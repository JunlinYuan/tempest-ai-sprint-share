"""Second look at the frames for a particle that a linked track misses inside its span (link.second_search_odds)."""
from __future__ import annotations
import contextlib, math
from pathlib import Path
from typing import Any, Callable, Iterator
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from tempest_track._sheet_model import parse_sheet_model, sheet_model_weight_uncentered_array
from tempest_track.contracts import map_raw_frame
from tempest_track.depth import depth_sheet_vals, sheet_halves_sl
from tempest_track.detect import _pix_var, load_detect_inputs, prepare_frame
from tempest_track.ingest import open_stack
from tempest_track.render import FWHM_TO_SIGMA, sheet_exponents, sheet_exposure_weight

_soft = lambda r: np.sign(r) * np.sqrt(5.0 * np.log1p(r * r / 4.0))  # residual whose half square is Student-t with 4 degrees of freedom


@contextlib.contextmanager
def looker(setup_p: Path, manifest_p: Path, vals: dict[str, Any], trk_depth: dict[str, Any] | None) -> Iterator[tuple[Any, ...]]:
    """What SecondSearch needs beside the tracks: a reader of one sweep's forward slices in time order (times, depth coordinates,
    background-free images, saturation masks and background levels, as the detector prepares them), the sheet, the detector's settings."""
    cfg, sw = load_detect_inputs(setup_p, manifest_p), vals["sweep"]; fwd, n = sorted(int(i) for i in sw["forward_slice_indices"]), int(cfg["manifest"]["n_frames"])
    with open_stack(manifest_p) as stack:
        def read(s: int) -> tuple[np.ndarray, ...]:
            fr = [cfg["phase"] + s * cfg["fps"] + i for i in fwd]; raw = [stack[f] for f in fr]; pre = [prepare_frame(im, f, cfg) for f, (_, im) in zip(fr, raw)]
            return (np.array([t for t, _ in raw], float), np.array([map_raw_frame(f, n, sw)["z_sl"] for f in fr], float),
                    np.stack([p[0] for p in pre]), np.stack([p[1] for p in pre]), np.array([p[2] for p in pre], float))
        yield read, sheet_weight(vals, trk_depth), {**cfg, "n_fwd": len(fwd)}


def sheet_weight(vals: dict[str, Any], trk_depth: dict[str, Any] | None) -> Callable[[np.ndarray, float], np.ndarray]:
    """Light of a particle at depth z in each slice, relative to its brightness, by the sheet the depth fit uses."""
    vals = depth_sheet_vals(vals, trk_depth); cam, sw, opt = vals["camera"], vals["sweep"], vals["optics"]; dz = float(sw["slice_spacing_mm"])
    hd = 0.5 * float(cam["exposure_us"]) * 1e-6 * float(cam["frame_rate_hz"]); sm = parse_sheet_model(opt, dz, len(sw["forward_slice_indices"]))
    if sm is not None: return lambda c, z: sheet_model_weight_uncentered_array(c - hd - z + sm.d_cm, c + hd - z + sm.d_cm, sm)
    f = float(opt["sheet_fwhm_mm"]) / dz; up, dn = sheet_halves_sl(vals) or (None, None); be = sheet_exponents(opt)
    return lambda c, z: np.array([sheet_exposure_weight(z, z, v - hd, v + hd, f * FWHM_TO_SIGMA, f, opt["sheet_profile"], sigma_up=up, sigma_down=dn, betas=be) for v in c])


class SecondSearch:
    """Fits the pixels of one sweep with the particles whose tracks pass there, each a Gaussian spot of the setup's width
    that moves along its track's path and is lit by the sheet. Path: the cubic through the track's two observations
    on each side of the gap. Prior of each particle: its path and its track's median brightness, each in the noise the same
    prediction has on the run's own tracks (the path Student-t with 4 degrees of freedom, the log brightness normal)."""
    def __init__(self, tr: dict[str, np.ndarray], read: Callable[[int], tuple[np.ndarray, ...]], weight: Callable[[np.ndarray, float], np.ndarray],
                 cfg: dict[str, Any], b_window: int) -> None:
        self.read, self.weight, self.cfg, self.bw, self.sd = read, weight, cfg, b_window, {}
        self.X = np.column_stack([tr["x_px"], tr["y_px"], tr["z_sl"]]).astype(float); self.t, self.b, self.sw = np.array(tr["t_s"], float), np.array(tr["brightness"], float), np.array(tr["frame"])
        self.rows = {int(k): (r := np.flatnonzero(tr["track_id"] == k))[np.argsort(self.sw[r], kind="stable")] for k in np.unique(tr["track_id"])}

    def path(self, r: np.ndarray, i: int, j: int) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Cubic through r[i-2:i] and r[j:j+2] (rows of one track): times, positions; and the median brightness around."""
        if i < 2 or j + 2 > r.size: return None
        q = np.r_[r[i - 2:i], r[j:j + 2]]
        if np.any(np.diff(self.t[q]) <= 0): return None
        near = np.r_[r[max(i - self.bw // 2, 0):i], r[j:j + self.bw // 2]]
        return self.t[q], self.X[q], float(np.median(self.b[near]))

    @staticmethod
    def at(p: tuple[np.ndarray, np.ndarray, float], t: Any) -> np.ndarray:
        """Lagrange interpolation of the path at the times t."""
        t = np.atleast_1d(np.asarray(t, float)); L = [np.prod([(t - p[0][m]) / (p[0][k] - p[0][m]) for m in range(4) if m != k], axis=0) for k in range(4)]
        return sum(l[:, None] * x for l, x in zip(L, p[1]))

    def noise(self, gap: int) -> np.ndarray | None:
        """Robust scatter (x px, y px, z slices, log brightness) of the same prediction over a gap of `gap` sweeps on the run's own tracks."""
        if gap not in self.sd:
            e = []
            for r in self.rows.values():
                for i in range(2, r.size - gap - 1):
                    if self.sw[r[i + gap + 1]] - self.sw[r[i - 2]] != gap + 3 or (p := self.path(r, i, i + gap)) is None: continue
                    k = r[i + gap // 2]
                    if self.b[k] > 0 and p[2] > 0: e.append([*(self.X[k] - self.at(p, self.t[k])[0]), math.log(self.b[k] / p[2])])
            sd = 1.4826 * np.median(np.abs(np.asarray(e)), axis=0) if len(e) >= 30 else np.zeros(4); self.sd[gap] = sd if np.all(sd > 0) else None
        return self.sd[gap]

    def fit(self, s: int, comps: list[tuple[tuple[np.ndarray, np.ndarray, float], np.ndarray]], others: list[int] = []) -> dict[str, Any]:
        """Most likely positions of the particles `comps` (path, prior noise) in sweep s, and the log odds that the last one is
        there: against the same fit without it, with the pixel noise raised to the misfit of the full fit where there is signal.
        others: rows of the other particles in sweep s, whose light is taken as measured."""
        tk, ck, img, sat, bg = self.read(s); sig, K = self.cfg["sig0"], len(comps); o = np.argsort(ck)
        cs, ts = ck[o], tk[o]
        def when(z: float) -> float:  # depth to time, beyond the scan along its nearest two slices, as the depth stage
            j = 0 if z < cs[0] else -2
            return float(np.interp(z, cs, ts)) if cs[0] <= z <= cs[-1] else float(ts[j] + (ts[j + 1] - ts[j]) / (cs[j + 1] - cs[j]) * (z - cs[j]))
        start, P = [], [self.at(p, tk) for p, _ in comps]
        for p, _ in comps:
            z = float(np.mean(p[1][1:3, 2]))
            for _ in range(5): z = float(np.clip(self.at(p, when(z))[0, 2], -0.5, ck.max() + 0.5))
            start.append(z)
        here = np.array([self.at(p, when(z))[0] for (p, _), z in zip(comps, start)]); m = math.ceil(6 * sig) + 2; ny, nx = img.shape[1:]
        c0, c1, r0, r1 = (int(np.clip(v, 0, n - 1)) for v, n in ((here[:, 0].min() - m, nx), (here[:, 0].max() + m, nx), (here[:, 1].min() - m, ny), (here[:, 1].max() + m, ny)))
        D, ok = img[:, r0:r1 + 1, c0:c1 + 1].copy(), ~sat[:, r0:r1 + 1, c0:c1 + 1]; cols, rws, g = np.arange(c0, c1 + 1), np.arange(r0, r1 + 1), math.sqrt(2) * sig
        edge = lambda a, v: 0.5 * (erf((a[None, :] + 0.5 - v[:, None]) / g) - erf((a[None, :] - 0.5 - v[:, None]) / g))
        fixed = np.zeros(D.shape)
        for i in others:
            x, y, z = self.X[i]
            if c0 - m <= x <= c1 + m and r0 - m <= y <= r1 + m: fixed += (self.b[i] * self.weight(ck, z))[:, None, None] * edge(rws, np.full(tk.size, y))[:, :, None] * edge(cols, np.full(tk.size, x))[:, None, :]
        def model(q: np.ndarray, ks: list[int]) -> np.ndarray:
            out = fixed.copy()
            for k, (dx, dy, z, la) in zip(ks, q.reshape(-1, 4)):
                w = math.exp(la) * self.weight(ck, z); out += w[:, None, None] * edge(rws, P[k][:, 1] + dy)[:, :, None] * edge(cols, P[k][:, 0] + dx)[:, None, :]
            return out
        def prior(q: np.ndarray, ks: list[int]) -> np.ndarray:
            r = np.array([np.array([dx, dy, z - self.at(comps[k][0], when(z))[0, 2], la - math.log(comps[k][0][2])]) / comps[k][1] for k, (dx, dy, z, la) in zip(ks, q.reshape(-1, 4))]).reshape(-1, 4)
            r[:, :3] = _soft(r[:, :3]); return r.ravel()
        var = lambda M: np.stack([_pix_var(np.maximum(f + b, 0.0), self.cfg) for f, b in zip(M, bg)])
        def solve(ks: list[int], V: np.ndarray, q0: np.ndarray) -> np.ndarray:
            if not ks: return q0
            return least_squares(lambda q: np.concatenate([((model(q, ks) - D) / np.sqrt(V))[ok], prior(q, ks)]), q0, x_scale=np.tile([0.1, 0.1, 0.1, 0.1], len(ks)), max_nfev=60).x
        full, less = list(range(K)), list(range(K - 1)); q = np.array([v for k in full for v in (0.0, 0.0, start[k], math.log(comps[k][0][2]))]); V = var(D)
        for _ in range(3): q = solve(full, V, q); V = var(model(q, full))
        M = model(q, full); lit = ok & (M > self.cfg["thr"]); s2 = max(1.0, float(np.sum((M - D)[lit] ** 2 / V[lit])) / max(1, int(lit.sum()) - 4 * K))
        V = V * s2; q = solve(full, V, q); q1 = min((solve(less, V, v) for v in (q[:-4], np.array([v for k in less for v in (0.0, 0.0, start[k], math.log(comps[k][0][2]))]))), key=lambda v: self._cost(model(v, less), D, V, ok, prior(v, less)))
        a, b = self._cost(model(q, full), D, V, ok, prior(q, full)), self._cost(model(q1, less), D, V, ok, prior(q1, less)); pos = []
        for k, (dx, dy, z, la) in enumerate(q.reshape(-1, 4)):
            tz = when(z); xy = self.at(comps[k][0], tz)[0, :2]; pos.append((tz, xy[0] + dx, xy[1] + dy, z, math.exp(la)))
        return {"log_odds": b - a, "pos": pos, "s2": s2, "prior": prior(q, full).reshape(-1, 4)}

    def run(self, odds: float) -> int:
        """Fill, in time order, the missing sweeps inside the tracks where the missing particle is at least `odds` times likelier there
        than not, and correct the positions of the particles its light was merged with (tracks within 6 spot widths; farther apart
        two spots do not overlap). A particle found outside the frame or the scan stays missing. Returns the sweeps filled."""
        ny, nx, z1, n = self.cfg["ny"] - 0.5, self.cfg["nx"] - 0.5, self.cfg["n_fwd"] - 0.5, 0
        for s, k in sorted((s, k) for k, r in self.rows.items() for a, b in zip(self.sw[r[:-1]], self.sw[r[1:]]) for s in range(int(a) + 1, int(b))):
            r = self.rows[k]; i = int(np.searchsorted(self.sw[r], s)); p, sd = self.path(r, i, i), self.noise(int(self.sw[r[i]] - self.sw[r[i - 1]]) - 1)
            if p is None or sd is None or self.noise(1) is None: continue
            here = {int(q[j]): (q, j) for q in self.rows.values() if (j := int(np.searchsorted(self.sw[q], s))) < q.size and self.sw[q[j]] == s}
            mates = [m for m in here if np.hypot(*(self.X[m, :2] - self.at(p, self.t[m])[0, :2])) < 6 * self.cfg["sig0"]]; paths = [self.path(here[m][0], here[m][1], here[m][1] + 1) for m in mates]
            if any(q is None for q in paths): continue
            f = self.fit(s, [(q, self.noise(1)) for q in paths] + [(p, sd)], [m for m in here if m not in mates]); P = np.array(f["pos"])
            if f["log_odds"] <= math.log(odds) or not np.all((P[:, 1:4] >= -0.5) & (P[:, 1:4] <= (nx, ny, z1))): continue
            for m, q in zip(mates, P): self.t[m], self.X[m], self.b[m] = q[0], q[1:4], q[4]
            self.rows[k] = np.insert(r, i, self.sw.size); n += 1
            self.sw, self.t, self.X, self.b = np.append(self.sw, s), np.append(self.t, P[-1, 0]), np.vstack([self.X, P[-1, 1:4]]), np.append(self.b, P[-1, 4])
        return n

    def tracks(self) -> dict[str, np.ndarray]:
        """The tracks with the filled rows, in sweep order."""
        tid = np.empty(self.sw.size, np.int64)
        for k, r in self.rows.items(): tid[r] = k
        o = np.argsort(self.sw, kind="stable"); return {"frame": self.sw[o], "t_s": self.t[o], "x_px": self.X[o, 0], "y_px": self.X[o, 1], "z_sl": self.X[o, 2], "track_id": tid[o], "brightness": self.b[o]}

    @staticmethod
    def _cost(M: np.ndarray, D: np.ndarray, V: np.ndarray, ok: np.ndarray, pr: np.ndarray) -> float:
        return 0.5 * float(np.sum((M - D)[ok] ** 2 / V[ok]) + np.sum(pr ** 2))
