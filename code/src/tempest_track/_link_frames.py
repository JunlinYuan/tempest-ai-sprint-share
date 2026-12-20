"""Corrections after linking that read the frames again: odd rows refitted (link.refit_odds) and rows at the image edge dropped
(link.edge_drop_probability).

look: the reader of _second_search.looker, (read, weight, cfg).
  read(sweep) -> (times s, depth coordinates in slices, background-free slices in counts (slice, row, column), saturation masks, background levels)
  of the sweep's forward slices; weight(depth coordinates, z) -> the sheet's light at each slice for a particle at depth z (slices);
  cfg: detector settings, of which these steps read sig0 (spot width, px), nx and ny (image size, px), thr (counts) and the noise keys of
  detect._pix_var (has_map, g_codes, g_levels, full_scale, gain, shot_n, read_n).
Each step fits the run's motion (_link_motion.Motion) and learns the spot model (spot width against depth, light scatter between slices) again from the
tracks it receives. Entries of link.correction_scales read: REFIT_KEYS, EDGE_KEYS."""
from __future__ import annotations

import math
from itertools import combinations, permutations
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf, ndtr

from tempest_track._link_motion import MOTION_KEYS, Motion, learnable
from tempest_track._second_search import _soft
from tempest_track.detect import _pix_var

MODEL_KEYS = MOTION_KEYS + ("motion_row_noise", "short_track_brightness_log", "model_edge_px", "model_alone_px", "model_prior_px", "slice_light_counts")
REFIT_KEYS = MODEL_KEYS + ("edge_noise_px", "row_noise", "prediction_floor", "prediction_cap", "top_speed_px", "neighbour_margin_px", "light_margin_px",
                           "same_place", "spot_log_width_px", "hold_noise", "move_min")
EDGE_KEYS = MODEL_KEYS + ("edge_band_px", "inside_px", "edge_noise_px", "edge_start_px", "edge_others_px", "row_noise", "edge_floor")


class _Spots:
    """Pixels of one sweep against a spot that moves along a path, and the spot model learnt from the run."""

    def __init__(self, look: tuple[Any, ...], scales: dict[str, Any]) -> None:
        self.read, self.weight, self.cfg = look
        self.scales = scales
        self.sig0 = float(self.cfg["sig0"])
        self.nx, self.ny = self.cfg["nx"], self.cfg["ny"]
        self.ws = None
        self.cr = 0.0
        self.cache = {}

    def frame(self, s: int) -> tuple[np.ndarray, ...]:
        if s not in self.cache:
            if len(self.cache) > 20:
                self.cache.clear()
            self.cache[s] = self.read(s)
        return self.cache[s]

    def spot(self, cols: np.ndarray, rws: np.ndarray, cx: np.ndarray, cy: np.ndarray, sig: float) -> np.ndarray:
        """Light of a round Gaussian spot of width sig (px) at (cx, cy) per slice, integrated over each pixel: (slice, row, column)."""
        g = math.sqrt(2) * sig
        e = lambda a, v: 0.5 * (erf((a[None, :] + 0.5 - v[:, None]) / g) - erf((a[None, :] - 0.5 - v[:, None]) / g))
        return e(rws, cy)[:, :, None] * e(cols, cx)[:, None, :]

    def width(self, z: float) -> tuple[float, float]:
        """Log spot width (px) at depth z and its scatter; the detector's width until the model is learnt."""
        if self.ws is None:
            return math.log(self.sig0), 0.3
        c, sd = self.ws
        return max(float(c(z)), math.log(0.3 * self.sig0)), sd

    def fit(self, s: int, x0: np.ndarray, vel: np.ndarray, prior: np.ndarray, sd: np.ndarray, lb: float, sb: float, others: Any = (), free: bool = True) -> tuple[Any, ...]:
        """Most likely centre (x, y, z), log brightness, log width and slice factors of one spot in sweep s. x0: start; vel: px per slice-time step
        (moves the spot during the sweep); prior and sd: path position and its noise; lb and sb: log brightness and its scatter; others: fixed light
        (x, y, z, brightness, velocity). Returns the estimate, its covariance, the variance factor and (model, data, mask, fixed light)."""
        tk, ck, img, sat, bg = self.frame(s)
        m = math.ceil(5 * self.sig0) + 1
        c0, c1, r0, r1 = max(0, int(x0[0]) - m), min(self.nx - 1, int(x0[0]) + m + 1), max(0, int(x0[1]) - m), min(self.ny - 1, int(x0[1]) + m + 1)
        D, ok = img[:, r0:r1 + 1, c0:c1 + 1], ~sat[:, r0:r1 + 1, c0:c1 + 1]
        cols, rws = np.arange(c0, c1 + 1), np.arange(r0, r1 + 1)
        fixed = np.zeros(D.shape)
        for x, y, z, b, v in others:
            fixed += (b * self.weight(ck, z))[:, None, None] * self.spot(cols, rws, x + v[0] * (ck - z), y + v[1] * (ck - z), math.exp(self.width(z)[0]))
        lit = np.flatnonzero(self.weight(ck, float(prior[2])) > 1e-3) if free and self.cr > 0 else np.empty(0, int)

        def model(p: np.ndarray) -> np.ndarray:
            w = math.exp(min(p[3], 15)) * self.weight(ck, p[2])
            if lit.size:
                w = w.copy()
                w[lit] *= np.exp(np.clip(p[5:], -2, 2))
            return fixed + w[:, None, None] * self.spot(cols, rws, p[0] + vel[0] * (ck - p[2]), p[1] + vel[1] * (ck - p[2]), math.exp(p[4]))

        def pr(p: np.ndarray) -> np.ndarray:
            lw, sw = self.width(p[2])
            return np.r_[_soft((p[:3] - prior) / sd), (p[3] - lb) / sb, (p[4] - lw) / sw, p[5:] / max(self.cr, 1e-3)]

        var = lambda M: np.stack([_pix_var(np.maximum(f + b, 0.0), self.cfg) for f, b in zip(M, bg)])
        p = np.r_[x0, lb, self.width(prior[2])[0], np.zeros(lit.size)]
        p[2] = prior[2]
        V = np.maximum(var(D), var(np.zeros(D.shape)))
        f = lambda q, V: np.concatenate([((model(q) - D) / np.sqrt(V))[ok], pr(q)])
        for _ in range(3):
            h = least_squares(f, p, args=(V,), x_scale=0.1, max_nfev=40)
            p = h.x
            M = model(p)
            V = var(M)
        on = ok & (M > self.cfg["thr"])
        s2 = max(1.0, float(np.sum((M - D)[on] ** 2 / V[on])) / max(1, int(on.sum()) - 5)) if on.any() else 1.0
        h = least_squares(f, p, args=(V * s2,), x_scale=0.1, max_nfev=40)
        C = np.linalg.pinv(h.jac.T @ h.jac)
        return h.x, C, s2, (M, D, ok, fixed)

    def learn(self, ph: Motion, rows: list[int]) -> None:
        """Spot width against depth (a lens: focus width, slope, focus depth) and the light's scatter between slices, from isolated rows inside the image."""
        W, Z, R = [], [], []
        prior_sd = np.full(3, float(self.scales["model_prior_px"]))
        for i in rows:
            k = ph.ids.index(int(ph.tid[i]))
            s = int(ph.sw[i])
            x = ph.px(ph.P[i])
            v = slope(ph, k, s)
            if not np.isfinite(v).all():
                continue
            q, C, s2, (M, D, ok, _) = self.fit(s, x, v, x, prior_sd, math.log(max(ph.b[i], 1.0)), 0.3)
            if not ok[M > self.cfg["thr"]].all():
                continue
            W.append(q[4])
            Z.append(q[2])
            a, b = M.sum((1, 2)), D.sum((1, 2))
            g = a > float(self.scales["slice_light_counts"])
            R += ((b[g] - a[g]) / a[g]).tolist()
        W, Z = np.array(W), np.array(Z)
        if W.size < 25:
            return
        law = lambda c, z: 0.5 * np.log(c[0] ** 2 + (c[1] * (z - c[2])) ** 2)
        best = min((least_squares(lambda c: np.r_[law(c, Z) - W], [0.7 * self.sig0, 0.1 * self.sig0, z0], loss="soft_l1", f_scale=0.05, x_scale=[0.1, 0.02, 1.0]) for z0 in (Z.min() - 2, np.median(Z), Z.max() + 2)), key=lambda h: h.cost)
        sd = 1.4826 * np.median(np.abs(law(best.x, Z) - W))
        self.ws = ((lambda z, c=best.x: law(c, z)), max(sd, 0.03))
        self.cr = float(np.clip(1.4826 * np.median(np.abs(R)), 0.02, 0.5)) if len(R) >= 30 else 0.1


def slope(ph: Motion, k: int, s: int) -> np.ndarray:
    """Motion of track k in sweep s in px per slice of depth scanned (the spot moves while the sheet passes)."""
    v = ph.V[k, s] / ph.u
    return v[:2] * ph.zt[1]


def _models(tr: dict[str, np.ndarray], meta: dict[str, Any], look: tuple[Any, ...], dt_sw: float, n_sweeps: int, scales: dict[str, Any]) -> tuple[Any, ...]:
    """The run's motion (with its clock and short tracks adopted) and spot model; rows as (x, y, z) and each row's distance inside the image edge (px)."""
    ph = Motion(tr, meta, dt_sw, n_sweeps, scales)
    ph.clock()
    sp = _Spots(look, scales)
    x = np.column_stack([tr["x_px"], tr["y_px"], tr["z_sl"]]).astype(float)
    D = np.column_stack([x[:, 0] + 0.5, sp.nx - 0.5 - x[:, 0], x[:, 1] + 0.5, sp.ny - 0.5 - x[:, 1]])
    d = D.min(axis=1)
    rng = np.random.default_rng(0)
    big = [i for i in ph.ids if ph.rows[i].size >= 50]
    cand = rng.permutation(np.concatenate([ph.rows[i] for i in big]))[:1500]
    pick = []
    for i in cand:
        o = np.flatnonzero(ph.sw == ph.sw[i])
        r = np.hypot(*(x[o, :2] - x[i, :2]).T)
        if d[i] > float(scales["model_edge_px"]) and np.sort(r)[1:2].min(initial=99) > float(scales["model_alone_px"]):
            pick.append(int(i))
        if len(pick) >= 160:
            break
    sp.learn(ph, pick)
    ph.adopt()
    return ph, sp, x, D, d


class _Refit:
    """Step 2: rows off the motion of their own track fitted again in the frames with every particle whose light reaches them."""

    def __init__(self, tr: dict[str, np.ndarray], meta: dict[str, Any], look: tuple[Any, ...], dt_sw: float, n_sweeps: int, odds: float, scales: dict[str, Any]) -> None:
        self.ph, self.sp, x, _, _ = _models(tr, meta, look, dt_sw, n_sweeps, scales)
        self.tr, self.odds, self.scales = tr, math.log(odds), scales
        ph = self.ph
        K, n = len(ph.ids), ph.n
        self.B = np.full((K, n), np.nan)
        self.Q = np.full((K, n, 3), np.nan)
        self.new = np.zeros((K, n), bool)
        for k, i in enumerate(ph.ids):
            r = ph.rows[i]
            self.B[k, ph.sw[r]] = np.log(np.maximum(ph.b[r], 1.0))
            self.Q[k, ph.sw[r]] = x[r]
        self.odd = np.zeros((K, n), bool)
        self.done = set()
        self.others = []
        self.dead = np.zeros((K, n), bool)
        e = self.resid()  # how odd a row is: the run's scatter of positions and of brightness about its level
        self.sd = 1.4826 * np.nanmedian(np.abs(e), axis=(0, 1))
        self.level()
        self.sb = 1.4826 * float(np.nanmedian(np.abs(self.B - self.lev)))

    def out(self) -> dict[str, np.ndarray]:
        """The tracks: measured rows untouched, fitted rows as fitted, in sweep order."""
        ph = self.ph
        k, s = np.nonzero(np.isfinite(ph.T))
        row = ph.at_row[k, s]
        c = {"frame": s, "t_s": ph.T[k, s] * ph.dt, "x_px": self.Q[k, s, 0], "y_px": self.Q[k, s, 1], "z_sl": self.Q[k, s, 2], "track_id": np.array(ph.ids)[k], "brightness": np.exp(self.B[k, s])}
        m = ~self.new[k, s]
        o = np.argsort(s, kind="stable")
        for q in ("t_s", "brightness"):
            c[q][m] = np.asarray(self.tr[q], float)[row[m]]
        return {q: v[o] for q, v in c.items()}

    def edge(self, p: np.ndarray) -> float:
        return min(p[0] + 0.5, self.sp.nx - 0.5 - p[0], p[1] + 0.5, self.sp.ny - 0.5 - p[1])

    # ---- how odd is a row
    def level(self) -> None:
        """Median log brightness of the 11 sweeps around each sweep, its own left out."""
        K, n = self.B.shape
        pad = np.pad(self.B, ((0, 0), (5, 5)), constant_values=np.nan)
        w = np.stack([pad[:, i:i + n] for i in range(11) if i != 5])
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.lev = np.nanmedian(w, axis=0)

    def resid(self) -> np.ndarray:
        """Every row against the cubic through the two rows on each side (nan where one is missing), px and slices."""
        T, X = self.ph.T, self.Q
        e = np.full(X.shape, np.nan)
        t = T[:, 2:-2]
        tn = [T[:, 2 + o:T.shape[1] - 2 + o] for o in (-2, -1, 1, 2)]
        Xn = [X[:, 2 + o:X.shape[1] - 2 + o] for o in (-2, -1, 1, 2)]
        p = 0
        for a in range(4):
            c = 1.0
            for b in range(4):
                if b != a:
                    c = c * (t - tn[b]) / (tn[a] - tn[b])
            p = p + c[..., None] * Xn[a]
        e[:, 2:-2] = X[:, 2:-2] - p
        return e

    def score(self) -> np.ndarray:
        """How odd each row is: its miss from the cubic or from its brightness level, in the run's scatter (0 where there is no row)."""
        with np.errstate(invalid="ignore"):
            e = np.nanmax(np.abs(np.nan_to_num(self.resid())) / self.sd, axis=2)
        self.level()
        b = np.abs(np.nan_to_num(self.B - self.lev)) / self.sb
        c = np.maximum(e, b)
        c[~np.isfinite(self.ph.T)] = 0
        return c

    # ---- prediction and fit
    def predict(self, k: int, s: int, W: int = 7) -> dict[str, Any] | None:
        """Where track k should be in sweep s from its other rows within W sweeps (odd ones left out) and the motion; None when it cannot be told."""
        ph, sc = self.ph, self.scales
        lo, hi = max(s - W, 0), min(s + W, ph.n - 1)
        sw = np.arange(lo, hi + 1)
        use = np.isfinite(ph.T[k, sw]) & (sw != s) & ~self.odd[k, sw]
        if use.sum() < 3:
            return None
        g = np.flatnonzero(use)
        a, z = min(lo + g[0], s), max(lo + g[-1], s)
        use = use[a - lo:z - lo + 1]
        sx = np.abs(ph.u) * np.asarray(sc["row_noise"], float)
        r = np.arange(a, z + 1)
        far = np.array([self.edge(q) if np.isfinite(q[0]) else 9.0 for q in self.Q[k, r]]) < float(sc["edge_noise_px"])
        fit = self.new[k, r]
        h = ph.path(k, a, z, use, sx * np.where(far & ~fit, 4.0, 1.0)[:, None], ph.sa(k))
        if h is None:
            return None
        if not np.isfinite(h[3][s - a]).all() or np.any(h[3][s - a] / np.abs(ph.u) > float(sc["prediction_cap"])):
            return None
        j = s - a
        q = np.arange(max(0, s - 12), min(ph.n, s + 13))
        b = self.B[k, q]
        ok = np.isfinite(b) & (q != s) & ~self.odd[k, q]
        if ok.sum() < 3:
            return None
        return {"k": k, "x": ph.px(h[1][j]), "sd": np.maximum(h[3][j] / np.abs(ph.u), list(sc["prediction_floor"])), "v": (h[2][j] / ph.u * ph.zt[1])[:2], "lb": float(np.median(b[ok]))}

    def fit(self, s: int, C: list[dict[str, Any]], starts: Any = None, V: Any = None, box: Any = None, only: bool = False, pix: bool = False) -> dict[str, Any]:
        """Most likely positions of the particles C (predictions) in sweep s: rows x, y, z, log brightness, log width; cost with its pixel variances.
        pix: the pixels alone decide, no prior from path, brightness or width (positions marked "hard" are held where they are). Returns p, cost,
        V, box, f (cost of any parameters) and fp (cost of the pixels alone)."""
        sp = self.sp
        tk, ck, img, sat, bg = sp.frame(s)
        m = math.ceil(5 * sp.sig0) + 1
        c = np.array([q["x"] for q in C])
        n = len(C)
        if box is None:
            box = (*(int(np.clip(v, 0, sp.nx - 1)) for v in (c[:, 0].min() - m, c[:, 0].max() + m + 1)), *(int(np.clip(v, 0, sp.ny - 1)) for v in (c[:, 1].min() - m, c[:, 1].max() + m + 1)))
        c0, c1, r0, r1 = box
        D, ok = img[:, r0:r1 + 1, c0:c1 + 1], ~sat[:, r0:r1 + 1, c0:c1 + 1]
        cols, rws = np.arange(c0, c1 + 1), np.arange(r0, r1 + 1)
        w_lo, w_hi = (float(v) for v in self.scales["spot_log_width_px"])
        one = lambda p, q: (math.exp(min(p[3], 15)) * sp.weight(ck, p[2]))[:, None, None] * sp.spot(cols, rws, p[0] + q["v"][0] * (ck - p[2]), p[1] + q["v"][1] * (ck - p[2]), math.exp(np.clip(p[4], w_lo, w_hi)))
        fixed = np.zeros(D.shape)
        for x, y, z, b, v in self.others:
            fixed += (b * sp.weight(ck, z))[:, None, None] * sp.spot(cols, rws, x + v[0] * (ck - z), y + v[1] * (ck - z), math.exp(sp.width(z)[0]))
        model = lambda p: sum((one(a, q) for a, q in zip(p.reshape(-1, 5), C)), fixed)

        def pr(p: np.ndarray) -> np.ndarray:
            r = []
            for a, q in zip(p.reshape(-1, 5), C):
                lw, sw = sp.width(a[2])
                u = (a[:3] - q["x"]) / q["sd"]
                r += [*u] if pix and q.get("hard") else [] if pix else [*(u if q.get("hard") else _soft(u)), (a[3] - q["lb"]) / self.sb, (a[4] - lw) / sw]
            return np.array(r)

        var = lambda M: np.stack([_pix_var(np.maximum(f + b, 0.0), sp.cfg) for f, b in zip(M, bg)]) + (sp.cr * M) ** 2
        f = lambda p, V: np.concatenate([((model(p) - D) / np.sqrt(V))[ok], pr(p)])
        cost = lambda p, V: 0.5 * float(np.sum(f(p, V) ** 2))
        given = V is not None
        base = np.concatenate([np.r_[q["x"], q["lb"], sp.width(q["x"][2])[0]] for q in C])
        best = None
        for st in ([] if only else [base]) + [np.concatenate([np.r_[x, q["lb"], sp.width(x[2])[0]] for x, q in zip(x0, C)]) for x0 in (starts or [])]:
            p, U = st, V if given else np.maximum(var(model(st)), var(D))
            for _ in range(1 if given else 3):
                p = least_squares(f, p, args=(U,), x_scale=0.1, max_nfev=30).x
                if not given:
                    U = var(model(p))
            q = cost(p, U) + (0.0 if given else 0.5 * float(np.sum(np.log(U[ok]))))
            if best is None or q < best[0]:
                best = (q, p, U)
        _, p, U = best
        M = model(p)
        on = ok & (M > sp.cfg["thr"])
        if not given:
            s2 = max(1.0, float(np.sum((M - D)[on] ** 2 / U[on])) / max(1, int(on.sum()) - 4 * n)) if on.any() else 1.0
            U = U * s2
            p = least_squares(f, p, args=(U,), x_scale=0.1, max_nfev=30).x
        return {"p": p.reshape(-1, 5), "cost": cost(p, U), "V": U, "box": box, "f": lambda q: cost(q, U),
                "fp": lambda q: 0.5 * float(np.sum((((model(q) - D) / np.sqrt(U))[ok]) ** 2))}

    def put(self, k: int, s: int, p: np.ndarray) -> None:
        ph = self.ph
        self.Q[k, s] = p[:3]
        self.B[k, s] = p[3]
        ph.T[k, s] = s + ph.zt[0] + ph.zt[1] * p[2]
        ph.X[k, s] = ph.o + ph.u * p[:3]
        self.new[k, s] = True
        self.odd[k, s] = False
        ph._vel(k)

    def drop(self, k: int, s: int) -> None:
        self.Q[k, s] = np.nan
        self.B[k, s] = np.nan
        self.ph.T[k, s] = np.nan
        self.ph.X[k, s] = np.nan
        self.new[k, s] = False
        self.dead[k, s] = True
        self.ph._vel(k)

    def sweep(self, s: int, k0: int) -> None:
        """Fits sweep s around track k0 with the tracks that pass there, those that miss the sweep too, and acts on what it finds."""
        if self.dead[k0, s]:
            return
        P = self.predict(k0, s)
        if P is None:
            return
        C, ph, sc = [P], self.ph, self.scales
        R = 4 * self.sp.sig0 + float(sc["neighbour_margin_px"])
        top = float(sc["top_speed_px"])
        for k in range(len(ph.ids)):
            if k == k0 or self.dead[k, s]:
                continue
            near = [q for q in (s, s - 1, s + 1, s - 2, s + 2, s - 3, s + 3) if 0 <= q < ph.n and np.isfinite(ph.T[k, q])]
            if not near or np.hypot(*(self.Q[k, near[0], :2] - P["x"][:2])) > R + top * abs(near[0] - s):
                continue
            here = np.isfinite(ph.T[k, s])
            inside = np.isfinite(ph.T[k, max(0, s - 6):s]).any() and np.isfinite(ph.T[k, s + 1:s + 7]).any()
            if not here and not inside:
                continue
            q = self.predict(k, s)
            if q is not None and np.hypot(*(q["x"][:2] - P["x"][:2])) <= R:
                C.append(q)
        C = C[:1] + sorted(C[1:], key=lambda q: np.hypot(*(q["x"][:2] - P["x"][:2])))[:3]
        have = [np.isfinite(ph.T[q["k"], s]) for q in C]
        self.others = self.light(s, C)
        now = [self.Q[q["k"], s] if h else q["x"] for q, h in zip(C, have)]
        f = self.fit(s, C, [now])
        f = self.named(s, C, f, have)
        if f is None:
            return
        p = f["p"]
        if not np.isfinite(p).all() or np.any(p[:, 2] < -0.5) or np.any(p[:, 2] > self.sp.cfg["n_fwd"] - 0.5):
            return
        acts = []
        move_min = list(sc["move_min"])
        for j, q in enumerate(C):  # is this particle's light there at all: the same pixels without it
            k = q["k"]
            inner = self.edge(p[j])
            if have[j] and j == 0 or not have[j]:
                rest = [c for i, c in enumerate(C) if i != j]
                gain = (self.fit(s, rest, [p[[i for i in range(len(C)) if i != j], :3]], f["V"], f["box"])["cost"] if rest else self.empty(s, C, f)) - f["cost"]
            else:
                gain = math.inf
            if not have[j] and gain > self.odds and inner > 0 and self.alone(s, C, f, j) > self.odds:
                acts.append(("fill", k, p[j]))
            elif have[j] and (inner <= 0 or gain < self.odds / 3 and not (np.isfinite(ph.T[k, max(0, s - 4):s]).any() and np.isfinite(ph.T[k, s + 1:s + 5]).any())):
                acts.append(("drop", k, p[j]))
            elif have[j]:
                d = np.abs(p[j, :3] - self.Q[k, s])
                z = p.copy()
                z[j, :3] = self.Q[k, s]
                h = self.hold(s, C, f, j, self.Q[k, s])
                was = min(f["f"](z.ravel()), f["f"](h))
                cam = min(f["fp"](z.ravel()), f["fp"](h), f["fp"](self.hold(s, C, f, j, self.Q[k, s], pix=True))) - f["fp"](p.ravel())  # the frames alone must prefer the new place
                if was - f["cost"] > self.odds and cam > self.odds and np.any(d > move_min):
                    acts.append(("move", k, p[j]))
        for a, k, q in acts:
            if a in ("fill", "move"):
                self.put(k, s, q)
            else:
                self.drop(k, s)

    def hold(self, s: int, C: list[dict[str, Any]], f: dict[str, Any], j: int, x: np.ndarray, pix: bool = False) -> np.ndarray:
        """Parameters with particle j kept at x, the rest free (pix: fitted to the pixels alone, j held fast so nothing adapts to a drift)."""
        D = [dict(q) for q in C]
        D[j]["x"] = np.array(x)
        D[j]["sd"] = np.full(3, 1e-4 if pix else float(self.scales["hold_noise"]))
        D[j]["hard"] = True
        st = f["p"][:, :3].copy()
        st[j] = x
        w = np.array([self.Q[q["k"], s] if np.isfinite(self.Q[q["k"], s, 0]) else r for q, r in zip(C, f["p"][:, :3])])
        w[j] = x
        h = self.fit(s, D, [st, w], f["V"], f["box"], only=True, pix=pix)
        p = h["p"].copy()
        p[j, :3] = x
        return p.ravel()

    def alone(self, s: int, C: list[dict[str, Any]], f: dict[str, Any], j: int) -> float:
        """How much better the pixels are with particle j than with the others alone, refitted to the pixels without any prior, starting also with
        each neighbour on j's spot: a fill is made by the frames."""
        rest = [c for i, c in enumerate(C) if i != j]
        now = f["fp"](f["p"].ravel())
        if not rest:
            z = f["p"].copy()
            z[j, 3] = -20.0
            return f["fp"](z.ravel()) - now
        o = [i for i in range(len(C)) if i != j]
        a = f["p"][o, :3]
        st = [a] + [np.where(np.arange(len(o))[:, None] == m, f["p"][j, :3], a) for m in range(len(o))]
        return self.fit(s, rest, st, f["V"], f["box"], only=True, pix=True)["cost"] - now

    def light(self, s: int, C: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        """Rows of sweep s of the tracks not being fitted whose light reaches the fit: (x, y, z, brightness, velocity), held fixed."""
        ph, out = self.ph, []
        c = np.array([q["x"][:2] for q in C])
        m = 10 * self.sp.sig0 + float(self.scales["light_margin_px"])
        for k in np.flatnonzero(np.isfinite(ph.T[:, s])):
            x = self.Q[k, s]
            if any(q["k"] == k for q in C) or np.min(np.abs(c - x[:2]).max(axis=1)) > m:
                continue
            v = slope(ph, k, s)
            out.append((*x, math.exp(self.B[k, s]), v if np.isfinite(v).all() else np.zeros(2)))
        return out

    def named(self, s: int, C: list[dict[str, Any]], f: dict[str, Any], have: list[bool]) -> dict[str, Any] | None:
        """The fit with every particle beside its own row: who is who is decided by the tracks, not here. None when it does not hold."""
        j = [i for i, h in enumerate(have) if h]
        if len(j) < 2:
            return f
        same = float(self.scales["same_place"])
        old = np.array([self.Q[C[i]["k"], s] for i in j])
        far = lambda p: min(permutations(range(len(j))), key=lambda o: sum(np.linalg.norm(p[j[a], :3] - old[b]) for b, a in enumerate(o)))
        for turn in range(2):
            o = far(f["p"])
            q = f["p"][j, :3]
            if any(np.all(np.abs(q[a] - q[b]) < same) for a, b in combinations(range(len(j)), 2)):
                st = old
            elif o == tuple(range(len(j))):
                return f
            else:
                st = q[list(o)]
            if turn:
                return None
            x = f["p"][:, :3].copy()
            x[j] = st
            f = self.fit(s, C, [x], only=True)
            if not np.isfinite(f["p"]).all():
                return None

    def empty(self, s: int, C: list[dict[str, Any]], f: dict[str, Any]) -> float:
        """Cost with the one particle's light switched off, its brightness prior left out."""
        z = f["p"].ravel().copy()
        z[3] = -20.0
        pr = 0.5 * ((z[3] - C[0]["lb"]) / self.sb) ** 2
        return f["f"](z) - pr

    # ---- the order of work
    def run(self, limit: float = 6.0, passes: int = 4) -> dict[str, np.ndarray]:
        """Odd rows first, the oddest of its neighbourhood first, up to `passes` times; then sweeps missing inside a track and the rows at its ends."""
        for _ in range(passes):
            c = self.score()
            self.odd = c > limit
            todo = sorted(((-c[k, s], k, s) for k, s in zip(*np.nonzero(self.odd)) if (k, s) not in self.done))
            for _, k, s in todo:
                if c[k, s] < np.nanmax(c[k, max(0, s - 2):s + 3]) - 1e-9 and any((k, q) not in self.done for q in range(max(0, s - 2), s + 3) if c[k, q] > c[k, s]):
                    continue
                self.done.add((k, s))
                self.sweep(int(s), int(k))
            if not todo:
                break
        self.odd = self.score() > limit
        for k in range(len(self.ph.ids)):
            s = np.flatnonzero(np.isfinite(self.ph.T[k]))
            for a, b in zip(s[:-1], s[1:]):
                if 1 < b - a <= 6:
                    for q in range(a + 1, b):
                        self.sweep(int(q), k)
            for q in (*s[:2], *s[-2:]):
                if 0 < q < self.ph.n - 1 and s.size >= 6:
                    self.sweep(int(q), k)
        return self.out()


def refit_odd_rows(tr: dict[str, np.ndarray], meta: dict[str, Any], look: tuple[Any, ...], dt_sweep_s: float, n_sweeps: int, odds: float,
                   scales: dict[str, Any]) -> dict[str, np.ndarray]:
    """Step 2 of the corrections after linking (link.refit_odds). A row that is odd for its track (beyond 6 of the run's scatter from the cubic through
    two rows on each side, or from its brightness level) is fitted again in the pixels of its sweep with up to 3 neighbours, other light held fixed.
    A missing row is filled, or a row moved by at least move_min, when both the fit with its predicted path and brightness and the fit of the pixels
    alone prefer that by more than log(odds); a row the fit puts outside the image is dropped, and so is one whose light is not needed and whose track
    has no row within 4 sweeps on one side. Then sweeps missing inside tracks (gaps up to 6) and the two rows at each track end are fitted the same way.
    tr: tracks columns, sweeps 0 .. n_sweeps - 1; meta: positions meta; look: see the module; scales: link.correction_scales (REFIT_KEYS).
    Returns new tracks in sweep order; unchanged when no track has 60 rows."""
    if not learnable(tr):
        return tr
    return _Refit(tr, meta, look, dt_sweep_s, n_sweeps, odds, scales).run()


def drop_edge_rows(tr: dict[str, np.ndarray], meta: dict[str, Any], look: tuple[Any, ...], dt_sweep_s: float, n_sweeps: int, b_window: int,
                   probability: float, scales: dict[str, Any]) -> dict[str, np.ndarray]:
    """Step 4 of the corrections after linking (link.edge_drop_probability). Each row within edge_band_px of the image edge is judged: its path from
    the track's other rows within 8 sweeps and the motion, then a fit of its sweep's pixels, give the probability that its centre is outside the
    image. Rows above `probability` are dropped, the surest first; rows of the same track within 8 sweeps are then judged again without them.
    tr, meta, look, scales (EDGE_KEYS) as for refit_odd_rows; b_window: how many of the track's rows give its brightness. Unchanged when no track has 60 rows."""
    if not learnable(tr):
        return tr
    ph, sp, x, D, d = _models(tr, meta, look, dt_sweep_s, n_sweeps, scales)
    sw, tid, sc = ph.sw, ph.tid, scales
    inside, soft_px, start_px, others_px = (float(sc[k]) for k in ("inside_px", "edge_noise_px", "edge_start_px", "edge_others_px"))
    e = []
    lb_all = np.log(np.maximum(ph.b, 1.0))
    for r in ph.rows.values():
        r = r[d[r] > inside]
        for i in range(5, r.size - 5, 3):
            e.append(lb_all[r[i]] - np.median(lb_all[np.r_[r[i - 5:i], r[i + 1:i + 6]]]))
    sb = 1.4826 * float(np.median(np.abs(e))) if len(e) >= 30 else 0.3

    def judge(i: int, skip: Any = (), W: int = 8) -> float | None:
        """Probability that the centre of row i is outside the image, from its path (without the rows in skip) and its sweep's pixels."""
        k = ph.ids.index(int(tid[i]))
        s = int(sw[i])
        lo, hi = max(s - W, 0), min(s + W, ph.n - 1)
        sws = np.arange(lo, hi + 1)
        r = ph.at_row[k, sws]
        use = (r >= 0) & (sws != s)
        use &= ~np.isin(r, list(skip))
        if use.sum() < 3:
            return None
        g = np.flatnonzero(use)
        lo2, hi2 = min(lo + g[0], s), max(lo + g[-1], s)
        use = use[lo2 - lo:hi2 - lo + 1]
        sx, sa = np.abs(ph.u) * np.asarray(sc["row_noise"], float), ph.sa(k)
        rr = ph.at_row[k, lo2:hi2 + 1]
        inner = np.where(rr >= 0, d[rr], 9.0) > soft_px
        h = ph.path(k, lo2, hi2, use, np.where(inner[:, None], sx, 4 * sx), sa)
        if h is None:
            return None
        t, xs, v, sd = h
        j = s - lo2
        p = ph.px(xs[j])
        sd = np.maximum(sd[j] / np.abs(ph.u), float(sc["edge_floor"]))
        rows = ph.rows[ph.ids[k]]
        rows = rows[d[rows] > inside]
        rows = rows[np.argsort(np.abs(sw[rows] - s), kind="stable")[:b_window]]
        if rows.size < 3:
            return None
        lb = float(np.median(np.log(np.maximum(ph.b[rows], 1.0))))
        ei = int(np.argmin(D[i]))
        ax = ei // 2
        E = [-0.5, sp.nx - 0.5, -0.5, sp.ny - 0.5][ei]
        sg = -1 if ei % 2 else 1
        vel = v[j] / ph.u * ph.zt[1]
        oth = [(*x[q], ph.b[q], np.nan_to_num(slope(ph, ph.ids.index(int(tid[q])), s))) for q in np.flatnonzero(sw == s) if q != i and np.hypot(*(x[q, :2] - x[i, :2])) < others_px]
        q, C, s2, _ = sp.fit(s, np.r_[np.clip(p[:2], x[i, :2] - start_px, x[i, :2] + start_px), p[2]], vel[:2], p, sd, lb, sb, oth)
        u, su = sg * (q[ax] - E), math.sqrt(max(C[ax, ax], 1e-6))
        return float(ndtr(-u / su))

    def log_odds(p: float) -> float:
        p = min(max(float(p), 1e-3), 1 - 1e-3)
        return math.log(p / (1 - p))

    score = lambda i, gone=(): (lambda q: log_odds(q) if q is not None else None)(judge(i, gone))
    gone = set()
    res = {i: score(i) for i in (int(i) for i in np.flatnonzero(d < float(sc["edge_band_px"])))}
    lim = log_odds(probability)
    while True:
        bad = [i for i in res if res[i] is not None and res[i] > lim]
        if not bad:
            break
        i = max(bad, key=lambda q: res[q])
        gone.add(i)
        res.pop(i)
        for q in [q for q in res if tid[q] == tid[i] and abs(sw[q] - sw[i]) <= 8]:
            res[q] = score(q, gone)
    keep = np.ones(sw.size, bool)
    keep[list(gone)] = False
    return {k: v[keep] for k, v in tr.items()}
