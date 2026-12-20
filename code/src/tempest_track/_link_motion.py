"""Equations of motion learnt from one run's own tracks, and the exchange test at close passes that uses them (link.motion_exchange_odds).

Motion: every track's acceleration is fitted as a function of its position and velocity (trap, drag, rotation) and of the other particles' positions
(pair-force terms, distance and height dependent). These are predictions used to decide links, not measured forces. Positions in mm, times in sweeps.
exchange_by_motion: two tracks exchange their rows at a close pass when the exchange scores better than the rows as linked by more than log(odds).

Entries of link.correction_scales read here: pair_ranges_mm and pair_min_mm (Motion), close_pass_px (exchange_by_motion), motion_row_noise
(Motion.sa) and short_track_brightness_log (Motion.adopt), the last two only by the frame steps (_link_frames)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from tempest_track.contracts import pixels_to_meters

LEARN_ROWS = 60  # a step learns nothing from a run without a track this long; it returns the tracks unchanged
OWN_ROWS = 300  # a track with this many usable rows gets its own equations of motion, the others the pooled ones
LEVEL_WINDOWS = (40, 80, 160, 320)  # sweeps over which brightness and depth levels are compared before and after a pass
MOTION_KEYS = ("pair_ranges_mm", "pair_min_mm")
EXCHANGE_KEYS = MOTION_KEYS + ("close_pass_px",)


def learnable(tr: dict[str, np.ndarray]) -> bool:
    """True when the run has a track with at least LEARN_ROWS rows."""
    tid = np.asarray(tr["track_id"])
    return tid.size > 0 and int(np.unique(tid, return_counts=True)[1].max()) >= LEARN_ROWS


class Motion:
    """The run's equations of motion. tr: tracks; meta: positions meta (pixels_to_meters); dt_sw: s per sweep; scales: link.correction_scales.
    Dense tables over tracks (k, in sorted track ids) and sweeps: T time (sweeps), X position (mm), V velocity (mm per sweep), at_row row index."""

    def __init__(self, tr: dict[str, np.ndarray], meta: dict[str, Any], dt_sw: float, n_sweeps: int, scales: dict[str, Any]) -> None:
        self.meta, self.dt, self.n, self.scales = meta, dt_sw, n_sweeps, scales
        self.lam, self.r_min = tuple(float(v) for v in scales["pair_ranges_mm"]), float(scales["pair_min_mm"])
        x, y, z = pixels_to_meters(tr["x_px"], tr["y_px"], tr["z_sl"], meta)
        self.P = 1e3 * np.column_stack([x, y, z])
        self.t = np.asarray(tr["t_s"], float) / dt_sw
        self.sw = np.asarray(tr["frame"])
        tid = np.asarray(tr["track_id"])
        self.tid = tid
        self.b = np.asarray(tr["brightness"], float)
        self.rows = {int(k): (r := np.flatnonzero(tid == k))[np.argsort(self.sw[r], kind="stable")] for k in np.unique(tid)}
        p0 = np.array(pixels_to_meters(np.zeros(1), np.zeros(1), np.zeros(1), meta)).ravel() * 1e3
        p1 = np.array(pixels_to_meters(np.ones(1), np.ones(1), np.ones(1), meta)).ravel() * 1e3
        self.o, self.u = p0, p1 - p0  # mm of pixel 0 and per pixel or slice
        self.c = np.median(self.P, axis=0)
        self.s = np.maximum(1.4826 * np.median(np.abs(self.P - self.c), axis=0), 1e-6)
        self.ids = sorted(self.rows)
        K = len(self.ids)
        self.T = np.full((K, n_sweeps), np.nan)
        self.X = np.full((K, n_sweeps, 3), np.nan)
        self.at_row = np.full((K, n_sweeps), -1)
        for k, i in enumerate(self.ids):
            r = self.rows[i]
            self.T[k, self.sw[r]] = self.t[r]
            self.X[k, self.sw[r]] = self.P[r]
            self.at_row[k, self.sw[r]] = r
        self.V = np.full_like(self.X, np.nan)
        for k in range(K):
            self._vel(k)
        self._fit()

    def _vel(self, k: int) -> None:
        """Velocity of track k at its rows: slope of the parabola through three neighbouring rows, one-sided at an end; gaps of up to 5 sweeps bridged."""
        s = np.flatnonzero(np.isfinite(self.T[k]))
        self.V[k] = np.nan
        if s.size < 3:
            return
        t, x = self.T[k, s], self.X[k, s]
        j = np.clip(np.arange(s.size), 1, s.size - 2)
        a, b, c = t[j - 1], t[j], t[j + 1]
        u = t
        with np.errstate(all="ignore"):
            v = x[j - 1] * ((2 * u - b - c) / ((a - b) * (a - c)))[:, None] + x[j] * ((2 * u - a - c) / ((b - a) * (b - c)))[:, None] + x[j + 1] * ((2 * u - a - b) / ((c - a) * (c - b)))[:, None]
        v[(s[j + 1] - s[j - 1]) > 7] = np.nan
        self.V[k, s] = v

    def others(self, k: int, sw: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Positions of all other tracks at the times t (one per sweep in sw): the nearest row within 2 sweeps moved by its velocity."""
        X, d = np.full((len(self.ids), len(sw), 3), np.nan), np.full((len(self.ids), len(sw)), np.inf)
        for o in (0, -1, 1, -2, 2):
            q = np.asarray(sw) + o
            g = (q >= 0) & (q < self.n)
            qq = np.clip(q, 0, self.n - 1)
            dt = t[None] - self.T[:, qq]
            y = self.X[:, qq] + self.V[:, qq] * dt[..., None]
            ok = g[None] & np.isfinite(y).all(axis=2) & (np.abs(dt) < d)
            X[ok] = y[ok]
            d[ok] = np.abs(dt)[ok]
        X[k] = np.nan
        return X

    def feats(self, k: int, sw: np.ndarray, t: np.ndarray, x: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
        """Features of the acceleration of track k, one array (n, F) per axis: trap and drag terms, and pair-force terms of the other tracks."""
        u = (x - self.c) / self.s
        one = np.ones(len(u))
        base = np.column_stack([one, u, u ** 2, u[:, 0] * u[:, 1], u[:, 0] * u[:, 2], u[:, 1] * u[:, 2], u[:, 2] ** 3, v])
        O = self.others(k, sw, t)
        D = x[None] - O
        r = np.sqrt(np.nansum(D ** 2, axis=2))
        bad = ~np.isfinite(D).all(axis=2)
        r = np.where(bad, 1.0, np.maximum(r, self.r_min))
        D = np.where(bad[..., None], 0.0, D)
        w = np.ones((len(self.ids), 1))
        B = [np.where(bad, 0.0, w * np.exp(-r / l) / r ** 2) for l in self.lam]
        pz = [np.sum(b, axis=0) for b in B]
        out = []
        for a in range(3):
            f = [np.sum(b * D[..., a], axis=0) for b in B]
            h = [np.sum(b * D[..., a] * D[..., 2], axis=0) for b in B]
            out.append(np.column_stack([base, *f, *h, *(pz if a == 2 else [])]) if a == 2 else np.column_stack([base, *f, *h]))
        return out

    def _second(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Rows of track k with both neighbours: (sweeps, second divided difference)."""
        ok = np.isfinite(self.T[k])
        s = np.flatnonzero(ok[1:-1] & ok[:-2] & ok[2:]) + 1
        t, x = self.T[k], self.X[k]
        h0, h1 = t[s] - t[s - 1], t[s + 1] - t[s]
        return s, 2 * ((x[s + 1] - x[s]) / h1[:, None] - (x[s] - x[s - 1]) / h0[:, None]) / (h0 + h1)[:, None]

    def _fit(self) -> None:
        """Robust ridge regression of every track's acceleration; tracks with fewer than OWN_ROWS rows use the pooled fit."""
        self.coef, data = {}, {}
        for k in range(len(self.ids)):
            s, a = self._second(k)
            if s.size < 20:
                continue
            q = np.unique(np.r_[s - 1, s, s + 1])
            F = self.feats(k, q, self.T[k, q], self.X[k, q], self.V[k, q])
            pos = np.searchsorted(q, s)
            G = [(f[pos - 1] + 10 * f[pos] + f[pos + 1]) / 12 for f in F]
            g = np.isfinite(a).all(axis=1) & np.all([np.isfinite(f).all(axis=1) for f in G], axis=0)
            data[k] = (s[g], a[g], [f[g] for f in G])
        big = [k for k in data if data[k][0].size >= OWN_ROWS]

        def solve(F: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            m, sd = F.mean(0), F.std(0)
            sd[sd < 1e-12] = np.inf
            H = np.column_stack([np.ones(len(F)), (F - m) / sd])
            w = np.ones(len(y))
            for _ in range(4):
                R = np.diag(np.r_[0.0, np.full(H.shape[1] - 1, 1e-4 * len(y))])
                c = np.linalg.solve(H.T @ (w[:, None] * H) + R, H.T @ (w * y))
                e = y - H @ c
                sg = 1.4826 * np.median(np.abs(e)) + 1e-12
                w = 1 / (1 + (e / (3 * sg)) ** 2) ** 2
            return c, m, sd, sg

        if not big:
            big = list(data)
        self.pool = [solve(np.vstack([data[k][2][a] for k in big]), np.concatenate([data[k][1][:, a] for k in big])) for a in range(3)] if big else None
        for k in data:
            self.coef[k] = [solve(data[k][2][a], data[k][1][:, a]) for a in range(3)] if data[k][0].size >= OWN_ROWS else self.pool
        self.data = data
        self.sd_acc = np.median([[c[3] for c in self.coef[k]] for k in big], axis=0) if big else None

    def acc(self, k: int, sw: np.ndarray, t: np.ndarray, x: np.ndarray, v: np.ndarray, coef: Any = None) -> np.ndarray:
        """Predicted acceleration (mm per sweep²) of track k at the given sweeps, times, positions and velocities."""
        F = self.feats(k, sw, t, x, v)
        c = coef or self.coef.get(k) or self.pool
        return np.column_stack([c[a][0][0] + ((F[a] - c[a][1]) / c[a][2]) @ c[a][0][1:] for a in range(3)])

    def path(self, k: int, lo: int, hi: int, use: np.ndarray, sx: np.ndarray, sa: np.ndarray, coef: Any = None) -> tuple[np.ndarray, ...] | None:
        """Most likely positions of track k in sweeps lo..hi from the rows in the sweeps `use` (bool over lo..hi) and the equations of motion.
        sx: noise of a measured position, sa: of the equations (per axis, mm and mm per sweep²). Returns times, positions, velocities, sd; None with
        fewer than 3 rows. Needs clock() first."""
        sw = np.arange(lo, hi + 1)
        n = sw.size
        T, X = self.T[k, sw].copy(), self.X[k, sw].copy()
        g = use & np.isfinite(T)
        if g.sum() < 3:
            return None
        near = np.flatnonzero(g)
        frac = float(np.median(T[g] - sw[g]))
        t = np.where(g, T, sw + frac)
        x = np.where(g[:, None], X, 0.0)  # start: parabola through the nearest rows
        for j in np.flatnonzero(~g):
            m = near[np.argsort(np.abs(near - j), kind="stable")[:4]]
            x[j] = [np.polyval(np.polyfit(m - j, X[m, a], 2), 0.0) for a in range(3)]
        sd = np.zeros((n, 3))
        sx = np.broadcast_to(np.asarray(sx, float), (n, 3))
        for _ in range(4):
            v = np.gradient(x, axis=0)
            h0, h1 = np.diff(t)[:-1, None], np.diff(t)[1:, None]
            v[1:-1] = ((x[2:] - x[1:-1]) / h1 * h0 + (x[1:-1] - x[:-2]) / h0 * h1) / (h0 + h1)
            v[0] = (x[1] - x[0]) / (t[1] - t[0])
            v[-1] = (x[-1] - x[-2]) / (t[-1] - t[-2])
            a = self.acc(k, sw, t, x, v, coef)
            A = np.zeros((n - 2, n))
            h0, h1 = t[1:-1] - t[:-2], t[2:] - t[1:-1]
            r = np.arange(n - 2)
            d = 0.5 * (h0 + h1)
            A[r, r] = 1 / (h0 * d)
            A[r, r + 2] = 1 / (h1 * d)
            A[r, r + 1] = -(1 / h0 + 1 / h1) / d
            rhs = (a[:-2] + 10 * a[1:-1] + a[2:]) / 12
            for ax in range(3):
                M = A.T @ A / sa[ax] ** 2 + np.diag(g / sx[:, ax] ** 2)
                y = A.T @ rhs[:, ax] / sa[ax] ** 2 + np.where(g, np.nan_to_num(X[:, ax]), 0.0) / sx[:, ax] ** 2
                C = np.linalg.inv(M)
                x[:, ax] = C @ y
                sd[:, ax] = np.sqrt(np.diag(C))
            zs = (x[:, 2] - self.o[2]) / self.u[2]
            t = np.where(g, T, sw + self.zt[0] + self.zt[1] * zs)
        return t, x, v, sd

    def adopt(self) -> None:
        """Short tracks take the equations of the long track that explains their motion, depth and brightness best and is not seen at the same time."""
        scale_b = float(self.scales["short_track_brightness_log"])
        big = [k for k in self.data if self.data[k][0].size >= OWN_ROWS]
        seen = np.isfinite(self.T)
        lb = np.log(np.maximum(self.b, 1.0))
        lev = {k: np.median(lb[self.rows[self.ids[k]]]) for k in range(len(self.ids))}
        zm = {k: np.nanmedian(self.X[k, :, 2]) for k in range(len(self.ids))}
        for k in range(len(self.ids)):
            if k in big:
                continue
            best = None
            for c in big:
                if (seen[k] & seen[c]).sum() > 2:
                    continue
                cost = ((lev[k] - lev[c]) / scale_b) ** 2 + ((zm[k] - zm[c]) / self.s[2]) ** 2
                if k in self.data and self.data[k][0].size >= 3:
                    s, a, F = self.data[k]
                    for ax in range(3):
                        co, m, sd, sg = self.coef[c][ax]
                        e = a[:, ax] - co[0] - ((F[ax] - m) / sd) @ co[1:]
                        cost += float(np.sum(np.log1p((e / sg) ** 2 / 4) * 5 + 2 * np.log(sg / self.sd_acc[ax])))
                if best is None or cost < best[0]:
                    best = (cost, c)
            if best is not None:
                self.coef[k] = self.coef[best[1]]

    def sa(self, k: int) -> np.ndarray:
        """Noise of the equations of track k (mm per sweep²): the fit's scatter less that of the measured rows (motion_row_noise)."""
        c = self.coef.get(k) or self.pool
        r = np.array([v[3] for v in c])
        n = np.abs(self.u) * np.asarray(self.scales["motion_row_noise"], float)
        return np.sqrt(np.maximum(r ** 2 - 6 * n ** 2, (0.3 * r) ** 2))

    def clock(self) -> None:
        """Time within the sweep as a line in depth, from the rows themselves."""
        z = (self.P[:, 2] - self.o[2]) / self.u[2]
        f = self.t - self.sw
        A = np.column_stack([np.ones(z.size), z])
        self.zt = np.linalg.lstsq(A, f, rcond=None)[0]

    def px(self, x: np.ndarray) -> np.ndarray:
        """mm to pixels and slices."""
        return (x - self.o) / self.u


class _Passes:
    """Close passes of two tracks and the score of an exchange there, from the paths and from each track's brightness and depth levels."""

    def __init__(self, tr: dict[str, np.ndarray], meta: dict[str, Any], dt_sw: float, n_sweeps: int, scales: dict[str, Any], pad: int = 4) -> None:
        self.tr, self.n, self.reach, self.pad = tr, n_sweeps, float(scales["close_pass_px"]), pad
        self.ph = ph = Motion(tr, meta, dt_sw, n_sweeps, scales)
        self.row = ph.at_row.copy()
        self.ids = np.array(ph.ids)
        self.sw = ph.sw
        self.lb = np.log(np.maximum(ph.b, 1.0))
        self.X = np.column_stack([tr["x_px"], tr["y_px"], tr["z_sl"]]).astype(float)
        self.owner = np.empty(self.sw.size, int)
        for k in range(len(self.ids)):
            self.owner[self.row[k][self.row[k] >= 0]] = k
        self.near = np.zeros(self.row.shape, bool)
        self.all = self.find()
        for a, b, s0, s1 in self.all:
            self.near[[a, b], s0:s1 + 1] = True
        e = {}
        for k in range(len(self.ids)):
            r = self.row[k]
            s = np.flatnonzero(r >= 0)
            if s.size < LEARN_ROWS:
                continue
            q = np.sort(np.random.default_rng(0).choice(np.arange(1, s.size - 1), min(400, s.size - 2), replace=False))
            q = q[(s[q + 1] - s[q - 1] == 2)]
            e[k] = self.miss(r[s[q - 1]], r[s[q]], r[s[q + 1]], k)
        pool = np.concatenate(list(e.values()))
        sd = lambda v: 1.4826 * np.nanmedian(np.abs(v), axis=0)
        self.sa0 = sd(pool)
        self.sa = {k: sd(v) for k, v in e.items()}
        self.sl = {}
        for w in LEVEL_WINDOWS:
            st = []
            for k in range(len(self.ids)):
                for c in range(w // 2, self.n - w // 2, 20):
                    u, v = self.level(k, c, w, -1), self.level(k, c, w, 1)
                    if u is not None and v is not None:
                        st.append(v - u)
            if len(st) >= 40:
                self.sl[w] = 1.4826 * np.median(np.abs(np.array(st)), axis=0)

    def miss(self, i: Any, j: Any, l: Any, k: int) -> np.ndarray:
        """Acceleration over the rows i, j, l (consecutive observations) less the one the equations of track k give at j (mm per sweep²)."""
        ph = self.ph
        t, P = ph.t, ph.P
        h0, h1 = (t[j] - t[i])[:, None], (t[l] - t[j])[:, None]
        v0, v1 = (P[j] - P[i]) / h0, (P[l] - P[j]) / h1
        a = 2 * (v1 - v0) / (h0 + h1)
        v = (v0 * h1 + v1 * h0) / (h0 + h1)
        out = np.empty((len(j), 3))
        own = self.owner[j]
        for o in np.unique(own):
            m = own == o
            out[m] = ph.acc(o, self.sw[j[m]], t[j[m]], P[j[m]], v[m], ph.coef.get(k) or ph.pool)
        return a - out

    def find(self) -> list[tuple[int, int, int, int]]:
        """Close passes: (track a, track b, first sweep, last sweep) where the two are within close_pass_px laterally; gaps over 6 sweeps split a pass."""
        out = []
        P = np.vstack([self.X, np.full(3, np.nan)])
        for a in range(len(self.ids)):
            for b in range(a + 1, len(self.ids)):
                d = np.hypot(*(P[self.row[a]] - P[self.row[b]])[:, :2].T)
                s = np.flatnonzero(d < self.reach)
                if s.size:
                    out += [(a, b, int(g[0]), int(g[-1])) for g in np.split(s, np.flatnonzero(np.diff(s) > 6) + 1)]
        return out

    def level(self, k: int, c: int, w: int, side: int, least: int = 12) -> np.ndarray | None:
        """Median log brightness and depth of track k over its w sweeps before (side -1: up to c - 1) or after (side 1: from c on), close passes left out."""
        u = slice(max(c - w, 0), max(c, 0)) if side < 0 else slice(c, c + w)
        r = self.row[k, u]
        q = r[(r >= 0) & ~self.near[k, u]]
        if q.size < max(least, w // 4):
            q = r[r >= 0]
        return np.array([np.median(self.lb[q]), np.median(self.X[q, 2])]) if q.size >= max(least, w // 3) else None

    def rough(self, r: np.ndarray, k: int) -> float:
        """How badly the rows r (one per sweep, -1 none) follow the equations of track k: a Cauchy sum of the misses in the run's scatter."""
        r = r[r >= 0]
        if r.size < 3:
            return 0.0
        e = self.miss(r[:-2], r[1:-1], r[2:], k) / self.sa.get(k, self.sa0)
        return 3.5 * float(np.sum(np.log1p(np.nansum(e ** 2, axis=1) / 4)))

    def score(self, a: int, b: int, s0: int, s1: int) -> tuple[float, float, int]:
        """(path, level, cut): log score for an exchange of tracks a and b from sweep `cut` on, by the paths and by the levels (nan: no level)."""
        lo, hi = max(s0 - self.pad, 0), min(s1 + self.pad + 1, self.n)
        A, B = self.row[a, lo:hi], self.row[b, lo:hi]
        keep = self.rough(A, a) + self.rough(B, b)
        path, cut = min((self.rough(np.r_[A[:c - lo], B[c - lo:]], a) + self.rough(np.r_[B[:c - lo], A[c - lo:]], b), c) for c in range(s0, s1 + 2))
        lev = {}
        for w, sl in self.sl.items():
            L = [self.level(a, s0, w, -1), self.level(b, s0, w, -1), self.level(a, s1 + 1, w, 1), self.level(b, s1 + 1, w, 1)]
            if all(v is not None for v in L):
                A0, B0, A1, B1 = L
                soft = lambda d: 2.5 * float(np.sum(np.log1p((d / sl) ** 2 / 4)))
                lev[w] = soft(A1 - A0) + soft(B1 - B0) - soft(A1 - B0) - soft(B1 - A0)
        return keep - path, (lev[max(lev)] if lev else math.nan), cut


def exchange_by_motion(tr: dict[str, np.ndarray], meta: dict[str, Any], dt_sweep_s: float, n_sweeps: int, odds: float, scales: dict[str, Any],
                       rounds: int = 12) -> dict[str, np.ndarray]:
    """Step 3 of the corrections after linking (link.motion_exchange_odds). Two tracks exchange their rows from one sweep of a close pass on when that
    scores better than the rows as linked by more than log(odds), by the paths and the levels together; or for at most 4 sweeps inside the pass when that
    scores better by more than log(odds) + 3, looked for only where both paths are rough by more than log(odds) + 5. The best change is made, then all is
    judged again, at most `rounds` times. tr: tracks columns, sweeps 0 .. n_sweeps - 1; dt_sweep_s: s per sweep; scales: link.correction_scales
    (EXCHANGE_KEYS). Returns new tracks; unchanged when no track has LEARN_ROWS rows."""
    tr = {k: np.array(v) for k, v in tr.items()}
    if not learnable(tr):
        return tr
    lim, done = math.log(odds), set()
    for _ in range(rounds):
        P = _Passes(tr, meta, dt_sweep_s, n_sweeps, scales)
        best = []
        for a, b, s0, s1 in P.all:
            path, lev, cut = P.score(a, b, s0, s1)
            g = path + (0.0 if lev != lev else lev)
            if path > -1e-9 and abs(path) < 1e-9:
                g = -1.0  # nothing on one side: no exchange to speak of
            if g > lim:
                best.append((g, a, b, cut, P.n))
            lo, hi = max(s0 - P.pad, 0), min(s1 + P.pad + 1, P.n)
            A, B = P.row[a, lo:hi], P.row[b, lo:hi]
            keep = P.rough(A, a) + P.rough(B, b)
            if keep < lim + 5:
                continue  # both paths are fine as they are
            for c1 in range(s0, s1 + 1):
                for c2 in range(c1 + 1, min(c1 + 4, s1 + 1) + 1):
                    U, V = A.copy(), B.copy()
                    w = slice(c1 - lo, c2 - lo)
                    U[w], V[w] = B[w], A[w]
                    g = keep - P.rough(U, a) - P.rough(V, b)
                    if g > lim + 3:
                        best.append((g, a, b, c1, c2))
        best = [v for v in best if (int(P.ids[v[1]]), int(P.ids[v[2]]), v[3], v[4]) not in done]
        if not best:
            break
        g, a, b, c1, c2 = max(best, key=lambda v: v[0])
        done.add((int(P.ids[a]), int(P.ids[b]), c1, c2))
        ra, rb = P.row[a, c1:c2], P.row[b, c1:c2]
        ra, rb = ra[ra >= 0].copy(), rb[rb >= 0].copy()
        tr["track_id"][ra], tr["track_id"][rb] = P.ids[b], P.ids[a]
    return tr
