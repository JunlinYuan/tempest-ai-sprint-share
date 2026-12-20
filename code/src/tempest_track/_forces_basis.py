"""Quadrature, endpoint-velocity, B-spline, covariance, and diagnostic kernels."""
from __future__ import annotations

import math
from typing import Any
import numpy as np

_KNOT_Q = np.array([0.04, 0.14, 0.32, 0.60])
_GL_U = np.array([0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262])
_GL_W = np.array([0.17392742256872692, 0.3260725774312731, 0.3260725774312731, 0.17392742256872692])
_H00, _H10 = 2 * _GL_U**3 - 3 * _GL_U**2 + 1, _GL_U**3 - 2 * _GL_U**2 + _GL_U
_H01, _H11 = -2 * _GL_U**3 + 3 * _GL_U**2, _GL_U**3 - _GL_U**2
_U2, _U3, _U4, _U5 = _GL_U**2, _GL_U**3, _GL_U**4, _GL_U**5
_QH0, _QH1 = 1 - 10 * _U3 + 15 * _U4 - 6 * _U5, _GL_U - 6 * _U3 + 8 * _U4 - 3 * _U5
_QH2, _QH3 = 0.5 * _U2 - 1.5 * _U3 + 1.5 * _U4 - 0.5 * _U5, 10 * _U3 - 15 * _U4 + 6 * _U5
_QH4, _QH5 = -4 * _U3 + 7 * _U4 - 3 * _U5, 0.5 * _U3 - _U4 + 0.5 * _U5


def bspline_basis(r: np.ndarray, knots: np.ndarray, r_ref: float, drop_end: int) -> np.ndarray:
    """Evaluate cubic B-spline basis scaled by (r_ref / r)^2 on (0, r_supp], dropping right tail modes."""
    rv, lo, hi, nb = np.asarray(r, float), float(knots[3]), float(knots[-4]), knots.size - 4
    rc = np.clip(rv, lo, hi)
    b = ((rc[:, None] >= knots[:-1]) & (rc[:, None] < knots[1:])).astype(np.float64)
    b[rc == hi, nb - 1] = 1.0
    for p in range(1, 4):
        d1, d2 = knots[p:-1] - knots[: -1 - p], knots[p + 1 :] - knots[1:-p]
        t1 = np.where(d1 > 0, (rc[:, None] - knots[: -1 - p]) / np.where(d1 > 0, d1, 1.0), 0.0) * b[:, :-1]
        t2 = np.where(d2 > 0, (knots[p + 1 :] - rc[:, None]) / np.where(d2 > 0, d2, 1.0), 0.0) * b[:, 1:]
        b = t1 + t2
    env = np.where((rv >= lo) & (rv <= hi), (r_ref / np.maximum(rv, 1e-12)) ** 2, 0.0)
    return b[:, : nb - drop_end] * env[:, None]


def make_knots(all_r: np.ndarray, r_min: float, r_supp: float) -> np.ndarray:
    """Build clamped cubic B-spline knot vector on [r_min, r_supp] with short-range quantile density."""
    sub = all_r[(all_r >= r_min) & (all_r <= r_supp)]
    qs = np.quantile(sub if sub.size >= 8 else np.linspace(r_min, r_supp, 7)[1:-1], _KNOT_Q)
    return np.concatenate(([r_min] * 4, np.unique(qs[(qs > r_min) & (qs < r_supp)]), [r_supp] * 4))


def _weno_z_weights(bs: tuple[np.ndarray, ...], dw: tuple[float, ...]) -> list[np.ndarray]:
    """Scale-invariant Borges et al. (2008) WENO-Z weights returning dw exactly when all bs == 0."""
    sb = sum(bs[1:], bs[0])
    pos = sb > 0.0
    tau = np.abs(bs[-1] - bs[0])
    eps = 1e-12 * sb
    al = [d * (1.0 + np.where(pos, tau / np.where(pos, b + eps, 1.0), 0.0) ** 2) for d, b in zip(dw, bs)]
    s = sum(al[1:], al[0])
    return [(ai / s)[:, None] for ai in al]


def _js_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Jiang-Shu (1996) smoothness indicator int_1^2 ((p'')^2 + (p''')^2) du for a 4-point cubic."""
    da, db = p2 - 2 * p1 + p0, p3 - 2 * p2 + p1
    return np.sum(0.25 * (da + db) ** 2 + (13.0 / 12.0) * (db - da) ** 2, axis=-1)


def endpoint_va(
    x: np.ndarray, vld: np.ndarray, dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant WENO-Z endpoint velocities (6th/4th/2nd-order) and 2nd-order accelerations."""
    k_len, n_p = vld.shape
    ok = vld & np.all(np.isfinite(x), axis=-1)
    v, a = np.full_like(x, np.nan), np.full_like(x, np.nan)
    if k_len < 3:
        z0 = np.zeros((k_len, n_p), bool)
        return v, z0, a, z0
    z = lambda s: np.zeros((abs(s), n_p), bool)
    sh = lambda s: np.vstack([z(s), ok[:-s]]) if s > 0 else np.vstack([ok[-s:], z(s)])
    p1, p2, p3, n1, n2, n3 = sh(1), sh(2), sh(3), sh(-1), sh(-2), sh(-3)
    ml, mr, mc = ok & (~p1) & n1 & n2, ok & p1 & p2 & (~n1), ok & p1 & n1
    m5, m7 = mc & p2 & n2, mc & p2 & p3 & n2 & n3
    v[ml] = (-3 * x[ml] + 4 * x[np.roll(ml, 1, 0)] - x[np.roll(ml, 2, 0)]) / (2 * dt)
    a[ml] = (x[np.roll(ml, 2, 0)] - 2 * x[np.roll(ml, 1, 0)] + x[ml]) / (dt * dt)
    v[mr] = (3 * x[mr] - 4 * x[np.roll(mr, -1, 0)] + x[np.roll(mr, -2, 0)]) / (2 * dt)
    a[mr] = (x[mr] - 2 * x[np.roll(mr, -1, 0)] + x[np.roll(mr, -2, 0)]) / (dt * dt)
    v[mc] = (x[np.roll(mc, 1, 0)] - x[np.roll(mc, -1, 0)]) / (2 * dt)
    a[mc] = (x[np.roll(mc, 1, 0)] - 2 * x[mc] + x[np.roll(mc, -1, 0)]) / (dt * dt)
    if np.any(m5):
        xm2, xm1, x0, xp1, xp2 = (x[np.roll(m5, s, 0)] for s in (-2, -1, 0, 1, 2))
        d20, d21, d22 = x0 - 2 * xm1 + xm2, xp1 - 2 * x0 + xm1, xp2 - 2 * xp1 + x0
        w0, w1, w2 = _weno_z_weights(
            (np.sum(d20**2, -1), np.sum(d21**2, -1), np.sum(d22**2, -1)), (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0))
        v[m5] = (w0 * (3 * x0 - 4 * xm1 + xm2) + w1 * (xp1 - xm1)
                 + w2 * (-3 * x0 + 4 * xp1 - xp2)) / (2 * dt)
        a[m5] = (w0 * d20 + w1 * d21 + w2 * d22) / (dt * dt)
    if np.any(m7):
        xm3, xm2, xm1, x0, xp1, xp2, xp3 = (x[np.roll(m7, s, 0)] for s in (-3, -2, -1, 0, 1, 2, 3))
        v0 = (11 * x0 - 18 * xm1 + 9 * xm2 - 2 * xm3) / (6 * dt)
        v1 = (2 * xp1 + 3 * x0 - 6 * xm1 + xm2) / (6 * dt)
        v2 = (-xp2 + 6 * xp1 - 3 * x0 - 2 * xm1) / (6 * dt)
        v3 = (2 * xp3 - 9 * xp2 + 18 * xp1 - 11 * x0) / (6 * dt)
        a0 = (2 * x0 - 5 * xm1 + 4 * xm2 - xm3) / (dt * dt)
        a1 = (xp1 - 2 * x0 + xm1) / (dt * dt)
        a3 = (2 * x0 - 5 * xp1 + 4 * xp2 - xp3) / (dt * dt)
        ws = _weno_z_weights((_js_cubic(xm3, xm2, xm1, x0), _js_cubic(xm2, xm1, x0, xp1),
                              _js_cubic(xm1, x0, xp1, xp2), _js_cubic(x0, xp1, xp2, xp3)),
                             (0.05, 0.45, 0.45, 0.05))
        v[m7] = ws[0] * v0 + ws[1] * v1 + ws[2] * v2 + ws[3] * v3
        a[m7] = ws[0] * a0 + (ws[1] + ws[2]) * a1 + ws[3] * a3
    v_ok = ml | mr | mc
    return v, v_ok, a, v_ok


def endpoint_vel(x: np.ndarray, vld: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute scale-invariant WENO-Z endpoint velocities on contiguous valid stretches."""
    v, v_ok, _, _ = endpoint_va(x, vld, dt)
    return v, v_ok


def quad_positions(
    x: np.ndarray, vld: np.ndarray, v_end: np.ndarray, v_ok: np.ndarray, dt: float,
    a_end: np.ndarray | None = None, a_ok: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate quintic/cubic-Hermite (linear fallback) trajectory at 4 Gauss-Legendre sub-sweep nodes."""
    k_len, n_p = vld.shape
    xq = np.full((max(0, k_len - 1), 4, n_p, 3), np.nan)
    if k_len < 2:
        return xq
    ok = vld & np.all(np.isfinite(x), axis=-1)
    m2 = ok[:-1] & ok[1:]
    mq = (m2 & v_ok[:-1] & v_ok[1:] & a_ok[:-1] & a_ok[1:]
          if (a_end is not None and a_ok is not None) else np.zeros_like(m2))
    if np.any(mq):
        si = np.nonzero(mq)
        x0, x1 = x[si[0], None, si[1]], x[si[0] + 1, None, si[1]]
        v0, v1 = v_end[si[0], None, si[1]] * dt, v_end[si[0] + 1, None, si[1]] * dt
        a0 = a_end[si[0], None, si[1]] * (dt * dt)  # type: ignore[index]
        a1 = a_end[si[0] + 1, None, si[1]] * (dt * dt)  # type: ignore[index]
        xq[si[0], :, si[1]] = (
            _QH0[None, :, None] * x0 + _QH1[None, :, None] * v0 + _QH2[None, :, None] * a0
            + _QH3[None, :, None] * x1 + _QH4[None, :, None] * v1 + _QH5[None, :, None] * a1)
    if np.any(mh := m2 & v_ok[:-1] & v_ok[1:] & (~mq)):
        si = np.nonzero(mh)
        x0, x1 = x[si[0], None, si[1]], x[si[0] + 1, None, si[1]]
        v0, v1 = v_end[si[0], None, si[1]] * dt, v_end[si[0] + 1, None, si[1]] * dt
        xq[si[0], :, si[1]] = (_H00[None, :, None] * x0 + _H10[None, :, None] * v0
                               + _H01[None, :, None] * x1 + _H11[None, :, None] * v1)
    if np.any(ml := m2 & (~mq) & (~mh)):
        si, u = np.nonzero(ml), _GL_U[None, :, None]
        xq[si[0], :, si[1]] = (1 - u) * x[si[0], None, si[1]] + u * x[si[0] + 1, None, si[1]]
    return xq


def pair_block(ctx: dict[str, Any], eqs: np.ndarray, rs: float, de: int) -> tuple[np.ndarray, dict]:
    """Assemble interval-averaged radial pair-force design matrix using O(1) prefix sums."""
    xq, qc, hm, kn = ctx["xq"], ctx["q_col"], ctx["hm"], ctx["knots"][(rs, de)]
    rr, nb, key = ctx["r_ref"], kn.size - 4 - de, ("p_cs", rs, de)
    if key not in ctx:
        psw, act = np.zeros((xq.shape[0], xq.shape[2], 3, nb)), np.flatnonzero(qc > 0.0)
        for ia in range(act.size):
            ci = int(act[ia])
            for ib in range(ia + 1, act.size):
                cj = int(act[ib])
                d = xq[:, :, ci] - xq[:, :, cj]
                rn = np.linalg.norm(d, axis=-1)
                m = np.isfinite(rn) & (rn > 1e-12) & (rn <= rs)
                if not np.any(m):
                    continue
                si, qi = np.nonzero(m)
                u = d[si, qi] / rn[si, qi, None]
                cij = (qc[ci] * qc[cj]) * (_GL_W[qi, None, None] * u[:, :, None]
                                           * bspline_basis(rn[si, qi], kn, rr, de)[:, None, :])
                np.add.at(psw, (si, ci), cij)
                np.add.at(psw, (si, cj), -cij)
        ctx[key] = np.concatenate((np.zeros((1, xq.shape[2], 3, nb)), np.cumsum(psw, axis=0)), axis=0)
    cs, ks, cis = ctx[key], eqs[:, 0], eqs[:, 1]
    return ((cs[ks + hm, cis] - cs[ks - hm, cis]) / (2 * hm)).reshape(3 * eqs.shape[0], nb), {
        "knots_m": kn.tolist(), "r_ref_m": rr, "r_supp_m": rs, "drop_end": de}


def trap_block(ctx: dict[str, Any], eqs: np.ndarray, _rs: float, _de: int) -> tuple[np.ndarray, dict]:
    """Assemble per-class affine restoring-trap design matrix using O(1) prefix sums."""
    xq, sc_c, hm, nc = ctx["xq"], ctx["sc_col"], ctx["hm"], ctx["nc"]
    if "x_cs" not in ctx:
        xw = np.einsum("q,sqnd->snd", _GL_W, np.where(np.isfinite(xq), xq, 0.0))
        ctx["x_cs"] = np.concatenate((np.zeros((1, xq.shape[2], 3)), np.cumsum(xw, axis=0)), axis=0)
    ks, cis = eqs[:, 0], eqs[:, 1]
    xm = (ctx["x_cs"][ks + hm, cis] - ctx["x_cs"][ks - hm, cis]) / (2 * hm)
    at, rows, c0 = np.zeros((eqs.shape[0], 3, 6 * nc)), np.arange(eqs.shape[0]), 6 * sc_c[cis]
    for ax in range(3):
        at[rows, ax, c0 + 2 * ax] = 1.0
        at[rows, ax, c0 + 2 * ax + 1] = -xm[:, ax]
    return at.reshape(3 * eqs.shape[0], 6 * nc), {"n_classes": nc}


def block_cov(
    A: np.ndarray, res: np.ndarray, ks_eq: np.ndarray, cis_eq: np.ndarray, m_sw: int,
) -> tuple[np.ndarray | None, np.ndarray, int, int, float]:
    """Compute per-track-tau occupied-block SVD sandwich covariance (no A.T @ A squaring)."""
    k0, sl = int(ks_eq.min()), int(ks_eq.max()) - int(ks_eq.min()) + 1
    res3, tau = res.reshape(-1, 3), 1.0
    if sl >= 6:
        for ci in np.unique(cis_eq):
            mc = cis_eq == ci
            kc = ks_eq[mc] - k0
            if kc.size < 6:
                continue
            for ax in range(3):
                yv = res3[mc, ax]
                y_max = float(np.max(np.abs(yv)))
                if float(yv.max()) == float(yv.min()) or y_max == 0.0:
                    continue
                yc = yv - float(yv.mean())
                sc = float(np.max(np.abs(yc)))
                if sc <= 1e-12 * y_max:
                    continue
                y = np.zeros(sl)
                y[kc] = yc / sc
                g0 = float(np.dot(y, y)) / sl
                if g0 <= 1e-30:
                    continue
                s_r = 0.0
                for lag in range(1, sl // 2 + 1):
                    rho = (float(np.dot(y[lag:], y[:-lag])) / sl) / g0
                    if rho <= 0.0:
                        break
                    s_r += rho
                tau = max(tau, 1.0 + 2.0 * s_r)
    blk_sw = max(m_sw + 4 + int(math.ceil(2.0 * tau)), m_sw + 6)
    n_raw = sl // blk_sw
    if n_raw < 2:
        return None, np.zeros(ks_eq.size, np.int64), n_raw, blk_sw, tau
    raw_b = np.clip((ks_eq - k0) // blk_sw, 0, n_raw - 1)
    occ = np.unique(raw_b)
    n_blk, bids = int(occ.size), np.searchsorted(occ, raw_b)
    if n_blk < 2:
        return None, bids, n_blk, blk_sw, tau
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    keep = s > 1e-10 * s[0]
    Uk, sk, Vk = U[:, keep], s[keep], Vt[keep, :].T
    gb = np.array([Uk[m3 := np.repeat(bids == b, 3)].T @ res[m3] for b in range(n_blk)]) / sk[None, :]
    cov = (n_blk / (n_blk - 1.0)) * (Vk @ (gb.T @ gb) @ Vk.T)
    return cov, bids, n_blk, blk_sw, tau


def binned_rem(
    rnn: np.ndarray, res3: np.ndarray, bids: np.ndarray, n_blk: int, n_bins: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute non-cancelling binned RMS |f_residual| vs nearest-neighbor distance with block SE."""
    fnorm, ok_r = np.linalg.norm(res3, axis=1), np.isfinite(rnn)
    ed = (np.unique(np.quantile(rnn[ok_r], np.linspace(0, 1, n_bins + 1)))
          if np.any(ok_r) else np.array([0.0, 1.0]))
    rr, rf, rse = [], [], []
    for b0, b1 in zip(ed[:-1], ed[1:]):
        m = ok_r & (rnn >= b0) & ((rnn <= b1) if b1 == ed[-1] else (rnn < b1))
        if not np.any(m):
            continue
        rr.append(float(np.mean(rnn[m])))
        rf.append(float(np.sqrt(np.mean(fnorm[m] ** 2))))
        bv = ([float(np.sqrt(np.mean(fnorm[m & (bids == b)] ** 2)))
               for b in range(n_blk) if np.any(m & (bids == b))] if n_blk >= 2 else [])
        rse.append(float(np.std(bv, ddof=1) / math.sqrt(len(bv))) if len(bv) >= 2 else math.nan)
    return np.array(rr), np.array(rf), np.array(rse)


def trap_se_by_class(
    A: np.ndarray, cov: np.ndarray, tb: np.ndarray, sc_col: np.ndarray,
    cis_eq: np.ndarray, c0: int, nc: int,
) -> tuple[float, dict[str, Any]]:
    """Compute per-class horizontal and vertical trap force SE and SE/spread."""
    ct, bc_se, worst = cov[c0 : c0 + 6 * nc, c0 : c0 + 6 * nc], {}, 0.0
    for c in range(nc):
        r_idx = (3 * np.flatnonzero(sc_col[cis_eq] == c)[:, None] + np.arange(3)).ravel()
        At = A[r_idx, c0 + 6 * c : c0 + 6 * c + 6]
        Cc = ct[6 * c : 6 * c + 6, 6 * c : 6 * c + 6]
        v3 = np.maximum(0.0, np.einsum("ij,jk,ik->i", At, Cc, At)).reshape(-1, 3)
        ft_c = (At @ tb[c]).reshape(-1, 3)
        cxy = ft_c[:, :2] - ft_c[:, :2].mean(axis=0, keepdims=True)
        sxy = float(np.sqrt(np.mean(np.sum(v3[:, :2], axis=1))))
        sz = float(np.sqrt(np.mean(v3[:, 2])))
        pxy, pz = float(np.sqrt(np.mean(np.sum(cxy * cxy, axis=1)))), float(np.std(ft_c[:, 2]))
        bc_se[str(c)] = {
            "trap_xy_se_n": sxy, "trap_z_se_n": sz,
            "trap_xy_se_over_spread": sxy / pxy if pxy > 0 else None,
            "trap_z_se_over_spread": sz / pz if pz > 0 else None,
        }
        worst = max(worst, sxy, sz)
    return worst, bc_se


def scan_separations(
    x: np.ndarray, vld: np.ndarray, xq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute pairwise distances, per-particle nearest-neighbor distances, and quadrature min r."""
    k_len, n_p = vld.shape
    seps, nn_all = [], np.full((k_len, n_p), np.nan)
    for k in range(k_len):
        vis = np.flatnonzero(vld[k] & np.all(np.isfinite(x[k]), axis=1))
        if vis.size < 2:
            continue
        xv = x[k, vis]
        dm = np.linalg.norm(xv[:, None, :] - xv[None, :, :], axis=-1)
        seps.append(dm[np.triu_indices(vis.size, 1)])
        np.fill_diagonal(dm, np.inf)
        nn_all[k, vis] = dm.min(axis=1)
    if not seps:
        raise ValueError("no valid pairwise separations")
    all_r = np.concatenate(seps)
    r_min = float(all_r.min())
    if xq is not None and xq.shape[0] > 0:
        for ia in range(n_p):
            for ib in range(ia + 1, n_p):
                rn = np.linalg.norm(xq[:, :, ia] - xq[:, :, ib], axis=-1)
                if np.any(m := np.isfinite(rn) & (rn > 1e-12)):
                    r_min = min(r_min, float(rn[m].min()))
    return all_r, nn_all, r_min


def eval_pair_grid(
    kn: np.ndarray, all_r: np.ndarray, r_min: float, r_max: float, r_cut: float, r_supp: float,
    r_ref: float, dz_m: float, beta_p: np.ndarray, cov_p: np.ndarray | None, grid_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], float | None, float | None]:
    """Tabulate pair curve with explicit r_min/r_cut/r_max nodes, declared pad, and empirical SE."""
    r_lo = max(0.75 * r_min, r_min - 0.5 * dz_m) if dz_m > 0 else r_min
    r_hi = max(r_cut, r_max + max(0.05 * r_max, dz_m))
    pr = np.unique(np.concatenate([np.geomspace(r_lo, r_hi, max(8, grid_n - 3)), [r_min, r_cut, r_max]]))
    pf, pse = np.zeros(pr.size), np.full(pr.size, np.nan)
    in_s = pr >= r_min
    Bp = bspline_basis(pr[in_s], kn, r_ref, 2)
    pf[in_s] = Bp @ beta_p
    if cov_p is not None:
        pse[in_s] = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Bp, cov_p, Bp)))
    if np.any(lo_m := ~in_s):
        B0 = bspline_basis(np.array([r_min]), kn, r_ref, 2)
        sc = (r_min / pr[lo_m]) ** 2
        pf[lo_m] = float((B0 @ beta_p)[0]) * sc
        if cov_p is not None:
            pse[lo_m] = math.sqrt(max(0.0, float((B0 @ cov_p @ B0.T)[0, 0]))) * sc
    p_rms = p_rat = None
    if cov_p is not None:
        r_ev = (np.quantile(all_r[all_r <= r_cut], np.linspace(0, 1, grid_n))
                if np.any(all_r <= r_cut) else pr[(pr >= r_min) & (pr <= r_cut)])
        p_rms = float(np.sqrt(np.mean(np.interp(r_ev, pr, pse) ** 2)))
        p_spr = float(np.std(np.interp(r_ev, pr, pf)))
        p_rat = p_rms / p_spr if p_spr > 0 else None
    ext = {"r_lo_m": r_lo, "r_min_fitted_m": r_min, "r_hi_m": r_hi, "r_max_fitted_m": r_max,
           "r_cut_m": r_cut, "r_supp_m": r_supp, "short_range_law": "coulomb_r_inv2_from_r_min",
           "long_range_law": "zero_beyond_r_supp"}
    return pr, pf, pse, ext, p_rms, p_rat


def _shift_ratio(diff: np.ndarray, ref: np.ndarray, y_rms: float) -> float:
    """Component-centered shift/spread ratio with explicit scale-free zero-spread handling."""
    num = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    cent = ref - ref.mean(axis=0, keepdims=True)
    den = float(np.sqrt(np.mean(np.sum(cent * cent, axis=1))))
    q_sc = float(np.sqrt(np.mean(np.sum(ref * ref, axis=1))))
    if den > max(1e-12 * q_sc, 1e-12 * y_rms):
        return num / den
    if num <= max(1e-9 * q_sc, 1e-9 * y_rms):
        return 0.0
    denom = max(q_sc, 0.01 * y_rms)
    return num / denom if denom > 0.0 else 1e12


def eval_tail_check(
    solve_fn: Any, ctx: dict[str, Any], r_eval: np.ndarray, r_cut: float, r_supp: float, r_max: float,
    r_ref: float, terms: list[str], blk_sw: int, y_rms: float, pair_se: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Compare r_supp fit against relaxed-endpoint larger-support fit on identical equations."""
    r_tr_ex = min(r_max, 1.5 * r_cut)
    r_tr_sp = min(r_max, 1.5 * r_supp) if r_max > r_supp else r_max
    sc_c, cc_c = solve_fn(r_tr_ex, r_supp, 2)
    sr_c, _ = solve_fn(r_tr_ex, r_tr_sp, 0)
    if sc_c is None or sr_c is None:
        return None, "larger-support relaxed fit underdetermined or collinear"
    rms_c = float(np.sqrt(np.mean(sc_c["res"] ** 2)))
    rms_r = float(np.sqrt(np.mean(sr_c["res"] ** 2)))
    r_min = float(ctx["knots"][(r_supp, 2)][3])
    pr_d = r_eval[(r_eval >= r_min) & (r_eval <= r_max)]
    p_c = bspline_basis(pr_d, ctx["knots"][(r_supp, 2)], r_ref, 2) @ sc_c["beta"][
        slice(*sc_c["offs"]["pair"])]
    p_r = bspline_basis(pr_d, ctx["knots"][(r_tr_sp, 0)], r_ref, 0) @ sr_c["beta"][
        slice(*sr_c["offs"]["pair"])]
    in_c = pr_d <= r_cut
    p_ref = p_c[in_c] if np.any(in_c) else p_c
    p_sh = float(np.sqrt(np.mean((p_r - p_c) ** 2)))
    p_rat = _shift_ratio((p_r - p_c)[:, None], p_ref[:, None], y_rms)
    p_sp = float(np.std(p_ref))
    t_sh, t_by_c = 0.0, {}
    if "trap" in terms:
        tc, tr = slice(*sc_c["offs"]["trap"]), slice(*sr_c["offs"]["trap"])
        fc = (sc_c["A"][:, tc] @ sc_c["beta"][tc]).reshape(-1, 3)
        fr_ = (sr_c["A"][:, tr] @ sr_c["beta"][tr]).reshape(-1, 3)
        cls_eq = ctx["sc_col"][sc_c["eqs"][:, 1]]
        for c in range(ctx["nc"]):
            if not np.any(mc := cls_eq == c):
                continue
            rec_c: dict[str, float] = {}
            for ax, slc in (("xy", slice(0, 2)), ("z", slice(2, 3))):
                sh_c = _shift_ratio(fr_[mc, slc] - fc[mc, slc], fc[mc, slc], y_rms)
                rec_c[f"trap_{ax}_shift_over_spread"] = sh_c
                t_sh = max(t_sh, sh_c)
            t_by_c[str(c)] = rec_c
    ks_c = sc_c["eqs"][:, 0]
    raw_bc = (ks_c - int(ks_c.min())) // blk_sw
    db = [float(np.sqrt(np.mean(sr_c["res"][m3 := np.repeat(raw_bc == b, 3)] ** 2))
                - np.sqrt(np.mean(sc_c["res"][m3] ** 2))) for b in np.unique(raw_bc)]
    se_d = float(np.std(db, ddof=1) / math.sqrt(len(db))) if len(db) >= 2 else 0.0
    tol = max(2.0 * se_d, 0.02 * rms_c, 1e-12 * y_rms)
    p_amb = (p_sh > max(3.0 * pair_se, 0.10 * p_sp)) if p_sp > 1e-12 * y_rms else (p_rat > 0.10)
    amb = rms_r <= rms_c + tol and (p_amb or t_sh > 0.10)
    info = {"r_trial_m": r_tr_sp, "n_eq_common": cc_c["kept"], "rms_cut_n": rms_c, "rms_rel_n": rms_r,
            "pair_shift_over_spread": p_rat, "trap_shift_over_spread": t_sh,
            "trap_shift_by_class": t_by_c}
    return info, ("tail/gauge ambiguity under larger-support fit" if amb else None)


def unavail_result(
    t_s: np.ndarray, tids: np.ndarray, sca: np.ndarray, mka: np.ndarray, kin_meta: dict[str, Any],
    sp_s: str, avg_m: dict[str, Any], planar: bool, why: str, extra: dict | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build schema-valid unavailable forces arrays and fit_json metadata."""
    arrs = {"t_s": t_s, "track_ids": tids, "size_class": sca, "mass_kg": mka,
            "valid": np.zeros((t_s.size, tids.size), bool)}
    meta = {"manifest_path": str(kin_meta["manifest_path"]),
            "manifest_sha256": str(kin_meta["manifest_sha256"]), "method": str(kin_meta["method"]),
            "setup_path": sp_s, "units": {"t_s": "s", "mass_kg": "kg"}, "status": "unavailable",
            "unavailable_reason": why, "terms": [], "coefficients": extra or {}, "term_se": {},
            "unresolved_terms": {}, "rms_residual_n": None, "unexplained_fraction": None,
            "averaging": avg_m, "planar_only": planar}
    return arrs, meta


def opt_split_1d(v: np.ndarray, c: int) -> list[int]:
    """Exact optimal 1D contiguous C-cluster split minimizing within-cluster squared error."""
    n = v.size
    ps, ps2 = np.concatenate(([0.0], np.cumsum(v))), np.concatenate(([0.0], np.cumsum(v * v)))
    dp, prv = np.full((c + 1, n + 1), np.inf), np.zeros((c + 1, n + 1), dtype=np.int64)
    dp[0, 0] = 0.0
    for k in range(1, c + 1):
        for j in range(k, n - (c - k) + 1):
            i = np.arange(k - 1, j)
            s = ps[j] - ps[i]
            cost = dp[k - 1, i] + np.maximum(0.0, (ps2[j] - ps2[i]) - s * s / (j - i))
            bi = int(np.argmin(cost))
            dp[k, j], prv[k, j] = float(cost[bi]), int(i[bi])
    cuts, cur = [], n
    for k in range(c, 1, -1):
        cur = int(prv[k, cur])
        cuts.append(cur)
    return sorted(cuts)


def boundary_stats_1d(
    v: np.ndarray, cuts: list[int], fl: float,
) -> tuple[list[float], list[float], list[float]]:
    """Compute adjacent-cluster centroid gap ratios, midpoints, and floored pooled SDs."""
    bnds = [0, *cuts, v.size]
    segs = [v[bnds[i] : bnds[i + 1]] for i in range(len(bnds) - 1)]
    ratios, mids, sds = [], [], []
    for a, b in zip(segs[:-1], segs[1:]):
        ma, mb, dof = float(a.mean()), float(b.mean()), a.size + b.size - 2
        sp = math.sqrt(float(np.sum((a - ma) ** 2) + np.sum((b - mb) ** 2)) / dof) if dof > 0 else 0.0
        se = max(sp, fl)
        ratios.append(abs(mb - ma) / se)
        mids.append(0.5 * (ma + mb))
        sds.append(se)
    return ratios, mids, sds


def track_lifetimes(
    vld: np.ndarray, tids: np.ndarray, tracks: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return observed (first_k, last_k) sweep bounds per kinematics column for interior-gap detection."""
    k_len, n_p = vld.shape
    fk, lk = np.full(n_p, k_len, np.int64), np.full(n_p, -1, np.int64)
    for j in range(n_p):
        if (idx := np.flatnonzero(vld[:, j])).size:
            fk[j], lk[j] = int(idx[0]), int(idx[-1])
    if tracks is not None:
        tfr, ttid = np.asarray(tracks["frame"], np.int64), np.asarray(tracks["track_id"], np.int64)
        for j, tid in enumerate(tids.tolist()):
            if (idx := tfr[ttid == int(tid)]).size:
                fk[j] = min(int(fk[j]), max(0, int(idx.min())))
                lk[j] = max(int(lk[j]), min(k_len - 1, int(idx.max())))
    return fk, lk


def unassigned_segments(
    tracks: dict[str, np.ndarray], tracks_meta: dict[str, Any], un_tids: set[int], t_s: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build sorted physical-clock (t_u, p_u) trajectories for all unassigned tracks."""
    from tempest_track.contracts import pixels_to_meters
    xm, ym, zm = pixels_to_meters(tracks["x_px"], tracks["y_px"], tracks["z_sl"], tracks_meta)
    tfr, ttid = np.asarray(tracks["frame"], np.int64), np.asarray(tracks["track_id"], np.int64)
    has_t = "t_s" in tracks and tracks["t_s"].size == ttid.size
    tt_all = np.asarray(tracks["t_s"], float) if has_t else t_s[np.clip(tfr, 0, t_s.size - 1)]
    um = np.isin(ttid, list(un_tids))
    pts, ts, tids = np.column_stack((xm[um], ym[um], zm[um])), tt_all[um], ttid[um]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for tid in np.unique(tids):
        m = tids == tid
        o = np.argsort(ts[m])
        out.append((ts[m][o], pts[m][o]))
    return out


def _interp3(t_grid: np.ndarray, x_grid: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(t_q, t_grid, x_grid[:, d]) for d in range(3)])


def has_unassigned_near(
    un_trks: list[tuple[np.ndarray, np.ndarray]], t_s: np.ndarray, x: np.ndarray,
    k: int, hm: int, ci: int, rx: float,
) -> bool:
    """Return True if any unassigned track trajectory enters rx of particle ci on physical clock t_s."""
    t_w, x_w = t_s[k - hm : k + hm + 1], x[k - hm : k + hm + 1, ci]
    ta, tb = float(t_w[0]), float(t_w[-1])
    for tu, pu in un_trks:
        if float(tu[-1]) < ta or float(tu[0]) > tb:
            continue
        if tu.size == 1:
            t0 = float(tu[0])
            x0 = np.array([float(np.interp(t0, t_w, x_w[:, d])) for d in range(3)])
            if float(np.linalg.norm(pu[0] - x0)) < rx:
                return True
            continue
        lo, hi = max(ta, float(tu[0])), min(tb, float(tu[-1]))
        bk = np.unique(np.concatenate(([lo, hi], t_w[(t_w >= lo) & (t_w <= hi)],
                                       tu[(tu >= lo) & (tu <= hi)])))
        px_u, px_x = _interp3(tu, pu, bk), _interp3(t_w, x_w, bk)
        d_bk = px_u - px_x
        if bool(np.any(np.linalg.norm(d_bk, axis=1) < rx)):
            return True
        if bk.size >= 2:
            d0, d1 = d_bk[:-1], d_bk[1:]
            dd = d1 - d0
            den = np.sum(dd * dd, axis=1)
            u = np.clip(-np.sum(d0 * dd, axis=1) / np.where(den > 1e-30, den, 1.0), 0.0, 1.0)
            if bool(np.any(np.linalg.norm(d0 + u[:, None] * dd, axis=1) < rx)):
                return True
    return False


def _prov_src(setup_prov: dict[str, Any] | None, dotted: str) -> str:
    if not setup_prov:
        return ""
    if dotted in setup_prov:
        v = setup_prov[dotted]
        return str(v.get("source", "")) if isinstance(v, dict) else str(v)
    sec, _, key = dotted.partition(".")
    sub = setup_prov.get(sec)
    if isinstance(sub, dict) and key in sub:
        v = sub[key]
        return str(v.get("source", "")) if isinstance(v, dict) else str(v)
    return ""


def build_assumptions(
    setup_vals: dict[str, dict[str, Any]], setup_prov: dict[str, Any] | None, setup_sha256: str,
    a_obj: dict[str, Any] | None, r_supp: float, r_cut_spacings: float,
) -> dict[str, Any]:
    """Assemble assumptions dictionary recorded in forces fit_json coefficients."""
    exp_v = setup_vals.get("experiment", {})
    ovr_keys = (("benchmark", "reference_window_s"), ("benchmark", "reference_window_kernel"),
                ("benchmark", "close_pass_distance_mm"), ("optics", "spot_sigma_px"))
    ovrs = {f"{s}.{k}": {"value": setup_vals.get(s, {}).get(k), "source": _prov_src(setup_prov, f"{s}.{k}")}
            for s, k in ovr_keys if setup_vals.get(s, {}).get(k) not in ("", None)}
    return {
        "setup_sha256": setup_sha256, "density_kg_m3": setup_vals["particles"]["density_kg_m3"],
        "density_source": _prov_src(setup_prov, "particles.density_kg_m3"),
        "experiment_epstein": {k: {"value": exp_v[k], "source": _prov_src(setup_prov, f"experiment.{k}")}
                               for k in ("gas", "pressure_pa", "gas_temperature_k",
                                         "epstein_accommodation") if k in exp_v},
        "size_classes": setup_vals["particles"]["size_classes"],
        "size_classes_source": _prov_src(setup_prov, "particles.size_classes"),
        "setup_overrides": ovrs,
        "assignment": ({k: a_obj[k] for k in ("method", "observable", "status", "separability")}
                       if a_obj else {"method": "single_class"}),
        "tail_boundary": f"g(r_supp)=g'(r_supp)=0 at r_supp={r_supp:.6g} m ({r_cut_spacings}x spacing)",
    }



