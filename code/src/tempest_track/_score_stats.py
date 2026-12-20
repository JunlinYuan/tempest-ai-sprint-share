"""Pure signal-processing and statistical helpers for tempest_track.score."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _kernel_weights(half_w: int, dt: float, kernel: str) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 0 or not math.isfinite(dt):
        raise ValueError(f"dt must be positive finite, got {dt}")
    u = np.arange(-half_w, half_w + 1, dtype=np.float64) * dt
    if kernel == "savgol_poly2":
        if half_w < 1:
            raise ValueError("savgol_poly2 requires window >= 3 (half_w >= 1)")
        s0, s2, s4 = float(len(u)), float(np.sum(u * u)), float(np.sum(u**4))
        return u / s2, 2.0 * (s0 * u * u - s2) / (s0 * s4 - s2 * s2)
    if kernel == "pnas_quartic":
        if half_w < 2:
            raise ValueError("pnas_quartic requires window >= 5 (half_w >= 2)")
        simp = np.ones(2 * half_w + 1, dtype=np.float64)
        simp[1:-1:2], simp[2:-2:2] = 4.0, 2.0
        ht2, u2 = (half_w * dt) ** 2, u * u
        kv, ka = -simp * (4.0 * u * (u2 - ht2)), simp * (4.0 * (3.0 * u2 - ht2))
        return kv / float(np.sum(kv * u)), ka / float(np.sum(ka * 0.5 * u2))
    raise ValueError(f"Unknown smoothing kernel {kernel!r}")


def window_half_width(window_s: float, dt: float, kernel: str) -> int:
    w_raw = int(round(float(window_s) / float(dt)))
    if kernel == "pnas_quartic" and w_raw < 4:
        raise ValueError(f"pnas_quartic requires >= 5 points (window_s={window_s}, dt={dt})")
    return max(1 if kernel == "savgol_poly2" else 2, w_raw // 2)


def smooth_kinematics(
    x: np.ndarray, dt: float, kernel: str, window_s: float, *, valid_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Differentiate position array (K, ...) with locally centered smoothing stencils."""
    arr = np.asarray(x, dtype=np.float64)
    k_len = arr.shape[0]
    hw = window_half_width(window_s, dt, kernel)
    kv, ka = _kernel_weights(hw, dt, kernel)
    v, a, out_valid = np.full_like(arr, np.nan), np.full_like(arr, np.nan), np.zeros(k_len, dtype=bool)
    vm = np.ones(k_len, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if vm.shape != (k_len,):
        raise ValueError("valid_mask must have shape (K,)")
    sh = (2 * hw + 1,) + (1,) * (arr.ndim - 1)
    kv_b, ka_b = kv.reshape(sh), ka.reshape(sh)
    for k in range(hw, k_len - hw):
        if np.all(vm[k - hw : k + hw + 1]) and np.all(np.isfinite(seg := arr[k - hw : k + hw + 1] - arr[k : k + 1])):
            v[k], a[k], out_valid[k] = np.sum(kv_b * seg, axis=0), np.sum(ka_b * seg, axis=0), True
    return v, a, out_valid


def _span(t0: float, w: float, al: str) -> tuple[float, float]:
    return (t0 - w, t0) if al == "backward" else ((t0, t0 + w) if al == "forward" else (t0 - 0.5 * w, t0 + 0.5 * w))


def tile_force_intervals(
    t_tool: np.ndarray, avg_tool: dict[str, Any], t_truth: np.ndarray,
    avg_truth: dict[str, Any], avg_valid: np.ndarray,
) -> tuple[list[tuple[int, slice]] | None, str]:
    """Map each supported tool time index k to its exact contiguous truth interval slice."""
    tt, tr = np.asarray(t_tool, dtype=np.float64), np.asarray(t_truth, dtype=np.float64)
    av_raw = np.asarray(avg_valid, dtype=bool)
    av = av_raw.any(axis=1) if av_raw.ndim == 2 else av_raw
    if tr.size < 2 or tt.size == 0:
        return None, "insufficient time points for force interval tiling"
    dt_tr = float(np.median(np.diff(tr)))
    tol_t = 1e-6 * dt_tr
    idx_map = {k: j for k, tk in enumerate(tt)
               if abs(float(tr[j := int(np.argmin(np.abs(tr - tk)))]) - float(tk)) <= tol_t}
    if not idx_map:
        return None, "tool timestamps do not match truth clock endpoints"
    m_tool, w_tool, al_tool = avg_tool["method"], float(avg_tool["window_s"]), avg_tool["alignment"]
    m_tr, w_tr, al_tr = avg_truth["method"], float(avg_truth["window_s"]), avg_truth["alignment"]
    if m_tool == m_tr and al_tool == al_tr and abs(w_tool - w_tr) <= 1e-6 * max(w_tr, 1e-12):
        tiles = [(k, slice(j, j + 1)) for k, j in idx_map.items() if av[j]]
        return (tiles, "") if tiles else (None, "no avg_valid truth intervals match tool clock")
    if m_tool != "interval_mean" or m_tr != "interval_mean":
        return None, f"averaging method mismatch: tool={m_tool!r} vs truth={m_tr!r}"
    ratio = w_tool / w_tr
    m = int(round(ratio))
    if m < 1 or abs(ratio - m) > 1e-6:
        return None, f"tool window_s={w_tool} is not an integer multiple of truth window_s={w_tr}"
    if m > 1 and abs(w_tr - dt_tr) > tol_t:
        return None, "truth intervals are not contiguous for multi-step tiling"
    if al_tool == "centered" and al_tr in ("backward", "forward") and (m % 2 == 1):
        return None, "odd-multiple centered tool interval cannot be tiled by backward/forward truth"
    tiles = []
    for k, j_ref in idx_map.items():
        lo_t, hi_t = _span(float(tt[k]), w_tool, al_tool)
        lo_s, _ = _span(float(tr[j_ref]), w_tr, al_tr)
        j0 = j_ref + int(round((lo_t - lo_s) / dt_tr))
        j1 = j0 + m
        if (0 <= j0 and j1 <= tr.size and np.all(av[j0:j1]) and abs(_span(float(tr[j0]), w_tr, al_tr)[0] - lo_t) <= tol_t
                and abs(_span(float(tr[j1 - 1]), w_tr, al_tr)[1] - hi_t) <= tol_t):
            tiles.append((k, slice(j0, j1)))
    return (tiles, "") if tiles else (None, "no exact contiguous avg_valid tiling of tool force intervals")


def _subpixel_bins(coords: np.ndarray) -> np.ndarray:
    c = np.asarray(coords, dtype=np.float64)
    return np.minimum(9, np.floor(np.mod(c[np.isfinite(c)] + 0.5, 1.0) * 10.0).astype(np.int64))


def estimate_bin_corr_time(coords: np.ndarray, sweeps: np.ndarray, dt_sweep: float) -> tuple[float, float]:
    """Sweep-level centered bin-occupancy autocorrelation time (1/S PSD estimator)."""
    c, sw = np.asarray(coords, dtype=np.float64), np.asarray(sweeps, dtype=np.int64)
    ok = np.isfinite(c)
    c, sw = c[ok], sw[ok]
    if c.size == 0 or dt_sweep <= 0 or (s_len := int(sw.max()) - (s0 := int(sw.min())) + 1) < 2:
        return dt_sweep, 2.0 * dt_sweep
    counts = np.zeros((s_len, 10), dtype=np.float64)
    np.add.at(counts, (sw - s0, _subpixel_bins(c)), 1.0)
    n_s = counts.sum(axis=1)
    h_b = 10.0 * counts.sum(axis=0) / float(n_s.sum())
    tau_max = dt_sweep
    for b in range(10):
        y = counts[:, b] - (h_b[b] / 10.0) * n_s
        if (g0 := float(np.dot(y, y)) / s_len) <= 1e-12:
            continue
        s_rho = 0.0
        for lag in range(1, s_len // 2 + 1):
            if (rho := (float(np.dot(y[lag:], y[:-lag])) / s_len) / g0) <= 0.0:
                break
            s_rho += rho
        tau_max = max(tau_max, dt_sweep * (1.0 + 2.0 * s_rho))
    tau_corr = max(dt_sweep, tau_max)
    return tau_corr, max(2.0 * tau_corr, 2.0 * dt_sweep)


def _block_residuals(coords: np.ndarray, sweeps: np.ndarray, block_len_sw: int, *, s_span: tuple[int, int] | None = None,
                     block_ids: np.ndarray | None = None) -> tuple[np.ndarray, dict[int, np.ndarray], int]:
    """Histogram, residual per nonempty complete time block, and sample count: the one source of block and sample counts."""
    c, sw = np.asarray(coords, dtype=np.float64), np.asarray(sweeps, dtype=np.int64)
    ok = np.isfinite(c)
    c, sw = c[ok], sw[ok]
    if (n_tot := int(c.size)) == 0:
        return np.full(10, np.nan), {}, 0
    bins = _subpixel_bins(c)
    h = 10.0 * np.bincount(bins, minlength=10).astype(np.float64) / n_tot
    if block_ids is not None:
        bids = np.asarray(block_ids, dtype=np.int64)[ok]
    else:
        s0, s1 = s_span if s_span is not None else (int(sw.min()), int(sw.max()))
        if (n_complete := (s1 - s0 + 1) // max(1, block_len_sw)) < 1:
            return h, {}, n_tot
        bids = np.clip((sw - s0) // max(1, block_len_sw), 0, n_complete - 1)
    res: dict[int, np.ndarray] = {}
    for bid in np.unique(bids):
        m = bids == bid
        if (n_m := int(np.sum(m))) > 0:
            res[int(bid)] = (10.0 / n_tot) * (np.bincount(bins[m], minlength=10).astype(np.float64) - (h / 10.0) * n_m)
    return h, res, n_tot


def _block_se(blocks: list[np.ndarray]) -> np.ndarray:
    b = len(blocks)
    return np.sqrt((b / (b - 1.0)) * np.sum(np.vstack(blocks) ** 2, axis=0)) if b >= 2 else np.zeros(10)


def histogram_block_se(
    coords: np.ndarray, sweeps: np.ndarray, dt_sweep: float, tol_bin: float = 0.10, *,
    ref_coords: np.ndarray | None = None, ref_sweeps: np.ndarray | None = None,
    paired: bool = False, parent_positions: tuple[np.ndarray, np.ndarray] | None = None,
    parent_ref_positions: tuple[np.ndarray, np.ndarray] | None = None,
    block_ids: np.ndarray | None = None, ref_block_ids: np.ndarray | None = None,
    is_clipped: bool = False,
) -> dict[str, Any]:
    """Sub-pixel 10-bin histogram and complete-block ratio-estimator SE (Appendix A.4)."""
    c1, sw1, src1 = ((parent_positions[0], parent_positions[1], "parent")
                     if parent_positions is not None else (coords, sweeps, "clip" if is_clipped else "run"))
    tau1, tb1 = estimate_bin_corr_time(c1, sw1, dt_sweep)
    two_sample = ref_coords is not None or parent_ref_positions is not None
    if not two_sample:
        bl = max(2, int(math.ceil(tb1 / dt_sweep))) if dt_sweep > 0 else 2
        h1, r1, n1 = _block_residuals(c1, sw1, bl, block_ids=block_ids)
        h2, n2, n_min, src2, tau_out, b_tool, b_ref, b_cnt = np.ones(10), None, n1, "flat", tau1, len(r1), None, len(r1)
        se, large = _block_se(list(r1.values())), (n1 >= 10_000)
    else:
        c2, sw2, src2 = ((parent_ref_positions[0], parent_ref_positions[1], "parent")
                         if parent_ref_positions is not None
                         else (np.asarray(ref_coords), np.asarray(ref_sweeps), "clip" if is_clipped else "run"))
        tau2, tb2 = estimate_bin_corr_time(c2, sw2, dt_sweep)
        tau_out, bl = max(tau1, tau2), (max(2, int(math.ceil(max(tb1, tb2) / dt_sweep))) if dt_sweep > 0 else 2)
        s_span = None
        if paired and block_ids is None and ref_block_ids is None:
            ok1, ok2 = np.isfinite(np.asarray(c1, float)), np.isfinite(np.asarray(c2, float))
            s_all = np.concatenate([np.asarray(sw1, np.int64)[ok1], np.asarray(sw2, np.int64)[ok2]])
            if s_all.size:
                s_span = (int(s_all.min()), int(s_all.max()))
        h1, r1, n1 = _block_residuals(c1, sw1, bl, s_span=s_span, block_ids=block_ids)
        h2, r2, n2 = _block_residuals(c2, sw2, bl, s_span=s_span, block_ids=ref_block_ids)
        n_min, large, b_tool, b_ref = min(n1, n2), (n1 >= 10_000 and n2 >= 10_000), len(r1), len(r2)
        b_cnt = min(b_tool, b_ref)
        if paired:
            keys = sorted(set(r1) | set(r2))
            se = _block_se([r1.get(k, np.zeros(10)) - r2.get(k, np.zeros(10)) for k in keys])
        else:
            se = np.sqrt(_block_se(list(r1.values())) ** 2 + _block_se(list(r2.values())) ** 2)
    base = {"n_samples": n_min, "n_tool": n1, "n_ref": n2, "tool_source": src1, "ref_source": src2,
            "n_blocks": b_cnt, "n_blocks_tool": b_tool, "n_blocks_ref": b_ref, "tau_corr_s": tau_out}
    ref_tag = f", ref N={n2} ({src2})" if two_sample else ""
    b_tag = f"B_tool={b_tool}, B_ref={b_ref}" if two_sample else f"B={b_cnt}"
    if n_min == 0 or (not large and b_cnt < 2):
        return {**base, "hist": h1.tolist() if n1 else None, "ref_hist": h2.tolist() if (not two_sample or n2) else None,
                "se": None, "effective_tol": None, "bin_passed": None, "max_abs_diff": None, "passed": None, "worst": None,
                "available": False, "reason": "fewer than 2 nonempty complete time blocks per side",
                "note": f"tool N={n1} ({src1}){ref_tag}, {b_tag} (unavailable)"}
    eff, diff = (np.full(10, tol_bin) if large else np.maximum(tol_bin, 3.0 * se)), np.abs(h1 - h2)
    bin_ok = (diff <= eff).tolist()
    clip_note = " N from clip only (parent run not supplied)" if (is_clipped and not large and "clip" in (src1, src2)) else ""
    return {**base, "hist": h1.tolist(), "ref_hist": h2.tolist(), "se": se.tolist(), "effective_tol": eff.tolist(),
            "bin_passed": bin_ok, "max_abs_diff": float(np.max(diff)), "passed": bool(all(bin_ok)), "worst": float(np.max(diff - eff)), "available": True,
            "reason": "", "note": f"tool N={n1} ({src1}){ref_tag}, max_tol={float(np.max(eff)):.4f}, {b_tag}.{clip_note}".strip()}


_HIST_DETAIL = ("hist", "ref_hist", "se", "effective_tol", "bin_passed", "max_abs_diff", "passed", "available",
                "reason", "n_tool", "n_ref", "n_blocks", "n_blocks_tool", "n_blocks_ref", "tau_corr_s", "note")


def hist_parts(hists: dict[str, dict[str, Any]]) -> tuple[dict[str, float | None], dict[str, str], dict[str, Any]]:
    """Per-axis histogram results as verdict values (worst bin excess over its tolerance), absence reasons, and diagnostics."""
    return ({f"subpixel_hist_{ax}": h["worst"] for ax, h in hists.items()},
            {f"subpixel_hist_{ax}": h["reason"] for ax, h in hists.items() if not h["available"]},
            {"histogram_sources": {ax: h["note"] for ax, h in hists.items()}, "histogram_details": {ax: {k: h.get(k) for k in _HIST_DETAIL} for ax, h in hists.items()}})


def smooth_truth_ref(truth: dict[str, np.ndarray], dt_tr: float, kernel: str, win_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth truth positions once per particle on truth's own clock."""
    iv = truth["in_view"].astype(bool)
    v_ref, a_ref, rv = np.full_like(truth["xyz"], np.nan), np.full_like(truth["xyz"], np.nan), np.zeros_like(iv, bool)
    for p in range(iv.shape[1]):
        v_ref[:, p, :], a_ref[:, p, :], rv[:, p] = smooth_kinematics(truth["xyz"][:, p, :], dt_tr, kernel, win_s, valid_mask=iv[:, p])
    return v_ref, a_ref, rv


def sweep_close_pass_mask(xyz: np.ndarray, in_view: np.ndarray, d_cp_m: float) -> tuple[np.ndarray, int]:
    """Return per-(sweep, particle) close-pass mask and contiguous unordered encounter count."""
    k_len, n_p, _ = xyz.shape
    mask, active_prev, encounters = np.zeros((k_len, n_p), dtype=bool), set(), 0
    for s in range(k_len):
        cur, vis = set(), np.flatnonzero(in_view[s])
        for a_i in range(len(vis)):
            i = int(vis[a_i])
            for b_i in range(a_i + 1, len(vis)):
                j = int(vis[b_i])
                if float(np.linalg.norm(xyz[s, i] - xyz[s, j])) < d_cp_m:
                    cur.add((i, j)); mask[s, i] = mask[s, j] = True
        encounters += len(cur - active_prev); active_prev = cur
    return mask, encounters
