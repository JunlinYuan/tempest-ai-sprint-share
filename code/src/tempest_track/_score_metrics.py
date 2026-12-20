"""Pure known-answer measuring stages, whole-chain evaluator, and whole-stage aggregator (verdicts: _score_context.stage_verdict)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment

from tempest_track._score_context import (
    TRUE_LINK_MAX_GAP, BenchmarkContext, StageResult, spread_ratio, stage_result, stage_verdict, whole_chain_required,
)
from tempest_track._score_stats import hist_parts, histogram_block_se, tile_force_intervals
from tempest_track.contracts import ACCURACY_METRICS, TRACK_STATS_KEYS, map_raw_frame

REALISM_MAX_SWEEPS = 50
STAGE_SPECS: tuple[dict[str, str], ...] = (
    {"stage": "detect", "meta_key": "meta_json", "climb_metric": "max(pos_rms_x_px, pos_rms_y_px)", "unit": "px",
     "small": "rec/prec>=0.99, xy<=0.10 px", "large": "rec/prec>=0.97, xy<=0.10 px", "applicability": "sim (all); replay (hist report-only); real (spots_per_lit_frame <=10%)"},
    {"stage": "depth", "meta_key": "meta_json", "climb_metric": "pos_rms_z_sl [planar: xy px]", "unit": "sl",
     "small": "rec/prec>=0.99, dup=0, xy<=0.10, z<=0.20", "large": "rec/prec>=0.97, dup=0, xy<=0.10, z<=0.20", "applicability": "sim (all); replay (z hist report-only)"},
    {"stage": "link", "meta_key": "meta_json", "climb_metric": "swaps_per_100_close_passes", "unit": "per 100 cp",
     "small": "F1>=0.995, swaps<=0.5", "large": "F1>=0.98, swaps<=2.0", "applicability": "sim & replay"},
    {"stage": "kinematics", "meta_key": "meta_json", "climb_metric": "accel_rms_ref / accel_spread_ref", "unit": "% spread",
     "small": "vel<=5%, accel<=15% spread", "large": "vel<=5%, accel<=15% spread", "applicability": "sim at the truth's times (other clocks: printed, comparisons missing); replay report-only"},
    {"stage": "forces", "meta_key": "fit_json", "climb_metric": "max_term(rmse / term_spread)", "unit": "% spread",
     "small": "pair, and trap per size class, <=10% spread", "large": "pair, and trap per size class, <=10% spread", "applicability": "sim 3D only (replay & planar unavailable); any particle count"},
    {"stage": "whole chain", "meta_key": "meta_json", "climb_metric": "mean(r_s) accel reduction vs baseline", "unit": "%",
     "small": "mean-sd>=30%, S_base<=S_tool", "large": "mean-sd>=30%, S_base<=S_tool", "applicability": "sim (>=2 distinct seeds)"},
    {"stage": "agreement", "meta_key": "meta_json", "climb_metric": "max_axis_agree_pos_rms_m / identical_link_fraction / count_match_fraction", "unit": "m / frac",
     "small": "Real: <=tol_axis, links>=99.5%; Base: cnt/links>=99%", "large": "Real: <=tol_axis, links>=99.5%; Base: cnt/links>=99%", "applicability": "real frames (reference_tracks.csv); agreement never accuracy"},
)
STAGE_META_KEY = {s["stage"]: s["meta_key"] for s in STAGE_SPECS}
_KIN_KEYS = ("vel_rms_ref_window_m_s", "vel_rms_unsmoothed_m_s", "accel_rms_ref_window_m_s2",
             "accel_spread_ref_window_m_s2", "accel_rms_unsmoothed_m_s2")


def _no_values(ctx: BenchmarkContext, stage: str, keys: tuple[str, ...], reason: str, *, track_stats: dict[str, Any] | None = None,
               diagnostics: dict[str, Any] | None = None, notes: Any = None) -> StageResult:
    """A stage that could measure nothing: every listed comparison ends missing (or not applicable) with the reason."""
    names = (*keys, *(track_stats or {}), *(c.name for c in ctx.required[stage]))
    return stage_result(stage, ctx.required[stage], {}, (f"{stage}: unavailable", None, ""), dict.fromkeys(keys), why=dict.fromkeys(names, reason),
                        track_stats=track_stats, diagnostics=diagnostics, notes=ctx.notes if notes is None else notes)


def _match_1to1(est: np.ndarray, ref: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if est.shape[0] == 0 or ref.shape[0] == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    d2 = np.sum(((est[:, None, :] - ref[None, :, :]) / radii[None, None, :]) ** 2, axis=2)
    ri, ci = linear_sum_assignment(np.where(d2 <= 1.0, d2, 1e6))
    ok = d2[ri, ci] <= 1.0
    return ri[ok], ci[ok]


def _match_scored_first(
    est: np.ndarray, scored_ref: np.ndarray, unscored_ref: np.ndarray, radii: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single scored-first matching implementation shared by detect, depth, and link."""
    rows, columns = _match_1to1(est, scored_ref, radii)
    remaining = np.setdiff1d(np.arange(len(est), dtype=np.int64), rows, assume_unique=True)
    unscored_rows, unscored_columns = _match_1to1(est[remaining], unscored_ref, radii)
    ignored = remaining[unscored_rows]
    extra = np.setdiff1d(remaining, ignored, assume_unique=True)
    return rows, columns, ignored, unscored_columns, extra


def _rms_xy(dx: np.ndarray, dy: np.ndarray) -> tuple[float | None, float | None]:
    return (None, None) if dx.size == 0 else (float(np.sqrt(np.mean(dx * dx))), float(np.sqrt(np.mean(dy * dy))))


def _vec_rms(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((est - ref) ** 2, axis=1))))


def score_spots(ctx: BenchmarkContext, spots: dict[str, np.ndarray]) -> StageResult:
    """Score detect (spots.npz) against prebuilt BenchmarkContext (full scored-truth hist reference)."""
    setup, truth, clip = ctx.clip.setup, ctx.truth, ctx.clip
    radii = np.array([ctx.radii[1], ctx.radii[2]], dtype=np.float64)
    n_frames, sw_cfg = int(clip.manifest["n_frames"]), clip.sweep_cfg
    dt_sw, tol_bin = 1.0 / float(sw_cfg["sweep_rate_hz"]), float(setup["benchmark"]["tol_subpixel_bin"])
    ef, escor = truth["exp_raw_frame"].astype(np.int64), truth["exp_scored"].astype(bool)
    ex, ey = truth["exp_x_px"].astype(float), truth["exp_y_px"].astype(float)
    sf, sx, sy = spots["frame"].astype(np.int64), spots["x_px"].astype(float), spots["y_px"].astype(float)
    n_sc_fwd, n_sc_trn = int(np.sum(ctx.exp_scored_fwd)), int(np.sum(ctx.exp_scored_turn))
    se_base = {"drawn_total": int(ef.size), "drawn_fwd": int(np.sum(ctx.exp_is_fwd)), "drawn_turn": int(np.sum(ctx.exp_is_turn)),
               "scored_total": int(np.sum(escor)), "scored_fwd": n_sc_fwd, "scored_turn": n_sc_trn}
    counts = dict.fromkeys(("scored_found", "unscored_found", "turn_scored_found", "turn_unscored_found", "matched_to_nothing"), 0)
    e_hit, e_dx, e_dy = np.zeros(ef.size, bool), np.full(ef.size, np.nan), np.full(ef.size, np.nan)
    fwd_rec: list[tuple[float, float, float, float, int]] = []
    trn_rec: list[tuple[float, float, float, float, int]] = []
    for f in sorted(set(ef.tolist()) | set(sf.tolist())):
        info = clip.frame_map.get(f) or map_raw_frame(f, n_frames, sw_cfg)
        if (not info["active"] and info["reason"] != "turn") or (det_i := np.flatnonzero(sf == f)).size == 0:
            continue
        exp_i = np.flatnonzero(ef == f)
        sc_e, un_e = exp_i[escor[exp_i]], exp_i[~escor[exp_i]]
        ri_s, ci_s, ri_u, _, rem = _match_scored_first(
            np.column_stack([sx[det_i], sy[det_i]]),
            np.column_stack([ex[sc_e], ey[sc_e]]) if sc_e.size else np.empty((0, 2)),
            np.column_stack([ex[un_e], ey[un_e]]) if un_e.size else np.empty((0, 2)), radii,
        )
        for r_i, c_i in zip(ri_s, ci_s):
            d_i, e_i = int(det_i[r_i]), int(sc_e[c_i])
            e_hit[e_i], e_dx[e_i], e_dy[e_i] = True, sx[d_i] - ex[e_i], sy[d_i] - ey[e_i]
            (fwd_rec if info["active"] else trn_rec).append((sx[d_i], sy[d_i], ex[e_i], ey[e_i], int(info["sweep"])))
        counts["scored_found" if info["active"] else "turn_scored_found"] += int(ri_s.size)
        counts["unscored_found" if info["active"] else "turn_unscored_found"] += int(ri_u.size)
        counts["matched_to_nothing"] += int(rem.size)
    denom = counts["scored_found"] + counts["matched_to_nothing"]
    rec, prec = ((counts["scored_found"] / n_sc_fwd) if n_sc_fwd else None), ((counts["scored_found"] / denom) if (n_sc_fwd and denom) else None)
    fa, ta = (np.asarray(fwd_rec, float) if fwd_rec else np.empty((0, 5))), (np.asarray(trn_rec, float) if trn_rec else np.empty((0, 5)))
    rms_x, rms_y = _rms_xy(fa[:, 0] - fa[:, 2], fa[:, 1] - fa[:, 3])
    tr_rx, tr_ry = _rms_xy(ta[:, 0] - ta[:, 2], ta[:, 1] - ta[:, 3])
    h_val, h_why, h_diag = hist_parts({ax: histogram_block_se(fa[:, c], fa[:, 4], dt_sw, tol_bin, ref_coords=ref, ref_sweeps=ctx.detect_ref_sweeps, paired=True)
                                       for ax, c, ref in (("x", 0, ctx.detect_ref_x_px), ("y", 1, ctx.detect_ref_y_px))})
    thx, thy = (histogram_block_se(ta[:, c], ta[:, 4], dt_sw, tol_bin, ref_coords=ta[:, c + 2], ref_sweeps=ta[:, 4], paired=True) for c in (0, 1))
    subsets = {sn: {"n": (ns := int(np.sum(sm))), "recall": (float(np.sum(sm & e_hit)) / ns) if ns else None,
                    "pos_rms_x_px": (sxy := _rms_xy(e_dx[sm & e_hit], e_dy[sm & e_hit]))[0], "pos_rms_y_px": sxy[1]}
               for sn, sm in ctx.detect_subsets.items()}
    measured = {"detect_recall": rec, "detect_precision": prec, "pos_rms_x_px": rms_x, "pos_rms_y_px": rms_y, **h_val}
    return stage_result(
        "detect", ctx.required["detect"], measured, ("detect: max_xy_rms_px", max(rms_x, rms_y) if rms_x is not None else None, "px"),
        {**{k: measured[k] for k in ("detect_recall", "detect_precision", "pos_rms_x_px", "pos_rms_y_px")},
         **{f"subpixel_hist_{ax}": h_diag["histogram_details"][ax]["hist"] if h_val[f"subpixel_hist_{ax}"] is not None else None for ax in "xy"}},
        why=h_why, track_stats={"n_detections": int(sf.size)}, notes=ctx.notes,
        diagnostics={"scored_exposures": {**se_base, **counts},
                     "turn_summary": {"n_scored": n_sc_trn, "recall": (counts["turn_scored_found"] / n_sc_trn) if n_sc_trn else None,
                                      "pos_rms_x_px": tr_rx, "pos_rms_y_px": tr_ry, "hist_x": thx["hist"], "hist_y": thy["hist"], "n_matched": len(trn_rec)},
                     "subset_rms": subsets, **h_diag},
    )


def score_positions(ctx: BenchmarkContext, pos: dict[str, np.ndarray]) -> StageResult:
    """Score depth (positions.npz) against prebuilt BenchmarkContext (truth-only moving split & z hist ref)."""
    setup, truth, planar = ctx.clip.setup, ctx.truth, ctx.clip.planar
    _, rx, ry, rz = ctx.radii
    dims, radii = (2, np.array([rx, ry], float)) if planar else (3, np.array([rx, ry, rz], float))
    ref_pix = truth["pix_at_lit"] if "pix_at_lit" in truth else truth["pix"]
    sc_mask, un_mask = ctx.scored_sweeps, ctx.drawn_sweeps & ~ctx.scored_sweeps
    sw_arr = pos["sweep"].astype(np.int64)
    px_e, py_e, pz_e = pos["x_px"].astype(float), pos["y_px"].astype(float), pos["z_sl"].astype(float)
    n_sc_tot, n_hits, n_dups, n_unscored = int(np.sum(sc_mask)), 0, 0, 0
    n_fa = int(np.sum((sw_arr < 0) | (sw_arr >= sc_mask.shape[0])))
    hits_dx, hits_dy, hits_dz, est_z, hit_sw, hit_mov = [], [], [], [], [], []
    for s in range(sc_mask.shape[0]):
        if (det_i := np.flatnonzero(sw_arr == s)).size == 0:
            continue
        sc_c, un_c = np.flatnonzero(sc_mask[s]), np.flatnonzero(un_mask[s])
        e_mat = np.column_stack([px_e[det_i], py_e[det_i]] if planar else [px_e[det_i], py_e[det_i], pz_e[det_i]])
        s_mat = ref_pix[s, sc_c, :dims] if sc_c.size else np.empty((0, dims))
        u_mat = ref_pix[s, un_c, :dims] if un_c.size else np.empty((0, dims))
        ri_s, ci_s, ri_u, _, rem = _match_scored_first(e_mat, s_mat, u_mat, radii)
        n_hits += int(ri_s.size); n_unscored += int(ri_u.size); matched_c = set(ci_s.tolist())
        for r_i, c_i in zip(ri_s, ci_s):
            d_i, col = int(det_i[r_i]), int(sc_c[c_i])
            hits_dx.append(px_e[d_i] - float(ref_pix[s, col, 0])); hits_dy.append(py_e[d_i] - float(ref_pix[s, col, 1]))
            if not planar:
                hits_dz.append(pz_e[d_i] - float(ref_pix[s, col, 2])); est_z.append(pz_e[d_i])
            hit_sw.append(s); hit_mov.append(bool(ctx.depth_moving_mask[s, col]))
        for idx_r in rem.tolist():
            if s_mat.shape[0]:
                d2 = np.sum(((e_mat[idx_r][None, :] - s_mat) / radii[None, :]) ** 2, axis=1)
                if d2[j_near := int(np.argmin(d2))] <= 1.0 and j_near in matched_c:
                    n_dups += 1; continue
            n_fa += 1
    denom = n_hits + n_dups + n_fa
    rec, prec = ((n_hits / n_sc_tot) if n_sc_tot else None), ((n_hits / denom) if (n_sc_tot and denom) else None)
    dx, dy, mov = np.asarray(hits_dx), np.asarray(hits_dy), np.asarray(hit_mov, dtype=bool)
    rms_x, rms_y = _rms_xy(dx, dy)
    rms_z = float(np.sqrt(np.mean(np.asarray(hits_dz) ** 2))) if (not planar and hits_dz) else None
    mov_rx, mov_ry = _rms_xy(dx[mov], dy[mov])
    sta_rx, sta_ry = _rms_xy(dx[~mov], dy[~mov])
    dt_sw, tol_bin = 1.0 / float(setup["sweep"]["sweep_rate_hz"]), float(setup["benchmark"]["tol_subpixel_bin"])
    h_val, why, h_diag = hist_parts({} if planar else {"z": histogram_block_se(
        np.asarray(est_z), np.asarray(hit_sw), dt_sw, tol_bin, ref_coords=ctx.depth_ref_z_sl, ref_sweeps=ctx.depth_ref_sweeps, paired=True)})
    if planar:
        why = {"pos_rms_z_sl": "planar_only run", "subpixel_hist_z": "planar_only run"}
    n_mov = int(np.sum(mov))
    mov_d: dict[str, Any] = {"n": n_mov, "pos_rms_x_px": mov_rx, "pos_rms_y_px": mov_ry,
                             **({"available": False, "reason": "no matched moving particles"} if n_mov == 0 else {})}
    measured = {"detect_recall": rec, "detect_precision": prec, "duplicates": n_dups if n_hits else None, "pos_rms_x_px": rms_x, "pos_rms_y_px": rms_y,
                "moving_pos_rms_x_px": mov_rx, "moving_pos_rms_y_px": mov_ry, "pos_rms_z_sl": rms_z, **h_val}
    return stage_result(
        "depth", ctx.required["depth"], measured,
        ("depth: max_xy_rms_px", max(rms_x, rms_y) if rms_x is not None else None, "px") if planar else ("depth: pos_rms_z_sl", rms_z, "sl"),
        {**{k: measured[k] for k in ("detect_recall", "detect_precision", "pos_rms_x_px", "pos_rms_y_px", "pos_rms_z_sl")},
         "subpixel_hist_z": h_diag["histogram_details"]["z"]["hist"] if h_val.get("subpixel_hist_z") is not None else None},
        why=why, track_stats={"n_detections": int(sw_arr.size)}, notes=ctx.notes,
        diagnostics={"subset_rms": {"moving": mov_d, "static": {"n": int(np.sum(~mov)), "pos_rms_x_px": sta_rx, "pos_rms_y_px": sta_ry},
                                    "duplicates": n_dups, "unscored_drawn_matched": n_unscored, "false_alarms": n_fa}, **h_diag},
    )


def _consecutive_links(frame: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(label >= 0)
    if idx.size < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    o = idx[np.lexsort((frame[idx], label[idx]))]
    same = label[o[1:]] == label[o[:-1]]
    return o[:-1][same], o[1:][same]


def score_tracks(ctx: BenchmarkContext, tracks: dict[str, np.ndarray]) -> StageResult:
    """Score link (tracks.npz) against prebuilt BenchmarkContext (0 true links -> unavailable, fail)."""
    setup, truth, planar = ctx.clip.setup, ctx.truth, ctx.clip.planar
    _, rx, ry, rz = ctx.radii
    dims, radii = (2, np.array([rx, ry], float)) if planar else (3, np.array([rx, ry, rz], float))
    ref_pix = truth["pix_at_lit"] if "pix_at_lit" in truth else truth["pix"]
    in_view, sc_mask = truth["in_view"].astype(bool), ctx.scored_sweeps
    fr, trk, ids = tracks["frame"].astype(np.int64), tracks["track_id"].astype(np.int64), truth["ids"].astype(np.int64)
    tx, ty, tz = tracks["x_px"].astype(float), tracks["y_px"].astype(float), tracks["z_sl"].astype(float)
    k_len, n_p = in_view.shape
    assigned_tid, matched_elig, at_cp = np.full(fr.size, -1, np.int64), np.zeros((k_len, n_p), bool), np.zeros(fr.size, bool)
    for s in range(k_len):
        if (det_i := np.flatnonzero(fr == s)).size == 0:
            continue
        sc_c, un_c = np.flatnonzero(sc_mask[s]), np.flatnonzero(in_view[s] & ~sc_mask[s])
        e_m = np.column_stack([tx[det_i], ty[det_i]] if planar else [tx[det_i], ty[det_i], tz[det_i]])
        ri_s, ci_s, ri_u, ci_u, _ = _match_scored_first(
            e_m, ref_pix[s, sc_c, :dims] if sc_c.size else np.empty((0, dims)),
            ref_pix[s, un_c, :dims] if un_c.size else np.empty((0, dims)), radii,
        )
        for ri, ci, cols in ((ri_s, ci_s, sc_c), (ri_u, ci_u, un_c)):
            for r_i, c_i in zip(ri, ci):
                d_i, col = int(det_i[r_i]), int(cols[c_i])
                assigned_tid[d_i], at_cp[d_i] = int(ids[col]), bool(ctx.close_pass_mask[s, col])
                if trk[d_i] >= 0:
                    matched_elig[s, col] = True
    sa, sb = _consecutive_links(fr, trk)
    if np.any(fr[sb] <= fr[sa]):
        raise ValueError("a track holds two rows of one sweep")
    tp = fp = swaps = 0
    for a, b in zip(sa, sb):
        ta_id, tb_id = int(assigned_tid[a]), int(assigned_tid[b])
        same = (ta_id == tb_id) and (ta_id >= 0)
        if same and (int(fr[a]), int(fr[b]), ta_id) in ctx.true_links:
            tp += 1
        elif same and int(fr[b] - fr[a]) > TRUE_LINK_MAX_GAP:
            continue
        else:
            fp += 1
            swaps += int(not same)
    # the sweeps the set covers, first to last row: broken links, link F1 and coverage count only these (a set without rows: the whole clip)
    first, last = (int(fr.min()), int(fr.max())) if fr.size else (0, k_len - 1)
    view, n_all = in_view[first:last + 1], len(ctx.true_links)
    n_links = sum(first <= a and b <= last for a, b, _ in ctx.true_links)
    sweeps_out = int(np.sum(in_view.any(axis=1))) - int(np.sum(view.any(axis=1)))
    p = (tp / (tp + fp)) if (tp + fp) else 0.0

    def f1_of(n_true: int) -> float | None:
        r = (tp / n_true) if n_true else 0.0
        return ((2.0 * p * r / (p + r)) if (p + r) else 0.0) if n_true else None
    f1 = f1_of(n_links)
    sw_rate = (100.0 * swaps / ctx.n_close_passes) if (ctx.n_close_passes > 0 and np.any(at_cp[sa] | at_cp[sb])) else None
    cov = (float(np.sum(matched_elig & in_view)) / int(np.sum(view))) if np.any(view) else None
    why = {"swaps_per_100_close_passes": "no close passes in truth" if ctx.n_close_passes == 0 else "no submitted link at a close pass",
           "coverage": "no in-view truth particles"}
    uniq_trk = np.unique(trk[trk >= 0])
    left_out = [f"link: counted on sweeps {first} to {last}, which this set covers; {sweeps_out} sweep(s) and {n_all - n_links} true links outside them "
                "are not counted; the pass decision uses the whole clip"] if sweeps_out else []
    return stage_result(
        "link", ctx.required["link"], {"link_f1": f1_of(n_all), "swaps_per_100_close_passes": sw_rate},
        ("link: swaps_per_100_close_passes", sw_rate, "per 100 cp") if sw_rate is not None else (
            ("link: 1 - link_f1", 1.0 - f1, "") if f1 is not None else ("link: unavailable", None, "")),
        {"link_f1": f1, "swaps_per_100_close_passes": sw_rate}, why=why,
        track_stats={"n_tracks": int(uniq_trk.size), "n_detections": int(fr.size),
                     "mean_track_length_sweeps": float(np.mean([np.sum(trk == t) for t in uniq_trk])) if uniq_trk.size else 0.0,
                     "coverage": cov, "breaks": n_links - tp, "swaps": swaps},
        diagnostics={"n_close_passes": ctx.n_close_passes, "sweeps_counted": [first, last], "sweeps_left_out": sweeps_out,
                     "true_links_left_out": n_all - n_links}, notes=[*ctx.notes, *left_out],
    )


def _match_kinematics_to_truth(
    kin: dict[str, np.ndarray], truth_xyz: np.ndarray, truth_valid: np.ndarray, r_phys: float, planar: bool
) -> dict[tuple[int, int], int]:
    dims, radii, mapping = (2 if planar else 3), np.full(2 if planar else 3, r_phys, float), {}
    for k in range(kin["t_s"].shape[0]):
        tc, rc = np.flatnonzero(kin["valid"][k]), np.flatnonzero(truth_valid[k])
        if tc.size and rc.size:
            ri, ci = _match_1to1(kin["x"][k, tc, :dims], truth_xyz[k, rc, :dims], radii)
            for r_i, c_i in zip(ri, ci):
                mapping[(k, int(tc[r_i]))] = int(rc[c_i])
    return mapping


def _exact_clock_pairs(t_est: np.ndarray, t_tr: np.ndarray, dt_tr: float) -> tuple[list[tuple[int, int]], bool]:
    pairs = [(k, j) for k, tk in enumerate(t_est)
             if abs(float(t_tr[j := int(np.argmin(np.abs(t_tr - tk)))]) - float(tk)) <= 1e-6 * dt_tr]
    return pairs, (t_est.size > 0 and len(pairs) == t_est.size)


def _interp_runs(
    runs_by_p: tuple[list[tuple[int, int]], ...], t_tr: np.ndarray, t_tool: np.ndarray,
    in_rng: np.ndarray, src_dsts: tuple[tuple[np.ndarray, np.ndarray], ...], valid_out: np.ndarray,
) -> None:
    for p, runs in enumerate(runs_by_p):
        for s0, s1 in runs:
            if s1 - s0 >= 2 and np.any(sel := in_rng & (t_tool >= t_tr[s0]) & (t_tool <= t_tr[s1 - 1])):
                for src, dst in src_dsts:
                    dst[sel, p, :] = CubicSpline(t_tr[s0:s1], src[s0:s1, p, :], axis=0, extrapolate=False)(t_tool[sel])
                valid_out[sel, p] = True


def score_kinematics(ctx: BenchmarkContext, kin: dict[str, np.ndarray]) -> StageResult:
    """Score kinematics (kinematics.npz) using set-wide truth spreads and fixed truth denominator."""
    setup, truth, planar = ctx.clip.setup, ctx.truth, ctx.clip.planar
    r_phys, dims, dt_tr = ctx.radii[0], (2 if planar else 3), ctx.dt_tr
    t_tool, t_tr, in_view = kin["t_s"].astype(float), truth["t"].astype(float), truth["in_view"].astype(bool)
    k_len, n_p = in_view.shape
    exact_pairs, all_exact = _exact_clock_pairs(t_tool, t_tr, dt_tr)
    is_exact = (t_tool.size == 0) or all_exact
    diag = {"clock_match": "exact" if is_exact else "interpolated"}
    notes = [*ctx.notes, *(["replay kinematics report-only"] if ctx.source_kind == "replay" else [])]
    if ctx.total_kin_eligible == 0:
        return _no_values(ctx, "kinematics", _KIN_KEYS, "no eligible kinematics truth points", track_stats={"coverage": None}, diagnostics=diag, notes=notes)
    if is_exact:
        j_arr = np.array([j for _, j in exact_pairs], dtype=np.int64)
        xyz_sub, iv_sub = truth["xyz"][j_arr], in_view[j_arr]
        v_ref, a_ref, ref_valid = ctx.v_ref[j_arr], ctx.a_ref[j_arr], ctx.kin_eligible[j_arr]
        v_uns, a_uns, uns_valid = truth["v"][j_arr], truth["a"][j_arr], iv_sub
        notes.append("unsmoothed comparison: deterministic part only")
    else:
        dts = np.diff(t_tool) if t_tool.size >= 2 else np.array([dt_tr])
        dt_u, in_rng = float(np.median(dts)), (t_tool >= t_tr[0]) & (t_tool <= t_tr[-1])
        if t_tool.size < 3 or dt_u <= 0 or not bool(np.all(np.abs(dts - dt_u) <= 1e-4 * dt_u)) or int(np.sum(in_rng)) < 3:
            return _no_values(ctx, "kinematics", _KIN_KEYS, "unsupported off-grid kinematics clock (requires >= 3 uniform timestamps in truth range "
                              "and truth stretches >= 2)", diagnostics={"clock_match": "unsupported"}, notes=notes)
        xyz_sub, v_uns, a_uns, v_ref, a_ref = (np.full((t_tool.size, n_p, 3), np.nan) for _ in range(5))
        iv_sub, ref_valid = np.zeros((t_tool.size, n_p), bool), np.zeros((t_tool.size, n_p), bool)
        _interp_runs(ctx.in_view_runs, t_tr, t_tool, in_rng, ((truth["xyz"], xyz_sub), (truth["v"], v_uns), (truth["a"], a_uns)), iv_sub)
        _interp_runs(ctx.kin_runs, t_tr, t_tool, in_rng, ((ctx.v_ref, v_ref), (ctx.a_ref, a_ref)), ref_valid)
        j_arr, uns_valid = np.empty(0, np.int64), iv_sub
        notes.append("off-grid clock: interpolated, approximate, printed only (the listed comparisons need the truth's times)")
    matches = _match_kinematics_to_truth(kin, xyz_sub, iv_sub, r_phys, planar) if t_tool.size else {}
    ev, rv, ea, ra, evu, rvu, eau, rau = ([] for _ in range(8))
    covered_cells: set[tuple[int, int]] = set()
    for (k, tc), rc in matches.items():
        if ref_valid[k, rc]:
            s_cell = int(j_arr[k]) if is_exact else math.floor((float(t_tool[k]) - float(t_tr[0])) / dt_tr + 0.5 - 1e-9)
            if 0 <= s_cell < k_len and ctx.kin_eligible[s_cell, rc]:
                covered_cells.add((s_cell, rc))
            ev.append(kin["v"][k, tc, :dims]); rv.append(v_ref[k, rc, :dims])
            ea.append(kin["a"][k, tc, :dims]); ra.append(a_ref[k, rc, :dims])
        if uns_valid[k, rc]:
            evu.append(kin["v"][k, tc, :dims]); rvu.append(v_uns[k, rc, :dims])
            eau.append(kin["a"][k, tc, :dims]); rau.append(a_uns[k, rc, :dims])
    cov = float(len(covered_cells)) / ctx.total_kin_eligible
    if not ev:
        return _no_values(ctx, "kinematics", _KIN_KEYS, "no matched eligible kinematics points", track_stats={"coverage": cov}, diagnostics=diag, notes=notes)
    v_rms, a_rms = _vec_rms(np.asarray(ev), np.asarray(rv)), _vec_rms(np.asarray(ea), np.asarray(ra))
    a_ratio = spread_ratio(a_rms, ctx.kin_a_spread, ctx.kin_a_q_scale)
    measured = {"vel_rms_ref_window_m_s": v_rms, "accel_rms_ref_window_m_s2": a_rms} if is_exact else {}
    return stage_result(
        "kinematics", ctx.required["kinematics"], measured, ("kinematics: accel_rms / accel_spread", None if a_ratio is None else 100.0 * a_ratio, "% spread"),
        {"vel_rms_ref_window_m_s": v_rms, "vel_rms_unsmoothed_m_s": _vec_rms(np.asarray(evu), np.asarray(rvu)) if evu else None,
         "accel_rms_ref_window_m_s2": a_rms, "accel_spread_ref_window_m_s2": ctx.kin_a_spread,
         "accel_rms_unsmoothed_m_s2": _vec_rms(np.asarray(eau), np.asarray(rau)) if eau else None},
        why=dict.fromkeys(_KIN_KEYS, "no matched in-view kinematics points" if is_exact else "estimates are off the truth's clock"),
        track_stats={"coverage": cov}, diagnostics=diag, notes=notes,
    )


_FORCE_KEYS = ("force_term_rmse_n", "force_term_spread_n")


def score_forces(ctx: BenchmarkContext, forces: dict[str, np.ndarray], fit_meta: dict[str, Any], kin: dict[str, np.ndarray]) -> StageResult:
    """Measure forces (forces.npz) per setup term against the bound pair law and the truth's saved terms."""
    truth = ctx.truth
    if ctx.clip.planar or ctx.source_kind != "simulation":
        return _no_values(ctx, "forces", _FORCE_KEYS, "planar_only run" if ctx.clip.planar else "forces scored on simulation only")
    if fit_meta.get("status") != "ok":
        return _no_values(ctx, "forces", _FORCE_KEYS, fit_meta.get("unavailable_reason") or "forces fit status unavailable")
    tiles, tile_err = tile_force_intervals(forces["t_s"], fit_meta["averaging"], truth["t"], ctx.truth_meta["averaging"], truth["avg_valid"])
    if tiles is None:
        return _no_values(ctx, "forces", _FORCE_KEYS, tile_err)
    r_phys, dt_tr, t_tr = ctx.radii[0], ctx.dt_tr, truth["t"].astype(float)
    kin_t_map = dict(_exact_clock_pairs(kin["t_s"].astype(float), t_tr, dt_tr)[0])
    kin_id_to_col, frc_ids = {int(tid): i for i, tid in enumerate(kin["track_ids"])}, forces["track_ids"].astype(np.int64)
    k_to_kin_k = {k: next((kk for kk, tk in enumerate(kin["t_s"]) if abs(float(tk) - float(forces["t_s"][k])) <= 1e-6 * dt_tr), None) for k, _ in tiles}
    pair_map, av = {}, truth["avg_valid"]
    for k, sl in tiles:
        if (kk := k_to_kin_k.get(k)) is None or kk not in kin_t_map:
            continue
        j_end = kin_t_map[kk]
        rc_vis, kc_vis = np.flatnonzero(truth["in_view"][j_end]), np.flatnonzero(kin["valid"][kk])
        if not rc_vis.size or not kc_vis.size:
            continue
        ri, ci = _match_1to1(kin["x"][kk, kc_vis, :3], truth["xyz"][j_end, rc_vis, :3], np.full(3, r_phys))
        k2r = {int(kc_vis[r_i]): int(rc_vis[c_i]) for r_i, c_i in zip(ri, ci)}
        for fcol, fid in enumerate(frc_ids):
            if forces["valid"][k, fcol] and forces["size_class"][fcol] >= 0 and (kcol := kin_id_to_col.get(int(fid))) in k2r:  # an unassigned track is not compared
                rc = k2r[kcol]
                if bool(np.all(av[sl, rc] if av.ndim == 2 else av[sl])):
                    pair_map[(k, fcol)] = (sl, rc)
    if not pair_map:
        return _no_values(ctx, "forces", _FORCE_KEYS, "no forces columns matched to kinematics/truth track_ids")
    if not ctx.force_required_terms:
        return _no_values(ctx, "forces", _FORCE_KEYS, "no force terms configured in setup")
    fit_set, unres = set(fit_meta.get("terms") or ()), (fit_meta.get("unresolved_terms") or {})
    rmse: dict[str, float | None] = {}
    why: dict[str, str] = {}
    for term in ctx.force_required_terms:  # the setup's terms, never the submission's: an unlisted fitted term is not graded
        subs, key, reason = [(sub, cols, of_c) for sub, (t, cols, of_c) in ctx.force_subs.items() if t == term], f"f_{term}", ""
        if term in unres:
            reason = f"required term {term!r} unresolved: {unres[term]}"
        elif term not in fit_set or any(k not in forces for k in (("pair_r_m", "pair_f_n") if term == "pair" else (key,))):
            reason = f"required term {term!r} missing from submission"
        elif term == "pair":
            rp, pr, pf = ctx.force_pair_r_m, forces["pair_r_m"].astype(float), forces["pair_f_n"].astype(float)
            if ctx.force_pair_f_n is None:
                reason = "hidden simulation.force_params absent"
            elif rp.size == 0 or pr.size < 2 or float(pr.min()) > float(rp.min()) or float(pr.max()) < float(rp.max()):
                reason = "no eligible truth pair separations" if rp.size == 0 else "pair_r_m does not cover eligible [r_min, r_max]"
            else:
                order = np.argsort(pr)
                rmse["pair"] = _vec_rms(np.interp(rp, pr[order], pf[order])[:, None], ctx.force_pair_f_n[:, None])
        elif key not in truth:
            reason = f"truth force term {term!r} unavailable"
        else:
            est_v = np.array([forces[key][k, fc, :] for k, fc in pair_map])
            ref_v = np.array([np.mean(truth[key][sl, rc, :], axis=0) for sl, rc in pair_map.values()])
            rows = {sub: of_c[[rc for _, rc in pair_map.values()]] for sub, _, of_c in subs}  # each row's class is the matched truth particle's
            rmse.update({sub: _vec_rms(est_v[rows[sub]][:, cols], ref_v[rows[sub]][:, cols]) for sub, cols, _ in subs if sub in ctx.force_term_spreads and rows[sub].any()})
        for sub, _, _ in subs:
            if rmse.setdefault(sub, None) is None:
                why[sub] = reason or ("no force rows matched to this size class" if sub in ctx.force_term_spreads else f"truth force term {term!r} unavailable")
    states = stage_verdict(ctx.required["forces"], rmse, why)[1]
    term_errs = {sub: {"rmse_n": v, "spread_n": None, "ratio": None, "passed": False, "reason": why[sub]} if v is None else
                 {"rmse_n": v, "spread_n": ctx.force_term_spreads[sub][0], "ratio": spread_ratio(v, *ctx.force_term_spreads[sub]),
                  "passed": states.get(sub, {}).get("state") == "passed"} for sub, v in rmse.items()}
    graded = [e for sub, e in term_errs.items() if states.get(sub, {}).get("state") != "not applicable"] or list(term_errs.values())  # a class the set never shows has no row to head the result
    worst = max(graded, key=lambda x: (1, 0.0) if x["ratio"] is None else (0, x["ratio"]))
    return stage_result("forces", ctx.required["forces"], rmse, ("forces: max_term(rmse / spread)", None if worst["ratio"] is None else 100.0 * worst["ratio"], "% spread"),
                        {"force_term_rmse_n": worst["rmse_n"], "force_term_spread_n": worst["spread_n"]},
                        why={**why, **dict.fromkeys(_FORCE_KEYS, worst.get("reason", "force term unavailable"))},
                        diagnostics={"force_terms": term_errs}, notes=ctx.notes)


def evaluate_whole_chain_seeds(seed_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate paired whole-chain seeds against prebuilt BenchmarkContexts (replay -> report_only)."""
    per_seed, reds, covs = [], [], []
    required = whole_chain_required([sc["ctx"] for sc in seed_cases])
    for idx, sc in enumerate(seed_cases):
        ctx: BenchmarkContext = sc["ctx"]
        t_kin, b_kin, truth = sc["tool_kin"], sc["base_kin"], ctx.truth
        r_phys, planar, dims = ctx.radii[0], ctx.clip.planar, (2 if ctx.clip.planar else 3)
        t_tr, dt_tr, iv = truth["t"].astype(float), ctx.dt_tr, truth["in_view"].astype(bool)
        def _match_set(kin_d: dict[str, np.ndarray]) -> tuple[dict[tuple[int, int], tuple[int, int]], bool]:
            pairs, ok = _exact_clock_pairs(kin_d["t_s"].astype(float), t_tr, dt_tr)
            if not ok:
                return {}, False
            idx_m = [j for _, j in pairs]
            mm = _match_kinematics_to_truth(kin_d, truth["xyz"][idx_m], iv[idx_m], r_phys, planar)
            return {(idx_m[k], rc): (k, c) for (k, c), rc in mm.items() if ctx.kin_eligible[idx_m[k], rc]}, True
        t_set, t_exact = _match_set(t_kin)
        b_set, b_exact = _match_set(b_kin)
        n_el = ctx.total_kin_eligible
        covered = bool(n_el > 0 and t_exact and b_exact and set(b_set).issubset(set(t_set)))
        covs.append(covered)
        shared = sorted(set(t_set) & set(b_set)) if (t_exact and b_exact and n_el > 0) else []
        et = eb = red = None
        if shared:
            ra = np.array([ctx.a_ref[p[0], p[1], :dims] for p in shared])
            et = _vec_rms(np.array([t_kin["a"][t_set[p][0], t_set[p][1], :dims] for p in shared]), ra)
            eb = _vec_rms(np.array([b_kin["a"][b_set[p][0], b_set[p][1], :dims] for p in shared]), ra)
            red = (1.0 - et / eb) if eb > 0 else None
        if red is not None and math.isfinite(red):
            reds.append(red)
        per_seed.append({
            "seed_index": idx, "seed_score_path": str(sc.get("seed_score_path", "")), "source_kind": ctx.source_kind,
            "clock_match": "exact" if (t_exact and b_exact) else "off_grid",
            "tool_coverage": (len(t_set) / n_el) if n_el > 0 else None, "baseline_coverage": (len(b_set) / n_el) if n_el > 0 else None,
            "baseline_covered": covered, "accel_rms_tool_shared_m_s2": et, "accel_rms_base_shared_m_s2": eb,
            "reduction": red, "tool_force_errors": sc.get("tool_force_errors"), "baseline_force_errors": sc.get("baseline_force_errors"),
        })
    n_seeds, mean_r, sd_r = len(seed_cases), (float(np.mean(reds)) if reds else None), (float(np.std(reds, ddof=1)) if len(reds) >= 2 else None)
    measured = {"accel_reduction_mean_minus_sd": (mean_r - sd_r) if (sd_r is not None and len(reds) == n_seeds) else None,
                "baseline_covered_seeds": float(np.mean(covs)) if covs else None}
    passed, table = stage_verdict(required, measured, {"accel_reduction_mean_minus_sd": "a seed has no acceleration reduction (clock, coverage or zero baseline error)"})
    return {"n_seeds": n_seeds, "per_seed": per_seed, "mean_reduction": mean_r, "sd_reduction": sd_r,
            "baseline_covered_all_seeds": bool(covs) and all(covs), "report_only": not required, "passed": passed, "comparisons": table}


def aggregate_stage_results(results: list[StageResult], *, report_kind: str, label_prefix: str = "", extra_label: str = "") -> dict[str, Any]:
    """Emit whole-stage diagnostics JSON and project frozen top-level score.json summary."""
    order = {"whole chain": 6, "forces": 5, "kinematics": 4, "link": 3, "depth": 2, "detect": 1, "agreement": 0}
    ordered = sorted(results, key=lambda r: order.get(r.stage, -1))
    stage_results, gated = {r.stage: r.to_dict() for r in ordered}, [r for r in ordered if not r.report_only]
    headline = max(gated or ordered, key=lambda r: order.get(r.stage, -1))
    passed = all(r.passed for r in gated) if gated else False
    metrics: dict[str, Any] = {k: None for k in ACCURACY_METRICS} if report_kind != "agreement" else {}
    tstats, unavail = dict.fromkeys(TRACK_STATS_KEYS), {}
    for stage, sr in stage_results.items():
        for k, v in sr["metrics"].items():
            if not (stage == "depth" and k in ("detect_recall", "detect_precision") and "detect" in stage_results):
                metrics[k] = v
                if v is not None:
                    unavail.pop(k, None)
        for k, v in sr["track_stats"].items():
            if v is not None:
                tstats[k] = v; unavail.pop(k, None)
        for k, reason in sr["unavailable_metrics"].items():
            if (k in metrics and metrics[k] is None) or (k in tstats and tstats[k] is None):
                unavail[k] = reason
    for d in (metrics, tstats):
        unavail.update({k: "stage not included in input" for k, v in d.items() if v is None and k not in unavail})
    notes = [s for s in (label_prefix, extra_label) if s] + [n for r in ordered for n in r.notes]
    val_s = f"{headline.climb_value:.6g}" if headline.climb_value is not None else "unavailable"
    label = "; ".join(dict.fromkeys(n for n in notes if n))
    return {"passed": passed, "climb_line": f"CLIMB [{headline.climb_label}]: {val_s}{f' {headline.climb_unit}' if headline.climb_unit else ''}",
            "metrics": metrics, "track_stats": tstats, "unavailable_metrics": unavail,
            "diagnostics": {"report_kind": report_kind, "label": label, "stage_results": stage_results}, "label": label}
