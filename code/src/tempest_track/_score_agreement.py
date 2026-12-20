"""Pure real-frames agreement scoring (Real frames, Baseline, and real-example detect)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from tempest_track._score_context import (
    TARGET_POS_RMS_MAX_PX, TARGET_Z_RMS_MAX_SL, AgreementContext, ClipGeometry, StageResult, is_planar, stage_result,
)
from tempest_track._score_stats import hist_parts, histogram_block_se
from tempest_track.contracts import AGREEMENT_METRICS, TRACK_STATS_KEYS, pixels_to_meters


def _spec_matches_setup(spec: dict[str, Any], setup: dict[str, Any]) -> bool:
    """Identify whether a published curve's source run matches setup by experiment identity."""
    exp, par, dat = setup.get("experiment", {}), setup.get("particles", {}), setup.get("data", {})
    s_msha, d_msha = str(spec.get("source_manifest_sha256") or ""), str(dat.get("source_manifest_sha256") or "")
    if s_msha and d_msha:
        return s_msha == d_msha
    sg, gas = str(spec.get("gas") or "").strip().lower(), str(exp.get("gas") or "").strip().lower()
    pres, sp, scnt, pcnt = exp.get("pressure_pa"), spec.get("pressure_pa"), spec.get("particle_count"), par.get("count")
    srun, ename = str(spec.get("run") or "").strip().lower(), str(exp.get("name") or "").strip().lower()
    return not ((sg and gas and sg != gas) or (sp is not None and (pres is None or not math.isclose(float(pres), float(sp), rel_tol=0.10)))
                or (scnt is not None and (pcnt is None or int(pcnt) != int(scnt))) or (srun and ename and srun not in ename))


def published_curve_matches_setup(curve: dict[str, Any], setup: dict[str, Any]) -> bool:
    """Check whether a published pair-force curve matches setup's experiment identity."""
    if is_planar(setup):
        return False
    runs = curve.get("supported_runs")
    return True if not runs else any(_spec_matches_setup(spec, setup) for spec in runs)


def score_real_spots(clip: ClipGeometry, spots: dict[str, np.ndarray]) -> StageResult:
    """Measure real-frames detect: spots per lit frame against the setup's calibrated count (10% tolerance)."""
    lit_set, sf = set(clip.lit_frames), spots["frame"].astype(np.int64)
    cal = clip.setup["optics"].get("spots_per_lit_frame")
    obs = (sum(int(f) in lit_set for f in sf.tolist()) / len(lit_set)) if lit_set else None
    rel = abs(obs - float(cal)) / float(cal) if (obs is not None and clip.required["detect"][0].n) else None
    return stage_result(
        "detect", clip.required["detect"], {"spots_per_lit_frame": rel}, ("detect-real: rel_count_diff", rel, ""), dict.fromkeys(AGREEMENT_METRICS),
        why={**dict.fromkeys(AGREEMENT_METRICS, "real-example detect check (no reference tracks)"), **dict.fromkeys(TRACK_STATS_KEYS, "spots-only input")},
        track_stats={k: (int(sf.size) if k == "n_detections" else None) for k in TRACK_STATS_KEYS},
        diagnostics={"real_spots": {"obs_spots_per_lit_frame": obs, "cal_spots_per_lit_frame": cal, "n_lit_frames": len(lit_set), "rel_count_diff": rel}},
        notes=[*clip.notes, f"real-example detect: observed spots_per_lit_frame={obs}, calibrated={cal}, tolerance={clip.required['detect'][0].limit}"],
    )


def _match_m(est: np.ndarray, ref: np.ndarray, r_max: float) -> tuple[np.ndarray, np.ndarray]:
    if est.shape[0] == 0 or ref.shape[0] == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    d = np.linalg.norm(est[:, None, :] - ref[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(np.where(d <= r_max, d, 1e6))
    ok = d[ri, ci] <= r_max
    return ri[ok], ci[ok]


def _diff_row(sweep: int, t_s: float, kind: str, **extra: Any) -> dict[str, Any]:
    return {"sweep": sweep, "dest_sweep": "", "t_s": t_s, "tool_track_id": "", "ref_track_id": "",
            "next_tool_track_id": "", "next_ref_track_id": "", "dx_m": "", "dy_m": "", "dz_m": "", "kind": kind, **extra}


def _meters_to_set_axis(axis: str, world_m: np.ndarray, clip: ClipGeometry) -> np.ndarray:
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    return np.full_like(world_m, np.nan) if (axis == "z" and clip.planar) else (
        world_m - clip.origin_m[idx]) / (clip.axis_signs[idx] * (clip.px_x_m, clip.px_y_m, float(clip.dz_m or np.nan))[idx]) - 0.5


def _tool_axis_to_set(axis: str, coords: np.ndarray, meta: dict[str, Any], clip: ClipGeometry) -> np.ndarray:
    c, idx = np.asarray(coords, dtype=float), {"x": 0, "y": 1, "z": 2}[axis]
    z0 = np.zeros_like(c)
    return _meters_to_set_axis(axis, pixels_to_meters(c if idx == 0 else z0, c if idx == 1 else z0, c if idx == 2 else z0, meta)[idx], clip)


def score_agreement(
    agr_ctx: AgreementContext, tracks: dict[str, np.ndarray], tracks_meta: dict[str, Any], *,
    forces: dict[str, np.ndarray] | None = None, fit_meta: dict[str, Any] | None = None,
    differences_path_str: str | None = None,
    parent_positions: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    parent_ref_positions: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[StageResult, list[dict[str, Any]]]:
    """Score tracks/forces on real frames in the set's own frame and separation sample."""
    clip, offset, use_z = agr_ctx.clip, agr_ctx.ref_sweep_offset, agr_ctx.use_z
    setup, planar, px_x, px_y, dz_m = clip.setup, clip.planar, clip.px_x_m, clip.px_y_m, clip.dz_m
    method = "baseline" if str(tracks_meta.get("method", "tool")) == "baseline" else "tool"
    required = agr_ctx.required["agreement"][method] + (agr_ctx.required["forces"][method] if forces is not None else ())
    dt_sw, tol_bin = 1.0 / float(clip.sweep_cfg["sweep_rate_hz"]), float(setup["benchmark"]["tol_subpixel_bin"])
    xm, ym, zm = pixels_to_meters(tracks["x_px"], tracks["y_px"], tracks["z_sl"], tracks_meta)
    t_xpx, t_ypx, t_zsl = (_meters_to_set_axis(ax, wm, clip) for ax, wm in (("x", xm), ("y", ym), ("z", zm)))
    t_sw, t_t, t_id = tracks["frame"].astype(np.int64), tracks["t_s"].astype(float), tracks["track_id"].astype(np.int64)
    r_sw, r_id, r_xyz = agr_ctx.ref_sw, agr_ctx.ref_id, agr_ctx.ref_xyz
    r_x, r_y, r_z = r_xyz[:, 0], r_xyz[:, 1], r_xyz[:, 2]
    notes = list(clip.notes)
    if setup.get("data", {}).get("reference_tracks_path"):
        if "unconfirmed" in str(setup.get("_prov", {}).get("data.reference_tracks_path", "")): notes.append("public PNAS version, unconfirmed")
        elif "public PNAS 2025 files" in str(setup.get("_ref_tracks_note") or ""): notes.append("public PNAS 2025 files")
    active_sws = clip.active_sweeps
    p_tool = {ax: (_tool_axis_to_set(ax, c, tracks_meta, clip), sw) for ax, (c, sw) in (parent_positions or {}).items()}
    p_ref = parent_ref_positions or {}
    ax_spec = (("x", t_xpx, agr_ctx.ref_xpx), ("y", t_ypx, agr_ctx.ref_ypx), *((("z", t_zsl, agr_ctx.ref_zsl),) if use_z else ()))
    h_val, why, hist_diag = hist_parts({ax: histogram_block_se(tc, t_sw, dt_sw, tol_bin, ref_coords=rc, ref_sweeps=r_sw,
                                                              parent_positions=p_tool.get(ax), parent_ref_positions=p_ref.get(ax))
                                        for ax, tc, rc in ax_spec})
    uniq_t = np.unique(t_id[t_id >= 0])
    mean_len = float(np.mean([np.sum(t_id == i) for i in uniq_t])) if uniq_t.size else 0.0
    t_cnts = {int(s): int(np.sum(t_sw == s)) for s in np.unique(t_sw)}
    stats = {"n_tracks": int(uniq_t.size), "n_detections": int(t_sw.size), "mean_track_length_sweeps": mean_len}
    if offset is None:
        med_r = int(round(float(np.median(list(agr_ctx.ref_counts.values()))))) if agr_ctx.ref_counts else 0
        cnt_match = float(np.mean([t_cnts.get(s, 0) == med_r for s in active_sws])) if active_sws else None
        notes += ["sweep offset unknown; alignment unavailable", *(["no active sweeps in clip"] if cnt_match is None else [])]
        return stage_result(
            "agreement", required, {}, ("agreement-unaligned: count_match_fraction", cnt_match, ""), dict.fromkeys(AGREEMENT_METRICS),
            why={**dict.fromkeys(AGREEMENT_METRICS, "ref_sweep_offset unknown (unaligned)"), **dict.fromkeys(("coverage", "breaks", "swaps"), "unaligned agreement")},
            track_stats={**stats, "coverage": None, "breaks": None, "swaps": None}, diagnostics={"count_match_fraction": cnt_match, **hist_diag}, notes=notes,
        ), []
    r_phys = min(5.0 * float(setup["optics"]["spot_sigma_px"]) * min(px_x, px_y),
                 0.45 * float(setup["benchmark"]["close_pass_distance_mm"]) * 1e-3)
    dims = 3 if use_z else 2
    cnt_match = float(np.mean([t_cnts.get(s, 0) == agr_ctx.ref_counts.get(s + offset, 0) for s in active_sws])) if active_sws else None
    dxs, dys, dzs, diff_rows, matched_ref = [], [], [], [], 0
    sw_ref_to_tool, sw_tool_to_ref, sw_time = {}, {}, {}
    for s in active_sws:
        ti, ri_all = np.flatnonzero(t_sw == s), np.flatnonzero(r_sw == (s + offset))
        sw_time[s] = float(np.median(t_t[ti])) if ti.size else s * dt_sw
        t_pos = np.column_stack([xm[ti], ym[ti], zm[ti]])[:, :dims] if ti.size else np.empty((0, dims))
        r_pos = r_xyz[ri_all, :dims] if ri_all.size else np.empty((0, dims))
        mi, mj = _match_m(t_pos, r_pos, r_phys)
        m_ti, m_rj = set(mi.tolist()), set(mj.tolist())
        matched_ref += int(mi.size)
        for a, b in zip(mi, mj):
            t_idx, r_idx = int(ti[a]), int(ri_all[b])
            dx, dy = float(xm[t_idx] - r_x[r_idx]), float(ym[t_idx] - r_y[r_idx])
            dz = float(zm[t_idx] - r_z[r_idx]) if use_z else float("nan")
            dxs.append(dx); dys.append(dy)
            if use_z:
                dzs.append(dz)
            sw_ref_to_tool[(s, int(r_id[r_idx]))] = int(t_id[t_idx])
            sw_tool_to_ref[(s, int(t_id[t_idx]))] = int(r_id[r_idx])
            if (abs(dx) > TARGET_POS_RMS_MAX_PX * px_x or abs(dy) > TARGET_POS_RMS_MAX_PX * px_y
                    or (use_z and dz_m is not None and abs(dz) > TARGET_Z_RMS_MAX_SL * dz_m)):
                diff_rows.append(_diff_row(s, sw_time[s], "position", tool_track_id=int(t_id[t_idx]),
                                           ref_track_id=int(r_id[r_idx]), dx_m=dx, dy_m=dy, dz_m=("" if not use_z else dz)))
        for idx_r in range(ri_all.size):
            if idx_r not in m_rj:
                diff_rows.append(_diff_row(s, sw_time[s], "missing_ref", ref_track_id=int(r_id[ri_all[idx_r]])))
        for idx_t in range(ti.size):
            if idx_t not in m_ti:
                diff_rows.append(_diff_row(s, sw_time[s], "extra_tool", tool_track_id=int(t_id[ti[idx_t]])))
    n_ident = n_breaks = n_swaps = 0
    for s0, s1, pid in agr_ctx.ref_links:
        t0, t1 = sw_ref_to_tool.get((s0, pid)), sw_ref_to_tool.get((s1, pid))
        if t0 is not None and t1 is not None and t0 >= 0 and t0 == t1:
            n_ident += 1
        else:
            n_breaks += 1
            is_swap = (t0 is not None and t0 >= 0 and sw_tool_to_ref.get((s1, t0)) not in (None, pid))
            n_swaps += int(is_swap)
            if t0 is not None or t1 is not None:
                diff_rows.append(_diff_row(s0, sw_time.get(s0, s0 * dt_sw), "swap" if is_swap else "link_mismatch",
                                           dest_sweep=s1, tool_track_id="" if t0 is None else t0, ref_track_id=pid,
                                           next_tool_track_id="" if t1 is None else t1, next_ref_track_id=pid))
    ident_frac = (n_ident / len(agr_ctx.ref_links)) if agr_ctx.ref_links else None
    cov = (matched_ref / agr_ctx.n_ref_positions) if agr_ctx.n_ref_positions > 0 else None
    rms_x = float(np.sqrt(np.mean(np.asarray(dxs) ** 2))) if dxs else None
    rms_y = float(np.sqrt(np.mean(np.asarray(dys) ** 2))) if dys else None
    rms_z = float(np.sqrt(np.mean(np.asarray(dzs) ** 2))) if (use_z and dzs) else None
    published_curve = agr_ctx.published_curve
    pair_rms = pair_unavail = pair_cov = None
    pair_extrap = False
    if planar:
        pair_unavail = "planar_only run"
    elif forces is None or fit_meta is None:
        pair_unavail = "no forces.npz supplied"
    elif "pair" in (fit_meta.get("unresolved_terms") or {}):
        pair_unavail = "pair term unresolved"
    elif fit_meta.get("status") != "ok" or "pair" not in (fit_meta.get("terms") or []) or "pair_r_m" not in forces or "pair_f_n" not in forces:
        pair_unavail = "pair term not fitted"
    elif published_curve is None:
        pair_unavail = "compatible published pair-force curve unavailable"
    else:
        pr, pf = forces["pair_r_m"].astype(float), forces["pair_f_n"].astype(float)
        cr, cf = np.asarray(published_curve["curve"]["r_m"], float), np.asarray(published_curve["curve"]["f_n"], float)
        r_pub_set = agr_ctx.ref_pair_r_m[(agr_ctx.ref_pair_r_m >= float(cr.min())) & (agr_ctx.ref_pair_r_m <= float(cr.max()))]
        if r_pub_set.size == 0:
            pair_unavail = "no lab pair separations inside published curve range"
        else:
            r_eval = r_pub_set[(r_pub_set >= float(pr.min())) & (r_pub_set <= float(pr.max()))] if pr.size >= 2 else np.empty(0)
            pair_cov = float(r_eval.size) / float(r_pub_set.size)
            if r_eval.size == 0:
                pair_unavail = "no lab pair separations in overlapping curve range"
            else:
                ord_p, ord_c = np.argsort(pr), np.argsort(cr)
                pair_rms = float(np.sqrt(np.mean((np.interp(r_eval, pr[ord_p], pf[ord_p]) - np.interp(r_eval, cr[ord_c], cf[ord_c])) ** 2)))
                if pair_cov < 1.0:
                    notes.append(f"partial pair-force coverage ({r_eval.size}/{r_pub_set.size} lab pairs in published range)")
                if isinstance(src_run := published_curve.get("source_run"), dict):
                    if not _spec_matches_setup(src_run, setup):
                        notes.append("published pair-force curve applied cross-run (source run differs from setup)")
                    else:
                        cls = (setup.get("particles") or {}).get("size_classes") or []
                        pair_d, setup_d = src_run.get("pair_diameter_um"), (cls[0]["diameter_um"] if cls else None)
                        if pair_d is not None and setup_d is not None and not math.isclose(float(setup_d), float(pair_d), rel_tol=0.10):
                            notes.append(f"plotted pair is {float(pair_d):g} um small-particle pair in mixed-size {src_run.get('run', 'source')} run (setup diameter {float(setup_d):g} um)")
                if (plotted := (published_curve.get("parameters") or {}).get("plotted_range_m")) and bool(np.any(r_eval > float(plotted[1]))):
                    pair_extrap = True
                    notes.append(f"pair-force comparison includes extrapolated tail (> {float(plotted[1]) * 1e3:.2f} mm)")
    avail_ax = [(ax, v) for ax, v in (("x", rms_x), ("y", rms_y), *((("z", rms_z),) if use_z else ())) if v is not None]
    w_ax, w_val = max(avail_ax, key=lambda kv: kv[1]) if avail_ax else ("", None)
    climb = ("agreement-baseline: identical_link_fraction", ident_frac, "") if method == "baseline" else (
        (f"agreement-real: max_axis_agree_pos_rms_m (axis={w_ax})", w_val, "m") if avail_ax else ("agreement-real: max_axis_agree_pos_rms_m", None, ""))
    metrics = {"agree_pos_rms_x_m": rms_x, "agree_pos_rms_y_m": rms_y, "agree_pos_rms_z_m": rms_z, "identical_link_fraction": ident_frac,
               "agree_pair_force_rms_n": pair_rms, "differences_path": differences_path_str}
    why.update({"agree_pos_rms_x_m": "no matched detections", "agree_pos_rms_y_m": "no matched detections",
                "agree_pos_rms_z_m": "no matched z detections" if use_z else ("planar_only run" if planar else "sweep_direction is sweep-relative"),
                "identical_link_fraction": "no eligible reference links", "coverage": "no reference positions in clip",
                "agree_pair_force_rms_n": pair_unavail or "unavailable", "differences_path": "differences.csv not written"})
    res = stage_result(
        "agreement", required, {**metrics, **h_val, "count_match_fraction": cnt_match,
                                "agree_pair_force_rms_n": "unresolved" if pair_unavail == "pair term unresolved" else pair_rms},
        climb, metrics, why=why, track_stats={**stats, "coverage": cov, "breaks": n_breaks, "swaps": n_swaps},
        diagnostics={"count_match_fraction": cnt_match, "pair_force_extrapolated": pair_extrap, "pair_force_coverage": pair_cov, **hist_diag}, notes=notes,
    )
    table = res.diagnostics["comparisons"]
    res.diagnostics["partial_result"] = table.get("agree_pair_force_rms_n", {}).get("state") == "missing"
    if agr_ctx.baseline_score is None and method != "baseline":
        res.notes.append("floor-only comparison passed (--baseline-score absent)" if all(r["state"] == "passed" for k, r in table.items() if k.startswith("agree_pos"))
                         else "floor-only comparison exceeded; supply --baseline-score for full Real-frames tolerance")
    if res.diagnostics["partial_result"]:
        res.notes.append("partial Real-frames result: published pair-force comparison unavailable")
    return res, diff_rows
