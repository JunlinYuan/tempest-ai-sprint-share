"""Covering tests for tempest_track._score_metrics and tempest_track._score_context."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tempest_track._score_context import StageResult, build_benchmark_context, build_clip_geometry
from tempest_track._score_metrics import (
    aggregate_stage_results, evaluate_whole_chain_seeds, score_forces, score_kinematics, score_positions, score_spots, score_tracks,
)
from tempest_track.contracts import (
    RUN_SHEET_REQUIRED, SIMULATE_REQUIRED, load_setup, resolve_size_classes, validate_format,
)
from tempest_track.simulate import _parse_force_params, scalar_pair_force

ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = ROOT / "examples/shared_sim_15p"
SHARED_TRUTH = ROOT / "examples/shared_sim_15p_truth.npz"
SHARED_SRC = ROOT / "examples/shared_sim_15p_source.toml"


def _ctx(truth: dict, vals: dict, man: dict, *, source: str = "simulation", avg: dict | None = None, source_setup: dict | None = None):
    tmeta = {"source": source, **({"averaging": avg} if avg else {})}
    return build_benchmark_context(build_clip_geometry(man, vals), truth, tmeta, source_setup=source_setup)


def test_context_validation_detect_depth_moving_and_tracks() -> None:
    vals, _ = load_setup(SHARED_DIR / "setup.toml", required=RUN_SHEET_REQUIRED)
    man = validate_format("manifest", SHARED_DIR / "manifest.json")
    with np.load(SHARED_TRUTH, allow_pickle=False) as td:
        truth = {k: td[k] for k in td.files if k != "meta_json"}
    clip = build_clip_geometry(man, vals)
    with pytest.raises(ValueError, match="missing required fields"):
        build_benchmark_context(clip, {k: v for k, v in truth.items() if k != "exp_scored"}, {"source": "simulation"})
    with pytest.raises(ValueError, match="source must be"):
        build_benchmark_context(clip, truth, {})
    v2 = copy.deepcopy(vals); v2["benchmark"]["scored_crlb_max_px"] = 0.25; v2["camera"]["pixel_scale_mm"] = [0.04, 0.08]
    sp = {"frame": truth["exp_raw_frame"], "x_px": truth["exp_x_px"], "y_px": truth["exp_y_px"]}
    r_det = score_spots(_ctx(truth, v2, man), sp)
    assert r_det.passed and r_det.metrics["detect_recall"] == pytest.approx(1.0) and r_det.diagnostics["turn_summary"]["n_scored"] > 0
    assert set(r_det.diagnostics["subset_rms"]) == {"near_threshold", "saturated", "close_pass"} and len(r_det.diagnostics["histogram_details"]["x"]["effective_tol"]) == 10
    # Empty submitted spots on nonempty truth -> recall=0.0, precision=None (unavailable), passed=False
    r_emp_sp = score_spots(_ctx(truth, v2, man), {"frame": np.empty(0, np.int64), "x_px": np.empty(0), "y_px": np.empty(0)})
    assert not r_emp_sp.passed and r_emp_sp.metrics["detect_recall"] == 0.0 and r_emp_sp.metrics["detect_precision"] is None
    assert "detect_precision" in r_emp_sp.unavailable_metrics
    # Detect truth-side subpixel histogram is invariant to dropping half the submitted detections; 3-sweep tool (<2 blocks) withholds
    r_det_full = score_spots(_ctx(truth, vals, man), sp)
    r_det_half = score_spots(_ctx(truth, vals, man), {k: v[::2] for k, v in sp.items()})
    for ax in ("x", "y"):
        assert r_det_half.diagnostics["histogram_details"][ax]["ref_hist"] == r_det_full.diagnostics["histogram_details"][ax]["ref_hist"]
    sel_3sw = (sp["frame"] // int(vals["sweep"]["frames_per_sweep"])) < 3
    r_det_3sw = score_spots(_ctx(truth, vals, man), {k: v[sel_3sw] for k, v in sp.items()})
    assert not r_det_3sw.passed and not r_det_3sw.diagnostics["histogram_details"]["x"]["available"]
    assert r_det_3sw.diagnostics["histogram_details"]["x"]["n_blocks_tool"] == 1 and r_det_3sw.diagnostics["histogram_details"]["x"]["n_blocks_ref"] >= 2
    assert "subpixel_hist_x" in r_det_3sw.unavailable_metrics
    # Weak render (0 scored forward): NO early return -> genuine unscored/turn matched, matched_to_nothing=0, rates None, passed=False
    r_weak = score_spots(_ctx({**truth, "exp_scored": np.zeros_like(truth["exp_scored"])}, vals, man), sp)
    assert not r_weak.passed and r_weak.metrics["detect_recall"] is None and r_weak.metrics["detect_precision"] is None
    assert r_weak.diagnostics["scored_exposures"]["matched_to_nothing"] == 0 and r_weak.diagnostics["scored_exposures"]["unscored_found"] > 0
    # Depth: unscored ignored, duplicate fails AND reports duplicates==1, empty submission -> precision=None, dark fails with null x-RMS
    tr_dim = {**truth, "exp_scored": truth["exp_scored"].copy()}; tr_dim["exp_scored"][::2] = False
    sws, cols = np.nonzero(tr_dim["in_view"]); pix = tr_dim["pix_at_lit"]
    pos = {"sweep": sws, "x_px": pix[sws, cols, 0].copy(), "y_px": pix[sws, cols, 1].copy(), "z_sl": pix[sws, cols, 2].copy()}
    r_unsc = score_positions(_ctx(tr_dim, vals, man), pos)
    assert r_unsc.metrics["detect_recall"] == pytest.approx(1.0) and r_unsc.metrics["detect_precision"] == pytest.approx(1.0)
    bctx = _ctx(truth, vals, man)
    with pytest.raises(ValueError):
        bctx.v_ref[0] = 0.0
    with pytest.raises(ValueError):
        bctx.truth["xyz"][0] = 0.0
    r_pos = score_positions(bctx, pos)
    assert r_pos.passed and r_pos.diagnostics["subset_rms"]["duplicates"] == 0
    r_pos_half = score_positions(bctx, {k: v[::2] for k, v in pos.items()})
    assert r_pos_half.diagnostics["histogram_details"]["z"]["ref_hist"] == r_pos.diagnostics["histogram_details"]["z"]["ref_hist"]
    r_dup = score_positions(bctx, {k: np.append(v, v[0] + (0.01 if k == "x_px" else 0)) for k, v in pos.items()})
    assert not r_dup.passed and r_dup.diagnostics["subset_rms"]["duplicates"] == 1
    r_emp_pos = score_positions(bctx, {"sweep": np.empty(0, np.int64), "x_px": np.empty(0), "y_px": np.empty(0), "z_sl": np.empty(0)})
    assert not r_emp_pos.passed and r_emp_pos.metrics["detect_recall"] == 0.0 and r_emp_pos.metrics["detect_precision"] is None
    assert "detect_precision" in r_emp_pos.unavailable_metrics
    slow_mask = ~bctx.depth_moving_mask[sws, cols]
    r_slow = score_positions(bctx, {k: v[slow_mask] for k, v in pos.items()})
    assert r_slow.diagnostics["subset_rms"]["moving"]["n"] == 0 and r_slow.diagnostics["subset_rms"]["moving"]["available"] is False
    assert r_slow.diagnostics["subset_rms"]["static"]["n"] == int(np.sum(slow_mask))
    tr_dark = {**truth, "exp_raw_frame": np.empty(0, np.int64), "exp_truth_id": np.empty(0, np.int64), "exp_scored": np.empty(0, bool),
               "exp_x_px": np.empty(0), "exp_y_px": np.empty(0), "exp_peak": np.empty(0), "exp_crlb_x_px": np.empty(0), "exp_crlb_y_px": np.empty(0)}
    r_dark = score_positions(_ctx(tr_dark, vals, man), {"sweep": np.array([0]), "x_px": np.array([0.0]), "y_px": np.array([0.0]), "z_sl": np.array([0.0])})
    assert not r_dark.passed and r_dark.metrics["detect_recall"] is None and r_dark.metrics["pos_rms_x_px"] is None
    assert r_dark.diagnostics["subset_rms"]["false_alarms"] == 1
    # Tracks: coverage, link F1 invariant to reference_window_s, 1-sweep (0 true links -> link_f1=None, passed=False)
    trk = {"frame": sws, "x_px": pix[sws, cols, 0], "y_px": pix[sws, cols, 1], "z_sl": pix[sws, cols, 2], "track_id": truth["ids"][cols]}
    keep = np.arange(sws.size) % 2 == 0
    r_trk = score_tracks(bctx, {k: v[keep] for k, v in trk.items()})
    assert r_trk.track_stats["coverage"] == pytest.approx(float(np.sum(keep)) / sws.size)
    v_win = copy.deepcopy(vals); v_win["benchmark"]["reference_window_s"] = 0.5
    assert score_tracks(_ctx(truth, v_win, man), trk).metrics["link_f1"] == pytest.approx(1.0)
    tr_1sw = {**truth, "t": truth["t"][:1], "xyz": truth["xyz"][:1], "pix": truth["pix"][:1], "pix_at_lit": truth["pix_at_lit"][:1],
              "in_view": truth["in_view"][:1], "v": truth["v"][:1], "a": truth["a"][:1], "avg_valid": truth["avg_valid"][:1]}
    r_1sw = score_tracks(_ctx(tr_1sw, vals, {**man, "n_frames": 20}), {k: v[sws == 0] for k, v in trk.items()})
    assert not r_1sw.passed and r_1sw.metrics["link_f1"] is None and "link_f1" in r_1sw.unavailable_metrics
    agg = aggregate_stage_results([r_det, r_pos, r_trk], report_kind="test")
    assert set(agg["diagnostics"]) == {"report_kind", "label", "stage_results"}
    assert "n_close_passes" in agg["diagnostics"]["stage_results"]["link"]["diagnostics"]
    assert set(agg["diagnostics"]["stage_results"]["detect"]["diagnostics"]["subset_rms"]) == {"near_threshold", "saturated", "close_pass"}
    assert "moving" in agg["diagnostics"]["stage_results"]["depth"]["diagnostics"]["subset_rms"]
    # Two stages with distinct detection counts & coverages both preserved in stage_results
    agg_cnt = aggregate_stage_results([
        StageResult("detect", True, False, "d", 0.0, "px", metrics={"detect_recall": 1.0}, track_stats={"n_detections": 500}),
        StageResult("link", True, False, "l", 0.0, "per 100 cp", metrics={"link_f1": 1.0}, track_stats={"n_detections": 75, "coverage": 1.0}),
    ], report_kind="test")
    assert agg_cnt["diagnostics"]["stage_results"]["detect"]["track_stats"]["n_detections"] == 500
    assert agg_cnt["diagnostics"]["stage_results"]["link"]["track_stats"]["n_detections"] == 75


def test_kinematics_truth_cell_coverage_window_and_replay() -> None:
    vals, _ = load_setup(SHARED_DIR / "setup.toml", required=RUN_SHEET_REQUIRED)
    man = validate_format("manifest", SHARED_DIR / "manifest.json")
    with np.load(SHARED_TRUTH, allow_pickle=False) as td:
        tr = {k: td[k] for k in td.files if k != "meta_json"}
    bctx = _ctx(tr, vals, man)
    # Zero-spread floor at origin and shifted; alternate reference_window_s changes total_kin_eligible
    dt, t20 = 0.005, (np.arange(20) + 0.5) * 0.005
    for offset in ([0.0, 0.0, 0.0], [10.3, -5.7, 2.1]):
        xyz = np.broadcast_to(np.array(offset), (20, 15, 3)).copy()
        tr_z = {**tr, "t": t20, "xyz": xyz, "in_view": np.ones((20, 15), bool), "v": np.zeros_like(xyz), "a": np.zeros_like(xyz), "avg_valid": np.ones((20, 15), bool)}
        r_z = score_kinematics(_ctx(tr_z, vals, man), {"t_s": t20, "track_ids": tr["ids"], "valid": np.ones((20, 15), bool),
                                                       "x": xyz, "v": np.full_like(xyz, 1e-16), "a": np.full_like(xyz, 1e-15)})
        assert r_z.passed and r_z.climb_value == pytest.approx(0.0)
    v_alt = copy.deepcopy(vals); v_alt["benchmark"]["reference_window_s"] = 0.04
    assert _ctx(tr, v_alt, man).total_kin_eligible > bctx.total_kin_eligible
    # Omitted exact sweep lowers coverage; zero valid simulation kinematics fails directory; 0 eligible -> coverage=None
    keep_t = np.arange(tr["t"].size) != 25
    r_omit = score_kinematics(bctx, {"t_s": tr["t"][keep_t], "track_ids": tr["ids"], "valid": tr["in_view"][keep_t],
                                     "x": tr["xyz"][keep_t], "v": tr["v"][keep_t], "a": tr["a"][keep_t]})
    assert r_omit.track_stats["coverage"] == pytest.approx(495 / 510)
    r_zero = score_kinematics(bctx, {"t_s": tr["t"], "track_ids": tr["ids"], "valid": np.zeros_like(tr["in_view"]),
                                     "x": tr["xyz"], "v": tr["v"], "a": tr["a"]})
    assert not r_zero.passed and not r_zero.report_only and r_zero.track_stats["coverage"] == 0.0
    assert not aggregate_stage_results([StageResult("link", True, False, "l", 0.0, "", metrics={"link_f1": 1.0}), r_zero], report_kind="test")["passed"]
    tr_short = {**tr, "t": tr["t"][:5], "xyz": tr["xyz"][:5], "in_view": tr["in_view"][:5], "v": tr["v"][:5], "a": tr["a"][:5], "avg_valid": tr["avg_valid"][:5]}
    r_noelig = score_kinematics(_ctx(tr_short, vals, man), {"t_s": tr["t"][:5], "track_ids": tr["ids"], "valid": tr["in_view"][:5],
                                                            "x": tr["xyz"][:5], "v": tr["v"][:5], "a": tr["a"][:5]})
    assert not r_noelig.passed and r_noelig.track_stats["coverage"] is None and "coverage" in r_noelig.unavailable_metrics
    # Off-grid truth-cell coverage: padded vs decimated identical valid estimates -> identical 210/510; start=0 vs start=5 -> identical 420/510
    t_off = tr["t"][:-1] + 0.002
    ok_off = np.zeros((t_off.size, 15), bool); ok_off[10:38, :] = True
    c0 = score_kinematics(bctx, {"t_s": t_off, "track_ids": tr["ids"], "valid": ok_off, "x": tr["xyz"][:-1], "v": tr["v"][:-1], "a": tr["a"][:-1]}).track_stats["coverage"]
    c5 = score_kinematics(bctx, {"t_s": t_off[5:], "track_ids": tr["ids"], "valid": ok_off[5:], "x": tr["xyz"][5:-1], "v": tr["v"][5:-1], "a": tr["a"][5:-1]}).track_stats["coverage"]
    assert c0 == pytest.approx(420 / 510) and c5 == pytest.approx(420 / 510)
    ev = (np.arange(t_off.size) % 2 == 0)
    ok_ev = ok_off & ev[:, None]
    c_pad = score_kinematics(bctx, {"t_s": t_off, "track_ids": tr["ids"], "valid": ok_ev, "x": tr["xyz"][:-1], "v": tr["v"][:-1], "a": tr["a"][:-1]}).track_stats["coverage"]
    c_dec = score_kinematics(bctx, {"t_s": t_off[ev], "track_ids": tr["ids"], "valid": ok_ev[ev], "x": tr["xyz"][:-1][ev], "v": tr["v"][:-1][ev], "a": tr["a"][:-1][ev]}).track_stats["coverage"]
    assert c_pad == pytest.approx(210 / 510) and c_dec == pytest.approx(210 / 510)
    # Multi-estimate cell (dt=2.5ms -> 2 ests per truth cell): removing 1 preserves coverage, removing both lowers it
    t_2x = np.arange(tr["t"][8], tr["t"][16] + 1e-9, 0.0025)
    x_2x = np.stack([np.stack([np.interp(t_2x, tr["t"], tr["xyz"][:, p, ax]) for ax in range(3)], axis=1) for p in range(15)], axis=1)
    ok_2x = np.ones((t_2x.size, 15), bool)
    cov_full = score_kinematics(bctx, {"t_s": t_2x, "track_ids": tr["ids"], "valid": ok_2x, "x": x_2x, "v": np.zeros_like(x_2x), "a": np.zeros_like(x_2x)}).track_stats["coverage"]
    ok_m1 = ok_2x.copy(); ok_m1[3, 0] = False  # t[8]+0.0075 shares cell with t[8]+0.005 (or 0.01) -> check cell removal
    ok_m2 = ok_m1.copy(); ok_m2[2, 0] = False
    cov_m1 = score_kinematics(bctx, {"t_s": t_2x, "track_ids": tr["ids"], "valid": ok_m1, "x": x_2x, "v": np.zeros_like(x_2x), "a": np.zeros_like(x_2x)}).track_stats["coverage"]
    cov_m2 = score_kinematics(bctx, {"t_s": t_2x, "track_ids": tr["ids"], "valid": ok_m2, "x": x_2x, "v": np.zeros_like(x_2x), "a": np.zeros_like(x_2x)}).track_stats["coverage"]
    assert cov_m1 == pytest.approx(cov_full) and cov_m2 < cov_full
    # Set-wide kinematics spread invariance: returning only the 20% lowest-amplitude rows with 0.06 m/s^2 error keeps spread & passes
    a_mag = np.where(bctx.kin_eligible, np.linalg.norm(np.nan_to_num(bctx.a_ref), axis=2), np.inf)
    low_flat = np.argsort(a_mag.ravel())[: bctx.total_kin_eligible // 5]
    low_mask = np.zeros_like(bctx.kin_eligible); low_mask.ravel()[low_flat] = True
    v_ok_ref, a_ok_ref = np.nan_to_num(bctx.v_ref), np.nan_to_num(bctx.a_ref)
    a_pert = a_ok_ref + np.array([0.06, 0.0, 0.0])
    r_all_p = score_kinematics(bctx, {"t_s": tr["t"], "track_ids": tr["ids"], "valid": bctx.kin_eligible, "x": tr["xyz"], "v": v_ok_ref, "a": a_pert})
    r_low_p = score_kinematics(bctx, {"t_s": tr["t"], "track_ids": tr["ids"], "valid": low_mask, "x": tr["xyz"], "v": v_ok_ref, "a": a_pert})
    assert r_all_p.passed and r_low_p.passed
    assert r_low_p.metrics["accel_spread_ref_window_m_s2"] == pytest.approx(r_all_p.metrics["accel_spread_ref_window_m_s2"], rel=1e-12, abs=0.0)
    # Off-grid visibility-gap / short-stretch: printed, listed comparisons missing (never a way out of the gate); exact-clock replay report-only
    iv_gap = tr["in_view"].copy(); iv_gap[15:20, 0] = False; iv_gap[2:, 1] = False
    r_off = score_kinematics(_ctx({**tr, "in_view": iv_gap}, vals, man),
                             {"t_s": t_off, "track_ids": tr["ids"], "valid": np.ones((t_off.size, 15), bool),
                              "x": tr["xyz"][:-1], "v": tr["v"][:-1], "a": tr["a"][:-1]})
    r_rep = score_kinematics(_ctx(tr, vals, man, source="replay"),
                             {"t_s": tr["t"], "track_ids": tr["ids"], "valid": tr["in_view"], "x": tr["xyz"], "v": tr["v"], "a": tr["a"]})
    assert not r_off.report_only and not r_off.passed and r_off.diagnostics["clock_match"] == "interpolated" and r_rep.report_only
    assert r_off.metrics["accel_rms_ref_window_m_s2"] is not None and {c["state"] for c in r_off.diagnostics["comparisons"].values()} == {"missing"}
    link_ok = StageResult("link", True, False, "l", 0.0, "per 100 cp", metrics={"link_f1": 1.0})
    assert aggregate_stage_results([link_ok, r_rep], report_kind="test")["passed"] and not aggregate_stage_results([link_ok, r_rep, r_off], report_kind="test")["passed"]
    r_unsup = score_kinematics(bctx, {"t_s": t_off[:2], "track_ids": tr["ids"], "valid": np.ones((2, 15), bool),
                                      "x": tr["xyz"][:2], "v": tr["v"][:2], "a": tr["a"][:2]})
    assert not r_unsup.passed and not r_unsup.report_only and r_unsup.diagnostics["clock_match"] == "unsupported"
    assert "truth stretches >= 2" in r_unsup.unavailable_metrics["vel_rms_ref_window_m_s"]
    # Cubic replay off-grid -> machine-zero error & report_only=True
    tc, to = np.broadcast_to(tr["t"][:, None, None], tr["xyz"].shape), np.broadcast_to(t_off[:, None, None], tr["xyz"][:-1].shape)
    tr_cub = {**tr, "xyz": tc**3 + 0.2 * tc**2 + 0.1 * tc, "v": 3 * tc**2 + 0.4 * tc + 0.1, "a": 6 * tc + 0.4}
    r_cub = score_kinematics(_ctx(tr_cub, vals, man, source="replay"),
                             {"t_s": t_off, "track_ids": tr["ids"], "valid": np.ones((t_off.size, 15), bool),
                              "x": to**3 + 0.2 * to**2 + 0.1 * to, "v": 3 * to**2 + 0.4 * to + 0.1, "a": 6 * to + 0.4})
    assert r_cub.report_only and r_cub.metrics["vel_rms_ref_window_m_s"] < 1e-14 and r_cub.metrics["accel_rms_ref_window_m_s2"] < 1e-14
    agg_s = aggregate_stage_results([StageResult("link", True, False, "l", 0.0, "", metrics={"link_f1": 1.0}, track_stats={"coverage": 1.0}), r_omit, r_cub], report_kind="test")
    assert agg_s["diagnostics"]["stage_results"]["link"]["track_stats"]["coverage"] == 1.0 and agg_s["diagnostics"]["stage_results"]["kinematics"]["track_stats"]["coverage"] < 1.0


def test_forces_truth_separations_and_whole_chain_replay() -> None:
    vals, _ = load_setup(SHARED_DIR / "setup.toml", required=RUN_SHEET_REQUIRED)
    src_vals, _ = load_setup(SHARED_SRC, required=SIMULATE_REQUIRED)
    man = validate_format("manifest", SHARED_DIR / "manifest.json")
    with np.load(SHARED_TRUTH, allow_pickle=False) as td:
        tr = {k: td[k] for k in td.files if k != "meta_json"}
    m = float(resolve_size_classes(src_vals)["class_mass_kg"][0])
    avg = {"method": "interval_mean", "window_s": 0.005, "alignment": "backward"}
    bctx = _ctx(tr, vals, man, avg=avg, source_setup=src_vals)
    pair_fn, rc = _parse_force_params(src_vals["simulation"]["force_params"], m, require_trap=True)
    perm = np.arange(tr["ids"].size)[::-1]
    kin = {"t_s": tr["t"], "track_ids": tr["ids"], "valid": tr["in_view"], "x": tr["xyz"], "v": tr["v"], "a": tr["a"]}
    r_grid = np.unique(np.concatenate([bctx.force_pair_r_m, [rc, rc * 1.5, 0.05]]))
    f_grid = np.array([scalar_pair_force(pair_fn, float(r)) if r < rc else 0.0 for r in r_grid])
    frc = {"t_s": tr["t"], "track_ids": tr["ids"][perm], "size_class": tr["size_class"][perm], "valid": tr["avg_valid"][:, perm] & tr["in_view"][:, perm],
           "f_trap": tr["f_trap"][:, perm, :], "f_pair": tr["f_pair"][:, perm, :], "pair_r_m": r_grid, "pair_f_n": f_grid}
    fmeta = {"status": "ok", "terms": ["pair", "trap"], "unresolved_terms": {}, "averaging": avg}
    r_full_f = score_forces(bctx, frc, fmeta, kin)
    assert r_full_f.passed and r_full_f.metrics["force_term_rmse_n"] < 1e-18
    # Dropping required pair term on a pair+trap setup MUST fail and report 'pair' missing while retaining valid trap metrics
    frc_no_pair = {k: v for k, v in frc.items() if k != "f_pair" and not k.startswith("pair_")}
    r_nopair = score_forces(bctx, frc_no_pair, {**fmeta, "terms": ["trap"]}, kin)
    assert not r_nopair.passed and r_nopair.metrics["force_term_rmse_n"] is None and r_nopair.climb_value is None
    assert "pair" in r_nopair.diagnostics["force_terms"] and not r_nopair.diagnostics["force_terms"]["pair"]["passed"]
    assert "missing" in r_nopair.diagnostics["force_terms"]["pair"]["reason"]
    assert r_nopair.diagnostics["force_terms"]["trap_xy"]["passed"] and r_nopair.diagnostics["force_terms"]["trap_xy"]["rmse_n"] < 1e-18
    assert r_nopair.diagnostics["force_terms"]["trap_z"]["passed"] and r_nopair.diagnostics["force_terms"]["trap_z"]["rmse_n"] < 1e-18
    # Bad source setup fails Newton binding DURING build_benchmark_context (before score_forces!)
    bad_src = copy.deepcopy(src_vals); bad_src["simulation"]["force_params"]["A_yuk_j_m"] *= 2.0
    with pytest.raises(ValueError, match="Newton binding"):
        _ctx(tr, vals, man, avg=avg, source_setup=bad_src)
    # Pair separation range & per-term spreads come from truth context (invariant to subsetting / trimming rows!)
    s25 = np.arange(len(tr["t"])) == 25
    r_s25 = np.linalg.norm(tr["xyz"][25, :, None, :] - tr["xyz"][25, None, :, :], axis=2)
    r_s25 = r_s25[np.triu_indices(15, 1)]
    pk = (r_grid >= r_s25.min() - 1e-12) & (r_grid <= r_s25.max() + 1e-12)
    f_pad = {**frc, "valid": frc["valid"] & s25[:, None], "pair_r_m": r_grid[pk], "pair_f_n": f_grid[pk]}
    f_trm = {**frc, "t_s": tr["t"][s25], "valid": frc["valid"][s25], "f_trap": frc["f_trap"][s25], "f_pair": frc["f_pair"][s25], "pair_r_m": r_grid[pk], "pair_f_n": f_grid[pk]}
    r_fp, r_ft = score_forces(bctx, f_pad, fmeta, kin), score_forces(bctx, f_trm, fmeta, kin)
    assert not r_fp.passed and not r_ft.passed and r_fp.diagnostics["force_terms"]["pair"]["ratio"] is None
    assert r_fp.diagnostics["force_terms"]["pair"] == r_ft.diagnostics["force_terms"]["pair"]
    assert r_ft.diagnostics["force_terms"]["trap_xy"]["spread_n"] == pytest.approx(r_full_f.diagnostics["force_terms"]["trap_xy"]["spread_n"], rel=1e-12, abs=0.0)
    assert r_ft.diagnostics["force_terms"]["trap_z"]["spread_n"] == pytest.approx(r_full_f.diagnostics["force_terms"]["trap_z"]["spread_n"], rel=1e-12, abs=0.0)
    json.dumps(r_fp.diagnostics, allow_nan=False)
    # Constant force terms: exact passes, 0.0 AND 0.5 fail; distinct per-term scales & lateral px scale leaves trap_z unchanged
    tr_c = {**tr, "f_trap": np.broadcast_to(np.array([3e-13, 4e-13, 1e-15]), tr["f_trap"].shape).copy()}
    tr_c["f_total"], tr_c["a_avg"] = tr_c["f_trap"].copy(), tr_c["f_trap"] / m
    v_trap = copy.deepcopy(vals); v_trap["forces"]["terms"] = ["trap"]
    ctx_c, fm_trap = _ctx(tr_c, v_trap, man, avg=avg), {"status": "ok", "terms": ["trap"], "unresolved_terms": {}, "averaging": avg}
    f_trap = {**frc, "f_trap": tr_c["f_trap"][:, perm, :]}
    assert score_forces(ctx_c, f_trap, fm_trap, kin).passed
    for scale in (0.0, 0.5):
        assert not score_forces(ctx_c, {**f_trap, "f_trap": f_trap["f_trap"] * scale}, fm_trap, kin).passed
    f_z_bad = f_trap["f_trap"].copy(); f_z_bad[:, :, 2] += 2e-15
    assert not score_forces(ctx_c, {**f_trap, "f_trap": f_z_bad}, fm_trap, kin).passed
    v_trap_px = copy.deepcopy(v_trap); v_trap_px["camera"]["pixel_scale_mm"] = [0.20, 0.20]
    ctx_c_px = _ctx(tr_c, v_trap_px, man, avg=avg)
    assert ctx_c_px.force_term_spreads["trap_z"] == ctx_c.force_term_spreads["trap_z"]
    assert ctx_c_px.force_term_spreads["trap_xy"][1] == pytest.approx(ctx_c.force_term_spreads["trap_xy"][1], rel=1e-12, abs=0.0)
    tr_zero_f = {**tr, "f_trap": np.zeros_like(tr["f_trap"])}
    assert _ctx(tr_zero_f, v_trap_px, man, avg=avg).force_term_spreads["trap_z"] == _ctx(tr_zero_f, v_trap, man, avg=avg).force_term_spreads["trap_z"]
    assert _ctx(tr_zero_f, v_trap_px, man, avg=avg).force_term_spreads["trap_xy"][1] > _ctx(tr_zero_f, v_trap, man, avg=avg).force_term_spreads["trap_xy"][1]
    # Whole-chain: sim passes, off-grid (tool_coverage==0.0) & miss fail, zero baseline error -> reduction=None, replay report_only
    v_ref, a_ref = np.nan_to_num(bctx.v_ref), np.nan_to_num(bctx.a_ref)
    kin_t = {"t_s": tr["t"], "track_ids": tr["ids"], "valid": tr["in_view"].copy(), "x": tr["xyz"], "v": v_ref, "a": a_ref + 0.01}
    kin_b = {"t_s": tr["t"], "track_ids": tr["ids"], "valid": tr["in_view"].copy(), "x": tr["xyz"], "v": v_ref, "a": a_ref + 0.10}
    wc_ok = evaluate_whole_chain_seeds([{"ctx": bctx, "tool_kin": kin_t, "base_kin": kin_b,
                                         "tool_force_errors": 1e-14, "baseline_force_errors": 5e-14}] * 2)
    assert wc_ok["passed"] and not wc_ok["report_only"] and wc_ok["mean_reduction"] == pytest.approx(0.90)
    assert wc_ok["per_seed"][0]["tool_force_errors"] == 1e-14 and wc_ok["per_seed"][0]["baseline_force_errors"] == 5e-14
    wc_off = evaluate_whole_chain_seeds([{"ctx": bctx, "tool_kin": {**kin_t, "t_s": tr["t"] + 0.002}, "base_kin": kin_b}] * 2)
    assert not wc_off["passed"] and wc_off["per_seed"][0]["clock_match"] == "off_grid" and wc_off["per_seed"][0]["tool_coverage"] == 0.0
    kin_exact = {"t_s": tr["t"], "track_ids": tr["ids"], "valid": tr["in_view"].copy(), "x": tr["xyz"], "v": v_ref, "a": a_ref}
    wc_eb0 = evaluate_whole_chain_seeds([{"ctx": bctx, "tool_kin": kin_exact, "base_kin": kin_exact}] * 2)
    assert not wc_eb0["passed"] and wc_eb0["per_seed"][0]["reduction"] is None and wc_eb0["per_seed"][0]["accel_rms_base_shared_m_s2"] == 0.0
    assert wc_eb0["per_seed"][0]["tool_coverage"] == pytest.approx(1.0) and wc_eb0["per_seed"][0]["baseline_coverage"] == pytest.approx(1.0)
    kin_miss = {**kin_t, "valid": kin_t["valid"].copy()}; kin_miss["valid"][20, 0] = False
    assert not evaluate_whole_chain_seeds([{"ctx": bctx, "tool_kin": kin_miss, "base_kin": kin_b}, {"ctx": bctx, "tool_kin": kin_t, "base_kin": kin_b}])["passed"]
    ctx_rep = _ctx(tr, vals, man, source="replay")
    wc_rep = evaluate_whole_chain_seeds([{"ctx": ctx_rep, "tool_kin": {**kin_t, "a": tr["a"] + 0.01}, "base_kin": {**kin_b, "a": tr["a"] + 0.10}}] * 2)
    assert wc_rep["report_only"] and not wc_rep["passed"] and wc_rep["mean_reduction"] == pytest.approx(0.90)
    v40 = copy.deepcopy(vals); v40["particles"]["count"] = 40
    res40 = score_kinematics(_ctx(tr, v40, man), {"t_s": tr["t"], "track_ids": tr["ids"], "valid": tr["in_view"], "x": tr["xyz"], "v": v_ref, "a": a_ref})
    assert not res40.passed and any("unbracketed particle count N=40" in n for n in res40.notes)
