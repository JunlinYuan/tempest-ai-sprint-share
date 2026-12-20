"""Focused tests for Hill-climb G camera response model, active exposure_crlb, and two-step calibration."""
from __future__ import annotations

import json, math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tomli_w
import tomlkit

from tempest_track import cli, render as rnd
from tempest_track._camera_response import (
    CAMERA_RESPONSE_SPEC, active_code_width, active_crlb_variance, apply_camera_frame,
    apply_shoulder_inverse, build_forward_edges, build_local_comb_weights,
    parse_camera_response, validate_response_params,
)
from tempest_track._score_realism import setup_scope
from tempest_track.calibrate import detect_values
from tempest_track.contracts import (
    SIMULATE_REQUIRED, file_sha256, invert_grey_map, load_setup, setup_digest, tracker_settings_path, validate_format,
)
from tempest_track.render import exposure_crlb, render_trajectory, write_sweep_bundle

ROOT = Path(__file__).resolve().parents[1]


def _make_setup_and_traj(
    tmp_path: Path, *, bd: int = 8, nx: int = 48, ny: int = 40, fps: int = 4, n_sw: int = 4,
    resp: dict[str, Any] | None = None, g_codes: list[int] | None = None,
    g_counts: list[int] | None = None, g_levels: list[float] | None = None,
    g_rule: str = "plain_linear", gain: float = 1.0, gain_src: str = "assumed",
    flux: float = 400.0, bg: float = 0.0, rn: float = 0.5,
) -> tuple[Path, Path, dict[str, Any]]:
    doc = tomlkit.parse((ROOT / "setups" / "template.toml").read_text("utf-8"))
    fs = (1 << bd) - 1
    sets = {
        "data": {"archive_path": "frames.zip", "camera_file_format": "zip_sweep_npz", "source_manifest_sha256": "a" * 64},
        "experiment": {"name": "cam_test", "gas": "argon", "pressure_pa": 10.0, "gas_temperature_k": 300.0, "epstein_accommodation": 1.44},
        "camera": {"width_px": nx, "height_px": ny, "bit_depth": bd, "pixel_scale_mm": 0.05, "frame_rate_hz": 1000.0,
                   "exposure_us": 100.0, "raw_timestamp_meaning": "exposure_midpoint", "midpoint_offset_s": 0.0,
                   "origin_m": [0.0, 0.0, 0.0], "axis_signs": [1, 1, 1],
                   "grey_codes": g_codes if g_codes is not None else [0, 1, fs],
                   "grey_code_counts": g_counts if g_counts is not None else [1000, 100, 10],
                   "grey_linear_levels": g_levels if g_levels is not None else [],
                   "grey_map_rule": g_rule},
        "sweep": {"frames_per_sweep": fps, "sweep_rate_hz": 1000.0 / fps, "sweep_pattern": "sawtooth",
                  "sweep_direction": "up", "phase_offset_frames": 0, "forward_slice_indices": list(range(1, fps)),
                  "turn_slice_indices": [0], "lit_slice_indices": list(range(1, fps)), "slice_spacing_mm": 0.1},
        "optics": {"sheet_fwhm_mm": 0.25, "sheet_profile": "gaussian", "spot_sigma_px": 0.7, "spot_shape": "gaussian",
                   "spot_shape_params": {}, "spot_flux_counts": flux, "brightness_sd": 0.0, "saturation_level": float(fs),
                   "background_by_slice_counts": [bg] * fps, "read_noise_counts": rn, "shot_noise": True,
                   "gain_counts_per_e": gain, "spots_per_lit_frame": 2.0, "saturated_fraction": 0.0},
        "particles": {"count": 2, "density_kg_m3": 1500.0, "typical_speed_m_s": 0.01, "typical_spacing_mm": 0.5,
                      "depth_spread_mm": 0.1, "close_pass_rate_hz": 1.0,
                      "size_classes": [{"diameter_um": 5.0, "count": 2, "drag_coeff_s_inv": 5.0, "drag_source": "given",
                                        "charge_factor": 1.0, "charge_factor_source": "given",
                                        "relative_brightness": 1.0, "relative_brightness_source": "given", "source": "given", "note": ""}]},
        "benchmark": {"planar_only": False, "close_pass_distance_mm": 0.25, "reference_window_s": 0.02,
                      "reference_window_kernel": "savgol_poly2", "tol_spacing": 0.05, "tol_speed": 0.1, "tol_accel": 0.1,
                      "tol_depth_close_pass": 0.15, "tol_image": 0.1, "tol_saturated_near_zero": 0.01,
                      "tol_background_near_zero": 1.0, "tol_moving_px": 0.02, "tol_subpixel_bin": 0.1, "scored_crlb_max_px": 0.1},
    }
    for sec, kv in sets.items():
        for k, v in kv.items():
            doc[sec][k]["value"] = v
    doc["optics"]["gain_counts_per_e"]["source"] = gain_src
    if resp is None:
        doc["camera"].pop("response_params", None)
    else:
        doc["camera"]["response_params"] = {"value": resp, "source": "fitted", "note": "test camera response"}
    tmp_path.mkdir(parents=True, exist_ok=True)
    sp = tmp_path / "cam_test.toml"
    sp.write_text(tomlkit.dumps(doc), encoding="utf-8")
    nf = n_sw * fps
    t = np.arange(nf, dtype=float) / 1000.0
    x = np.zeros((nf, 2, 3), dtype=float)
    x[:, 0] = [14.5 * 5e-5, 16.5 * 5e-5, 1.5 * 1e-4]
    x[:, 1] = [30.5 * 5e-5, 22.5 * 5e-5, 2.5 * 1e-4]
    v = np.zeros_like(x); a = np.zeros_like(x)
    tp = tmp_path / "traj.npz"
    meta = {"source": "simulation", "dt_s": 0.001, "units": {"t": "s", "x": "m", "v": "m/s", "a": "m/s^2", "mass_kg": "kg",
                                              "a_avg": "m/s^2", "f_total": "N", "f_drag": "N", "f_thermal": "N"},
            "terms": ["drag", "thermal"], "averaging": {"method": "interval_mean", "window_s": 0.004, "alignment": "backward"}}
    m_p = 1500.0 * (math.pi / 6.0) * (5e-6) ** 3
    traj = {"t": t, "ids": np.array([0, 1], dtype=np.int64), "size_class": np.array([0, 0], dtype=np.int64),
            "mass_kg": np.array([m_p, m_p]), "x": x, "v": v, "a": a,
            "avg_valid": np.ones((nf, 2), dtype=bool), "a_avg": a, "f_total": a, "f_drag": a, "f_thermal": a,
            "meta_json": np.array(json.dumps(meta))}
    np.savez_compressed(tp, **traj)
    return sp, tp, traj


def test_schema_validation_digest_and_score_scope(tmp_path: Path) -> None:
    sp_leg, _, _ = _make_setup_and_traj(tmp_path / "leg", resp=None)
    (tmp_path / "emp").mkdir()
    sp_emp, _, _ = _make_setup_and_traj(tmp_path / "emp", resp={})
    (tmp_path / "act").mkdir()
    rp = {"comb_bin_edges": "full", "shot_noise_model": "gamma", "temporal_read_noise_counts": 0.2,
          "fpn_sigma_counts": 0.1, "dark_spatial_quad": [0.0, 0.1, 0.0, 0.0, 0.0, 0.0], "dark_slice_offsets": [0.0, 0.01, -0.01, 0.0]}
    sp_act, _, _ = _make_setup_and_traj(tmp_path / "act", resp=rp, g_codes=[0, 2, 142, 255], g_counts=[1000, 100, 50, 10],
                                        g_levels=[0.0, 1.0, 100.0, 255.0], g_rule="camera_response(c_dense=142,top=255)")
    validate_format("setup", sp_leg)
    validate_format("setup", sp_emp)
    validate_format("setup", sp_act)
    assert "response_params" not in tomlkit.parse((ROOT / "setups" / "template.toml").read_text("utf-8"))["camera"]
    doc_rp = tomlkit.parse(sp_leg.read_text("utf-8"))
    doc_rp["camera"]["response_params"] = {"value": rp, "source": "fitted", "note": "test camera response"}
    sp_rp_only = tmp_path / "rp_only.toml"
    sp_rp_only.write_text(tomlkit.dumps(doc_rp), encoding="utf-8")
    validate_format("setup", sp_rp_only)
    assert setup_digest(sp_rp_only) != setup_digest(sp_leg)
    vals_act, _ = load_setup(sp_act)
    assert setup_scope(vals_act)[2] == 142
    assert validate_response_params({"comb_bin_edges": "sparse"}) is not None
    assert validate_response_params({"unknown_key": 1}) is not None
    assert validate_response_params({"dark_spatial_quad": [1.0, 2.0]}) is not None
    assert validate_response_params({"dark_slice_offsets": [0.0, 0.1]}, fps=4) is not None
    assert validate_response_params({"fpn_sigma_counts": -0.1}) is not None


def test_legacy_parity_serial_parallel_and_no_noise(tmp_path: Path) -> None:
    (tmp_path / "leg").mkdir(); (tmp_path / "emp").mkdir()
    sp_leg, tp, traj = _make_setup_and_traj(tmp_path / "leg", resp=None)
    sp_emp, _, _ = _make_setup_and_traj(tmp_path / "emp", resp={})
    v_leg, _ = load_setup(sp_leg); v_emp, _ = load_setup(sp_emp)
    imgs_l, tr_l, _, _ = render_trajectory(v_leg, traj, seed=101, noise=True, workers=1)
    imgs_e, tr_e, _, _ = render_trajectory(v_emp, traj, seed=101, noise=True, workers=1)
    for a, b in zip(imgs_l, imgs_e):
        assert np.array_equal(a, b)
    assert np.array_equal(tr_l["exp_crlb_x_px"], tr_e["exp_crlb_x_px"])
    assert np.array_equal(tr_l["exp_scored"], tr_e["exp_scored"])

    # Active camera response: serial vs parallel bit-identical + --no-noise drops only random terms
    (tmp_path / "act").mkdir()
    rp = {"comb_bin_edges": "full", "shot_noise_model": "gamma", "temporal_read_noise_counts": 0.4,
          "fpn_sigma_counts": 0.3, "dark_spatial_quad": [2.0, 4.0, 0.0, 0.0, 0.0, 0.0], "dark_slice_offsets": [0.0, 0.5, -0.5, 0.2]}
    sp_act, _, _ = _make_setup_and_traj(tmp_path / "act", resp=rp, g_codes=list(range(256)),
                                        g_counts=[1000] + [100 + (i % 3) * 40 for i in range(1, 255)] + [50],
                                        g_levels=[float(i) for i in range(256)], g_rule="camera_response(c_dense=10,top=255)")
    v_act, _ = load_setup(sp_act)
    im1, tr1, _, _ = render_trajectory(v_act, traj, seed=202, noise=True, workers=1)
    im2, tr2, _, _ = render_trajectory(v_act, traj, seed=202, noise=True, workers=2)
    for a, b in zip(im1, im2):
        assert np.array_equal(a, b)
    assert np.array_equal(tr1["exp_crlb_x_px"], tr2["exp_crlb_x_px"])
    im_nn1, _, _, _ = render_trajectory(v_act, traj, seed=202, noise=False, workers=1)
    im_nn2, _, _, _ = render_trajectory(v_act, traj, seed=999, noise=False, workers=1)
    for a, b in zip(im_nn1, im_nn2):
        assert np.array_equal(a, b)
    # Spatial dark gradient survives --no-noise
    assert float(im_nn1[0][0, :, -5:].mean()) > float(im_nn1[0][0, :, :5].mean())


def test_active_exposure_crlb_monte_carlo_and_gain_sensitivity() -> None:
    """Verify active exposure_crlb across 0.10 px boundary (~1,000 draws within 10%) and gain 0.7..1.4."""
    cam = {"grey_codes": list(range(256)), "grey_code_counts": [1000] + [100] * 255, "grey_linear_levels": [float(i) for i in range(256)],
           "response_params": {"comb_bin_edges": "off", "shot_noise_model": "gamma", "temporal_read_noise_counts": 1.2,
                               "fpn_sigma_counts": 0.9, "dark_spatial_quad": [], "dark_slice_offsets": []}}
    opt = {"read_noise_counts": 1.5}
    cr = parse_camera_response(cam, opt, 4, 24, 24, 255.0, seed=1)
    assert cr is not None
    sig_px, bg, xp, yp = 0.8, 0.0, 12.2, 11.7
    # Check both sides of 0.10 px threshold (bright < 0.10 px, dim > 0.10 px)
    c_hi = exposure_crlb(500.0, xp, yp, 24, 24, bg, sig_px, 1.5, True, gain=1.0, camera_response=cr)
    c_lo = exposure_crlb(25.0, xp, yp, 24, 24, bg, sig_px, 1.5, True, gain=1.0, camera_response=cr)
    assert max(c_hi) < 0.10 < max(c_lo)
    # Gain sensitivity 0.7 vs 1.4 monotonic
    c_g07 = exposure_crlb(200.0, xp, yp, 24, 24, bg, sig_px, 1.5, True, gain=0.7, camera_response=cr)
    c_g14 = exposure_crlb(200.0, xp, yp, 24, 24, bg, sig_px, 1.5, True, gain=1.4, camera_response=cr)
    assert c_g07[0] < c_g14[0] and c_g07[1] < c_g14[1]

    # Independent ~1,000-draw Monte Carlo through the ACTIVE renderer (apply_camera_frame) with fitted dark field & comb near 0.10 px cutoff
    from tempest_track._vendor import synth_images as vsi
    from tempest_track.contracts import invert_grey_map
    gc_mc = list(range(256))
    gn_mc = [1000] + [120 if (i % 4) else 220 for i in range(1, 255)] + [80]
    gl_mc = [float(i) for i in range(256)]
    cam_mc = {"grey_codes": gc_mc, "grey_code_counts": gn_mc, "grey_linear_levels": gl_mc,
              "response_params": {"comb_bin_edges": "full", "shot_noise_model": "gamma", "temporal_read_noise_counts": 1.2,
                                  "fpn_sigma_counts": 0.9, "dark_spatial_quad": [6.0, 4.0, 0.0, -2.0, 0.0, 0.0],
                                  "dark_slice_offsets": [0.0, 1.5, -1.0, 0.5]}}
    cr_mc = parse_camera_response(cam_mc, opt, 4, 24, 24, 255.0, seed=1)
    assert cr_mc is not None and cr_mc["comb_bin_edges"] == "full"
    e_int, sl_mc = 175.0, 1
    sx_b, sy_b = exposure_crlb(e_int, xp, yp, 24, 24, 0.0, sig_px, 1.5, True, gain=1.0, camera_response=cr_mc, sl_bg=sl_mc)
    assert 0.07 < max(sx_b, sy_b) < 0.11  # right near the 0.10 px eligibility boundary
    s2 = math.sqrt(2.0) * sig_px; inv_n = 1.0 / (math.sqrt(2.0 * math.pi) * sig_px)
    cols = np.arange(8, 17); rows = np.arange(7, 16)
    gx = 0.5 * (vsi._erf((cols + 0.5 - xp) / s2) - vsi._erf((cols - 0.5 - xp) / s2))
    gy = 0.5 * (vsi._erf((rows + 0.5 - yp) / s2) - vsi._erf((rows - 0.5 - yp) / s2))
    dgx = inv_n * (np.exp(-0.5 * ((cols - 0.5 - xp) / sig_px) ** 2) - np.exp(-0.5 * ((cols + 0.5 - xp) / sig_px) ** 2))
    dgy = inv_n * (np.exp(-0.5 * ((rows - 0.5 - yp) / sig_px) ** 2) - np.exp(-0.5 * ((rows + 0.5 - yp) / sig_px) ** 2))
    psf = np.outer(gy, gx); sig_full = np.zeros((24, 24), dtype=float); sig_full[7:16, 8:17] = e_int * psf
    bg_win = cr_mc["d_field"][7:16, 8:17] + float(cr_mc["s_sl"][sl_mc])
    mu_win = sig_full[7:16, 8:17] + bg_win
    var = active_crlb_variance(sig_full[7:16, 8:17], mu_win, cr_mc, 1.0, True, True)
    J = np.stack([(e_int * np.outer(gy, dgx)).ravel(), (e_int * np.outer(dgy, gx)).ravel(), psf.ravel()], axis=1)
    W = np.linalg.inv((J.T / var.ravel()) @ J) @ (J.T / var.ravel())
    lut_mc = invert_grey_map(np.arange(256), gc_mc, gl_mc, full_scale=255.0)
    n_draws = 1000
    dx_hat = np.empty(n_draws); dy_hat = np.empty(n_draws)
    for k in range(n_draws):
        # Vary seed per draw so FPN is averaged across recordings exactly as parse_camera_response([seed, 37]) does
        cr_k = {**cr_mc, "fpn": np.random.default_rng([1000 + k, 37]).normal(0.0, 0.9, size=(24, 24))}
        raw_img = apply_camera_frame(sig_full, sl_mc, 0.0, k, 1000 + k, cr_k, 1.0, True, True, 255.0, np.uint8)
        lin_win = lut_mc[raw_img[7:16, 8:17]]
        dth = W @ (lin_win - mu_win).ravel()
        dx_hat[k], dy_hat[k] = dth[0], dth[1]
    assert abs(float(np.std(dx_hat, ddof=1)) - sx_b) / sx_b < 0.10
    assert abs(float(np.std(dy_hat, ddof=1)) - sy_b) / sy_b < 0.10


def _render_synth_dataset(
    tmp_path: Path, name: str, *, bd: int, nx: int, ny: int, fps: int, n_sw: int,
    kappa: float, ped: float, rn: float, fpn: float, flux: float, gain: float = 1.0,
) -> tuple[Path, Path]:
    """Generate a known-answer synthetic dataset (8-bit or 12-bit, linear or nonlinear with pedestal)."""
    d = tmp_path / name; d.mkdir(parents=True, exist_ok=True)
    fs = (1 << bd) - 1
    codes = list(range(fs + 1))
    gl_old = np.arange(fs + 1, dtype=float)
    if kappa > 0.0:
        gl = (float(fs) * apply_shoulder_inverse(gl_old / float(fs), kappa)).tolist()
        gl[0], gl[-1] = 0.0, float(fs)
        rule = f"camera_response(c_dense=10,top={fs})"
    else:
        gl, rule = [], "plain_linear"
    rp = {"comb_bin_edges": "off", "shot_noise_model": "gamma", "temporal_read_noise_counts": rn,
          "fpn_sigma_counts": fpn, "dark_spatial_quad": [ped, 0.4 * (ped > 0), 0.0, -0.3 * (ped > 0), 0.0, 0.0] if ped > 0 else [],
          "dark_slice_offsets": [0.0] * fps if ped > 0 else []}
    sp, _, traj = _make_setup_and_traj(
        d, bd=bd, nx=nx, ny=ny, fps=fps, n_sw=n_sw, resp=rp,
        g_codes=codes, g_counts=[100] * (fs + 1), g_levels=gl, g_rule=rule, flux=flux, bg=ped, rn=rn, gain=gain,
    )
    vals, _ = load_setup(sp)
    imgs, _, _, aux = render_trajectory(vals, traj, seed=42, noise=True, workers=1)
    # Add several spots at varying brightnesses for bright tail when kappa > 0
    if kappa > 0.0:
        rng = np.random.default_rng(123)
        cr = parse_camera_response(vals["camera"], vals["optics"], fps, ny, nx, float(fs), seed=42)
        assert cr is not None
        yy, xx = np.mgrid[:ny, :nx]
        for s_i, stack in enumerate(imgs):
            for sl in range(1, fps):
                sig = np.zeros((ny, nx), dtype=float)
                # Keep 2 clean Gaussian spots for measures.py + exponential bright band in top strip for shoulder recovery
                sig += 1800.0 * np.exp(-0.5 * ((xx - 30.0) ** 2 + (yy - 50.0) ** 2) / 1.1 ** 2)
                sig += 1600.0 * np.exp(-0.5 * ((xx - 65.0) ** 2 + (yy - 55.0) ** 2) / 1.1 ** 2)
                sig[:18, :60] = rng.exponential(float(fs) * 0.28, size=(18, 60))
                stack[sl] = apply_camera_frame(sig, sl, ped, s_i * fps + sl, 42, cr, gain, True, True, float(fs), stack.dtype)
    mpath, _ = write_sweep_bundle(d / "bundle", vals, imgs, aux)
    return sp, mpath


def test_12bit_clean_linear_and_noisy_nonlinear_unclipped_known_answer(tmp_path: Path) -> None:
    """Two 12-bit synthetic known-answer checks (clean linear + noisy nonlinear with above-zero dark pedestal)."""
    # 1. Clean linear 12-bit (no saturation, no comb, different size/sweep length)
    sp_lin, mp_lin = _render_synth_dataset(tmp_path, "lin12", bd=12, nx=96, ny=80, fps=6, n_sw=12,
                                           kappa=0.0, ped=0.0, rn=2.0, fpn=0.0, flux=1200.0)
    b1, r1 = tmp_path / "lin12_s1.toml", tmp_path / "lin12_r1.json"
    b2, r2 = tmp_path / "lin12_s2.toml", tmp_path / "lin12_r2.json"
    assert cli.main(["calibrate", "--camera-only", "--setup", str(sp_lin), "--manifest", str(mp_lin), "--out", str(b1), "--record-out", str(r1)]) == 0
    assert cli.main(["calibrate", "--camera-response", "--setup", str(b1), "--manifest", str(mp_lin), "--out", str(b2), "--record-out", str(r2)]) == 0
    rec1 = json.loads(r2.read_text("utf-8"))
    assert rec1["kappa"] == 0.0 and rec1["comb_bin_edges"] == "off" and not rec1["saturation_confirmed"]

    # 2. Noisy nonlinear 12-bit with above-zero dark pedestal (tests unclipped dark + compression + no comb)
    sp_nl, mp_nl = _render_synth_dataset(tmp_path, "nl12", bd=12, nx=96, ny=80, fps=6, n_sw=16,
                                         kappa=0.35, ped=40.0, rn=3.0, fpn=2.0, flux=3500.0)
    c1, rc1 = tmp_path / "nl12_s1.toml", tmp_path / "nl12_r1.json"
    c2, rc2 = tmp_path / "nl12_s2.toml", tmp_path / "nl12_r2.json"
    assert cli.main(["calibrate", "--camera-only", "--setup", str(sp_nl), "--manifest", str(mp_nl), "--out", str(c1), "--record-out", str(rc1)]) == 0
    assert cli.main(["calibrate", "--camera-response", "--setup", str(c1), "--manifest", str(mp_nl), "--out", str(c2), "--record-out", str(rc2)]) == 0
    rec2 = json.loads(rc2.read_text("utf-8"))
    v2, _ = load_setup(c2)
    rp2 = v2["camera"]["response_params"]
    assert rec2["dark_mode"] == "unclipped_direct" and rec2["comb_bin_edges"] == "off" and rec2["saturation_confirmed"]
    # Plan known-answer bars: compression <= 15%, dark offset <= 10%, temporal noise <= 10%
    assert abs(rec2["kappa"] - 0.35) / 0.35 < 0.15
    assert abs(rp2["dark_spatial_quad"][0] - 40.0) / 40.0 < 0.10
    assert abs(rp2["temporal_read_noise_counts"] - 3.0) / 3.0 < 0.10


def test_calibrate_handoffs_given_map_out_of_map_scale_and_tracker(tmp_path: Path) -> None:
    sp, mp = _render_synth_dataset(tmp_path, "h8", bd=8, nx=64, ny=48, fps=4, n_sw=8,
                                   kappa=0.0, ped=15.0, rn=1.5, fpn=0.8, flux=400.0)
    s1, r1 = tmp_path / "s1.toml", tmp_path / "r1.json"
    s2, r2 = tmp_path / "s2.toml", tmp_path / "r2.json"
    # F3: Step 1 refuses out-of-bounds sweep range (no silent clipping)
    assert cli.main(["calibrate", "--camera-only", "--setup", str(sp), "--manifest", str(mp), "--sweep-range", "0:99", "--out", str(tmp_path / "oob_s1.toml"), "--record-out", str(r1)]) == 2
    assert cli.main(["calibrate", "--camera-only", "--setup", str(sp), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(s1), "--record-out", str(r1)]) == 0
    # Sweep-range mismatch refused
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1), "--manifest", str(mp), "--sweep-range", "0:4", "--out", str(s2), "--record-out", str(r2)]) == 2
    # Matching sweep-range + --tracker-from succeeds and writes sibling tracker
    tr_in = tmp_path / "src.tracker.toml"
    tr_in.write_text((ROOT / "setups" / "template.tracker.toml").read_text("utf-8"), encoding="utf-8")
    # F10: collision between --record-out and sibling tracker OR manifest archive refused before writing --out
    bad_out = tmp_path / "coll.toml"
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1), "--manifest", str(mp), "--sweep-range", "0:6", "--tracker-from", str(tr_in), "--out", str(bad_out), "--record-out", str(tracker_settings_path(bad_out))]) == 2
    assert not bad_out.exists()
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(bad_out), "--record-out", str(mp.parent / "frames.zip")]) == 2
    assert not bad_out.exists()
    # F10: missing or malformed --tracker-from refused before writing --out
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1), "--manifest", str(mp), "--sweep-range", "0:6", "--tracker-from", str(tmp_path / "missing.tracker.toml"), "--out", str(bad_out), "--record-out", str(r2)]) == 2
    assert not bad_out.exists()
    bad_tr = tmp_path / "bad.tracker.toml"; bad_tr.write_text("not = [valid toml\n", encoding="utf-8")
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1), "--manifest", str(mp), "--sweep-range", "0:6", "--tracker-from", str(bad_tr), "--out", str(bad_out), "--record-out", str(r2)]) == 2
    assert not bad_out.exists()
    # F3: missing sweeps= token in source_manifest_sha256 note refused
    doc_notok = tomlkit.parse(s1.read_text("utf-8")); doc_notok["data"]["source_manifest_sha256"]["note"] = "legacy note"
    s1_notok = tmp_path / "s1_notok.toml"; s1_notok.write_text(tomlkit.dumps(doc_notok), encoding="utf-8")
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1_notok), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(bad_out), "--record-out", str(r2)]) == 2
    # F3: out-of-bounds sweep range refused
    doc_oob = tomlkit.parse(s1.read_text("utf-8")); doc_oob["data"]["source_manifest_sha256"]["note"] = "64-hex (sweeps=0:99)"
    s1_oob = tmp_path / "s1_oob.toml"; s1_oob.write_text(tomlkit.dumps(doc_oob), encoding="utf-8")
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1_oob), "--manifest", str(mp), "--sweep-range", "0:99", "--out", str(bad_out), "--record-out", str(r2)]) == 2
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1), "--manifest", str(mp), "--sweep-range", "0:6", "--tracker-from", str(tr_in), "--out", str(s2), "--record-out", str(r2)]) == 0
    # F3: rerunning Step 2 on Step 2 output is refused (cannot double-apply calibration)
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s2), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(tmp_path / "s2_again.toml"), "--record-out", str(tmp_path / "r2_again.json")]) == 2
    tr_out = tracker_settings_path(s2); assert tr_out.is_file()
    # F4: verify handed-off tracker manifest binding and original detector formulas preserved
    from tempest_track.contracts import load_tracker_settings
    v_s2, _ = load_setup(s2); tr_vals = load_tracker_settings(tr_out); tr_raw = tomlkit.parse(tr_out.read_text("utf-8"))
    assert tr_vals["chain"]["source_manifest_sha256"] == v_s2["data"]["source_manifest_sha256"]
    assert "temporal_read_noise_counts" not in str(tr_raw["detect"]["threshold_counts"]["formula"])
    assert "temporal_read_noise_counts" not in str(tr_raw["detect"]["minmass"]["formula"])
    # --scale-from copies camera.response_params verbatim as estimated
    sc_out = tmp_path / "scaled.toml"
    assert cli.main(["calibrate", "--scale-from", str(s2), "--target-count", "10", "--out", str(sc_out)]) == 0
    v_sc, p_sc = load_setup(sc_out, required=SIMULATE_REQUIRED)
    assert p_sc["camera.response_params"] == "estimated" and v_sc["camera"]["response_params"] == v_s2["camera"]["response_params"]
    # Step 1 omits stale camera.response_params
    s3, r3 = tmp_path / "s3.toml", tmp_path / "r3.json"
    assert cli.main(["calibrate", "--camera-only", "--setup", str(s2), "--manifest", str(mp), "--out", str(s3), "--record-out", str(r3)]) == 0
    v_s3, _ = load_setup(s3)
    assert not v_s3["camera"]["response_params"] and "response_params" not in tomlkit.parse(s3.read_text("utf-8"))["camera"]
    # F10: explicit --tracker-from refused when benchmark.reference_window_s is empty (no silent skip)
    doc_nowin = tomlkit.parse(s1.read_text("utf-8")); doc_nowin["benchmark"]["reference_window_s"]["value"] = ""
    s1_nowin = tmp_path / "s1_nowin.toml"; s1_nowin.write_text(tomlkit.dumps(doc_nowin), encoding="utf-8")
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s1_nowin), "--manifest", str(mp), "--sweep-range", "0:6", "--tracker-from", str(tr_in), "--out", str(bad_out), "--record-out", str(r2)]) == 2
    assert not bad_out.exists()
    # F7: given shot_noise=True survives Step 1 even when pedestal heuristic fires (estimated gain*bg > var_dark) and Step 2
    doc_sn = tomlkit.parse(s1.read_text("utf-8"))
    doc_sn["optics"]["shot_noise"].update(value=True, source="given")
    doc_sn["optics"]["gain_counts_per_e"].update(value=1.0, source="estimated")
    s_sn_in = tmp_path / "s_sn_in.toml"; s_sn_in.write_text(tomlkit.dumps(doc_sn), encoding="utf-8")
    s_sn1, r_sn1 = tmp_path / "s_sn1.toml", tmp_path / "r_sn1.json"
    assert cli.main(["calibrate", "--camera-only", "--setup", str(s_sn_in), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(s_sn1), "--record-out", str(r_sn1)]) == 0
    rec_sn1 = json.loads(r_sn1.read_text("utf-8"))
    assert rec_sn1["image"]["shot_noise"] is False and "pedestal:" in str(rec_sn1["meta"]["notes"].get("shot_noise", ""))
    v_sn1, p_sn1 = load_setup(s_sn1, required=())
    assert v_sn1["optics"]["shot_noise"] is True and p_sn1["optics.shot_noise"] == "given"
    s_sn2, r_sn2 = tmp_path / "s_sn2.toml", tmp_path / "r_sn2.json"
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s_sn1), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(s_sn2), "--record-out", str(r_sn2)]) == 0
    v_sn2, p_sn2 = load_setup(s_sn2, required=())
    assert v_sn2["optics"]["shot_noise"] is True and p_sn2["optics.shot_noise"] == "given"
    # F4 & F9: exact given grey_linear_levels & unscaled given gain preserved; empty size_classes succeeds
    doc_ex = tomlkit.parse(s1.read_text("utf-8"))
    exact_lv = [float(i) + 1e-7 * (i % 5) for i in range(256)]; exact_lv[0], exact_lv[-1] = 0.0, 255.0
    exact_g = 1.123456789
    doc_ex["camera"]["grey_codes"].update(value=list(range(256)), source="given")
    doc_ex["camera"]["grey_code_counts"].update(value=[1] * 256, source="given")
    doc_ex["camera"]["grey_linear_levels"].update(value=exact_lv, source="given")
    doc_ex["camera"]["grey_map_rule"].update(value="given_exact", source="given")
    doc_ex["particles"]["size_classes"]["value"] = []
    doc_ex["optics"]["gain_counts_per_e"].update(value=exact_g, source="given")
    s_ex_in = tmp_path / "s_ex_in.toml"; s_ex_in.write_text(tomlkit.dumps(doc_ex), encoding="utf-8")
    # F4: Step 1 refuses --reference-camera-setup when camera.grey_linear_levels is given
    assert cli.main(["calibrate", "--camera-only", "--setup", str(s_ex_in), "--manifest", str(mp), "--reference-camera-setup", str(s1), "--out", str(tmp_path / "ref_bad.toml"), "--record-out", str(tmp_path / "ref_bad.json")]) == 2
    s_ex_s1, r_ex_s1 = tmp_path / "s_ex_s1.toml", tmp_path / "r_ex_s1.json"
    assert cli.main(["calibrate", "--camera-only", "--setup", str(s_ex_in), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(s_ex_s1), "--record-out", str(r_ex_s1)]) == 0
    s_ex_out, r_ex_out = tmp_path / "s_ex_out.toml", tmp_path / "r_ex_out.json"
    assert cli.main(["calibrate", "--camera-response", "--setup", str(s_ex_s1), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(s_ex_out), "--record-out", str(r_ex_out)]) == 0
    v_ex, p_ex = load_setup(s_ex_out, required=())
    assert v_ex["camera"]["grey_linear_levels"] == exact_lv
    assert v_ex["optics"]["gain_counts_per_e"] == exact_g and p_ex["optics.gain_counts_per_e"] == "given"
    # Given map with missing observed code refused in both step 1 and step 2
    doc_g = tomlkit.parse(s1.read_text("utf-8"))
    doc_g["camera"]["grey_codes"].update(value=[0, 255], source="given")
    doc_g["camera"]["grey_code_counts"].update(value=[1, 1], source="given")
    doc_g["camera"]["grey_linear_levels"].update(value=[0.0, 255.0], source="given")
    doc_g["camera"]["grey_map_rule"].update(value="given_test", source="given")
    sg = tmp_path / "given_bad.toml"; sg.write_text(tomlkit.dumps(doc_g), encoding="utf-8")
    assert cli.main(["calibrate", "--camera-only", "--setup", str(sg), "--manifest", str(mp), "--out", str(tmp_path / "g1.toml"), "--record-out", str(tmp_path / "gr1.json")]) == 2
    assert cli.main(["calibrate", "--camera-response", "--setup", str(sg), "--manifest", str(mp), "--sweep-range", "0:6", "--out", str(tmp_path / "g2.toml"), "--record-out", str(tmp_path / "gr2.json")]) == 2


def test_review_regressions_frame7_comb_tail_and_active_crlb_bg() -> None:
    """Regressions for F1 (active CRLB dark bg), F2/M1 (frame 7 vs FPN seed), F8 (zero-width bin & unsampled tail)."""
    # F2/M1: frame 7 with shot_noise=False must NOT correlate with FPN
    cam = {"grey_codes": list(range(256)), "grey_code_counts": [1000] + [100] * 255, "grey_linear_levels": [float(i) for i in range(256)],
           "response_params": {"comb_bin_edges": "off", "shot_noise_model": "gamma", "temporal_read_noise_counts": 5.0,
                               "fpn_sigma_counts": 5.0, "dark_spatial_quad": [100.0, 0.0, 0.0, 0.0, 0.0, 0.0], "dark_slice_offsets": [0.0, 0.0]}}
    cr = parse_camera_response(cam, {"read_noise_counts": 5.0}, 2, 64, 64, 255.0, seed=101)
    assert cr is not None and cr["fpn"] is not None
    fr7 = apply_camera_frame(np.zeros((64, 64)), 0, 0.0, 7, 101, cr, 1.0, False, True, 255.0, np.uint8).astype(float)
    temporal_part = fr7 - 100.0 - cr["fpn"]
    assert abs(float(np.corrcoef(temporal_part.ravel(), cr["fpn"].ravel())[0, 1])) < 0.15

    # F8: interior zero-width bin (exact edge) stays positive in active_code_width, and tail above max_obs keeps smooth widths
    codes = np.arange(32, dtype=np.int64); levels = codes.astype(float)
    counts = np.array([1000] + [200] * 18 + [0] * 13, dtype=float); counts[8] = 0.0  # proved gap at 8, unsampled tail 19..31
    w_c, st_i, en_obs = build_local_comb_weights(codes, counts, 31)
    assert w_c[8] == 0.0 and np.all(w_c[19:] == 1.0)
    e_sm, w_sm = build_forward_edges(codes, levels, None, 31.0)
    edges, widths = build_forward_edges(codes, levels, w_c, 31.0, st_i, en_obs)
    assert np.allclose(widths[19:], w_sm[19:], atol=1e-12)
    cr_c = {"codes_arr": codes, "inner_edges": edges[1:-1], "bin_widths": np.maximum(widths, 1e-6), "full_scale": 31.0}
    assert float(active_code_width(float(edges[8]), cr_c)) > 0.0

    # F1: active CRLB responds to spatial dark_spatial_quad + dark_slice_offsets on uneven bin widths
    cam_bg = {"grey_codes": [0, 10, 20, 255], "grey_code_counts": [1000, 100, 100, 10], "grey_linear_levels": [0.0, 2.0, 50.0, 255.0],
              "response_params": {"comb_bin_edges": "off", "shot_noise_model": "gamma", "temporal_read_noise_counts": 0.0,
                                  "fpn_sigma_counts": 0.0, "dark_spatial_quad": [0.0, 60.0, 0.0, 0.0, 0.0, 0.0], "dark_slice_offsets": [0.0, 20.0]}}
    cr_bg = parse_camera_response(cam_bg, {"read_noise_counts": 0.0}, 2, 32, 32, 255.0, seed=1)
    c_left = exposure_crlb(50.0, 4.0, 16.0, 32, 32, 0.0, 0.8, 0.0, False, noise=False, camera_response=cr_bg, sl_bg=0)
    c_right = exposure_crlb(50.0, 28.0, 16.0, 32, 32, 0.0, 0.8, 0.0, False, noise=False, camera_response=cr_bg, sl_bg=1)
    assert c_right[0] > c_left[0] * 2.0
