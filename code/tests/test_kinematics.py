
from __future__ import annotations

import importlib.util, json, tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tomli_w

from tempest_track import cli
from tempest_track._score_stats import smooth_kinematics
from tempest_track.cli import main
from tempest_track.contracts import (
    load_setup, manifest_identity, map_raw_frame, pixels_to_meters, resolve_local_path, validate_format,
)
from tempest_track.kinematics import kinematics_from_tracks

ROOT = Path(__file__).resolve().parents[1]
SHARED_EX = ROOT / "examples/shared_sim_15p"
SHARED_TRUTH = ROOT / "examples/shared_sim_15p_truth.npz"
SHA_A = "a" * 64


def _m_to_px(xm: np.ndarray, ym: np.ndarray, zm: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, ...]:
    ox, oy, oz = meta["origin_m"]
    sx, sy, sz = meta["axis_signs"]
    px = meta["pixel_scale_m"]
    px_x, px_y = (float(px[0]), float(px[1])) if isinstance(px, (list, tuple)) else (float(px), float(px))
    xp = (xm - ox) / (sx * px_x) - 0.5
    yp = (ym - oy) / (sy * px_y) - 0.5
    zs = np.full_like(xp, np.nan) if meta["planar_only"] else (zm - oz) / (sz * float(meta["slice_spacing_m"])) - 0.5
    return xp, yp, zs


def _setup_dict(*, planar: bool = False, kernel: str = "savgol_poly2", rate: float = 200.0,
                px_mm: Any = 0.0439, dz_mm: float | None = 0.1253,
                origin: list[float] | None = None, signs: list[int] | None = None) -> dict[str, dict[str, Any]]:
    return {
        "camera": {"pixel_scale_mm": px_mm, "origin_m": origin or [0.002, -0.003, 0.001],
                   "axis_signs": signs or [1, -1, -1]},
        "sweep": {"frames_per_sweep": 20, "sweep_rate_hz": rate, "sweep_pattern": "sawtooth",
                  "sweep_direction": "up", "phase_offset_frames": 0,
                  "forward_slice_indices": list(range(16)), "turn_slice_indices": list(range(16, 20)),
                  "slice_spacing_mm": None if planar else dz_mm},
        "benchmark": {"planar_only": planar, "reference_window_kernel": kernel},
    }


def _tmeta_from_setup(setup: dict[str, dict[str, Any]], *, mpath: str = "manifest.json",
                      msha: str = SHA_A) -> dict[str, Any]:
    px = setup["camera"]["pixel_scale_mm"]
    px_m = [1e-3 * float(v) for v in px] if isinstance(px, list) else 1e-3 * float(px)
    dz = setup["sweep"]["slice_spacing_mm"]
    return {
        "manifest_path": mpath, "manifest_sha256": msha, "method": "tool", "setup_path": "setup.toml",
        "units": {"t_s": "s", "x_px": "px", "y_px": "px", "z_sl": "sl", "brightness": "counts"},
        "planar_only": bool(setup["benchmark"]["planar_only"]), "pixel_scale_m": px_m,
        "slice_spacing_m": None if (setup["benchmark"]["planar_only"] or dz is None) else 1e-3 * float(dz),
        "origin_m": list(setup["camera"]["origin_m"]), "axis_signs": list(setup["camera"]["axis_signs"]),
    }


def _save_tracks(path: Path, tracks: dict[str, np.ndarray], meta: dict[str, Any]) -> Path:
    np.savez(path, **tracks, brightness=np.full(tracks["frame"].size, 100.0),
             meta_json=np.array(json.dumps(meta)))
    validate_format("tracks", path)
    return path


def _write_tracker(path: Path, smoothing_window_s: float | str, memory_sweeps: int | str = 3) -> Path:
    raw = tomllib.loads((ROOT / "setups/template.tracker.toml").read_text(encoding="utf-8"))
    raw["kinematics"]["smoothing_window_s"]["value"] = smoothing_window_s
    raw["link"]["memory_sweeps"]["value"] = memory_sweeps
    path.write_text(tomli_w.dumps(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("planar", [False, True])
def test_analytic_constant_accel_nonuniform_lit_times_and_nonzero_offset(
    planar: bool, tmp_path: Path,
) -> None:
    setup = _setup_dict(planar=planar, rate=100.0, px_mm=[0.05, 0.06], dz_mm=0.14,
                        origin=[0.004, -0.002, 0.0015], signs=[1, -1, -1])
    tmeta = _tmeta_from_setup(setup)
    k_len, dt, t0 = 30, 0.01, 0.3725
    t_common = t0 + np.arange(k_len, dtype=np.float64) * dt
    rng = np.random.default_rng(7)
    x0 = np.array([[0.001, -0.002, 0.0005], [-0.001, 0.003, -0.0008]])
    v0 = np.array([[0.025, -0.015, 0.012], [-0.018, 0.022, -0.009]])
    a0 = np.array([[0.40, -0.25, 0.35], [-0.30, 0.50, -0.20]])
    fr_l, tid_l, tl_l, xm_l, ym_l, zm_l = ([] for _ in range(6))
    for p, pid in enumerate((10, 25)):
        jitter = rng.uniform(-0.35 * dt, 0.35 * dt, size=k_len)
        tl = t_common + jitter
        tau = tl - t0
        pos = x0[p] + np.outer(tau, v0[p]) + 0.5 * np.outer(tau * tau, a0[p])
        fr_l.append(np.arange(k_len, dtype=np.int64))
        tid_l.append(np.full(k_len, pid, dtype=np.int64))
        tl_l.append(tl)
        xm_l.append(pos[:, 0]); ym_l.append(pos[:, 1]); zm_l.append(pos[:, 2])
    xp, yp, zs = _m_to_px(np.concatenate(xm_l), np.concatenate(ym_l), np.concatenate(zm_l), tmeta)
    tracks = {"frame": np.concatenate(fr_l), "track_id": np.concatenate(tid_l),
              "t_s": np.concatenate(tl_l), "x_px": xp, "y_px": yp, "z_sl": zs}
    arrs, meta = kinematics_from_tracks(
        tracks, tmeta, setup, {"smoothing_window_s": 0.06}, common_t0_s=t0, max_gap_sweeps=3,
    )
    out_p = tmp_path / f"kin_{planar}.npz"
    np.savez(out_p, **arrs, meta_json=np.array(json.dumps(meta)))
    validate_format("kinematics", out_p)
    assert np.allclose(arrs["t_s"], t_common, rtol=0.0, atol=1e-15)
    assert arrs["track_ids"].tolist() == [10, 25]
    hw, dims = 3, (2 if planar else 3)
    assert int(arrs["valid"].sum()) == 2 * (k_len - 2 * hw)
    for col in range(2):
        tau = t_common[hw:-hw] - t0
        x_true = x0[col, :dims] + np.outer(tau, v0[col, :dims]) + 0.5 * np.outer(tau * tau, a0[col, :dims])
        v_true = v0[col, :dims] + np.outer(tau, a0[col, :dims])
        a_true = np.broadcast_to(a0[col, :dims], v_true.shape)
        assert np.max(np.abs(arrs["x"][hw:-hw, col, :dims] - x_true)) < 1e-12
        assert np.max(np.abs(arrs["v"][hw:-hw, col, :dims] - v_true)) < 1e-12
        assert np.max(np.abs(arrs["a"][hw:-hw, col, :dims] - a_true)) < 1e-12
        if planar:
            assert np.all(np.isnan(arrs["x"][hw:-hw, col, 2]))
            assert np.all(np.isnan(arrs["v"][hw:-hw, col, 2]))
            assert np.all(np.isnan(arrs["a"][hw:-hw, col, 2]))


def test_uniform_clock_matches_savgol_and_preserves_oscillation_x() -> None:
    setup = _setup_dict(planar=False, rate=200.0)
    tmeta = _tmeta_from_setup(setup)
    k_len, dt, win_s = 60, 0.005, 0.08
    t = np.arange(k_len, dtype=np.float64) * dt
    xyz = np.column_stack((0.001 * np.sin(15.0 * t), 0.001 * np.cos(12.0 * t), 0.0005 * np.sin(100.0 * t)))
    xp, yp, zs = _m_to_px(xyz[:, 0], xyz[:, 1], xyz[:, 2], tmeta)
    tracks = {"frame": np.arange(k_len, dtype=np.int64), "track_id": np.zeros(k_len, dtype=np.int64),
              "t_s": t, "x_px": xp, "y_px": yp, "z_sl": zs}
    arrs, _ = kinematics_from_tracks(tracks, tmeta, setup, {"smoothing_window_s": win_s}, max_gap_sweeps=3)
    v_sg, a_sg, ok_sg = smooth_kinematics(xyz, dt, "savgol_poly2", win_s)
    assert np.array_equal(arrs["valid"][:, 0], ok_sg)
    assert np.max(np.abs(arrs["v"][ok_sg, 0] - v_sg[ok_sg])) < 1e-12
    assert np.max(np.abs(arrs["a"][ok_sg, 0] - a_sg[ok_sg])) < 1e-12
    # Unsmoothed common-clock x preserves 100 rad/s vertical oscillation without 80 ms attenuation.
    assert np.max(np.abs(arrs["x"][ok_sg, 0, 2] - xyz[ok_sg, 2])) < 1e-15


def test_gaps_spurious_zero_tracks_and_frame_times_sidecar(tmp_path: Path) -> None:
    setup = _setup_dict(planar=False, rate=200.0)
    # Build a synthetic manifest with non-uniform frame_times.npy sidecar (25 sweeps x 20 frames = 500).
    n_f = 500
    ft = 1.25 + np.arange(n_f, dtype=np.float64) * 0.00025 + 1e-6 * np.sin(np.arange(n_f) * 0.1)
    np.save(tmp_path / "frame_times.npy", ft)
    manifest = {
        "schema_version": "1.0", "dataset_id": "ft_test", "n_frames": n_f, "warnings": [],
        "source": {"path": "dummy.zip", "kind": "zip_tiff", "member_pattern": "f_{index:04d}.tif",
                   "member_start_index": 0, "files": [{"path": "dummy.zip", "sha256": SHA_A, "bytes": 12}]},
        "image": {"width_px": 288, "height_px": 224, "bit_depth": 8, "dtype": "uint8"},
        "timing": {"time_unit": "s", "epoch": "exposure_midpoint", "raw_timestamp_meaning": "exposure_midpoint",
                   "midpoint_offset_s": 0.0, "midpoint_offset_source": "known",
                   "time_origin_utc": "2026-01-01T00:00:00Z", "t0_s": float(ft[0]), "dt_s": 0.00025,
                   "frame_rate_hz": 4000.0, "exposure_s": 1e-4, "time_source": "camera_metadata",
                   "frame_times_npy": "frame_times.npy"},
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    msha = manifest_identity(manifest, mpath)
    tmeta = _tmeta_from_setup(setup, mpath=str(mpath), msha=msha)
    # Zero tracks (and all-spurious tracks) produce valid 0-track kinematics.npz.
    for fr_arr, tid_arr in ((np.empty(0, np.int64), np.empty(0, np.int64)),
                            (np.array([0, 1], np.int64), np.array([-1, -1], np.int64))):
        tr0 = {"frame": fr_arr, "track_id": tid_arr, "t_s": np.full(fr_arr.size, float(ft[8])),
               "x_px": np.full(fr_arr.size, 10.0), "y_px": np.full(fr_arr.size, 10.0),
               "z_sl": np.full(fr_arr.size, 5.0)}
        arrs0, meta0 = kinematics_from_tracks(tr0, tmeta, setup, {"smoothing_window_s": 0.02},
                                              manifest_path=mpath, max_gap_sweeps=3)
        assert arrs0["t_s"].shape == (25,) and arrs0["track_ids"].shape == (0,)
        p0 = tmp_path / f"zero_{fr_arr.size}.npz"
        np.savez(p0, **arrs0, meta_json=np.array(json.dumps(meta0)))
        validate_format("kinematics", p0)
    # Verify exact frame_times sidecar clock and gap handling:
    # track 0: 1-sweep bridged gap at sweep 6 (kept); track 1: 5-sweep large gap 9..13 (split, not bridged);
    # spurious track_id=-1 row dropped cleanly.
    exp_t = np.array([ft[s * 20 + 8] for s in range(25)])
    sw0 = np.array([s for s in range(15) if s != 6], dtype=np.int64)
    sw1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20, 21, 22], dtype=np.int64)
    sw_all = np.concatenate((sw0, sw1, np.array([3], dtype=np.int64)))
    tid_all = np.concatenate((np.zeros(sw0.size, np.int64), np.ones(sw1.size, np.int64), np.array([-1])))
    tl_all = exp_t[sw_all]
    xp = 50.0 + 2.0 * (tl_all - exp_t[0])
    yp = 60.0 - 1.5 * (tl_all - exp_t[0])
    zs = 4.0 + 0.5 * (tl_all - exp_t[0])
    gap_tr = {"frame": sw_all, "track_id": tid_all, "t_s": tl_all, "x_px": xp, "y_px": yp, "z_sl": zs}
    arrs, _ = kinematics_from_tracks(gap_tr, tmeta, setup, {"smoothing_window_s": 0.02},
                                     manifest_path=mpath, max_gap_sweeps=3)
    assert np.array_equal(arrs["t_s"], exp_t) and arrs["track_ids"].tolist() == [0, 1]
    assert bool(arrs["valid"][6, 0])  # 1-sweep interior gap bridged under link.memory_sweeps=3
    assert not bool(np.any(arrs["valid"][7:16, 1]))  # 5-sweep gap split; edge sweeps around gap stay invalid
    # With link.memory_sweeps=0, the 1-sweep interior gap is NOT bridged (gap limit comes from tracker).
    arrs_nogap, _ = kinematics_from_tracks(gap_tr, tmeta, setup, {"smoothing_window_s": 0.02},
                                           manifest_path=mpath, max_gap_sweeps=0)
    assert not bool(arrs_nogap["valid"][6, 0])
