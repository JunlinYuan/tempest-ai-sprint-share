"""Lit-time local-quadratic kinematics on the common sweep clock."""

from __future__ import annotations

import argparse, json, math
from pathlib import Path
from typing import Any
import numpy as np

from tempest_track.contracts import (
    load_setup, load_tracker_settings, manifest_identity, map_raw_frame, pixels_to_meters,
    resolve_local_path, tracker_settings_path, validate_format,
)

KIN_SETUP_REQUIRED = (
    "camera.pixel_scale_mm", "camera.origin_m", "camera.axis_signs", "sweep.frames_per_sweep",
    "sweep.sweep_rate_hz", "sweep.sweep_pattern", "sweep.sweep_direction", "sweep.phase_offset_frames",
    "sweep.forward_slice_indices", "sweep.turn_slice_indices", "benchmark.planar_only",
    "benchmark.reference_window_kernel",
)
SUPPORTED_KERNELS = ("savgol_poly2",)


def _chk(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)

def _px_pair(val: Any) -> tuple[float, float]:
    return (float(val[0]), float(val[1])) if isinstance(val, (list, tuple)) else (float(val), float(val))

def _check_spatial(tmeta: dict[str, Any], setup: dict[str, dict[str, Any]]) -> bool:
    planar = bool(setup["benchmark"]["planar_only"])
    _chk(bool(tmeta["planar_only"]) == planar, f"planar_only mismatch: tracks vs setup ({planar})")
    cam, sw = setup["camera"], setup["sweep"]
    t_px, s_px = _px_pair(tmeta["pixel_scale_m"]), tuple(1e-3 * v for v in _px_pair(cam["pixel_scale_mm"]))
    _chk(bool(np.allclose(t_px, s_px, rtol=1e-6, atol=1e-12)), f"pixel_scale_m mismatch: {t_px} vs {s_px}")
    _chk(bool(np.allclose(tmeta["origin_m"], cam["origin_m"], rtol=1e-6, atol=1e-12)), "origin_m mismatch")
    _chk([int(s) for s in tmeta["axis_signs"]] == [int(s) for s in cam["axis_signs"]], "axis_signs mismatch")
    if not planar:
        s_dz, t_dz = sw.get("slice_spacing_mm"), tmeta.get("slice_spacing_m")
        _chk(s_dz is not None and float(s_dz) > 0 and t_dz is not None and float(t_dz) > 0,
             "3D kinematics requires positive slice_spacing_mm and tracks slice_spacing_m")
        _chk(math.isclose(float(t_dz), 1e-3 * float(s_dz), rel_tol=1e-6, abs_tol=1e-12),
             f"slice_spacing_m mismatch: {t_dz} vs {1e-3 * float(s_dz)}")
    return planar

def _sweep_times(
    sw_cfg: dict[str, Any], mpath: Path | None, exp_sha: str, n_obs: int, t0_opt: float | None,
) -> tuple[np.ndarray, float]:
    rate = float(sw_cfg["sweep_rate_hz"])
    _chk(math.isfinite(rate) and rate > 0.0, f"sweep_rate_hz must be finite > 0, got {rate}")
    dt_nom = 1.0 / rate
    if mpath is None:
        t0 = 0.0 if t0_opt is None else float(t0_opt)
        _chk(math.isfinite(t0), f"common_t0_s must be finite, got {t0!r}")
        return t0 + np.arange(n_obs, dtype=np.float64) * dt_nom, dt_nom
    manifest = validate_format("manifest", mpath)
    _chk(manifest_identity(manifest, mpath) == exp_sha, "manifest_sha256 mismatch with tracks")
    n_f, tim = int(manifest["n_frames"]), manifest["timing"]
    ft_rel = tim.get("frame_times_npy")
    ft = (np.load(resolve_local_path(ft_rel, mpath), allow_pickle=False).astype(np.float64)
          if ft_rel else float(tim["t0_s"]) + np.arange(n_f, dtype=np.float64) * float(tim["dt_s"]))
    fps, phase = int(sw_cfg["frames_per_sweep"]), int(sw_cfg["phase_offset_frames"])
    k_len = max(0, (n_f - phase) // fps)
    t_s = np.empty(k_len, dtype=np.float64)
    for s in range(k_len):
        act = [f for f in range(phase + s * fps, phase + (s + 1) * fps)
               if map_raw_frame(f, n_f, sw_cfg)["active"]]
        _chk(bool(act), f"sweep {s} has zero active forward-pass frames")
        t_s[s] = ft[act[len(act) // 2]]
    dt_s = float(np.median(np.diff(t_s))) if k_len >= 2 else dt_nom
    _chk(math.isfinite(dt_s) and dt_s > 0.0, f"derived dt_s must be positive finite, got {dt_s}")
    return t_s, dt_s

def _eval_unsmoothed_x(tl_st: np.ndarray, pts_st: np.ndarray, t_k: float) -> np.ndarray:
    n, idx = tl_st.size, int(np.searchsorted(tl_st, t_k))
    i0 = (0 if idx <= 1 else n - 3 if idx >= n - 1 else
          (idx - 2 if abs(tl_st[idx - 2] - t_k) < abs(tl_st[idx + 1] - t_k) else idx - 1))
    u = tl_st[i0 : i0 + 3] - t_k
    us = u / max(float(np.max(np.abs(u))), 1e-12)
    return np.linalg.solve(np.column_stack((np.ones(3), us, 0.5 * us * us)), pts_st[i0 : i0 + 3])[0]


def _fit_track(
    sw: np.ndarray, tl: np.ndarray, pts: np.ndarray, t_s: np.ndarray, hw: int, max_gap: int,
    x_c: np.ndarray, v_c: np.ndarray, a_c: np.ndarray, ok_c: np.ndarray,
) -> None:
    dims, k_len = pts.shape[1], t_s.size
    for sl in np.split(np.arange(sw.size), np.flatnonzero(np.diff(sw) > max_gap + 1) + 1):
        if sl.size < 3:
            continue
        sw_st, tl_st, pts_st = sw[sl], tl[sl], pts[sl]
        for s in range(max(hw, int(sw_st[0]) + hw), min(k_len - hw - 1, int(sw_st[-1]) - hw) + 1):
            in_w = (sw_st >= s - hw) & (sw_st <= s + hw)
            tl_w, p_w, t_k = tl_st[in_w], pts_st[in_w], float(t_s[s])
            if tl_w.size < 3 or not (tl_w[0] <= t_k <= tl_w[-1]):
                continue
            sc = max(float(np.max(np.abs(u := tl_w - t_k))), 1e-12)
            us = u / sc
            coef, _, rank, _ = np.linalg.lstsq(
                np.column_stack((np.ones_like(us), us, 0.5 * us * us)), p_w, rcond=None)
            if rank == 3:
                x_c[s, :dims] = _eval_unsmoothed_x(tl_st, pts_st, t_k)
                v_c[s, :dims], a_c[s, :dims], ok_c[s] = coef[1] / sc, coef[2] / (sc * sc), True


def kinematics_from_tracks(
    tracks: dict[str, np.ndarray], tracks_meta: dict[str, Any], setup_vals: dict[str, dict[str, Any]],
    kin_cfg: dict[str, Any], *, manifest_path: Path | None = None, setup_path: str | Path = "",
    common_t0_s: float | None = None, max_gap_sweeps: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute common-clock unsmoothed x and lit-time local-quadratic v, a from tracks."""
    kernel = setup_vals["benchmark"].get("reference_window_kernel")
    _chk(kernel in SUPPORTED_KERNELS, f"Unsupported reference_window_kernel {kernel!r}")
    win = kin_cfg.get("smoothing_window_s")
    _chk(win is not None and not isinstance(win, bool) and math.isfinite(float(win)) and float(win) > 0.0,
         f"kinematics.smoothing_window_s must be finite > 0, got {win!r}")
    _chk(isinstance(max_gap_sweeps, (int, np.integer)) and not isinstance(max_gap_sweeps, bool)
         and int(max_gap_sweeps) >= 0, f"link.memory_sweeps must be int >= 0, got {max_gap_sweeps!r}")
    max_gap, planar = int(max_gap_sweeps), _check_spatial(tracks_meta, setup_vals)
    fr, tid = np.asarray(tracks["frame"]), np.asarray(tracks["track_id"])
    t_lit, x_px, y_px, z_sl = (np.asarray(tracks[k], float) for k in ("t_s", "x_px", "y_px", "z_sl"))
    _chk(fr.ndim == 1 and tid.ndim == 1 and np.issubdtype(fr.dtype, np.integer)
         and np.issubdtype(tid.dtype, np.integer), "frame and track_id must be 1D int arrays")
    _chk(len({fr.size, tid.size, t_lit.size, x_px.size, y_px.size, z_sl.size}) == 1, "unequal tracks lengths")
    _chk(fr.size == 0 or int(fr.min()) >= 0, "tracks frame indices must be >= 0")
    t_s, dt_s = _sweep_times(setup_vals["sweep"], manifest_path, str(tracks_meta["manifest_sha256"]),
                             int(fr.max()) + 1 if fr.size else 0, common_t0_s)
    _chk(fr.size == 0 or int(fr.max()) < t_s.size, "tracks frame index exceeds sweep count")
    k = tid >= 0
    fr, tid, t_lit, x_px, y_px, z_sl = fr[k], tid[k], t_lit[k], x_px[k], y_px[k], z_sl[k]
    _chk(bool(np.all(np.isfinite(t_lit)) and np.all(np.isfinite(x_px)) and np.all(np.isfinite(y_px))),
         "tracks t_s, x_px, y_px must be finite for track_id >= 0")
    _chk(bool(np.all(np.isnan(z_sl))) if planar else bool(np.all(np.isfinite(z_sl))),
         "tracks z_sl must be NaN for planar runs and finite for 3D runs")
    hw, ids = max(1, int(round(float(win) / dt_s)) // 2), np.unique(tid).astype(np.int64)
    valid = np.zeros((t_s.size, ids.size), dtype=bool)
    x_arr, v_arr, a_arr = (np.full((t_s.size, ids.size, 3), np.nan, dtype=np.float64) for _ in range(3))
    if ids.size:
        xm, ym, zm = pixels_to_meters(x_px, y_px, z_sl, tracks_meta)
        pts = np.column_stack((xm, ym)) if planar else np.column_stack((xm, ym, zm))
        o = np.lexsort((fr, tid))
        tid_s, fr_s, tl_s, pts_s = tid[o], fr[o], t_lit[o], pts[o]
        same = tid_s[1:] == tid_s[:-1]
        _chk(not bool(np.any(same & (fr_s[1:] == fr_s[:-1]))), "duplicate (track_id, frame) in tracks")
        _chk(not bool(np.any(same & (tl_s[1:] <= tl_s[:-1]))), "non-increasing t_s within a track")
        for col, sl in enumerate(np.split(np.arange(tid_s.size), np.flatnonzero(~same) + 1)):
            _fit_track(fr_s[sl], tl_s[sl], pts_s[sl], t_s, hw, max_gap,
                       x_arr[:, col], v_arr[:, col], a_arr[:, col], valid[:, col])
    m_str = str(manifest_path.absolute()) if manifest_path is not None else str(tracks_meta["manifest_path"])
    meta = {
        "manifest_path": m_str, "manifest_sha256": str(tracks_meta["manifest_sha256"]),
        "method": str(tracks_meta["method"]), "dt_s": float(dt_s), "planar_only": planar,
        "setup_path": str(setup_path) if str(setup_path) else str(tracks_meta["setup_path"]),
        "units": {"t_s": "s", "x": "m", "v": "m/s", "a": "m/s^2"},
        "averaging": {"method": "local_poly2", "window_s": float(2 * hw * dt_s), "alignment": "centered"},
    }
    return {"t_s": t_s, "track_ids": ids, "valid": valid, "x": x_arr, "v": v_arr, "a": a_arr}, meta


def preview_outputs(_args: argparse.Namespace) -> str:
    return "kinematics.npz"

def run(args: argparse.Namespace) -> int:
    nxt = f"just track --only kinematics --setup {args.setup} --preview"
    try:
        _chk(bool(args.input), "--input <tracks.npz> is required for kinematics")
        tpath = Path(args.input) / "tracks.npz" if Path(args.input).is_dir() else Path(args.input)
        _chk(tpath.is_file(), f"Tracks file not found: {tpath}")
        tmeta, spath = validate_format("tracks", tpath), Path(args.setup)
        setup_vals, _ = load_setup(spath, required=KIN_SETUP_REQUIRED)
        tp = tracker_settings_path(spath)
        _chk(tp.is_file(), f"Missing side-by-side tracker settings file: {tp}")
        trk_cfg = load_tracker_settings(tp, allow_empty=True)
        raw_m = str(tmeta["manifest_path"])
        mpath = next((p for p in (resolve_local_path(raw_m, tpath), Path(raw_m),
                                  spath.parent / "manifest.json") if p.is_file()), None)
        _chk(mpath is not None, f"Manifest not found ({raw_m!r}) or beside {spath}")
        with np.load(tpath, allow_pickle=False) as d:
            tracks = {k: np.array(d[k]) for k in ("frame", "t_s", "x_px", "y_px", "z_sl", "track_id")}
        arrs, meta = kinematics_from_tracks(
            tracks, tmeta, setup_vals, trk_cfg["kinematics"], manifest_path=mpath, setup_path=spath,
            max_gap_sweeps=trk_cfg["link"].get("memory_sweeps"))
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path, tmp_path = out_dir / "kinematics.npz", out_dir / ".kinematics.tmp.npz"
        try:
            np.savez(tmp_path, **arrs, meta_json=np.array(json.dumps(meta, allow_nan=False)))
            validate_format("kinematics", tmp_path)
            tmp_path.replace(out_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        print(f"KINEMATICS ok K={arrs['t_s'].size} N={arrs['track_ids'].size} "
              f"valid={int(arrs['valid'].sum())} dt_s={meta['dt_s']:.9g} out={out_path}")
        return 0
    except Exception as exc:
        print(f"REFUSED [kinematics]: {exc}\nNext: {nxt}")
        return 2
