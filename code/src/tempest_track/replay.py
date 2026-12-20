"""Part 1 replay trajectory builder: PNAS CSV registration, smoothing, Hermite interpolation, flatness."""
from __future__ import annotations

import csv, json
from pathlib import Path
from typing import Any
import numpy as np
from scipy.interpolate import BPoly
from scipy.signal import savgol_filter

from tempest_track._score_stats import histogram_block_se
from tempest_track.contracts import map_raw_frame, resolve_size_classes
from tempest_track.render import _geom_meta, meters_to_pixels

KNOT_PAD = 2  # Guarantees zero extrapolation for every phase_offset_frames in 0..fps-1


def check_planar_exclusion(vals: dict[str, Any], run_name: str) -> dict[str, str] | None:
    if bool(vals["benchmark"].get("planar_only")) or vals["sweep"].get("slice_spacing_mm") in (None, ""):
        return {"run_name": run_name, "reason": "planar_only run lacks a depth slice coordinate for 3D replay",
                "stand_in_set": f"{run_name}_sim", "evidence_path": ""}
    return None


def load_alignment(alignment_json: Path | None, run_name: str) -> dict[str, Any]:
    if alignment_json is None:
        return {"ref_sweep_offset": 0, "fit_sweep_range": None, "verified_overlap_ref_range": None}
    runs = json.loads(alignment_json.read_text(encoding="utf-8")).get("runs") or {}
    if run_name not in runs:
        raise ValueError(f"Run {run_name!r} not found in alignment JSON {alignment_json}")
    e = runs[run_name]
    off, fit, ov = int(e.get("ref_sweep_offset", 0)), e.get("fit_sweep_range"), e.get("verified_overlap_ref_range")
    return {"ref_sweep_offset": off,
            "fit_sweep_range": (int(fit[0]) + off, int(fit[1]) + off) if fit is not None else None,
            "verified_overlap_ref_range": (int(ov[0]), int(ov[1])) if ov is not None else None}


def load_pnas_tracks(csv_path: Path, *, units: str = "mm") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = {"mm": 1e-3, "m": 1.0}.get(units)
    if scale is None:
        raise ValueError(f"Unsupported reference_tracks_units={units!r}")
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = [(int(float(r["frame"])), int(float(r["particle"])),
                 float(r["x"]) * scale, float(r["y"]) * scale, float(r["z"]) * scale) for r in csv.DictReader(fh)]
    if not rows:
        raise ValueError(f"Empty PNAS track CSV: {csv_path}")
    sweeps = np.array(sorted({r[0] for r in rows}), dtype=np.int64)
    ids = np.array(sorted({r[1] for r in rows}), dtype=np.int64)
    s_map, p_map = {int(s): i for i, s in enumerate(sweeps)}, {int(p): j for j, p in enumerate(ids)}
    xyz = np.full((len(sweeps), len(ids), 3), np.nan, dtype=float)
    for fr, pid, x, y, z in rows:
        xyz[s_map[fr], p_map[pid]] = (x, y, z)
    return sweeps, ids, xyz


def find_gap_free_stretches(
    sweeps: np.ndarray, xyz_m: np.ndarray, *,
    excluded_ref_range: tuple[int, int] | None = None,
    overlap_ref_range: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    valid = np.all(np.isfinite(xyz_m), axis=(1, 2))
    if excluded_ref_range is not None:
        valid &= ~((sweeps >= excluded_ref_range[0]) & (sweeps <= excluded_ref_range[1]))
    if overlap_ref_range is not None:
        valid &= (sweeps >= overlap_ref_range[0]) & (sweeps <= overlap_ref_range[1])
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, ok in enumerate(valid):
        if ok and start is None:
            start = i
        elif ok and sweeps[i] != sweeps[i - 1] + 1:
            spans.append((start, i)); start = i
        elif not ok and start is not None:
            spans.append((start, i)); start = None
    if start is not None:
        spans.append((start, len(sweeps)))
    return spans


def select_disjoint_stretches(stretches: list[tuple[int, int]], lengths: list[int]) -> list[tuple[int, int]]:
    rem, chosen = [(a, b) for a, b in stretches if b > a], []
    for req in lengths:
        idx = next((i for i, (a, b) in enumerate(rem) if b - a >= req), None)
        if idx is None:
            raise ValueError(f"BLOCKED: insufficient disjoint gap-free sweeps (need {req}, rem {sum(b - a for a, b in rem)})")
        a, b = rem.pop(idx)
        chosen.append((a, a + req))
        if a + req < b:
            rem.insert(idx, (a + req, b))
    return chosen


def reserve_stretches(
    sweeps: np.ndarray, stretches: list[tuple[int, int]], starts: dict[str, int], lengths: dict[str, int],
) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]]]:
    """Reserve privately chosen gap-free stretches by reference sweep start; return (chosen, remaining_spans)."""
    rem, chosen = [(a, b) for a, b in stretches if b > a], {}
    for cid, req in lengths.items():
        sw0 = starts[cid]
        pos = int(np.searchsorted(sweeps, sw0))
        if pos >= len(sweeps) or int(sweeps[pos]) != sw0:
            raise ValueError(f"Private stretch start for {cid!r} not found in reference sweeps")
        idx = next((i for i, (a, b) in enumerate(rem) if a <= pos and pos + req <= b), None)
        if idx is None:
            raise ValueError(f"Private stretch for {cid!r} is not gap-free, out of range, or overlaps another case")
        a, b = rem.pop(idx)
        chosen[cid] = (pos, pos + req)
        for seg in ((pos + req, b), (a, pos)):
            if seg[1] > seg[0]:
                rem.insert(idx, seg)
    return chosen, rem


def savgol_window(reference_window_s: float, sweep_rate_hz: float) -> int:
    w = max(5, int(round(float(reference_window_s) * float(sweep_rate_hz))))
    return w if w % 2 == 1 else w + 1


def required_input_sweeps(n_out_sweeps: int, vals: dict[str, Any]) -> int:
    return int(n_out_sweeps) + 2 * (savgol_window(vals["benchmark"]["reference_window_s"], vals["sweep"]["sweep_rate_hz"]) // 2) + 2 * KNOT_PAD


def build_replay_trajectory(
    xyz_stretch_m: np.ndarray, ids: np.ndarray, vals: dict[str, Any], *, n_out_sweeps: int, seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Smooth stretch once (savgol_poly2), C^2 quintic Hermite interpolate to dt_frame, draw classes."""
    cam, sw, bm = vals["camera"], vals["sweep"], vals["benchmark"]
    fps, phase = int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"])
    dt_sw, dt_f = 1.0 / float(sw["sweep_rate_hz"]), 1.0 / float(cam["frame_rate_hz"])
    win = savgol_window(bm["reference_window_s"], sw["sweep_rate_hz"])
    hw, need = win // 2, int(n_out_sweeps) + 2 * (win // 2) + 2 * KNOT_PAD
    if len(xyz_stretch_m) < need:
        raise ValueError(f"Stretch length {len(xyz_stretch_m)} < required {need} sweeps")
    seg, slc = np.asarray(xyz_stretch_m[:need], dtype=float), slice(hw, hw + n_out_sweeps + 2 * KNOT_PAD)
    xk, vk, ak = (savgol_filter(seg, win, 2, deriv=d, delta=dt_sw, axis=0)[slc] for d in (0, 1, 2))
    n_frames = (int(n_out_sweeps) + (1 if phase > 0 else 0)) * fps
    f_act = [f for f in range(phase, phase + fps) if map_raw_frame(f, n_frames, sw)["active"]]
    mid_off = f_act[len(f_act) // 2] - phase
    t_knots = (phase + mid_off + (np.arange(len(xk), dtype=float) - KNOT_PAD) * fps) * dt_f
    t_f = np.arange(n_frames, dtype=float) * dt_f
    if t_f[0] < t_knots[0] or t_f[-1] > t_knots[-1]:
        raise ValueError("Replay Hermite frame grid extrapolates outside interior knots")
    n_p = len(ids)
    x_f, v_f, a_f = np.empty((n_frames, n_p, 3)), np.empty((n_frames, n_p, 3)), np.empty((n_frames, n_p, 3))
    for p in range(n_p):
        for ax in range(3):
            poly = BPoly.from_derivatives(t_knots, np.column_stack([xk[:, p, ax], vk[:, p, ax], ak[:, p, ax]]))
            x_f[:, p, ax], v_f[:, p, ax], a_f[:, p, ax] = poly(t_f), poly.derivative(1)(t_f), poly.derivative(2)(t_f)
    sc = resolve_size_classes(vals, require_drag=False)
    c_cnt, c_mass = sc["class_count"], sc["class_mass_kg"]
    if int(np.sum(c_cnt)) != n_p:
        raise ValueError(f"Track count {n_p} != setup particles.count {int(np.sum(c_cnt))}")
    s_cls = np.random.default_rng(int(seed)).permutation(np.repeat(np.arange(len(c_cnt), dtype=np.int64), c_cnt))
    meta = {"source": "replay", "seed": int(seed), "dt_s": dt_f, "terms": [],
            "averaging": {"method": str(bm["reference_window_kernel"]), "window_s": float(bm["reference_window_s"]), "alignment": "centered"},
            "units": {"t": "s", "mass_kg": "kg", "x": "m", "v": "m/s", "a": "m/s^2"}}
    traj = {"t": t_f, "ids": np.asarray(ids, dtype=np.int64), "size_class": s_cls,
            "mass_kg": c_mass[s_cls].astype(float), "x": x_f, "v": v_f, "a": a_f,
            "meta_json": np.array(json.dumps(meta))}
    return traj, xk[KNOT_PAD : KNOT_PAD + n_out_sweeps]


def check_replay_flatness(
    x_knots_out: np.ndarray, vals: dict[str, Any], *,
    truth_pix: np.ndarray | None = None, truth_in_view: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check x/y sub-pixel flatness gates and report 10-bin replay_truth depth histogram."""
    cam, sw, bm = vals["camera"], vals["sweep"], vals["benchmark"]
    if truth_pix is not None and truth_in_view is not None:
        pix = np.asarray(truth_pix, dtype=float)
        xp, yp, zs, iv = pix[..., 0], pix[..., 1], pix[..., 2], np.asarray(truth_in_view, dtype=bool)
    else:
        xp, yp, zs = meters_to_pixels(x_knots_out[..., 0], x_knots_out[..., 1], x_knots_out[..., 2], _geom_meta(vals))
        fwd = sw["forward_slice_indices"] or [s for s in range(int(sw["frames_per_sweep"])) if s not in sw["turn_slice_indices"]]
        iv = ((xp >= 0.0) & (xp < int(cam["width_px"])) & (yp >= 0.0) & (yp < int(cam["height_px"]))
              & np.isfinite(zs) & (zs >= 0.0) & (zs < len(fwd)))
    sw_idx, p_idx = np.nonzero(iv)
    dt_sw, tol = 1.0 / float(sw["sweep_rate_hz"]), float(bm["tol_subpixel_bin"])
    rx, ry = histogram_block_se(xp[sw_idx, p_idx], sw_idx, dt_sw, tol), histogram_block_se(yp[sw_idx, p_idx], sw_idx, dt_sw, tol)
    z_vals = zs[sw_idx, p_idx]
    z_dens = (np.histogram(np.mod(z_vals, 1.0), bins=10, range=(0.0, 1.0))[0] / max(len(z_vals), 1) * 10.0).tolist() if len(z_vals) else [0.0] * 10
    z_rep = {"bins": z_dens, "n_samples": int(len(z_vals)),
             "max_abs_diff": float(np.max(np.abs(np.asarray(z_dens) - 1.0))) if len(z_vals) else None}
    return {"passed": bool(rx["available"] and rx["passed"] and ry["available"] and ry["passed"]),
            "x": rx, "y": ry, "z_report_only": z_rep}
