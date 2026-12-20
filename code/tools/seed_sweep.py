"""Run one or more matched-simulation seeds at level 'motion' or 'chain'."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import sys
import tempfile
import time
import tomllib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w

from tempest_track import cli as cli_mod
from tempest_track import measures as measures_mod
from tempest_track import render as render_mod
from tempest_track import simulate as sim_mod
from tempest_track._vendor import synth_images as vsi
from tempest_track._workers import resolve_workers
from tempest_track.contracts import (
    SIMULATE_REQUIRED,
    file_sha256,
    load_setup,
    manifest_identity,
    map_raw_frame,
    setup_digest,
    tracker_settings_path,
    validate_format,
)


def parse_seed_spec(spec: str) -> list[int]:
    """Parse comma-separated integer seeds and inclusive A-B ranges (preserving order, no duplicates)."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty --seeds specification.")
    seeds: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"Empty token in --seeds {spec!r}.")
        if "-" in tok:
            bounds = tok.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError(f"Invalid seed range {tok!r} in --seeds {spec!r}.")
            lo, hi = int(bounds[0]), int(bounds[1])
            if hi < lo:
                raise ValueError(f"Reversed seed range {tok!r} in --seeds {spec!r}.")
            items = range(lo, hi + 1)
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid seed {tok!r} in --seeds {spec!r}.")
            items = (int(tok),)
        for s in items:
            if s in seen:
                raise ValueError(f"Duplicate seed {s} in --seeds {spec!r}.")
            seen.add(s)
            seeds.append(s)
    return seeds


def detect_cpu_family() -> str:
    """Return a stable CPU family identifier (model name + vendor/family/model on Linux)."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        fields: dict[str, str] = {}
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    if fields:
                        break
                    continue
                if ":" in line:
                    k, v = (p.strip() for p in line.split(":", 1))
                    if k in ("vendor_id", "cpu family", "model", "model name") and k not in fields:
                        fields[k] = re.sub(r"\s+", " ", v)
        except OSError:
            fields = {}
        if "model name" in fields:
            extra = [
                p for p in (
                    fields.get("vendor_id"),
                    f"family={fields['cpu family']}" if "cpu family" in fields else None,
                    f"model={fields['model']}" if "model" in fields else None,
                )
                if p
            ]
            return f"{fields['model name']} ({' '.join(extra)})" if extra else fields["model name"]
    proc = platform.processor().strip()
    mach = platform.machine().strip()
    if proc and mach and proc != mach:
        return f"{proc} ({mach})"
    return proc or mach or "unknown"


def extract_sweep_tracks(traj: dict[str, Any], vals: dict[str, Any]) -> dict[str, Any]:
    """Sample a simulated trajectory onto the sweep grid (t, xyz, in_view) matching render.py."""
    cam, sw, bm = vals["camera"], vals["sweep"], vals["benchmark"]
    fps, phase = int(sw["frames_per_sweep"]), int(sw.get("phase_offset_frames") or 0)
    traj_t, traj_x = np.asarray(traj["t"], dtype=float), np.asarray(traj["x"], dtype=float)
    n_files = len(traj_t) // fps
    n_frames = n_files * fps
    n_sweeps = max(0, (n_frames - phase) // fps)
    if n_sweeps < 1:
        raise ValueError(f"Trajectory too short ({len(traj_t)} frames) for >= 1 complete sweep.")
    n_p = int(len(traj["ids"]))
    gmeta = render_mod._geom_meta(vals)
    render_planar = gmeta["slice_spacing_m"] is None
    turn = [int(i) for i in (sw.get("turn_slice_indices") or [])]
    fwd = [int(i) for i in (sw.get("forward_slice_indices") or [])] or [s for s in range(fps) if s not in turn]
    nx, ny = int(cam["width_px"]), int(cam["height_px"])
    cam_vol = vsi.Camera(nx=nx, ny=ny, nz=1 if render_planar else len(fwd))

    xyz = np.empty((n_sweeps, n_p, 3), dtype=float)
    in_view = np.zeros((n_sweeps, n_p), dtype=bool)
    for s in range(n_sweeps):
        f_list = [
            (f, info["z_sl"])
            for f in range(phase + s * fps, phase + (s + 1) * fps)
            if (info := map_raw_frame(f, n_frames, sw))["active"]
        ]
        f_mid = f_list[len(f_list) // 2][0]
        xyz[s] = traj_x[f_mid]
        if render_planar:
            pix_mid = np.column_stack(
                render_mod.meters_to_pixels(traj_x[f_mid, :, 0], traj_x[f_mid, :, 1], traj_x[f_mid, :, 2], gmeta)
            )
            pl_v = np.column_stack([pix_mid[:, 0], pix_mid[:, 1], np.zeros(n_p)])
        else:
            fs = [fl[0] for fl in f_list]
            zs_sh = np.asarray([float(fl[1]) for fl in f_list])
            pix_s = np.stack(
                [
                    np.column_stack(
                        render_mod.meters_to_pixels(traj_x[f, :, 0], traj_x[f, :, 1], traj_x[f, :, 2], gmeta)
                    )
                    for f in fs
                ],
                axis=0,
            )
            pl_v = np.empty((n_p, 3), dtype=float)
            for i in range(n_p):
                g = pix_s[:, i, 2] - zs_sh
                idx = next((j for j in range(len(fs) - 1) if g[j] == 0.0 or g[j] * g[j + 1] <= 0.0), None)
                if idx is None:
                    j0 = int(np.argmin(np.abs(g)))
                    pl_v[i] = pix_s[j0, i]
                else:
                    al = 0.0 if g[idx] == g[idx + 1] else max(0.0, min(1.0, -g[idx] / (g[idx + 1] - g[idx])))
                    pl_v[i] = (1.0 - al) * pix_s[idx, i] + al * pix_s[idx + 1, i]
        in_view[s] = vsi.in_view(pl_v, cam_vol)

    rate = float(sw["sweep_rate_hz"])
    t_sw = np.arange(n_sweeps, dtype=float) / rate
    return {
        "t": t_sw,
        "xyz": xyz,
        "in_view": in_view,
        "ids": np.asarray(traj["ids"], dtype=np.int64),
        "size_class": np.asarray(traj["size_class"], dtype=np.int64),
        "mass_kg": np.asarray(traj["mass_kg"], dtype=float),
        "render_planar": render_planar,
        "motion_planar": bool(bm.get("planar_only")) or render_planar,
        "sweep_rate_hz": rate,
    }


def motion_from_sim_traj(
    traj: dict[str, Any], vals: dict[str, Any], *, sweep_tracks: dict[str, Any] | None = None
) -> dict[str, float | None]:
    """Compute realism motion rows directly from a simulated trajectory without rendering frames."""
    bm = vals["benchmark"]
    trk = sweep_tracks if sweep_tracks is not None else extract_sweep_tracks(traj, vals)
    motion_planar = bool(trk["motion_planar"])
    st = measures_mod.motion_statistics(
        trk["t"],
        trk["xyz"],
        trk["in_view"],
        planar_only=motion_planar,
        sweep_rate_hz=float(trk["sweep_rate_hz"]),
        reference_window_s=float(bm["reference_window_s"]),
        reference_window_kernel=str(bm.get("reference_window_kernel") or "savgol_poly2"),
        close_pass_distance_mm=float(bm["close_pass_distance_mm"]),
        v=None,
        a=None,
    )
    out: dict[str, float | None] = {
        "particle_count": float(len(trk["ids"])),
        "typical_spacing_mm": _opt_float(st.get("typical_spacing_mm")),
        "speed_spread_m_s": _opt_float(st.get("speed_spread_m_s")),
        "accel_spread_m_s2": _opt_float(st.get("accel_spread_m_s2")),
        "close_pass_rate_hz": _opt_float(st.get("close_pass_rate_hz")),
    }
    if not motion_planar:
        out["depth_spread_mm"] = _opt_float(st.get("depth_spread_mm"))
    out["typical_speed_m_s"] = _opt_float(st.get("typical_speed_m_s"))
    out["raw_speed_m_s"] = _opt_float(st.get("raw_speed_m_s"))
    out["in_view_fraction"] = float(np.mean(trk["in_view"]))
    return out


def _opt_float(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if np.isfinite(f) else None


def _max_hist_diff(vals: Any) -> float | None:
    if not isinstance(vals, list) or not vals:
        return None
    return float(max(abs(float(x) - 1.0) for x in vals))


def _resolve_tracker_template(setup_path: Path, vals: dict[str, Any], explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise ValueError(f"--tracker-settings not found: {explicit}")
        return explicit
    sib = tracker_settings_path(setup_path)
    if sib.is_file():
        return sib
    # No fallback to setups/<name>.tracker.toml: it holds real-frame choices (symmetric depth sheet, final-track
    # step, brightness weight) that a synthetic run must not pick up silently.
    raise ValueError(f"No tracker settings beside {setup_path}; pass --tracker-settings PATH.")


def _stage_tracker_settings(src: Path, dst: Path, manifest_sha256: str) -> None:
    raw = tomllib.loads(src.read_text(encoding="utf-8"))
    chain = raw.setdefault("chain", {})
    sm = chain.get("source_manifest_sha256")
    if isinstance(sm, dict):
        sm["value"] = manifest_sha256
    else:
        chain["source_manifest_sha256"] = {
            "value": manifest_sha256,
            "formula": "from_render_manifest",
            "tuned": False,
            "note": "Rendered bundle manifest_identity",
        }
    dst.write_text(tomli_w.dumps(raw), encoding="utf-8")


def _extract_test_score(score_path: Path, diag_path: Path) -> dict[str, Any]:
    pay = json.loads(score_path.read_text(encoding="utf-8"))
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
    m = pay.get("metrics") or {}
    ts = pay.get("track_stats") or {}
    sr = diag.get("stage_results") or {}
    det_m = (sr.get("detect") or {}).get("metrics") or {}
    dep_m = (sr.get("depth") or {}).get("metrics") or {}
    dep_d = (sr.get("depth") or {}).get("diagnostics") or {}

    accel_rms = _opt_float(m.get("accel_rms_ref_window_m_s2"))
    accel_sp = _opt_float(m.get("accel_spread_ref_window_m_s2"))
    accel_pct = (100.0 * accel_rms / accel_sp) if (accel_rms is not None and accel_sp and accel_sp > 0.0) else None
    force_rms = _opt_float(m.get("force_term_rmse_n"))
    force_sp = _opt_float(m.get("force_term_spread_n"))
    force_pct = (100.0 * force_rms / force_sp) if (force_rms is not None and force_sp and force_sp > 0.0) else None

    raw_ft = ((sr.get("forces") or {}).get("diagnostics") or {}).get("force_terms") or {}
    force_terms: dict[str, dict[str, Any]] = {}
    for term_name, entry in raw_ft.items():
        if not isinstance(entry, dict):
            continue
        ratio = _opt_float(entry.get("ratio"))
        force_terms[str(term_name)] = {
            "rmse_n": _opt_float(entry.get("rmse_n")),
            "spread_n": _opt_float(entry.get("spread_n")),
            "pct_spread": (100.0 * ratio) if ratio is not None else None,
            "passed": bool(entry.get("passed")),
            "reason": str(entry.get("reason") or ""),
        }

    out: dict[str, Any] = {
        "passed": bool(pay.get("passed")),
        "stage_passed": {st: bool(info.get("passed")) for st, info in sr.items() if isinstance(info, dict)},
        "force_terms": force_terms,
        "metrics": {
            "accel_rms_ref_window_m_s2": accel_rms,
            "accel_spread_ref_window_m_s2": accel_sp,
            "accel_pct_spread": accel_pct,
            "vel_rms_ref_window_m_s": _opt_float(m.get("vel_rms_ref_window_m_s")),
            "pos_rms_x_px": _opt_float(m.get("pos_rms_x_px")),
            "pos_rms_y_px": _opt_float(m.get("pos_rms_y_px")),
            "pos_rms_z_sl": _opt_float(m.get("pos_rms_z_sl")),
            "detect_pos_rms_x_px": _opt_float(det_m.get("pos_rms_x_px")),
            "detect_pos_rms_y_px": _opt_float(det_m.get("pos_rms_y_px")),
            "detect_recall": _opt_float(m.get("detect_recall")),
            "detect_precision": _opt_float(m.get("detect_precision")),
            "depth_recall": _opt_float(dep_m.get("detect_recall") or dep_m.get("recall")),
            "depth_precision": _opt_float(dep_m.get("detect_precision") or dep_m.get("precision")),
            "depth_duplicates": _opt_float(
                (dep_d.get("subset_rms") or {}).get("duplicates")
                if isinstance(dep_d.get("subset_rms"), dict) and "duplicates" in dep_d["subset_rms"]
                else (dep_d.get("duplicates") if "duplicates" in dep_d else dep_m.get("duplicates"))
            ),
            "link_f1": _opt_float(m.get("link_f1")),
            "swaps": _opt_float(ts.get("swaps")),
            "swaps_per_100_close_passes": _opt_float(m.get("swaps_per_100_close_passes")),
            "n_tracks": _opt_float(ts.get("n_tracks")),
            "breaks": _opt_float(ts.get("breaks")),
            "coverage": _opt_float(ts.get("coverage")),
            "mean_track_length_sweeps": _opt_float(ts.get("mean_track_length_sweeps")),
            "subpixel_hist_x_max_diff": _max_hist_diff(m.get("subpixel_hist_x")),
            "subpixel_hist_y_max_diff": _max_hist_diff(m.get("subpixel_hist_y")),
            "subpixel_hist_z_max_diff": _max_hist_diff(m.get("subpixel_hist_z")),
            "force_term_rmse_n": force_rms,
            "force_term_spread_n": force_sp,
            "force_pct_spread": force_pct,
        },
    }
    return out


def _extract_realism(realism_path: Path) -> dict[str, Any]:
    rec = json.loads(realism_path.read_text(encoding="utf-8"))
    checks_out: dict[str, dict[str, Any]] = {}
    pass_counts: dict[str, dict[str, int]] = {}
    for cat in ("motion", "images", "subpixel_hist"):
        rows = rec.get("checks", {}).get(cat, [])
        cat_map: dict[str, Any] = {}
        n_pass = 0
        for row in rows:
            res = str(row.get("result") or "")
            if res == "pass":
                n_pass += 1
            cat_map[str(row["name"])] = {
                "value": _opt_float(row.get("value")),
                "target": _opt_float(row.get("target")),
                "tolerance": _opt_float(row.get("tolerance")),
                "unit": str(row.get("unit") or ""),
                "result": res,
            }
        checks_out[cat] = cat_map
        pass_counts[cat] = {"passed": n_pass, "total": len(rows)}
    return {
        "reference_kind": str(rec.get("reference_kind") or ""),
        "passed": bool(rec.get("passed")),
        "pass_counts": pass_counts,
        "checks": checks_out,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_tracks_npz(
    path: Path, sweep_tracks: dict[str, Any], meta: dict[str, Any]
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz"
    np.savez_compressed(
        tmp,
        t=sweep_tracks["t"],
        xyz=sweep_tracks["xyz"],
        in_view=sweep_tracks["in_view"],
        ids=sweep_tracks["ids"],
        size_class=sweep_tracks["size_class"],
        mass_kg=sweep_tracks["mass_kg"],
        meta_json=np.array(json.dumps(meta, sort_keys=True)),
    )
    os.replace(tmp, path)
    return file_sha256(path)


def _fmt_seed_list(seeds: list[int]) -> str:
    if not seeds:
        return "[]"
    ordered = sorted(seeds)
    if (
        len(ordered) > 6
        and len(set(ordered)) == len(ordered)
        and (ordered[-1] - ordered[0] + 1) == len(ordered)
    ):
        return f"{ordered[0]}-{ordered[-1]} (n={len(ordered)})"
    return str(ordered)


def _validate_existing_campaign(path: Path, out_dir: Path, req: list[int]) -> None:
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Output directory {out_dir} contains unreadable campaign.json ({exc}); use a fresh --out-dir."
        ) from exc
    ex_seeds = existing.get("expected_seeds") if isinstance(existing, dict) else None
    valid_ex = (
        isinstance(ex_seeds, list)
        and bool(ex_seeds)
        and all(isinstance(x, int) and not isinstance(x, bool) for x in ex_seeds)
    )
    if not valid_ex or sorted(ex_seeds) != sorted(req):
        ex_desc = _fmt_seed_list(ex_seeds) if valid_ex else repr(ex_seeds)
        raise ValueError(
            f"Output directory {out_dir} already has campaign.json for seeds {ex_desc}, "
            f"which differs from requested seeds {_fmt_seed_list(req)}; use a fresh --out-dir."
        )


def _write_campaign_record(
    out_dir: Path,
    *,
    expected_seeds: list[int],
    level: str,
    sweeps: int,
    setup_path: Path,
) -> None:
    path = out_dir / "campaign.json"
    req = [int(s) for s in expected_seeds]
    if path.is_file():
        _validate_existing_campaign(path, out_dir, req)
        return
    payload = {
        "schema_version": "1.0",
        "expected_seeds": req,
        "level": level,
        "sweeps": int(sweeps),
        "setup_path": str(setup_path),
        "setup_sha256": setup_digest(setup_path),
        "source_setup_sha256": file_sha256(setup_path),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.link(tmp, path)
    except FileExistsError:
        _validate_existing_campaign(path, out_dir, req)
    finally:
        tmp.unlink(missing_ok=True)


def run_one_seed(
    *,
    setup_path: Path,
    out_dir: Path,
    seed: int,
    sweeps: int,
    level: str,
    tracker_settings: Path | None = None,
    real_manifest: Path | None = None,
    realism_max_sweeps: int = 50,
    workers: int | None = None,
    keep_frames: bool = False,
    keep_tracks: bool = False,
    burn_in_s: float | None = None,
    brightness_mode: str = "matched",
) -> dict[str, Any]:
    """Run one seed at level 'motion' or 'chain' and write <out_dir>/seed_<seed>.json."""
    if level not in ("motion", "chain"):
        raise ValueError(f"Unsupported --level {level!r}; expected 'motion' or 'chain'.")
    vals, _ = load_setup(setup_path, required=SIMULATE_REQUIRED)
    if not vals.get("simulation", {}).get("force_params") or not vals.get("simulation", {}).get("dust_temperature_k"):
        raise ValueError(
            f"Setup {setup_path} must already contain fixed fitted [simulation] force_params and dust_temperature_k."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / f"seed_{seed}.json"
    timings: dict[str, float] = {}
    t_total0 = time.perf_counter()
    hostname = socket.gethostname().split(".")[0]
    cpu_family = detect_cpu_family()
    s_sha = setup_digest(setup_path)
    src_sha = file_sha256(setup_path)

    rec: dict[str, Any] = {
        "schema_version": "1.0",
        "seed": int(seed),
        "level": level,
        "sweeps": int(sweeps),
        "setup_path": str(setup_path),
        "setup_sha256": s_sha,
        "source_setup_sha256": src_sha,
        "hostname": hostname,
        "cpu_family": cpu_family,
        "slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "cpus_allocated": resolve_workers(workers),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "ok",
        "kept_frames_dir": None,
        "tracks_path": None,
        "tracks_sha256": None,
        "timings_s": timings,
    }

    try:
        t0 = time.perf_counter()
        traj = sim_mod.run_simulation(vals, sweeps=sweeps, seed=seed, burn_in_s=burn_in_s)
        timings["simulate"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        sweep_tracks = extract_sweep_tracks(traj, vals)
        rec["motion"] = motion_from_sim_traj(traj, vals, sweep_tracks=sweep_tracks)
        timings["motion"] = time.perf_counter() - t0

        if keep_tracks:
            t0 = time.perf_counter()
            tracks_path = out_dir / f"seed_{seed}_tracks.npz"
            tracks_sha = _atomic_write_tracks_npz(
                tracks_path,
                sweep_tracks,
                {
                    "schema_version": "1.0",
                    "seed": int(seed),
                    "sweeps": int(sweeps),
                    "hostname": hostname,
                    "cpu_family": cpu_family,
                    "setup_sha256": s_sha,
                    "source_setup_sha256": src_sha,
                    "sweep_rate_hz": float(sweep_tracks["sweep_rate_hz"]),
                    "units": {"t": "s", "xyz": "m", "mass_kg": "kg"},
                },
            )
            rec["tracks_path"] = tracks_path.name
            rec["tracks_sha256"] = tracks_sha
            timings["save_tracks"] = time.perf_counter() - t0

        if level == "chain":
            tracker_tpl = _resolve_tracker_template(setup_path, vals, tracker_settings)
            if keep_frames:
                work_ctx = None
                work_root = out_dir / "frames" / f"seed_{seed}"
                work_root.mkdir(parents=True, exist_ok=True)
                rec["kept_frames_dir"] = str(work_root)
            else:
                work_ctx = tempfile.TemporaryDirectory(prefix=f"tempest_seed_{seed}_")
                work_root = Path(work_ctx.name)
            try:
                t0 = time.perf_counter()
                traj_p = work_root / "traj.npz"
                np.savez(traj_p, **traj)
                timings["save_traj"] = time.perf_counter() - t0

                case_dir = work_root / "case"
                truth_p = work_root / "case_truth.npz"
                source_p = work_root / "case_source.toml"
                shutil.copy2(setup_path, source_p)

                render_argv = [
                    "render",
                    "--setup", str(setup_path),
                    "--traj", str(traj_p),
                    "--out", str(case_dir),
                    "--seed", str(seed),
                    "--brightness-mode", brightness_mode,
                ]
                if real_manifest is not None:
                    render_argv.extend(["--reference-kind", "lab_run", "--reference-manifest", str(real_manifest)])
                else:
                    render_argv.extend(["--reference-kind", "declared_setup"])
                render_argv.extend(["--workers", str(resolve_workers(workers))])
                t0 = time.perf_counter()
                rc = cli_mod.main(render_argv)
                timings["render"] = time.perf_counter() - t0
                if rc != 0:
                    raise RuntimeError(f"render failed with exit code {rc}")

                man_p = case_dir / "manifest.json"
                m_sha = manifest_identity(validate_format("manifest", man_p), man_p)
                _stage_tracker_settings(tracker_tpl, case_dir / "setup.tracker.toml", m_sha)

                tool_dir = work_root / "tool"
                tool_argv = [
                    "track", "--method", "tool",
                    "--setup", str(case_dir / "setup.toml"),
                    "--input", str(man_p),
                    "--out", str(tool_dir),
                ]
                if workers is not None:
                    tool_argv.extend(["--workers", str(workers)])
                t0 = time.perf_counter()
                rc = cli_mod.main(tool_argv)
                timings["track_tool"] = time.perf_counter() - t0
                if rc != 0:
                    raise RuntimeError(f"track --method tool failed with exit code {rc}")

                base_dir = work_root / "baseline"
                base_argv = [
                    "track", "--method", "baseline",
                    "--setup", str(case_dir / "setup.toml"),
                    "--input", str(man_p),
                    "--out", str(base_dir),
                ]
                t0 = time.perf_counter()
                rc = cli_mod.main(base_argv)
                timings["track_baseline"] = time.perf_counter() - t0
                if rc != 0:
                    raise RuntimeError(f"track --method baseline failed with exit code {rc}")

                rendered_base_link = work_root / "case_baseline_tracks.npz"
                if rendered_base_link.exists() or rendered_base_link.is_symlink():
                    rendered_base_link.unlink()
                rendered_base_link.symlink_to((base_dir / "tracks.npz").resolve())

                tool_score_p = work_root / "tool_score_test.json"
                tool_diag_p = work_root / "tool_score_test_diagnostics.json"
                tool_score_p.unlink(missing_ok=True)
                tool_diag_p.unlink(missing_ok=True)
                t0 = time.perf_counter()
                rc = cli_mod.main([
                    "score", "--test",
                    "--setup", str(case_dir / "setup.toml"),
                    "--input", str(tool_dir),
                    "--truth", str(truth_p),
                    "--out", str(tool_score_p),
                ])
                timings["score_tool"] = time.perf_counter() - t0
                if rc not in (0, 1) or not tool_score_p.is_file():
                    raise RuntimeError(f"score --test (tool) refused or failed (exit {rc})")

                base_score_p = work_root / "base_score_test.json"
                base_diag_p = work_root / "base_score_test_diagnostics.json"
                base_score_p.unlink(missing_ok=True)
                base_diag_p.unlink(missing_ok=True)
                t0 = time.perf_counter()
                rc = cli_mod.main([
                    "score", "--test",
                    "--setup", str(case_dir / "setup.toml"),
                    "--input", str(base_dir),
                    "--truth", str(truth_p),
                    "--out", str(base_score_p),
                ])
                timings["score_baseline"] = time.perf_counter() - t0
                if rc not in (0, 1) or not base_score_p.is_file():
                    raise RuntimeError(f"score --test (baseline) refused or failed (exit {rc})")

                realism_p = work_root / "realism.json"
                realism_p.unlink(missing_ok=True)
                realism_argv = [
                    "score", "--realism",
                    "--setup", str(case_dir / "setup.toml"),
                    "--truth", str(truth_p),
                    "--out", str(realism_p),
                    "--max-sweeps", str(realism_max_sweeps),
                ]
                if real_manifest is not None:
                    realism_argv.extend(["--real-manifest", str(real_manifest)])
                realism_argv.extend(["--workers", str(resolve_workers(workers))])
                t0 = time.perf_counter()
                rc = cli_mod.main(realism_argv)
                timings["score_realism"] = time.perf_counter() - t0
                if rc not in (0, 1) or not realism_p.is_file():
                    raise RuntimeError(f"score --realism refused or failed (exit {rc})")

                rec["tool_test"] = _extract_test_score(tool_score_p, tool_diag_p)
                rec["baseline_test"] = _extract_test_score(base_score_p, base_diag_p)
                ta = rec["tool_test"]["metrics"].get("accel_rms_ref_window_m_s2")
                ba = rec["baseline_test"]["metrics"].get("accel_rms_ref_window_m_s2")
                rec["comparison"] = {
                    "accel_reduction_pct": (100.0 * (ba - ta) / ba) if (ta is not None and ba and ba > 0.0) else None
                }
                rec["realism"] = _extract_realism(realism_p)
            finally:
                if work_ctx is not None:
                    work_ctx.cleanup()

        timings["total"] = time.perf_counter() - t_total0
        _atomic_write_json(record_path, rec)
        return rec
    except Exception as exc:
        timings["total"] = time.perf_counter() - t_total0
        rec["status"] = "failed"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_write_json(record_path, rec)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run matched-simulation seed sweep task(s) at level motion or chain.")
    ap.add_argument("--setup", required=True, help="Matched source setup TOML (fixed fitted [simulation] values).")
    ap.add_argument("--out-dir", required=True, help="Directory for per-seed JSON records.")
    ap.add_argument("--level", choices=("motion", "chain"), required=True, help="Sweep level.")
    ap.add_argument("--sweeps", type=int, required=True, help="Number of sweeps per seed.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--seed", type=int, help="Run one explicit integer seed (e.g. --seed {task_id}).")
    grp.add_argument("--seeds", help="Comma-separated seeds or A-B ranges (e.g. 1001-1100).")
    ap.add_argument(
        "--task-index", type=int, default=None,
        help="0-based chunk/item index into --seeds list (for --array 0-(N-1)).",
    )
    ap.add_argument(
        "--chunk-size", type=int, default=1,
        help="Seeds per array task when --task-index is used (default 1; amortizes Slurm queue wait for fast motion sweeps).",
    )
    ap.add_argument("--tracker-settings", default=None, help="Tracker settings TOML template for level=chain.")
    ap.add_argument("--real-manifest", default=None, help="Real run manifest.json for lab_run realism in level=chain.")
    ap.add_argument("--realism-max-sweeps", type=int, default=50, help="Max sweeps for realism image measures (default 50).")
    ap.add_argument("--workers", type=int, default=None, help="Worker processes for track --method tool (default: allocated).")
    ap.add_argument("--keep-frames", action="store_true", help="Keep rendered frames/tracks/scores under <out-dir>/frames/.")
    ap.add_argument(
        "--keep-tracks", action="store_true",
        help="Save sweep-grid positions, times, and visibility per seed as <out-dir>/seed_<seed>_tracks.npz.",
    )
    ap.add_argument("--burn-in-s", type=float, default=None, help="Optional simulate burn-in seconds override.")
    ap.add_argument("--brightness-mode", choices=("matched", "random"), default="matched", help="Render brightness mode.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        if args.sweeps <= 0:
            raise ValueError("--sweeps must be > 0.")
        if args.chunk_size <= 0:
            raise ValueError("--chunk-size must be >= 1.")
        intended_seeds: list[int] | None = None
        if args.seed is not None:
            if args.task_index is not None:
                raise ValueError("--task-index can only be used with --seeds, not --seed.")
            if args.chunk_size != 1:
                raise ValueError("--chunk-size requires --seeds with --task-index.")
            seeds = [int(args.seed)]
            a_min = os.environ.get("TEMPEST_ARRAY_MIN") or os.environ.get("SLURM_ARRAY_TASK_MIN")
            a_max = os.environ.get("TEMPEST_ARRAY_MAX") or os.environ.get("SLURM_ARRAY_TASK_MAX")
            if a_min and a_max and a_min.isdigit() and a_max.isdigit():
                lo_a, hi_a = int(a_min), int(a_max)
                if lo_a <= int(args.seed) <= hi_a:
                    intended_seeds = list(range(lo_a, hi_a + 1))
        else:
            all_seeds = parse_seed_spec(args.seeds)
            intended_seeds = list(all_seeds)
            if args.task_index is not None:
                lo = args.task_index * args.chunk_size
                hi = min(len(all_seeds), lo + args.chunk_size)
                if args.task_index < 0 or lo >= len(all_seeds):
                    raise ValueError(
                        f"--task-index {args.task_index} (chunk_size={args.chunk_size}) out of range for {len(all_seeds)} seeds."
                    )
                seeds = all_seeds[lo:hi]
            else:
                seeds = all_seeds

        setup_p = Path(args.setup)
        out_dir = Path(args.out_dir)
        tracker_p = Path(args.tracker_settings) if args.tracker_settings else None
        real_m = Path(args.real_manifest) if args.real_manifest else None
        if intended_seeds is not None:
            _write_campaign_record(
                out_dir,
                expected_seeds=intended_seeds,
                level=args.level,
                sweeps=args.sweeps,
                setup_path=setup_p,
            )
        elif (camp := out_dir / "campaign.json").is_file():
            _validate_existing_campaign(camp, out_dir, seeds)

        for s in seeds:
            rec = run_one_seed(
                setup_path=setup_p,
                out_dir=out_dir,
                seed=s,
                sweeps=args.sweeps,
                level=args.level,
                tracker_settings=tracker_p,
                real_manifest=real_m,
                realism_max_sweeps=args.realism_max_sweeps,
                workers=args.workers,
                keep_frames=args.keep_frames,
                keep_tracks=args.keep_tracks,
                burn_in_s=args.burn_in_s,
                brightness_mode=args.brightness_mode,
            )
            print(
                f"SEED_OK seed={s} level={args.level} total_s={rec['timings_s']['total']:.2f} "
                f"out={out_dir / f'seed_{s}.json'}"
            )
        return 0
    except Exception as exc:
        print(f"SEED_SWEEP FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
