"""Collect per-seed sweep JSON records into summary tables and side-by-side real-block scatter."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tempest_track import measures as measures_mod
from tempest_track.contracts import SIMULATE_REQUIRED, load_setup
from tools.seed_sweep import parse_seed_spec

_SEED_FILE_RE = re.compile(r"^seed_(\d+)\.json$")

MOTION_ROWS_3D = (
    ("particle_count", "particles"),
    ("typical_spacing_mm", "mm"),
    ("speed_spread_m_s", "m/s"),
    ("accel_spread_m_s2", "m/s^2"),
    ("close_pass_rate_hz", "Hz"),
    ("depth_spread_mm", "mm"),
)

MOTION_ROWS_PLANAR = tuple(r for r in MOTION_ROWS_3D if r[0] != "depth_spread_mm")

CHAIN_METRIC_ROWS = (
    ("accel_rms_ref_window_m_s2", "m/s^2"),
    ("accel_pct_spread", "%"),
    ("vel_rms_ref_window_m_s", "m/s"),
    ("pos_rms_x_px", "px"),
    ("pos_rms_y_px", "px"),
    ("pos_rms_z_sl", "sl"),
    ("detect_pos_rms_x_px", "px"),
    ("detect_pos_rms_y_px", "px"),
    ("detect_recall", "frac"),
    ("detect_precision", "frac"),
    ("depth_recall", "frac"),
    ("depth_precision", "frac"),
    ("depth_duplicates", "count"),
    ("link_f1", "frac"),
    ("swaps", "count"),
    ("swaps_per_100_close_passes", "/100 cp"),
    ("n_tracks", "count"),
    ("breaks", "count"),
    ("coverage", "frac"),
    ("subpixel_hist_x_max_diff", "bin_diff"),
    ("subpixel_hist_y_max_diff", "bin_diff"),
    ("subpixel_hist_z_max_diff", "bin_diff"),
    ("force_term_rmse_n", "N"),
    ("force_pct_spread", "%"),
)


def summarize_values(vals: list[float]) -> dict[str, Any]:
    """Compute n, mean, sample SD (ddof=1), min, max for finite numeric values."""
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    arr = np.asarray(clean, dtype=float)
    sd = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "sd": sd,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def compute_real_block_motion(
    real_tracks_csv: Path, setup_path: Path, block_sweeps: int
) -> dict[str, Any]:
    """Compute realism motion rows on consecutive non-overlapping blocks of a real run's tracks."""
    if block_sweeps <= 0:
        raise ValueError(f"block_sweeps must be > 0, got {block_sweeps}")
    vals, _ = load_setup(setup_path, required=SIMULATE_REQUIRED)
    bm, sw = vals["benchmark"], vals["sweep"]
    planar = bool(bm.get("planar_only")) or sw.get("slice_spacing_mm") in (None, "")
    rate = float(sw["sweep_rate_hz"])
    ref_w = float(bm["reference_window_s"])
    ref_k = str(bm.get("reference_window_kernel") or "savgol_poly2")
    cp_mm = float(bm["close_pass_distance_mm"])

    trk = measures_mod.load_tracks(real_tracks_csv, vals)
    t, x, valid = trk["t"], trk["x"], trk["valid"]
    total_sweeps = int(len(t))
    n_blocks = total_sweeps // block_sweeps
    if n_blocks < 1:
        raise ValueError(
            f"Real tracks {real_tracks_csv} have {total_sweeps} sweeps, fewer than block_sweeps={block_sweeps}."
        )

    rows_spec = MOTION_ROWS_PLANAR if planar else MOTION_ROWS_3D
    row_names = [name for name, _ in rows_spec] + ["typical_speed_m_s"]

    full_st = measures_mod.motion_statistics(
        t, x, valid,
        planar_only=planar,
        sweep_rate_hz=rate,
        reference_window_s=ref_w,
        reference_window_kernel=ref_k,
        close_pass_distance_mm=cp_mm,
        v=None,
        a=None,
    )
    full_row: dict[str, float | None] = {
        "particle_count": float(np.median(np.sum(valid, axis=1))),
        **{k: full_st.get(k) for k in row_names if k != "particle_count"},
    }

    per_block: list[dict[str, Any]] = []
    bucket: dict[str, list[float]] = {k: [] for k in row_names}
    n_valid_blocks = 0
    for b in range(n_blocks):
        lo, hi = b * block_sweeps, (b + 1) * block_sweeps
        b_row: dict[str, Any] = {
            "block": b,
            "sweep_start": int(lo),
            "sweep_end": int(hi - 1),
            "particle_count": float(np.median(np.sum(valid[lo:hi], axis=1))),
        }
        try:
            st = measures_mod.motion_statistics(
                t[lo:hi], x[lo:hi], valid[lo:hi],
                planar_only=planar,
                sweep_rate_hz=rate,
                reference_window_s=ref_w,
                reference_window_kernel=ref_k,
                close_pass_distance_mm=cp_mm,
                v=None,
                a=None,
            )
        except ValueError as exc:
            b_row["error"] = str(exc)
            per_block.append(b_row)
            continue
        n_valid_blocks += 1
        for k in row_names:
            if k != "particle_count":
                b_row[k] = st.get(k)
            if b_row[k] is not None and math.isfinite(float(b_row[k])):
                bucket[k].append(float(b_row[k]))
        per_block.append(b_row)

    if n_valid_blocks == 0:
        raise ValueError(
            f"No real block of length {block_sweeps} in {real_tracks_csv} had a valid smoothing window."
        )

    return {
        "tracks_path": str(real_tracks_csv),
        "tracks_sha256": trk["sha256"],
        "total_sweeps": total_sweeps,
        "block_sweeps": int(block_sweeps),
        "n_blocks": n_valid_blocks,
        "n_blocks_total": n_blocks,
        "n_blocks_skipped": n_blocks - n_valid_blocks,
        "planar_only": planar,
        "full_run": full_row,
        "summary": {k: summarize_values(bucket[k]) for k in row_names},
        "blocks": per_block,
    }


def _record_cpu_family(rec: dict[str, Any]) -> str:
    fam = str(rec.get("cpu_family") or "").strip()
    if fam:
        return fam
    host = str(rec.get("hostname") or "").strip()
    if host:
        prefix = re.split(r"[-.\d]", host, maxsplit=1)[0]
        if prefix:
            return f"{prefix} (inferred from hostname)"
    return "unknown"


def _load_campaign_expected_seeds(records_dir: Path) -> list[int] | None:
    camp = records_dir / "campaign.json"
    if not camp.is_file():
        return None
    data = json.loads(camp.read_text(encoding="utf-8"))
    raw = data.get("expected_seeds")
    if not isinstance(raw, list) or not raw or not all(isinstance(x, int) and not isinstance(x, bool) for x in raw):
        raise ValueError(f"Invalid expected_seeds in {camp}")
    return [int(x) for x in raw]


def collect_records(
    records_dir: Path,
    *,
    expected_seeds: list[int] | None = None,
    real_tracks_csv: Path | None = None,
    setup_path: Path | None = None,
    block_sweeps: int | None = None,
) -> dict[str, Any]:
    """Read seed_*.json files in records_dir, summarize scatter, list failed tasks, and optionally score real blocks."""
    if not records_dir.is_dir():
        raise ValueError(f"Records directory not found: {records_dir}")

    found_files: dict[int, Path] = {}
    for p in sorted(records_dir.iterdir()):
        if not p.is_file():
            continue
        m = _SEED_FILE_RE.match(p.name)
        if m:
            found_files[int(m.group(1))] = p

    if expected_seeds is not None:
        intended_seeds: list[int] | None = list(expected_seeds)
        expected_seeds_source = "cli"
    else:
        intended_seeds = _load_campaign_expected_seeds(records_dir)
        expected_seeds_source = "campaign_record" if intended_seeds is not None else "unknown"
    coverage_known = intended_seeds is not None

    unexpected_seeds: list[int] = []
    if intended_seeds is not None:
        seed_order = list(intended_seeds)
        expected_set = set(intended_seeds)
        unexpected_seeds = sorted(s for s in found_files if s not in expected_set)
    else:
        seed_order = sorted(found_files)

    ok_records: list[dict[str, Any]] = []
    failed_tasks: list[dict[str, Any]] = []
    for s in seed_order:
        fp = found_files.get(s)
        if fp is None:
            failed_tasks.append({"seed": s, "status": "missing", "error": "record file missing"})
            continue
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            failed_tasks.append({"seed": s, "status": "corrupt", "error": f"{type(exc).__name__}: {exc}"})
            continue
        if rec.get("status") != "ok":
            failed_tasks.append({
                "seed": s,
                "status": str(rec.get("status") or "failed"),
                "error": str(rec.get("error") or "unknown error"),
            })
            continue
        rec_seed = rec.get("seed")
        if isinstance(rec_seed, bool) or rec_seed != s:
            failed_tasks.append({
                "seed": s,
                "status": "seed_mismatch",
                "error": f"file {fp.name} contains seed={rec_seed!r}",
            })
            continue
        ok_records.append(rec)

    sweeps_vals = sorted({int(r["sweeps"]) for r in ok_records if r.get("sweeps") is not None})
    levels = sorted({str(r["level"]) for r in ok_records if r.get("level")})
    setup_shas = sorted({str(r["setup_sha256"]) for r in ok_records if r.get("setup_sha256")})
    source_shas = sorted({str(r["source_setup_sha256"]) for r in ok_records if r.get("source_setup_sha256")})
    if len(sweeps_vals) > 1:
        raise ValueError(f"Mixed sweep lengths in {records_dir}: {sweeps_vals}")
    if len(levels) > 1:
        raise ValueError(f"Mixed sweep levels in {records_dir}: {levels}")
    if len(setup_shas) > 1:
        raise ValueError(f"Mixed setup_sha256 in {records_dir}: {setup_shas}")
    if len(source_shas) > 1:
        raise ValueError(f"Mixed source_setup_sha256 in {records_dir}: {source_shas}")
    if source_shas and any(not r.get("source_setup_sha256") for r in ok_records):
        raise ValueError(
            f"Mixed source_setup_sha256 provenance in {records_dir}: some records lack source_setup_sha256"
        )

    # Execution node & CPU family provenance
    fam_hosts: dict[str, set[str]] = {}
    fam_seeds: dict[str, list[int]] = {}
    for r in ok_records:
        fam = _record_cpu_family(r)
        fam_hosts.setdefault(fam, set()).add(str(r.get("hostname") or "unknown"))
        fam_seeds.setdefault(fam, []).append(int(r["seed"]))
    node_families = {
        fam: {"n_seeds": len(fam_seeds[fam]), "hosts": sorted(fam_hosts[fam]), "seeds": sorted(fam_seeds[fam])}
        for fam in sorted(fam_seeds)
    }
    mixed_cpu_families = len(node_families) > 1

    level = levels[0] if levels else "unknown"
    sweeps = sweeps_vals[0] if sweeps_vals else None

    # Motion summary across ok records
    motion_keys: list[str] = []
    for r in ok_records:
        for k in (r.get("motion") or {}):
            if k not in motion_keys:
                motion_keys.append(k)
    motion_summary = {
        k: summarize_values([r["motion"][k] for r in ok_records if k in (r.get("motion") or {}) and r["motion"][k] is not None])
        for k in motion_keys
    }

    # Timings summary across ok records
    timing_keys: list[str] = []
    for r in ok_records:
        for k in (r.get("timings_s") or {}):
            if k not in timing_keys:
                timing_keys.append(k)
    timings_summary = {
        k: summarize_values([r["timings_s"][k] for r in ok_records if k in (r.get("timings_s") or {}) and r["timings_s"][k] is not None])
        for k in timing_keys
    }

    # Chain summaries (if level == chain)
    chain_summary: dict[str, Any] | None = None
    if any("tool_test" in r for r in ok_records):
        tool_metrics: dict[str, dict[str, Any]] = {}
        base_metrics: dict[str, dict[str, Any]] = {}
        for mname, _ in CHAIN_METRIC_ROWS:
            t_vals = [
                r["tool_test"]["metrics"][mname]
                for r in ok_records
                if r.get("tool_test") and r["tool_test"]["metrics"].get(mname) is not None
            ]
            b_vals = [
                r["baseline_test"]["metrics"][mname]
                for r in ok_records
                if r.get("baseline_test") and r["baseline_test"]["metrics"].get(mname) is not None
            ]
            if t_vals or b_vals:
                tool_metrics[mname] = summarize_values(t_vals)
                base_metrics[mname] = summarize_values(b_vals)

        red_vals = [
            r["comparison"]["accel_reduction_pct"]
            for r in ok_records
            if (r.get("comparison") or {}).get("accel_reduction_pct") is not None
        ]

        def _summarize_force_terms(key: str) -> dict[str, Any]:
            names: list[str] = []
            for r in ok_records:
                for tn in ((r.get(key) or {}).get("force_terms") or {}):
                    if tn not in names:
                        names.append(tn)
            out_ft: dict[str, Any] = {}
            for tn in names:
                pcts: list[float] = []
                rmses: list[float] = []
                n_pass = n_total = 0
                for r in ok_records:
                    ent = ((r.get(key) or {}).get("force_terms") or {}).get(tn)
                    if not isinstance(ent, dict):
                        continue
                    n_total += 1
                    if ent.get("passed"):
                        n_pass += 1
                    if ent.get("pct_spread") is not None:
                        pcts.append(float(ent["pct_spread"]))
                    if ent.get("rmse_n") is not None:
                        rmses.append(float(ent["rmse_n"]))
                out_ft[tn] = {
                    "pct_spread": summarize_values(pcts),
                    "rmse_n": summarize_values(rmses),
                    "n_pass": n_pass,
                    "n_total": n_total,
                }
            return out_ft

        tool_force_terms = _summarize_force_terms("tool_test")
        base_force_terms = _summarize_force_terms("baseline_test")

        realism_summary: dict[str, dict[str, Any]] = {}
        for cat in ("motion", "images", "subpixel_hist"):
            row_order: list[str] = []
            for r in ok_records:
                for rn in ((r.get("realism") or {}).get("checks") or {}).get(cat, {}):
                    if rn not in row_order:
                        row_order.append(rn)
            cat_out: dict[str, Any] = {}
            for rn in row_order:
                vals_rn: list[float] = []
                n_pass = 0
                n_total = 0
                target = tol = None
                unit = ""
                for r in ok_records:
                    entry = (((r.get("realism") or {}).get("checks") or {}).get(cat) or {}).get(rn)
                    if not entry:
                        continue
                    n_total += 1
                    if entry.get("result") == "pass":
                        n_pass += 1
                    if entry.get("value") is not None:
                        vals_rn.append(float(entry["value"]))
                    if target is None and entry.get("target") is not None:
                        target = float(entry["target"])
                    if tol is None and entry.get("tolerance") is not None:
                        tol = float(entry["tolerance"])
                    if not unit and entry.get("unit"):
                        unit = str(entry["unit"])
                cat_out[rn] = {
                    **summarize_values(vals_rn),
                    "target": target,
                    "tolerance": tol,
                    "unit": unit,
                    "n_pass": n_pass,
                    "n_total": n_total,
                }
            realism_summary[cat] = cat_out

        chain_summary = {
            "tool_test": tool_metrics,
            "baseline_test": base_metrics,
            "tool_force_terms": tool_force_terms,
            "baseline_force_terms": base_force_terms,
            "accel_reduction_pct": summarize_values(red_vals),
            "realism": realism_summary,
        }

    real_blocks: dict[str, Any] | None = None
    if real_tracks_csv is not None:
        if setup_path is None:
            raise ValueError("--real-tracks requires --setup.")
        b_sw = block_sweeps if block_sweeps is not None else sweeps
        if b_sw is None:
            raise ValueError("Cannot infer --block-sweeps (no ok records); pass --block-sweeps explicitly.")
        real_blocks = compute_real_block_motion(real_tracks_csv, setup_path, int(b_sw))

    return {
        "schema_version": "1.0",
        "records_dir": str(records_dir),
        "level": level,
        "sweeps": sweeps,
        "setup_sha256": setup_shas[0] if setup_shas else None,
        "source_setup_sha256": source_shas[0] if source_shas else None,
        "coverage_known": coverage_known,
        "expected_seeds_source": expected_seeds_source,
        "n_expected": len(intended_seeds) if intended_seeds is not None else None,
        "n_ok": len(ok_records),
        "n_failed": len(failed_tasks),
        "seeds_ok": [int(r["seed"]) for r in ok_records],
        "unexpected_seeds": unexpected_seeds,
        "failed_tasks": failed_tasks,
        "node_families": node_families,
        "mixed_cpu_families": mixed_cpu_families,
        "motion": motion_summary,
        "real_blocks": real_blocks,
        "chain": chain_summary,
        "timings_s": timings_summary,
    }


def _fmt(v: float | None, sig: int = 4) -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    av = abs(float(v))
    if av == 0.0:
        return "0"
    if av < 1e-3 or av >= 1e5:
        return f"{v:.3e}"
    return f"{v:.{sig}g}"


def format_markdown(summary: dict[str, Any]) -> str:
    """Render structured seed-sweep summary as concise Markdown tables."""
    lines: list[str] = []
    lvl = summary["level"]
    sw = summary["sweeps"]
    cov_known = bool(summary.get("coverage_known", summary.get("n_expected") is not None))
    if cov_known:
        lines.append(
            f"# Seed Sweep Summary (`level={lvl}`, `sweeps={sw}`, `ok={summary['n_ok']}/{summary['n_expected']}`, `failed={summary['n_failed']}`)"
        )
    else:
        lines.append(
            f"# Seed Sweep Summary (`level={lvl}`, `sweeps={sw}`, `observed={summary['n_ok']} ok`, `failed={summary['n_failed']}`, `coverage=UNKNOWN`)"
        )
        lines.append("")
        lines.append(
            "> **Coverage unknown:** no intended seed set was supplied (`--expected-seeds` omitted and no `campaign.json` found); missing seeds cannot be detected."
        )
    if summary.get("mixed_cpu_families"):
        fams = ", ".join(f"{fam} (n={info['n_seeds']})" for fam, info in (summary.get("node_families") or {}).items())
        lines.append("")
        lines.append(
            f"> **WARNING — mixed CPU families:** seeds ran across multiple CPU families ({fams}); the same seed label can produce different trajectories across architectures."
        )
    lines.append("")

    # Motion table (side by side with real blocks when present)
    mot = summary["motion"]
    rb = summary.get("real_blocks")
    rows_spec = MOTION_ROWS_3D if "depth_spread_mm" in mot else MOTION_ROWS_PLANAR
    if rb is not None:
        lines.append(
            f"## Motion Scatter: {summary['n_ok']} Simulation Seeds vs {rb['n_blocks']} Consecutive Real Blocks ({rb['block_sweeps']} sweeps each)"
        )
        lines.append("")
        lines.append(
            "| Row (unit) | Sim mean | Sim SD | Sim min | Sim max | n | Real blk mean | Real blk SD | Real blk min | Real blk max | n_blk | Real full |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, unit in rows_spec:
            s = mot.get(name) or {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
            r = rb["summary"].get(name) or {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
            rf = rb["full_run"].get(name)
            lines.append(
                f"| `{name}` ({unit}) | {_fmt(s['mean'])} | {_fmt(s['sd'])} | {_fmt(s['min'])} | {_fmt(s['max'])} | {s['n']} "
                f"| {_fmt(r['mean'])} | {_fmt(r['sd'])} | {_fmt(r['min'])} | {_fmt(r['max'])} | {r['n']} | {_fmt(rf)} |"
            )
    else:
        lines.append(f"## Motion Scatter ({summary['n_ok']} Simulation Seeds)")
        lines.append("")
        lines.append("| Row (unit) | Mean | SD | Min | Max | n_seeds |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, unit in rows_spec:
            s = mot.get(name) or {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
            lines.append(
                f"| `{name}` ({unit}) | {_fmt(s['mean'])} | {_fmt(s['sd'])} | {_fmt(s['min'])} | {_fmt(s['max'])} | {s['n']} |"
            )
    lines.append("")

    # Chain test + realism tables
    ch = summary.get("chain")
    if ch is not None:
        lines.append(f"## Chain Test Measurements ({summary['n_ok']} Seeds, Ours vs Baseline)")
        lines.append("")
        lines.append(
            "| Metric (unit) | Ours mean | Ours SD | Ours min | Ours max | n | Base mean | Base SD | Base min | Base max | n |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, unit in CHAIN_METRIC_ROWS:
            if name not in ch["tool_test"] and name not in ch["baseline_test"]:
                continue
            ts = ch["tool_test"].get(name) or {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
            bs = ch["baseline_test"].get(name) or {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
            lines.append(
                f"| `{name}` ({unit}) | {_fmt(ts['mean'])} | {_fmt(ts['sd'])} | {_fmt(ts['min'])} | {_fmt(ts['max'])} | {ts['n']} "
                f"| {_fmt(bs['mean'])} | {_fmt(bs['sd'])} | {_fmt(bs['min'])} | {_fmt(bs['max'])} | {bs['n']} |"
            )
        red = ch["accel_reduction_pct"]
        if red["n"]:
            lines.append(
                f"| `accel_reduction_vs_base` (%) | {_fmt(red['mean'])} | {_fmt(red['sd'])} | {_fmt(red['min'])} | {_fmt(red['max'])} | {red['n']} | — | — | — | — | — |"
            )
        lines.append("")

        ft_names = list(dict.fromkeys([*(ch.get("tool_force_terms") or {}), *(ch.get("baseline_force_terms") or {})]))
        if ft_names:
            lines.append(f"## Per-Term Force Errors ({summary['n_ok']} Seeds, % Spread)")
            lines.append("")
            lines.append(
                "| Force term | Ours mean (%) | Ours SD | Ours min | Ours max | Ours n (pass) | Base mean (%) | Base SD | Base min | Base max | Base n (pass) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for tn in ft_names:
                te = (ch.get("tool_force_terms") or {}).get(tn)
                be = (ch.get("baseline_force_terms") or {}).get(tn)
                tp = (te or {}).get("pct_spread") or {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
                bp = (be or {}).get("pct_spread") or {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
                t_lbl = f"{tp['n']} ({te['n_pass']}/{te['n_total']})" if te else "0"
                b_lbl = f"{bp['n']} ({be['n_pass']}/{be['n_total']})" if be else "0"
                lines.append(
                    f"| `{tn}` | {_fmt(tp['mean'])} | {_fmt(tp['sd'])} | {_fmt(tp['min'])} | {_fmt(tp['max'])} | {t_lbl} "
                    f"| {_fmt(bp['mean'])} | {_fmt(bp['sd'])} | {_fmt(bp['min'])} | {_fmt(bp['max'])} | {b_lbl} |"
                )
            lines.append("")

        lines.append(f"## Chain Realism Rows ({summary['n_ok']} Seeds)")
        lines.append("")
        lines.append("| Category | Row (unit) | Mean | SD | Min | Max | n | Target | Pass |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for cat in ("motion", "images", "subpixel_hist"):
            for rn, st in (ch["realism"].get(cat) or {}).items():
                u = st["unit"] or "1"
                lines.append(
                    f"| `{cat}` | `{rn}` ({u}) | {_fmt(st['mean'])} | {_fmt(st['sd'])} | {_fmt(st['min'])} | {_fmt(st['max'])} | {st['n']} "
                    f"| {_fmt(st['target'])} | {st['n_pass']}/{st['n_total']} |"
                )
        lines.append("")

    # Timings table
    lines.append("## Per-Seed Stage Timings (s)")
    lines.append("")
    lines.append("| Stage | Mean (s) | SD (s) | Min (s) | Max (s) | n |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for stage, st in summary["timings_s"].items():
        lines.append(
            f"| `{stage}` | {_fmt(st['mean'])} | {_fmt(st['sd'])} | {_fmt(st['min'])} | {_fmt(st['max'])} | {st['n']} |"
        )
    lines.append("")

    # Execution nodes & CPU families
    nf = summary.get("node_families") or {}
    lines.append("## Execution Nodes & CPU Families")
    lines.append("")
    if not nf:
        lines.append("- None")
    else:
        for fam, info in nf.items():
            hosts_s = ", ".join(info["hosts"])
            lines.append(f"- `{fam}`: {info['n_seeds']} seeds on `{hosts_s}`")
        if summary.get("mixed_cpu_families"):
            lines.append("- **Warning:** table mixes multiple CPU families; identical seeds can diverge across architectures.")
    lines.append("")

    # Failed tasks
    lines.append("## Failed Tasks")
    lines.append("")
    if not summary["failed_tasks"]:
        lines.append("- None")
    else:
        for ft in summary["failed_tasks"]:
            lines.append(f"- seed `{ft['seed']}` ({ft['status']}): {ft['error']}")
    if summary.get("unexpected_seeds"):
        lines.append(
            f"- Unexpected seed files excluded: {', '.join(str(s) for s in summary['unexpected_seeds'])}"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Collect per-seed sweep JSON records and real-block motion scatter.")
    ap.add_argument("--records-dir", required=True, help="Directory containing seed_*.json records.")
    ap.add_argument("--expected-seeds", default=None, help="Optional expected seed spec (e.g. 1001-1100).")
    ap.add_argument("--real-tracks", default=None, help="Optional real run public reference_tracks.csv.")
    ap.add_argument("--setup", default=None, help="Setup TOML (required when --real-tracks is given).")
    ap.add_argument("--block-sweeps", type=int, default=None, help="Real block length in sweeps (default: sweep length).")
    ap.add_argument("--out-json", default=None, help="Optional path to write summary JSON.")
    ap.add_argument("--out-md", default=None, help="Optional path to write Markdown tables.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        exp = parse_seed_spec(args.expected_seeds) if args.expected_seeds else None
        summary = collect_records(
            Path(args.records_dir),
            expected_seeds=exp,
            real_tracks_csv=Path(args.real_tracks) if args.real_tracks else None,
            setup_path=Path(args.setup) if args.setup else None,
            block_sweeps=args.block_sweeps,
        )
        md = format_markdown(summary)
        if args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            mp = Path(args.out_md)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(md, encoding="utf-8")
        print(md, end="")
        return 0
    except Exception as exc:
        print(f"COLLECT_SEED_SWEEP FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
