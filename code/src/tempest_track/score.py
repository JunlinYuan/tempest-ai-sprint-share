"""CLI orchestration for tempest_track.score (--test, plain guard/agreement, --realism)."""

from __future__ import annotations

import argparse, csv, hashlib, importlib, json, lzma, struct, subprocess, tomllib, zipfile, zlib
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from tempest_track._score_agreement import published_curve_matches_setup, score_agreement, score_real_spots
from tempest_track._score_context import BenchmarkContext, build_agreement_context, build_benchmark_context, build_clip_geometry
from tempest_track._score_guard import load_verified_baseline_score, verify_guard, verify_real_reference
from tempest_track._score_metrics import (
    REALISM_MAX_SWEEPS, STAGE_META_KEY, aggregate_stage_results, evaluate_whole_chain_seeds,
    score_forces, score_kinematics, score_positions, score_spots, score_tracks,
)
from tempest_track._score_realism import evaluate_realism
from tempest_track._score_visual import (
    _measures_worker_kwargs, compute_lab_frame_extras, resolve_visual_key_path, verify_visual_review,
    write_visual_review_pairs,
)
from tempest_track._workers import resolve_workers, worker_pool
from tempest_track.contracts import (
    DIFF_HEADER, RUN_SHEET_REQUIRED, SIMULATE_REQUIRED, dataset_digest, file_sha256, load_setup,
    manifest_identity, rebase_manifest_path, resolve_data_path, resolve_local_path, setup_digest,
    tracker_settings_path, validate_format,
)

REPO_PUBLISHED_CURVE = Path("published_pair_force.json")
STAGE_FILES = (("detect", "spots.npz"), ("depth", "positions.npz"), ("link", "tracks.npz"),
               ("kinematics", "kinematics.npz"), ("forces", "forces.npz"))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = lambda prog: argparse.RawDescriptionHelpFormatter(prog, width=80)
    parser.add_argument("--whole-chain-seeds", help="JSON listing paired multi-seed whole-chain cases.")
    parser.add_argument("--ref-sweep-offset", type=int, help="Sweep offset aligning tool sweep 0 to lab CSV.")
    parser.add_argument("--baseline-score", help="Matched-rendered baseline accuracy score.json.")
    parser.add_argument("--real-manifest", help="Real zip_tiff manifest.json for lab_run, spot_ref, or agreement.")
    parser.add_argument("--visual-pairs-dir", help="Blinded PNG pairs dir (step 1 writes, step 2 reads).")
    parser.add_argument("--visual-review", help="Reviewer JSON for visual-review step 2.")
    parser.add_argument("--max-sweeps", type=int, default=REALISM_MAX_SWEEPS,
                        help="Max sweeps for --realism image measures (0 = all complete sweeps).")
    parser.add_argument("--n-pairs", type=int, help="Blinded visual-review pair count (default 4 or len(--visual-slices)).")
    parser.add_argument("--visual-slices", help="Comma-separated sweep slice indices for visual-review pairs.")
    parser.add_argument("--visual-key", help="External visual-review key JSON path (outside --visual-pairs-dir).")
    parser.add_argument("--public-realism", action="store_true", help="Omit local truth_path from realism.json.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Worker processes for parallel --realism image measures (default: 1 = serial; bounded by Slurm allocation and affinity).")
    parser.epilog = "See the README for the worked comparison."


def _code_rev() -> str:
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip() or "dev"
    except Exception: return "dev"

def _utc_now() -> str: return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_atomic_validated(path: Path, kind: str, write_fn: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        write_fn(tmp)
        validate_format(kind, tmp)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _write_validated_json(path: Path, kind: str, obj: Any) -> None:
    _write_atomic_validated(path, kind, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def _score_payload(
    *, report_kind: str, manifest: dict[str, Any], manifest_path: Path, m_sha: str, setup_path: Path, s_sha: str,
    input_path: Path, input_m_sha: str, source_kind: str, truth_path: str, truth_sha: str | None,
    realism_path: Path | None, realism_sha: str | None, comparison_basis: str, method: str, res: dict[str, Any],
    out_path: Path | None = None,
) -> dict[str, Any]:
    tp = tracker_settings_path(setup_path)
    mp_out = rebase_manifest_path(manifest_path, Path.cwd(), out_path) if out_path else str(manifest_path)
    rp_out = None if realism_path is None else (rebase_manifest_path(realism_path, Path.cwd(), out_path) if out_path else str(realism_path))
    return {
        "schema_version": "1.0", "report_kind": report_kind, "dataset_id": str(manifest["dataset_id"]),
        "input_path": str(input_path), "input_manifest_sha256": input_m_sha, "manifest_path": mp_out,
        "manifest_sha256": m_sha, "setup_path": str(setup_path), "setup_sha256": s_sha,
        "dataset_sha256": dataset_digest(m_sha, s_sha), "source_kind": source_kind, "truth_path": truth_path,
        "truth_sha256": truth_sha, "realism_record_path": rp_out,
        "realism_sha256": realism_sha, "comparison_basis": comparison_basis, "method": method, "label": res["label"],
        "passed": bool(res["passed"]), "metrics": res["metrics"], "track_stats": res["track_stats"],
        "unavailable_metrics": res["unavailable_metrics"], "tracker_settings_path": str(tp) if tp.exists() else "none",
        "code_revision": _code_rev(), "created_utc": _utc_now(),
    }


def _refuse(args: argparse.Namespace, reason: str, next_cmd: str) -> int:
    print(f"REFUSED [score]: {reason}\nNext: {next_cmd}")
    _write_json(Path(args.out), {"schema_version": "1.0", "status": "refused", "command": "score",
                                 "owner_thread": "Scorer", "reason": reason, "next_command": next_cmd})
    return 2


def _load_measures_fn() -> Any:
    for mn in ("tempest_track.measures", "tempest_track.calibrate"):
        try:
            if callable(fn := getattr(importlib.import_module(mn), "measure_image_and_motion", None)): return fn
        except ModuleNotFoundError: continue
    return None


def _call_measures(fn: Any, mp: Path, setup_p: Path, *, max_sweeps: int | None,
                   tracks_path: Path | None = None, already_smoothed: bool = False,
                   workers: int = 1, _pool: Any = None) -> dict[str, Any]:
    mod = importlib.sys.modules.get(getattr(fn, "__module__", ""))
    wkw = _measures_worker_kwargs(fn, workers, _pool)
    if getattr(fn, "MOTION_MEASURES_READY", False) or getattr(mod, "MOTION_MEASURES_READY", False):
        return fn(mp, setup_p, tracks_path=tracks_path, max_sweeps=max_sweeps, already_smoothed=already_smoothed, **wkw)
    res = fn(mp, setup_p, max_sweeps=max_sweeps, **wkw)
    if res.get("motion") is None and (res.get("meta") or {}).get("motion_status") != "deferred_to_part_2c":
        raise ValueError("Unexpected motion=None without meta.motion_status='deferred_to_part_2c'")
    return res


def _bundle_stem(truth_path: Path) -> Path:
    nm = truth_path.name
    return truth_path.parent / (nm[:-len("_truth.npz")] if nm.endswith("_truth.npz") else truth_path.stem)


def resolve_rendered_manifest(setup_path: Path | None, truth_path: Path | None = None) -> Path | None:
    """Resolve rendered-set manifest strictly from CLI set paths (never a tool header)."""
    cands = ([_bundle_stem(truth_path) / "manifest.json", truth_path.parent / "manifest.json"] if truth_path else []) + (
        [setup_path.parent / "manifest.json"] if setup_path is not None else [])
    return next((p for p in cands if p.exists()), None)


def resolve_real_manifest(
    setup_path: Path | None, real_manifest_path: Path | None = None, truth_path: Path | None = None, *, require_explicit: bool = False
) -> Path | None:
    """Resolve real-set manifest strictly from CLI set paths (never a tool header)."""
    if real_manifest_path is not None:
        return real_manifest_path if real_manifest_path.exists() else None
    if require_explicit:
        return None
    cands = ([truth_path.parent / "manifest.json"] if truth_path else []) + ([setup_path.parent / "manifest.json"] if setup_path else [])
    return next((p for p in cands if p.exists()), None)


def _detect_stage_files(inp: Path) -> list[tuple[str, Path]]:
    if inp.is_dir():
        return [(st, inp / fn) for st, fn in STAGE_FILES if (inp / fn).exists()]
    for st, fn in STAGE_FILES:
        if inp.name == fn or inp.stem.endswith(fn[:-4]) or inp.stem.startswith(f"{fn[:-4]}_"):
            return [(st, inp)]
    if inp.suffix == ".npz" and inp.exists():
        with np.load(inp, allow_pickle=False) as d:
            ks = set(d.files)
        for st, req in (("forces", {"fit_json"}), ("kinematics", {"track_ids", "v"}), ("link", {"track_id"}), ("depth", {"sweep", "n_slices"}), ("detect", {"frame", "size_px"})):
            if req.issubset(ks):
                return [(st, inp)]
    raise ValueError(f"Cannot infer stage from input path {inp}")


def _read_npz_stage(stage: str, path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    kind = {"detect": "spots", "depth": "positions", "link": "tracks", "kinematics": "kinematics", "forces": "forces"}[stage]
    meta, mkey = validate_format(kind, path), STAGE_META_KEY[stage]
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files if k != mkey}, meta


def _load_stages(stages: list[tuple[str, Path]]) -> tuple[dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]], list[dict[str, Any]]]:
    """Read each stage file ONCE plus required sibling kinematics.npz for standalone forces.npz."""
    loaded = {st: _read_npz_stage(st, fp) for st, fp in stages}
    metas = [loaded[st][1] for st, _ in stages]
    if "forces" in loaded and "kinematics" not in loaded:
        k_path = dict(stages)["forces"].parent / "kinematics.npz"
        if not k_path.exists():
            raise ValueError(f"forces.npz requires sibling kinematics.npz: {k_path}")
        k_arrs, k_meta = _read_npz_stage("kinematics", k_path)
        loaded["_forces_kinematics"] = (k_arrs, k_meta)
        metas.append(k_meta)
    return loaded, metas


def _verify_tool_metas(stage_metas: list[dict[str, Any]], expected_m_sha: str, hint: str = "") -> str:
    methods = {str(m["method"]) for m in stage_metas}
    if len(methods) != 1:
        raise ValueError(f"Input stage files must share one method, got {sorted(methods)}")
    for sm in stage_metas:
        if sm.get("manifest_sha256") != expected_m_sha:
            raise ValueError(f"Tool manifest_sha256 does not match resolved manifest{hint}")
    return next(iter(methods))


def _first_existing(paths: tuple[Path | None, ...]) -> Path | None: return next((p for p in paths if p is not None and p.exists()), None)


def resolve_companion_inputs(args: argparse.Namespace) -> dict[str, Path | None]:
    """Single companion resolver printed by --preview and used by run (never opens tool files)."""
    setup_p = Path(args.setup) if getattr(args, "setup", None) else None
    truth_p = Path(args.truth) if getattr(args, "truth", None) else None
    inp_p = Path(args.input) if getattr(args, "input", None) else None
    real_m = Path(args.real_manifest) if getattr(args, "real_manifest", None) else None
    is_real = (not getattr(args, "realism", False)) and (truth_p is None or truth_p.suffix == ".csv")
    man_p = resolve_real_manifest(setup_p, real_m, truth_p) if is_real else resolve_rendered_manifest(setup_p, truth_p)
    comp: dict[str, Path | None] = {
        "manifest": man_p if (man_p and man_p.exists()) else None,
        "realism_record": _first_existing((Path(args.realism_record) if getattr(args, "realism_record", None) else None,
                                           (man_p.parent / "realism.json") if man_p else None)),
        "source_setup": _first_existing((Path(f"{_bundle_stem(truth_p)}_source.toml") if (truth_p and truth_p.suffix != ".csv") else None,)),
    }
    if inp_p and ((inp_p.is_dir() and (inp_p / "forces.npz").exists()) or inp_p.name == "forces.npz" or inp_p.stem.endswith("forces")):
        comp["forces_kinematics"] = _first_existing(((inp_p if inp_p.is_dir() else inp_p.parent) / "kinematics.npz",))
    if setup_p:
        comp["tracker_settings"] = _first_existing((tracker_settings_path(setup_p),))
    if getattr(args, "realism", False):
        comp["rendered_baseline_tracks"] = _first_existing((Path(f"{_bundle_stem(truth_p)}_baseline_tracks.npz") if truth_p else None,
                                                            (man_p.parent / "baseline_tracks.npz") if man_p else None))
        comp["real_baseline_tracks"] = _first_existing(((real_m.parent.parent / f"{real_m.parent.name}_baseline_tracks.npz") if real_m else None,
                                                        (real_m.parent / "baseline_tracks.npz") if real_m else None))
        csv_p = None
        for sp_c in (comp["source_setup"], setup_p):
            if sp_c and sp_c.exists():
                try:
                    if rp := load_setup(sp_c, required=RUN_SHEET_REQUIRED)[0]["data"].get("reference_tracks_path"):
                        if (c := _first_existing((resolve_local_path(rp, sp_c), resolve_data_path(rp)))):
                            csv_p = c; break
                except Exception:
                    pass
        comp["lab_reference_csv"] = csv_p or _first_existing(((real_m.parent / "reference_tracks.csv") if real_m else None,))
    if truth_p and truth_p.suffix == ".csv":
        comp["published_pair_force"] = _first_existing(((man_p.parent / "published_pair_force.json") if man_p else None, REPO_PUBLISHED_CURVE))
    if getattr(args, "visual_review", None) and (getattr(args, "visual_pairs_dir", None) or getattr(args, "visual_key", None)):
        vp = Path(args.visual_pairs_dir) if getattr(args, "visual_pairs_dir", None) else None
        comp["visual_review_key"] = _first_existing((Path(args.visual_key) if getattr(args, "visual_key", None) else (vp.parent / f"{vp.name}.key.json" if vp else None),))
    return comp


def planned_output_paths(args: argparse.Namespace) -> list[str]:
    """Deterministic successful-run output list from CLI args alone."""
    out, stem = Path(args.out), Path(args.out).parent / Path(args.out).stem
    if getattr(args, "whole_chain_seeds", None):
        sp, n = Path(args.whole_chain_seeds), 0
        if sp.exists():
            try: n = len(json.loads(sp.read_text(encoding="utf-8")))
            except Exception: pass
        return [*(str(Path(f"{stem}_seed{i}.json")) for i in range(n)), str(Path(f"{stem}_summary.json"))]
    if getattr(args, "realism", False):
        vp = Path(args.visual_pairs_dir) if getattr(args, "visual_pairs_dir", None) else None
        kp = Path(args.visual_key) if getattr(args, "visual_key", None) else (vp.parent / f"{vp.name}.key.json" if vp else None)
        return [str(out), *([str(vp / "pair_*.png"), str(kp)] if (vp and not getattr(args, "visual_review", None)) else [])]
    outs = [str(out), str(Path(f"{stem}_diagnostics.json"))]
    if getattr(args, "truth", None) and str(args.truth).endswith(".csv") and getattr(args, "ref_sweep_offset", None) is not None:
        outs.append(str(out.parent / "differences.csv"))
    return outs


def preview_outputs(args: argparse.Namespace) -> str:
    c_str = ", ".join(f"{k}={v if v is not None else '(missing)'}" for k, v in resolve_companion_inputs(args).items())
    return f"inputs=[{c_str}] outputs=[{', '.join(planned_output_paths(args))}]"


def authorize_accuracy(
    manifest_path: Path, setup_path: Path, truth_path: Path, realism_path: Path, stage_metas: list[dict[str, Any]],
) -> dict[str, Any]:
    """Single authorization gate for ordinary and multi-seed accuracy scoring."""
    return verify_guard(manifest_path, setup_path, truth_path, realism_path, stage_metas)


def _load_source_setup(setup_path: Path, truth_path: Path, pub_setup: dict[str, Any]) -> dict[str, Any] | None:
    src_p = Path(f"{_bundle_stem(truth_path)}_source.toml")
    if src_p.exists():
        vals, _ = load_setup(src_p, required=SIMULATE_REQUIRED)
        return vals if vals.get("simulation", {}).get("force_params") else None
    if pub_setup.get("simulation", {}).get("force_params"):
        return load_setup(setup_path, required=SIMULATE_REQUIRED)[0]
    return None


def _build_known_context(setup_path: Path, truth_path: Path, manifest_path: Path) -> tuple[BenchmarkContext, str, str]:
    """Build immutable BenchmarkContext (including optional hidden source pair law) before prediction I/O."""
    s_vals, _ = load_setup(setup_path, required=RUN_SHEET_REQUIRED)
    man = validate_format("manifest", manifest_path)
    m_sha, s_sha, t_sha = manifest_identity(man, manifest_path), setup_digest(setup_path), file_sha256(truth_path)
    tmeta = validate_format("render_output", manifest_path.parent, truth_path=truth_path)
    rm_p = manifest_path.parent / "meta.json"
    rmeta = validate_format("render_meta", rm_p) if rm_p.exists() else None
    src_setup = _load_source_setup(setup_path, truth_path, s_vals)
    with np.load(truth_path, allow_pickle=False) as td:
        xyz_sha = hashlib.sha256(np.ascontiguousarray(td["xyz"]).tobytes()).hexdigest()
        truth = {k: td[k] for k in td.files if k != "meta_json"}
    clip = build_clip_geometry(man, s_vals, manifest_sha256=m_sha, setup_sha256=s_sha)
    return build_benchmark_context(clip, truth, tmeta, render_meta=rmeta, source_setup=src_setup), t_sha, xyz_sha


def _score_known_answer(
    bctx: BenchmarkContext, stage_files: list[tuple[str, Path]], loaded: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]],
    setup_path: Path, truth_path: Path, manifest_path: Path, t_sha: str, *,
    report_kind: str, realism_path: Path | None, realism_sha: str | None, method: str,
    extra_label: str = "", out_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str, bool]:
    results = [fn(bctx, loaded[st][0]) for st, fn in (
        ("detect", score_spots), ("depth", score_positions), ("link", score_tracks), ("kinematics", score_kinematics)
    ) if st in loaded]
    if "forces" in loaded:
        results.append(score_forces(bctx, loaded["forces"][0], loaded["forces"][1], (loaded["kinematics"] if "kinematics" in loaded else loaded["_forces_kinematics"])[0]))
    agg = aggregate_stage_results(results, report_kind=report_kind,
                                  label_prefix="[TEST MEASUREMENT — not accuracy]" if report_kind == "test" else "", extra_label=extra_label)
    pay = _score_payload(
        report_kind=report_kind, manifest=bctx.clip.manifest, manifest_path=manifest_path, m_sha=bctx.clip.manifest_sha256,
        setup_path=setup_path, s_sha=bctx.clip.setup_sha256,
        input_path=stage_files[0][1].parent if len(stage_files) > 1 else stage_files[0][1],
        input_m_sha=bctx.clip.manifest_sha256, source_kind=bctx.source_kind, truth_path=str(truth_path),
        truth_sha=t_sha, realism_path=realism_path, realism_sha=realism_sha, comparison_basis="time", method=method, res=agg,
        out_path=out_path,
    )
    return pay, agg["diagnostics"], agg["climb_line"], bool(agg["passed"])


def _print_summary(climb_line: str, diag: dict[str, Any], label: str) -> None:
    print(climb_line)
    det_d = ((diag.get("stage_results") or {}).get("detect") or {}).get("diagnostics") or {}
    if se := det_d.get("scored_exposures"):
        print(f"EXPOSURES: drawn={se['drawn_total']} (fwd={se['drawn_fwd']}, turn={se['drawn_turn']}), "
              f"scored={se['scored_total']} (fwd={se['scored_fwd']}, turn={se['scored_turn']}); "
              f"detections: scored_found={se['scored_found']}, unscored_found={se['unscored_found']}, "
              f"matched_to_nothing={se['matched_to_nothing']} (turn_scored={se['turn_scored_found']}, turn_unscored={se['turn_unscored_found']})")
    if (ts := det_d.get("turn_summary")) and ts.get("n_scored"):
        print(f"TURN (ungated): n={ts['n_scored']} recall={ts['recall']:.4f} rms_x={ts['pos_rms_x_px']} rms_y={ts['pos_rms_y_px']}")
    if (sr := det_d.get("subset_rms")) and any(k in sr for k in ("near_threshold", "saturated", "close_pass")):
        print("SUBSETS: " + " | ".join(
            f"{k}(n={sr[k]['n']},rec={sr[k]['recall']},rx={sr[k]['pos_rms_x_px']},ry={sr[k]['pos_rms_y_px']})"
            for k in ("near_threshold", "saturated", "close_pass") if k in sr))
    if label:
        print(f"LABEL: {label}")


def _write_differences_csv(path: Path, manifest_sha: str, rows: list[dict[str, Any]]) -> None:
    def _dump(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(f"# manifest_sha256={manifest_sha}\n")
            w = csv.DictWriter(fh, fieldnames=DIFF_HEADER); w.writeheader()
            w.writerows({k: r.get(k, "") for k in DIFF_HEADER} for r in rows)
    _write_atomic_validated(path, "differences", _dump)


def _publish_score_and_diag(out: Path, pay: dict[str, Any], diag: dict[str, Any], climb: str) -> int:
    _write_validated_json(out, "score", pay); _write_json(Path(f"{out.parent / out.stem}_diagnostics.json"), diag)
    _print_summary(climb, diag, pay["label"])
    return 0 if pay["passed"] else 1


def _run_realism(args: argparse.Namespace) -> int:
    if (measures_fn := _load_measures_fn()) is None:
        return _refuse(args, "Image measurements are unavailable.", "just score --realism --preview")
    if not args.setup or not args.truth:
        return _refuse(args, "--realism requires --setup and --truth.", "just score --realism --preview")
    setup_p, truth_p, out = Path(args.setup), Path(args.truth), Path(args.out)
    if (man_p := resolve_rendered_manifest(setup_p, truth_p)) is None:
        return _refuse(args, f"Rendered manifest.json missing for {setup_p} / {truth_p}", "just score --realism --preview")
    comp = resolve_companion_inputs(args)
    real_m = resolve_real_manifest(setup_p, Path(args.real_manifest) if args.real_manifest else None, require_explicit=True)
    try:
        w_arg = getattr(args, "workers", 1)
        nw = resolve_workers(1 if w_arg is None else w_arg)
        msw = int(getattr(args, "max_sweeps", REALISM_MAX_SWEEPS))
        if msw < 0: raise ValueError(f"--max-sweeps must be >= 0, got {msw}")
        max_sw, raw_vs = (None if msw == 0 else msw), getattr(args, "visual_slices", None)
        v_sl = [int(x.strip()) for x in raw_vs.split(",") if x.strip()] if raw_vs is not None else None
        if raw_vs is not None and not v_sl: raise ValueError("--visual-slices must list integer slice indices")
        np_arg = getattr(args, "n_pairs", None)
        if np_arg is not None and v_sl is not None and int(np_arg) != len(v_sl):
            raise ValueError(f"--n-pairs ({np_arg}) conflicts with --visual-slices length ({len(v_sl)})")
        n_pairs = int(np_arg) if np_arg is not None else (len(v_sl) if v_sl is not None else 4)
        ctx = verify_real_reference(man_p, setup_p, truth_p, real_manifest_path=real_m,
                                    rendered_baseline_tracks=comp.get("rendered_baseline_tracks"),
                                    real_baseline_tracks=comp.get("real_baseline_tracks"))
        with np.load(truth_p, allow_pickle=False) as td:
            r_cnt, rep_pix, rep_iv = int(td["ids"].size), *((td["pix"], td["in_view"]) if ctx["source_kind"] == "replay" else (None, None))
        sw_cfg = ctx["setup"]["sweep"]
        fps_sw = int(sw_cfg.get("frames_per_sweep") or 1)
        ph_sw = int(sw_cfg.get("phase_offset_frames") or 0)
        avail_sw = max(0, (int(ctx["rendered_manifest"]["n_frames"]) - ph_sw) // max(fps_sw, 1))
        if isinstance(rm := ctx.get("real_manifest"), dict) and rm.get("n_frames"):
            avail_sw = max(avail_sw, max(0, (int(rm["n_frames"]) - ph_sw) // max(fps_sw, 1)))
        if max_sw is not None:
            avail_sw = min(avail_sw, max_sw)
        pool_n = min(nw, max(avail_sw, 1)) if nw > 1 and avail_sw > 1 else 1
        pool_ctx = worker_pool(pool_n) if pool_n > 1 else nullcontext(None)
        with pool_ctx as pool:
            r_meas = _call_measures(measures_fn, man_p, setup_p, max_sweeps=max_sw, tracks_path=truth_p,
                                    already_smoothed=(ctx["source_kind"] == "replay"), workers=nw, _pool=pool)
            real_meas = real_p_cnt = r_bt = l_bt = vr_dict = lab_ex = None
            if ctx["reference_kind"] in ("lab_run", "declared_setup_with_spot_ref") and real_m is not None:
                csv_p = comp.get("lab_reference_csv") if ctx["reference_kind"] == "lab_run" else None
                if ctx["reference_kind"] == "lab_run":
                    if csv_p is None: raise ValueError("lab_run --realism requires lab reference_tracks.csv")
                    validate_format("reference_tracks", csv_p)
                    with csv_p.open(encoding="utf-8") as fh:
                        sw_c: dict[int, int] = {}
                        for row in csv.DictReader(fh): sw_c[int(row["frame"])] = sw_c.get(int(row["frame"]), 0) + 1
                    real_p_cnt = float(np.median(list(sw_c.values()))) if sw_c else 0.0
                    r_bt, _ = _read_npz_stage("link", comp["rendered_baseline_tracks"])  # type: ignore[arg-type]
                    l_bt, _ = _read_npz_stage("link", comp["real_baseline_tracks"])  # type: ignore[arg-type]
                real_meas = _call_measures(measures_fn, real_m, setup_p, max_sweeps=max_sw, tracks_path=csv_p,
                                           workers=nw, _pool=pool)
                if ctx["reference_kind"] == "lab_run":
                    lab_ex = compute_lab_frame_extras(man_p, real_m, setup_p, ctx["setup"], r_meas, real_meas,
                                                      measures_fn, workers=nw, _pool=pool)
                    vp, vk = (Path(args.visual_pairs_dir) if args.visual_pairs_dir else None), (Path(args.visual_key) if getattr(args, "visual_key", None) else None)
                    if args.visual_review:
                        if (kp := resolve_visual_key_path(vp, vk) if vp else vk) is None: raise ValueError("--visual-review requires --visual-pairs-dir or --visual-key")
                        vr_dict = verify_visual_review(Path(args.visual_review), kp, rendered_manifest_sha256=ctx["manifest_sha256"],
                                                       real_manifest_sha256=str(ctx["real_manifest_sha256"]), real_archive_sha256=str(ctx["verified_real_archive_sha256"]),
                                                       setup_sha256=ctx["setup_sha256"], pairs_dir=vp, realism_path=out)
                    elif vp is not None:
                        write_visual_review_pairs(man_p, real_m, ctx["setup"], vp, setup_sha256=ctx["setup_sha256"], n_pairs=n_pairs, visual_slices=v_sl, key_path=vk)
        rec = evaluate_realism(dataset_id=str(ctx["rendered_manifest"]["dataset_id"]), setup_path=rebase_manifest_path(setup_p, Path.cwd(), out),
            truth_path=None if getattr(args, "public_realism", False) else str(truth_p), rendered_measures=r_meas, rendered_particle_count=r_cnt,
            real_measures=real_meas, real_particle_count=real_p_cnt, rendered_baseline_tracks=r_bt, real_baseline_tracks=l_bt,
            replay_truth_pix=rep_pix, replay_truth_in_view=rep_iv, visual_review=vr_dict, lab_extras=lab_ex, code_revision=_code_rev(),
            **{k: ctx[k] for k in ("manifest_sha256", "setup_sha256", "dataset_sha256", "truth_sha256", "source_kind", "reference_kind", "reference_description", "setup")})
        _write_validated_json(out, "realism", rec)
    except (OSError, KeyError, ValueError, RuntimeError, EOFError, struct.error, zlib.error, lzma.LZMAError, zipfile.BadZipFile, BrokenProcessPool) as exc:
        return _refuse(args, str(exc), "just score --realism --preview")
    print(f"REALISM [{ctx['reference_kind']}]: passed={rec['passed']} ({out})")
    return 0 if rec["passed"] else 1


def _run_whole_chain(args: argparse.Namespace) -> int:
    sp = Path(args.whole_chain_seeds)
    try:
        cases = json.loads(sp.read_text(encoding="utf-8"))
        if not isinstance(cases, list) or not cases:
            raise ValueError("--whole-chain-seeds must be a non-empty JSON list")
    except (OSError, ValueError) as exc:
        return _refuse(args, str(exc), "just score --preview")
    seen_m, seen_seed, seen_xyz, ref_kinds, ref_labels = set(), set(), set(), set(), set()
    prepared, eval_cases, seed_payloads = [], [], []
    out, report_kind = Path(args.out), ("test" if args.test else "accuracy")
    stem = out.parent / out.stem
    try:
        # Pass 1: build ALL seed contexts strictly from set files before opening any tool/baseline file.
        for idx, c in enumerate(cases):
            s_p, tr_p = resolve_local_path(c["setup"], sp), resolve_local_path(c["truth"], sp)
            if (man_p := resolve_rendered_manifest(s_p, tr_p)) is None:
                raise ValueError(f"Seed {idx}: cannot locate manifest.json from set paths")
            bctx, t_sha, xyz_sha = _build_known_context(s_p, tr_p, man_p)
            if bctx.render_meta is None:
                raise ValueError(f"Seed {idx}: missing render meta.json beside {man_p}")
            if (pk := bctx.render_meta.get("expected_reference_kind")) is not None:
                ref_kinds.add(pk)
                if len(ref_kinds) > 1:
                    raise ValueError(f"Whole-chain seeds cannot mix reference kinds: {sorted(ref_kinds)}")
            m_sha, seed_sha = bctx.clip.manifest_sha256, bctx.render_meta["seed_sha256"]
            if m_sha in seen_m or seed_sha in seen_seed or xyz_sha in seen_xyz:
                raise ValueError(f"Seed {idx} duplicates an earlier seed's manifest, seed_sha256, or truth xyz")
            seen_m.add(m_sha); seen_seed.add(seed_sha); seen_xyz.add(xyz_sha)
            prepared.append((idx, c, s_p, tr_p, man_p, bctx, t_sha))
        # Pass 2: open tool & baseline files, verify manifest/guard, and score against prebuilt contexts.
        for idx, c, s_p, tr_p, man_p, bctx, t_sha in prepared:
            t_stages, b_stages = _detect_stage_files(resolve_local_path(c["tool_input"], sp)), _detect_stage_files(resolve_local_path(c["baseline_input"], sp))
            t_loaded, t_metas = _load_stages(t_stages)
            b_loaded, b_metas = _load_stages(b_stages)
            t_method = _verify_tool_metas(t_metas, bctx.clip.manifest_sha256)
            if _verify_tool_metas(b_metas, bctx.clip.manifest_sha256) != "baseline":
                raise ValueError(f"Seed {idx}: baseline_input must have method='baseline'")
            if "kinematics" not in t_loaded or "kinematics" not in b_loaded:
                raise ValueError(f"Seed {idx}: whole-chain requires kinematics.npz for tool and baseline")
            r_p, r_sha, extra_lbl = None, None, ""
            if not args.test:
                r_p = resolve_local_path(c["realism_record"], sp) if c.get("realism_record") else man_p.parent / "realism.json"
                gctx = authorize_accuracy(man_p, s_p, tr_p, r_p, t_metas)
                authorize_accuracy(man_p, s_p, tr_p, r_p, b_metas)
                r_sha, extra_lbl = gctx["realism_sha256"], str(gctx["realism"].get("label", ""))
                ref_labels.add(extra_lbl)
                if len(ref_labels) > 1:
                    raise ValueError(f"Whole-chain seeds cannot mix reference labels: {sorted(ref_labels)}")
            seed_out = Path(f"{stem}_seed{idx}.json")
            payload, _, _, _ = _score_known_answer(bctx, t_stages, t_loaded, s_p, tr_p, man_p, t_sha, report_kind=report_kind,
                                                   realism_path=r_p, realism_sha=r_sha, method=t_method, extra_label=extra_lbl, out_path=seed_out)
            seed_payloads.append((seed_out, payload))
            b_force_err = None
            if "forces" in b_loaded:
                b_pay, _, _, _ = _score_known_answer(bctx, b_stages, b_loaded, s_p, tr_p, man_p, t_sha, report_kind=report_kind,
                                                     realism_path=r_p, realism_sha=r_sha, method="baseline", extra_label=extra_lbl)
                b_force_err = b_pay["metrics"].get("force_term_rmse_n")
            eval_cases.append({"ctx": bctx, "tool_kin": t_loaded["kinematics"][0], "base_kin": b_loaded["kinematics"][0],
                               "seed_score_path": str(seed_out), "tool_force_errors": payload["metrics"].get("force_term_rmse_n"),
                               "baseline_force_errors": b_force_err})
    except (OSError, KeyError, ValueError) as exc:
        return _refuse(args, str(exc), "just score --preview")
    summary = evaluate_whole_chain_seeds(eval_cases)
    for sp_out, pay in seed_payloads:
        _write_validated_json(sp_out, "score", pay)
    lbl_parts = ["[TEST MEASUREMENT — not accuracy]" if args.test else (next(iter(ref_labels), "") or "whole-chain accuracy")]
    if summary["report_only"]:
        lbl_parts.append("replay whole-chain report-only")
    sum_lbl = "; ".join(p for p in lbl_parts if p)
    _write_json(Path(f"{stem}_summary.json"), {"schema_version": "1.0", "report_kind": report_kind, **summary,
                                               "label": sum_lbl, "code_revision": _code_rev(), "created_utc": _utc_now()})
    mr = summary["mean_reduction"]
    print(f"CLIMB [whole chain]: mean_accel_reduction={(100.0 * mr) if mr is not None else 'unavailable'} %\nLABEL: {sum_lbl}")
    return 0 if summary["passed"] else 1


def _build_real_clip(setup_p: Path, man_p: Path) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    s_vals, s_prov = load_setup(setup_p, required=RUN_SHEET_REQUIRED)
    s_vals["_prov"] = s_prov
    s_vals["_ref_tracks_note"] = str(tomllib.loads(setup_p.read_text(encoding="utf-8")).get("data", {}).get("reference_tracks_path", {}).get("note") or "")
    man = validate_format("manifest", man_p)
    return build_clip_geometry(man, s_vals, manifest_sha256=manifest_identity(man, man_p), setup_sha256=setup_digest(setup_p)), man, s_vals


def run(args: argparse.Namespace) -> int:
    if (w_arg := getattr(args, "workers", None)) is not None:
        try:
            resolve_workers(w_arg)
        except ValueError as exc:
            return _refuse(args, str(exc), "just score --realism --preview")
    if args.realism:
        return _run_realism(args)
    if args.whole_chain_seeds:
        return _run_whole_chain(args)
    if not args.input:
        return _refuse(args, "--input is required.", "just score --preview")
    if not (inp_p := Path(args.input)).exists() or not (setup_p := Path(args.setup)).exists():
        return _refuse(args, f"Input or setup missing: {inp_p}, {setup_p}", "just score --preview")
    out, real_m = Path(args.out), (Path(args.real_manifest) if args.real_manifest else None)
    # Mode A: Real-example detect (--input spots.npz without --truth)
    if not args.truth:
        if (man_p := resolve_real_manifest(setup_p, real_m)) is None:
            return _refuse(args, "Cannot locate real manifest.json from --real-manifest or --setup.", "just score --real-manifest <path> --preview")
        try:
            clip, man, _ = _build_real_clip(setup_p, man_p)
            stages = _detect_stage_files(inp_p)
            if len(stages) != 1 or stages[0][0] != "detect":
                raise ValueError("--truth is required unless scoring spots.npz on real frames.")
            sp_arrs, sp_meta = _read_npz_stage("detect", stages[0][1])
            method = _verify_tool_metas([sp_meta], clip.manifest_sha256, " (pass --real-manifest <path>)")
            agg = aggregate_stage_results([score_real_spots(clip, sp_arrs)], report_kind="agreement")
            pay = _score_payload(report_kind="agreement", manifest=man, manifest_path=man_p, m_sha=clip.manifest_sha256,
                                 setup_path=setup_p, s_sha=clip.setup_sha256, input_path=inp_p, input_m_sha=sp_meta["manifest_sha256"],
                                 source_kind="real", truth_path="none", truth_sha=None, realism_path=None, realism_sha=None,
                                 comparison_basis="sweep", method=method, res=agg, out_path=out)
            return _publish_score_and_diag(out, pay, agg["diagnostics"], agg["climb_line"])
        except (OSError, ValueError) as exc:
            return _refuse(args, str(exc), "just score --preview")
    if not (truth_p := Path(args.truth)).exists():
        return _refuse(args, f"Truth/reference file missing: {truth_p}", "just score --preview")
    # Mode B: Real-frames agreement (--truth is reference_tracks.csv)
    if truth_p.suffix == ".csv":
        if (man_p := resolve_real_manifest(setup_p, real_m, truth_p)) is None:
            return _refuse(args, "Cannot locate real manifest.json from --real-manifest, --truth, or --setup.", "just score --real-manifest <path> --preview")
        try:
            validate_format("reference_tracks", truth_p)
            t_sha = file_sha256(truth_p)
            clip, man, s_vals = _build_real_clip(setup_p, man_p)
            b_score = load_verified_baseline_score(Path(args.baseline_score), man_p, setup=s_vals) if args.baseline_score else None
            cand_p = _first_existing((man_p.parent / "published_pair_force.json", REPO_PUBLISHED_CURVE))
            cand_c = json.loads(cand_p.read_text(encoding="utf-8")) if cand_p else None
            pub_curve = cand_c if (cand_c and published_curve_matches_setup(cand_c, s_vals)) else None
            with truth_p.open(encoding="utf-8") as fh:
                agr_ctx = build_agreement_context(clip, list(csv.DictReader(fh)), ref_sweep_offset=args.ref_sweep_offset,
                                                  baseline_score=b_score, published_curve=pub_curve)
            stages = dict(_detect_stage_files(inp_p))
            if (tr_entry := stages.get("link")) is None:
                raise ValueError("Real-frames agreement requires tracks.npz")
            tr_arrs, tr_meta = _read_npz_stage("link", tr_entry)
            f_arrs, f_meta = _read_npz_stage("forces", f_e) if (f_e := stages.get("forces")) else (None, None)
            method = _verify_tool_metas([tr_meta, *([f_meta] if f_meta else [])], clip.manifest_sha256, " (pass --real-manifest <path>)")
            diff_p = (out.parent / "differences.csv") if args.ref_sweep_offset is not None else None
            sr, diff_rows = score_agreement(agr_ctx, tr_arrs, tr_meta, forces=f_arrs, fit_meta=f_meta,
                                            differences_path_str=str(diff_p) if diff_p else None)
            agg = aggregate_stage_results([sr], report_kind="agreement")
            if diff_p is not None:
                _write_differences_csv(diff_p, clip.manifest_sha256, diff_rows)
            pay = _score_payload(report_kind="agreement", manifest=man, manifest_path=man_p, m_sha=clip.manifest_sha256,
                                 setup_path=setup_p, s_sha=clip.setup_sha256, input_path=inp_p, input_m_sha=tr_meta["manifest_sha256"],
                                 source_kind="real", truth_path=str(truth_p), truth_sha=t_sha, realism_path=None,
                                 realism_sha=None, comparison_basis="sweep", method=method, res=agg, out_path=out)
            return _publish_score_and_diag(out, pay, agg["diagnostics"], agg["climb_line"])
        except (OSError, ValueError) as exc:
            return _refuse(args, str(exc), "just score --real-manifest <path> --preview")
    # Mode C: Known-answer scoring (--test or guarded plain accuracy)
    if (man_p := resolve_rendered_manifest(setup_p, truth_p)) is None:
        return _refuse(args, "Cannot locate rendered manifest.json from --truth or --setup.", "just score --preview")
    try:
        bctx, t_sha, _ = _build_known_context(setup_p, truth_p, man_p)
        stages = _detect_stage_files(inp_p)
        loaded, stage_metas = _load_stages(stages)
        if args.test:
            method, r_p, r_sha, report_kind, extra_lbl = _verify_tool_metas(stage_metas, bctx.clip.manifest_sha256), None, None, "test", ""
        else:
            r_p = Path(args.realism_record) if args.realism_record else (man_p.parent / "realism.json")
            gctx = authorize_accuracy(man_p, setup_p, truth_p, r_p, stage_metas)
            r_sha, method, report_kind, extra_lbl = gctx["realism_sha256"], gctx["method"], "accuracy", str(gctx["realism"].get("label", ""))
        pay, diag, climb, _ = _score_known_answer(bctx, stages, loaded, setup_p, truth_p, man_p, t_sha, report_kind=report_kind,
                                                  realism_path=r_p, realism_sha=r_sha, method=method, extra_label=extra_lbl, out_path=out)
        return _publish_score_and_diag(out, pay, diag, climb)
    except (OSError, ValueError) as exc:
        return _refuse(args, str(exc), f"just score --test --setup {setup_p} --input {inp_p} --truth {truth_p} --out {out}")
