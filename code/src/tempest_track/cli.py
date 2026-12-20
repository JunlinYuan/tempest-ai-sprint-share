"""Command-line entry point for tempest-track (mirrored 1:1 by justfile)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

OWNERS: dict[str, tuple[str, str]] = {
    "ingest": ("Real frames", "manifest.json, frame_times.npy (when archive has timestamps)"),
    "calibrate": ("Real frames", "calibrated <name>.toml + <name>.tracker.toml"),
    "simulate": ("Truth chain", "truth_traj.npz"),
    "render": (
        "Truth chain",
        "frames.zip, manifest.json, meta.json, setup.toml, <out>_truth.npz",
    ),
    "score": ("Scorer", "score.json / realism.json"),
    "benchmark": ("Benchmark sets", "public/<set>/set_manifest.json + dev/frozen bundles"),
    "baseline": ("Baseline", "manifest.json, spots.npz, positions.npz, tracks.npz"),
    "detect": ("Detect", "spots.npz"),
    "depth": ("Depth", "positions.npz"),
    "link": ("Link", "tracks.npz"),
    "kinematics": ("Kinematics and forces", "kinematics.npz"),
    "forces": ("Kinematics and forces", "forces.npz"),
    "pipeline": ("Whole chain", "manifest.json -> forces.npz, chain_summary.json"),
    "tune": ("Whole chain", "tuned <name>.tracker.toml + tune_summary.json"),
}
TRACK_STAGES = ("ingest", "detect", "depth", "link", "kinematics", "forces", "baseline")
TOP_ONLY_MODULES = ("calibrate", "simulate", "render", "score")
TRACK_MODULES = ("ingest", "calibrate", "detect", "depth", "link", "kinematics", "forces", "baseline",
                 "simulate", "render", "score")


def _load_optional(target: str) -> ModuleType | None:
    try:
        return importlib.import_module(f"tempest_track.{target}")
    except ModuleNotFoundError as exc:
        if exc.name == f"tempest_track.{target}":
            return None
        raise


def _detect_track_target(argv: list[str]) -> str | None:
    if not argv or argv[0] != "track" or any(a in ("-h", "--help") for a in argv):
        return None
    only = method = None
    for idx, tok in enumerate(argv[1:], start=1):
        if tok == "--only" and idx + 1 < len(argv):
            only = argv[idx + 1]
        elif tok.startswith("--only="):
            only = tok.split("=", 1)[1]
        elif tok == "--method" and idx + 1 < len(argv):
            method = argv[idx + 1]
        elif tok.startswith("--method="):
            method = tok.split("=", 1)[1]
    if only and method == "baseline":
        return None
    return only if only in TRACK_STAGES else "pipeline"


def _route_top_only(argv: list[str]) -> list[str]:
    if not argv or argv[0] != "track":
        return argv
    only_mod, out = None, []
    idx = 1
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--only" and idx + 1 < len(argv):
            only_mod = argv[idx + 1]
            idx += 2
            continue
        if tok.startswith("--only="):
            only_mod = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok == "--method" and idx + 1 < len(argv) and argv[idx + 1] == "baseline":
            return argv
        if tok == "--method=baseline":
            return argv
        out.append(tok)
        idx += 1
    return [only_mod, *out] if only_mod in TOP_ONLY_MODULES else argv


def build_parser(*, active_track_target: str | None = None) -> argparse.ArgumentParser:
    fmt = lambda prog: argparse.HelpFormatter(prog, width=80)
    ap = argparse.ArgumentParser(
        prog="tempest-track", description="TEMPEST Sprint 1 tracking and benchmark CLI.",
        formatter_class=fmt,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    def add_cmd(
        name: str, desc: str, *, setup: bool = False, hook: str | None = None
    ) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=desc, description=desc, formatter_class=fmt)
        p.add_argument("--preview", action="store_true", help="Print action without writing.")
        if setup:
            p.add_argument("--setup", default="setups/template.toml", help="Experiment setup TOML.")
        if hook and (mod := _load_optional(hook)) and callable(getattr(mod, "add_arguments", None)):
            mod.add_arguments(p)
        return p

    p = add_cmd("calibrate", "Measure setup values and first tracker settings.", setup=True, hook="calibrate")
    p.add_argument("--manifest", help="Optional ingest manifest.json path.")
    p.add_argument("--out", help="Output calibrated setup TOML path.")

    p = add_cmd("tune", "Tune tracker settings (<name>.tracker.toml) on dev sets.", setup=True, hook="tune")
    p.add_argument("--dev-dir", help="Development datasets directory.")
    p.add_argument("--out", help="Output directory for the tuned tracker file and tune_summary.json.")

    p = add_cmd("simulate", "Simulate true trajectories with saved forces.", setup=True, hook="simulate")
    p.add_argument("--match", action="store_true", help="Match calibrated motion values.")
    p.add_argument("--motion-setup", help="Calibrated setup TOML with motion values for --match.")
    p.add_argument("--out", default=".cache/truth_traj.npz", help="Output truth_traj.npz path.")
    p.add_argument("--seed", type=int, default=101, help="Random seed.")

    p = add_cmd(
        "render",
        "Render truth_traj.npz into frames.zip, manifest.json, meta.json, setup.toml, and <out>_truth.npz.",
        setup=True,
        hook="render",
    )
    p.add_argument("--traj", default=".cache/truth_traj.npz", help="Input truth_traj.npz path.")
    p.add_argument("--out", default=".cache/render_out", help="Output bundle directory.")
    p.add_argument("--seed", type=int, default=101, help="Random seed.")
    p.add_argument("--stride", type=int, default=1, help="Trajectory snapshot stride.")

    p = add_cmd("track", "Run the chain to forces (ours or --method baseline), or one stage (--only).", setup=True)
    p.add_argument("--input", help="Input archive/manifest or upstream stage file.")
    p.add_argument("--out", default=".cache/track_out", help="Output directory for stage files.")
    p.add_argument("--only", choices=TRACK_MODULES, help="Run one stage on its upstream file.")
    p.add_argument("--method", choices=("tool", "baseline"),
                   help="Chain to run (default: chain.default_method of the tracker settings file).")
    p.add_argument("--workers", type=int, default=None,
                   help="Worker processes for parallel stages (default: allocated cores; 1 = serial).")
    tgts = (active_track_target,) if active_track_target not in (None, "pipeline") else ("pipeline", *TRACK_STAGES)
    for tgt in tgts:
        if (mod := _load_optional(tgt)) and callable(getattr(mod, "add_arguments", None)):
            mod.add_arguments(p.add_argument_group(f"{tgt} options"))

    p = add_cmd("score", "Score tool outputs (default, --realism, or --test).", setup=True, hook="score")
    p.add_argument("--input", help="Tool output directory or single-stage file.")
    p.add_argument("--truth", help="Hidden truth.npz or lab reference tracks CSV.")
    p.add_argument("--realism", action="store_true", help="Run realism checks and write realism.json.")
    p.add_argument("--test", action="store_true", help="Measure test errors without realism record.")
    p.add_argument("--realism-record", help="Path to passed realism.json for accuracy/tuning.")
    p.add_argument("--out", default=".cache/score.json", help="Output JSON path.")

    add_cmd("benchmark", "Build and package Part 1 replay or Part 2 simulation benchmark sets.", setup=True, hook="benchmark")

    return ap


def _preview_cmd(args: argparse.Namespace) -> str:
    parts = ["just", args.command]
    if args.command == "track":
        parts += ["--only", args.only] if args.only else (
            ["--method", "baseline"] if args.method == "baseline" else []
        )
    elif args.command == "score":
        parts += ["--realism"] if args.realism else (["--test"] if args.test else [])
    elif args.command == "simulate" and args.match:
        parts.append("--match")
    return " ".join([*parts, "--preview"])


def _resolve_target(args: argparse.Namespace) -> tuple[str | None, str | None, str]:
    cmd = args.command
    if cmd == "track":
        if args.only and args.method == "baseline":
            return (None, "Cannot combine --only with --method baseline.",
                    "just track --method baseline --preview")
        tgt = args.only or "pipeline"
        if args.only and args.method is None:  # one stage of ours; the pipeline reads its default itself
            args.method = "tool"
        return tgt, None, _preview_cmd(args)
    if cmd == "score" and args.realism and args.test:
        return None, "Cannot combine --realism with --test.", "just score --realism --preview"
    return cmd, None, _preview_cmd(args)


def _refuse(args: argparse.Namespace, target: str, reason: str, next_cmd: str) -> int:
    owner = OWNERS.get(target, ("unassigned", ""))[0]
    print(f"REFUSED [{args.command}]: {reason}\nNext: {next_cmd}")
    if args.command == "score" and not args.preview:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": "1.0", "status": "refused", "command": args.command,
            "owner_thread": owner, "reason": reason, "next_command": next_cmd,
        }
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 2


def main(argv: list[str] | None = None) -> int:
    raw = _route_top_only(list(sys.argv[1:] if argv is None else argv))
    args = build_parser(active_track_target=_detect_track_target(raw)).parse_args(raw)
    target, err, next_cmd = _resolve_target(args)
    if err or target is None:
        return _refuse(args, args.command, err or "Invalid arguments.", next_cmd)
    owner, outputs = OWNERS[target]
    mod = _load_optional(target)
    if args.preview:
        status = "built" if mod else f"not built yet ({owner})"
        if mod and callable(getattr(mod, "preview_outputs", None)):
            outputs = str(mod.preview_outputs(args))
        opts = {
            k: v for k, v in vars(args).items()
            if k not in ("command", "preview") and v not in (None, False)
        }
        print(f"PREVIEW [{args.command} -> tempest_track.{target}] status={status}\n"
              f"  args={opts} outputs={outputs}")
        return 0
    if mod is None:
        msg = f"Module 'tempest_track.{target}' is not built yet; owned by {owner}."
        return _refuse(args, target, msg, next_cmd)
    return int(mod.run(args))
