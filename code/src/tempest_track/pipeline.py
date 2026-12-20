"""`just track` from a camera stack to forces: the existing stages run in order, ours or the baseline's."""
from __future__ import annotations

import argparse, importlib, json
from pathlib import Path
from typing import Any

from tempest_track.contracts import (file_sha256, load_setup, load_tracker_settings, resolve_data_path,
                                     resolve_local_path, tracker_settings_path, validate_format)

TOOL = (("detect", "spots.npz"), ("depth", "positions.npz"), ("link", "tracks.npz"),
        ("kinematics", "kinematics.npz"), ("forces", "forces.npz"))
BASELINE = (("baseline", "tracks.npz"), *TOOL[3:])


def _bundle_manifest(args: argparse.Namespace) -> str | None:
    """The manifest.json beside the archive when it is that archive's own (a rendered bundle), as the baseline
    reads it: `ingest` would stamp another time origin and the bundle's truth could not score the result."""
    sp = Path(args.setup); data = load_setup(sp)[0]["data"]
    aa = getattr(args, "input", None) or data["archive_path"]
    arch = next((p for p in (Path(aa), resolve_local_path(aa, sp), resolve_data_path(aa)) if p.is_file()), None)
    sib = arch.parent / "manifest.json" if arch else None
    return str(sib) if (sib and sib.is_file() and data["camera_file_format"] == "zip_sweep_npz" and validate_format(
        "manifest", sib)["source"]["files"][0]["sha256"] == file_sha256(arch)) else None  # type: ignore[arg-type]


def plan(args: argparse.Namespace) -> tuple[str, list[tuple[str, str | None, str]]]:
    """(method, [(stage, its --input, the file it writes)]), the same for the preview and the run. The method
    is --method, else chain.default_method of the tracker file beside the setup; baseline options need it."""
    out, inp, tp = Path(args.out), getattr(args, "input", None), tracker_settings_path(Path(args.setup))
    method = getattr(args, "method", None) or str(
        load_tracker_settings(tp, allow_empty=True, require_source_manifest=False)["chain"]["default_method"])
    if method not in ("tool", "baseline"):
        raise ValueError(f"chain.default_method in {tp} is {method!r}; expected 'tool' or 'baseline'")
    opts = [o for o in ("baseline_tracker", "baseline_spiff_cdf", "baseline_sample_sweeps")
            if getattr(args, o, None) is not None]
    if method == "tool" and opts:
        raise ValueError(f"--{opts[0].replace('_', '-')} belongs to the baseline chain, but the chain chosen here is "
                         f"'tool' (--method, else chain.default_method of {tp}); add --method baseline")
    if "baseline_sample_sweeps" in opts: return method, [("baseline", inp, "")]  # timing sample: no file
    steps: list[tuple[str, str | None, str]] = []
    if method == "tool" and not (inp and Path(inp).name == "manifest.json") and not (inp := _bundle_manifest(args)):
        inp = getattr(args, "input", None)  # an archive with no manifest of its own: ingest it first
        steps, inp = [("ingest", inp, "manifest.json")], str(out / "manifest.json")
    for stage, name in (TOOL if method == "tool" else BASELINE):
        steps.append((stage, inp, name)); inp = str(out / name)
    return method, steps


def preview_outputs(args: argparse.Namespace) -> str:
    try:
        method, steps = plan(args)
    except (OSError, ValueError, KeyError) as exc:
        return f"(refused: {exc})"
    if steps[-1][2] == "": return "method=baseline timing sample of the baseline tracker only: no outputs"
    return (f"method={method} stages={'>'.join(s for s, _, _ in steps)} "
            f"outputs=[{', '.join(str(Path(args.out) / n) for _, _, n in steps)}, chain_summary.json]")


def run(args: argparse.Namespace) -> int:
    nxt = f"just track --setup {args.setup} --preview"
    out, done, sample = Path(args.out), [], getattr(args, "baseline_sample_sweeps", None) is not None
    try:
        if not sample:  # a refused rerun must not leave the earlier summary; the timing sample writes nothing
            (out / "chain_summary.json").unlink(missing_ok=True)
        method, steps = plan(args)
        planar = not sample and bool(load_setup(Path(args.setup))[0]["benchmark"]["planar_only"])
    except (OSError, ValueError, KeyError) as exc:
        print(f"REFUSED [track]: {exc}\nNext: {nxt}"); return 2
    if steps[-1][2] == "": return int(importlib.import_module("tempest_track.baseline").run(args))
    for stage, inp, name in steps:
        a = argparse.Namespace(**{**vars(args), "method": method, "input": inp, "out": str(out),
                                  "only": None if stage == "baseline" else stage,
                                  "workers": getattr(args, "workers", None)})
        if (rc := int(importlib.import_module(f"tempest_track.{stage}").run(a))) != 0:
            print(f"REFUSED [track]: stage '{stage}' stopped the {method} chain (exit {rc}); done before it: "
                  f"{[d['stage'] for d in done]}; no chain_summary.json written.\nNext: {nxt}")
            return 2
        done.append({"stage": stage, "file": str(out / name)})
    summary: dict[str, Any] = {
        "method": method, "setup": str(args.setup), "input": getattr(args, "input", None), "stages": done,
        "unavailable_by_design": ([{"what": w, "reason": "benchmark.planar_only is true in the setup"}
                                   for w in ("depth (z)", "forces")] if planar else [])}
    (out / "chain_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"TRACK ok method={method} stages={'>'.join(d['stage'] for d in done)} out={out / 'chain_summary.json'}")
    return 0
