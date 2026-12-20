"""`just tune`: tune the tunable tracker settings on development cases. Every score is a tuning result."""
from __future__ import annotations

import argparse, copy, inspect, json, math, shutil, subprocess, sys, tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import tomli_w

from tempest_track._workers import resolve_workers
from tempest_track.contracts import tracker_settings_path
from tempest_track.pipeline import BASELINE, TOOL

# (section, setting, first stage of our chain to run again). Every candidate is run and scored to the end of
# the chain and ordered by the acceleration error there (the kinematics climb metric).
TUNABLE = (("detect", "threshold_counts", "detect"), ("detect", "diameter_px", "detect"),
           ("detect", "minmass", "detect"), ("link", "search_radius_mm", "link"),
           ("link", "memory_sweeps", "link"), ("kinematics", "smoothing_window_s", "kinematics"),
           ("kinematics", "averaging_window_s", "forces"))
SHARED = ("memory_sweeps", "smoothing_window_s", "averaging_window_s")  # the baseline chain reads these too
LABEL = "tuning result: test measurements on development cases, never accuracy"
RULE = ("no met row lost on any case (our chain; the baseline chain too for the settings it reads), then fewer "
        "rows of ours not met, then the acceleration error over its spread at the end of the chain (mean over cases)")
Case = tuple[str, Path, Path]  # name, bundle folder (manifest.json, setup.toml), truth file


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--jobs", type=int, default=1, help="Candidate chains run at the same time.")
    parser.add_argument("--workers", type=int, default=None,
                        help="Worker processes per parallel stage (default: allocated cores; 1 = serial).")


def find_cases(dev_dir: str | None) -> list[Case]:
    """Every rendered development bundle under dev_dir: <name>/ with manifest.json, setup.toml and a meta.json
    whose release_tier is 'dev' (a frozen set is never read), and <name>_truth.npz beside it. A case that a
    benchmark set's index (set_manifest.json, in or above dev_dir) names in held_back_dev_cases is left out
    here, before any of its files is opened: neither the preview nor a trial sees it."""
    root, out, held = Path(dev_dir or ""), [], set()
    rr = root.resolve()
    for sm in [*rr.glob("**/set_manifest.json"), *(p / "set_manifest.json" for p in rr.parents)] if dev_dir else []:
        idx = json.loads(sm.read_text(encoding="utf-8")) if sm.is_file() else {}
        held |= {(sm.parent / c["bundle_rel_path"]).resolve() for c in idx.get("dev_cases", [])
                 if c["case_id"] in idx.get("held_back_dev_cases", [])}
    for t in sorted(root.glob("**/*_truth.npz")) if dev_dir and root.is_dir() else []:
        b = t.with_name(t.name[:-len("_truth.npz")]); meta = b / "meta.json"
        if (b.resolve() not in held and (b / "manifest.json").is_file() and (b / "setup.toml").is_file()
                and meta.is_file()
                and json.loads(meta.read_text(encoding="utf-8")).get("release_tier") == "dev"):
            out.append(("_".join(b.relative_to(root).parts), b, t))
    return out


def candidates(key: str, v: Any) -> list[Any]:
    if key == "diameter_px": return [d for d in (int(v) - 2, int(v) + 2) if d >= 3]  # odd, at least 3
    if key == "memory_sweeps": return [m for m in range(1, 6) if m != int(v)]
    return [round(float(v) * f, 6) for f in (0.5, 0.71, 1.41, 2.0)]


def _cli(*a: Any) -> int:
    return subprocess.run([sys.executable, "-m", "tempest_track", *map(str, a)], capture_output=True).returncode


def trial(d: Path, case: Case, trk: dict[str, Any], start: int, src: Path | None,
          chain: tuple[tuple[str, str], ...] = TOOL, workers: int | None = None) -> dict[str, Any] | None:
    """One case, one tracker file, one chain (ours or the baseline's): its stages from `start` to forces,
    scored. None: a stage or the scorer refused."""
    _, bundle, truth = case; d.mkdir(parents=True, exist_ok=True); sp = d / "setup.toml"
    sp.write_bytes((bundle / "setup.toml").read_bytes()); t = copy.deepcopy(trk)
    t["chain"]["source_manifest_sha256"]["value"] = tomllib.loads(sp.read_text(encoding="utf-8"))[
        "data"]["source_manifest_sha256"]["value"]
    tracker_settings_path(sp).write_text(tomli_w.dumps(t), encoding="utf-8")
    up = [fn for _, fn in chain[:start]] + (["spots.npz", "positions.npz"] if chain is BASELINE and start else [])
    for fn in up: shutil.copy2(src / fn, d / fn)  # type: ignore[operator]  # same depth: stored paths hold
    inp = bundle / "manifest.json" if start == 0 else d / chain[start - 1][1]
    w_arg = ["--workers", str(workers)] if workers is not None else []
    for stage, fn in chain[start:]:
        if _cli("track", "--only", stage, "--setup", sp, "--input", inp, "--out", d, *w_arg) != 0: return None
        inp = d / fn
    if _cli("score", "--test", "--setup", sp, "--input", d, "--truth", truth, "--out", d / "score.json") > 1:
        return None
    dg = json.loads((d / "score_diagnostics.json").read_text(encoding="utf-8"))["stage_results"]
    return {"met": {f"{s}.{r}": c["state"] == "passed" for s, v in dg.items()
                    for r, c in v["diagnostics"]["comparisons"].items()},
            "climb": {s: v["climb_value"] for s, v in dg.items()}}


def order_key(res: list[Any], cur: list[Any]) -> tuple[int, float] | None:
    """None: rejected (a refusal, or a row of ours or of the baseline that was met is not met now).
    Else (rows of ours not met, mean acceleration error over its spread at the end of our chain)."""
    if any(r is None or r["base_met"] is None for r in res) or any(
            m and not r[g].get(k, False) for r, c in zip(res, cur) for g in ("met", "base_met")
            for k, m in c[g].items()): return None
    cl = [r["climb"].get("kinematics") for r in res]
    return (sum(not m for r in res for m in r["met"].values()),
            math.inf if any(c is None for c in cl) else sum(cl) / len(cl))


def preview_outputs(args: argparse.Namespace) -> str:
    out = Path(args.out or ".cache/tune_out")
    return (f"cases={[c[0] for c in find_cases(args.dev_dir)]} settings={[f'{s}.{k}' for s, k, _ in TUNABLE]} "
            f"outputs=[{out / (Path(args.setup).stem + '.tracker.toml')}, {out / 'tune_summary.json'}]")


def run(args: argparse.Namespace) -> int:
    sp, out, cases = Path(args.setup), Path(args.out or ".cache/tune_out"), find_cases(args.dev_dir)
    tp, names, tuned = tracker_settings_path(sp), [s for s, _ in TOOL], out / (sp.stem + ".tracker.toml")
    if not cases or not tp.is_file() or tuned.resolve() == tp.resolve():
        print(f"REFUSED [tune]: no development case under --dev-dir {args.dev_dir!r}, or no tracker file {tp}, or "
              f"--out is the setup's own folder (the tracker file read would be overwritten).\n"
              f"Next: just tune --setup {sp} --dev-dir <folder of dev bundles> --out <new folder> --preview")
        return 2
    jobs = max(1, int(args.jobs))
    try:
        per_job = max(1, resolve_workers(None) // jobs)
        req_w = getattr(args, "workers", None)
        workers = per_job if req_w is None else min(resolve_workers(req_w), per_job)
    except ValueError as exc:
        print(f"REFUSED [tune]: {exc}\nNext: just tune --setup {sp} --preview")
        return 2
    trk, log, pass_w = tomllib.loads(tp.read_text(encoding="utf-8")), [], "workers" in inspect.signature(trial).parameters
    with ThreadPoolExecutor(jobs) as ex:
        def chains(tag: str, t: dict[str, Any], start: int, srcs: list[Path] | None,
                   chain: tuple[tuple[str, str], ...] = TOOL) -> tuple[list[Path], list[Any]]:
            ds = [out / "work" / c[0] / tag for c in cases]
            kw = {"workers": workers} if pass_w else {}
            return ds, [ex.submit(trial, d, c, t, start, srcs[i] if srcs else None, chain, **kw)
                        for i, (d, c) in enumerate(zip(ds, cases))]
        (dirs, futs), (bdirs, bfuts) = chains("start", trk, 0, None), chains("start_baseline", trk, 0, None, BASELINE)
        cur, base = [f.result() for f in futs], [f.result() for f in bfuts]
        if any(r is None for r in cur + base):
            print(f"REFUSED [tune]: the starting settings do not run to a score on every case for both chains "
                  f"(see {out / 'work'}).\nNext: just track --setup {sp} --preview"); return 2
        for r, b in zip(cur, base): r["base_met"] = b["met"]
        for sec, key, stage in TUNABLE:
            v0, start = trk[sec][key]["value"], names.index(stage); runs = []
            for v in candidates(key, v0):  # the baseline's tracks never change: its chain runs again from kinematics
                t = copy.deepcopy(trk); t[sec][key]["value"] = v
                bf = chains(f"{key}_{v}_baseline", t, 1, bdirs, BASELINE)[1] if key in SHARED else None
                runs.append((v, t, *chains(f"{key}_{v}", t, start, dirs), bf))
            k0 = order_key(cur, cur); best, tried = (k0, v0, trk, dirs, cur), []
            for v, t, ds, futs, bf in runs:
                res = [f.result() for f in futs]
                for r, c, b in zip(res, cur, bf or [None] * len(res)):
                    if r is not None: r["base_met"] = (b.result() or {}).get("met") if b else c["base_met"]
                k = order_key(res, cur)
                tried.append({"value": v, "rejected": k is None, "rows_not_met": k and k[0],
                              "accel_error": k and (None if math.isinf(k[1]) else k[1]), "taken": False})
                if k is not None and k < best[0]: best = (k, v, t, ds, res)  # type: ignore[operator]
            if best[1] != v0:
                trk, dirs, cur = best[2], best[3], best[4]
                trk[sec][key]["tuned"] = True; next(x for x in tried if x["value"] == best[1])["taken"] = True
            log.append({"setting": f"{sec}.{key}", "start": v0, "chosen": best[1], "baseline_chain_scored": key in SHARED,
                        "start_rows_not_met": k0[0], "start_accel_error": None if math.isinf(k0[1]) else k0[1],  # type: ignore
                        "candidates": tried})
    out.mkdir(parents=True, exist_ok=True)
    tuned.write_text(tomli_w.dumps(trk), encoding="utf-8")
    final = {c[0]: {"rows_not_met": sorted(k for k, m in r["met"].items() if not m), "climb": r["climb"],
                    "baseline_rows_not_met": sorted(k for k, m in r["base_met"].items() if not m)}
             for c, r in zip(cases, cur)}
    (out / "tune_summary.json").write_text(json.dumps(
        {"report_kind": "tuning", "label": LABEL, "setup": str(sp), "cases": [c[0] for c in cases], "rule": RULE,
         "settings": log, "final": final, "tracker": str(tuned)}, indent=2) + "\n", encoding="utf-8")
    print(f"TUNE ok [{LABEL}] changed={[x['setting'] for x in log if x['chosen'] != x['start']]} out={tuned}")
    return 0
