"""TrackPy + SPIFF baseline tracker behind frozen manifest/spots/positions/tracks formats."""
from __future__ import annotations
import argparse, json, math, os, shutil, tempfile, time, warnings
from concurrent.futures import ProcessPoolExecutor; from pathlib import Path; from typing import Any, Iterable
import numpy as np, pandas as pd, trackpy as tp; from tempest_track import ingest
from tempest_track.contracts import (RUN_SHEET_REQUIRED, apply_grey_map, file_sha256, invert_grey_map,
    load_setup, load_tracker_settings, manifest_identity, map_raw_frame, pixels_to_meters, resolve_data_path,
    rebase_manifest_path, resolve_local_path, tracker_settings_path, validate_format)
tp.quiet(); warnings.filterwarnings("ignore", module=r"trackpy\.")
BASELINE_PARAM_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("trackpy_params.diameter_xy", "odd>=3", "px", "required", "2D/3D lateral TrackPy diameter"),
    ("trackpy_params.diameter_z", "odd>=3", "sl", "req if N_fwd>1", "3D axial TrackPy diameter"),
    ("trackpy_params.minmass_2d", "num>=0", "counts", "required", "2D linear-count minmass"),
    ("trackpy_params.minmass_3d", "num>=0", "counts", "required", "3D linear-count minmass"),
    ("trackpy_params.search_range_mm", "num>0", "mm", "required", "Max sweep-to-sweep link distance"),
    ("trackpy_params.memory_sweeps", "int>=0", "sweeps", "required", "Max missed sweeps bridged"),
    ("trackpy_params.separation_xy", "num>0", "px", "optional (d+1)", "Min lateral feature separation"),
    ("trackpy_params.separation_z", "num>0", "sl", "optional (d+1)", "Min axial feature separation"),
    ("trackpy_params.noise_size", "num>=0", "px", "optional (1)", "Gaussian bandpass smoothing size"),
    ("trackpy_params.smoothing_size", "odd>=3", "px", "optional (d)", "Background boxcar size"),
    ("trackpy_params.percentile", "pct", "%", "optional (64)", "Peak brightness percentile cut"),
    ("trackpy_params.threshold", "num>=0", "counts", "optional (None)", "Min bandpass pixel threshold"),
    ("trackpy_params.preprocess", "bool", "—", "optional (true)", "Enable TrackPy bandpass filter"),
    ("trackpy_params.max_iterations", "int>=1", "—", "optional (10)", "Max centroid refine iterations"),
    ("trackpy_params.topn", "int>=1", "—", "optional (None)", "Keep top N spots per frame/sweep"),
    ("spiff_params.enabled", "bool", "—", "required", "Apply empirical-CDF SPIFF flattening"),
    ("spiff_params.axes", "axes", "—", "req if enabled", "Axes to flatten (z skipped planar)"),
    ("spiff_params.n_bins", "int>=2", "bins", "optional (64)", "SPIFF CDF histogram bin count"),
    ("spiff_params.min_samples", "int>=1", "spots", "optional (500)", "Min unsaturated spots to fit CDF"),
    ("spiff_params.cdf_path", "str", "—", "optional (None)", "Frozen SPIFF CDF .npz path"),
    ("spiff_params.cdf_sha256", "sha64", "—", "req if cdf_path", "SHA-256 of frozen SPIFF CDF"),
)
_F, _I64, _B = float, np.int64, np.bool_
_pack = lambda rows, dt: {k: np.asarray([rw[j] for rw in rows], t) for j, (k, t) in enumerate(dt.items())}
_SP_DT = dict(frame=_I64, t_s=_F, x_px=_F, y_px=_F, brightness=_F, peak=_F, size_px=_F, saturated=_B)
_PT_DT = dict(sweep=_I64, t_s=_F, x_px=_F, y_px=_F, z_sl=_F, brightness=_F, n_slices=_I64, saturated=_B)
_TR_DT = dict(frame=_I64, t_s=_F, x_px=_F, y_px=_F, z_sl=_F, track_id=_I64, brightness=_F)
_I = lambda v: isinstance(v, int) and not isinstance(v, bool)
_N = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
_PRED = {"odd>=3": lambda v: _I(v) and v >= 3 and v % 2 == 1, "num>=0": lambda v: _N(v) and v >= 0,
    "num>0": lambda v: _N(v) and v > 0, "int>=0": lambda v: _I(v) and v >= 0,
    "int>=1": lambda v: _I(v) and v >= 1, "int>=2": lambda v: _I(v) and v >= 2,
    "pct": lambda v: _N(v) and 0 <= v < 100, "bool": lambda v: isinstance(v, bool),
    "str": lambda v: isinstance(v, str) and bool(v.strip()),
    "sha64": lambda v: isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v),
    "axes": lambda v: isinstance(v, list) and bool(v) and len(set(v)) == len(v) and set(v) <= set("xyz")}
def _chk(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _win(r: Any, d: int, h: int, w: int) -> tuple[slice, slice]:
    x, y = int(round(float(r.x))), int(round(float(r.y)))
    return slice(max(0, y - d), min(h, y + d + 1)), slice(max(0, x - d), min(w, x + d + 1))
def validate_baseline_params(tracker: dict[str, Any], *, n_fwd: int) -> tuple[dict[str, Any], dict[str, Any]]:
    base = tracker.get("baseline") or {}; tpp, spp = base.get("trackpy_params"), base.get("spiff_params")
    _chk(isinstance(tpp, dict) and isinstance(spp, dict), "[baseline] needs trackpy_params & spiff_params.")
    by_s = {"trackpy_params": tpp, "spiff_params": spp}
    for s, d in by_s.items():
        bad = set(d) - {f.split(".", 1)[1] for f, *_ in BASELINE_PARAM_SPECS if f.startswith(f"{s}.")}
        _chk(not bad, f"Unknown {s} keys: {sorted(bad)}")
    for fq, kind, _, req, _ in BASELINE_PARAM_SPECS:
        s, k = fq.split(".", 1); d = by_s[s]
        if (req == "required" or (req == "req if N_fwd>1" and n_fwd > 1) or (req == "req if enabled" and
                d.get("enabled") is True) or (req == "req if cdf_path" and "cdf_path" in d)):
            _chk(k in d, f"{fq} is required.")
        if k in d and not (fq == "spiff_params.axes" and not d.get("enabled") and d[k] == []):
            _chk(_PRED[kind](d[k]), f"{fq} invalid for {kind}: {d[k]!r}")
    return dict(tpp), dict(enabled=spp["enabled"], axes=list(spp.get("axes", [])),
        n_bins=int(spp.get("n_bins", 64)), min_samples=int(spp.get("min_samples", 500)),
        cdf_path=spp.get("cdf_path"), cdf_sha256=spp.get("cdf_sha256"))
def apply_spiff(coords: np.ndarray, *, n_bins: int, min_samples: int, cdf: np.ndarray | None = None,
                eligible_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    if (x := np.asarray(coords, float)).size == 0: return x.copy(), cdf
    k = np.floor(x + 0.5); u = np.clip(x - k, -0.5, 0.5)
    if cdf is not None:
        cy = np.asarray(cdf, float); _chk(cy.ndim == 1 and cy.size >= 3, "bad spiff cdf.")
        return np.where(np.isfinite(x), k + np.interp(u, np.linspace(-0.5, 0.5, cy.size), cy), np.nan), cy
    m = np.isfinite(x) if eligible_mask is None else (np.isfinite(x) & np.asarray(eligible_mask, bool))
    if (u_ok := u[m]).size < min_samples: return x.copy(), None
    edges = np.linspace(-0.5, 0.5, n_bins + 1)
    cnts, _ = np.histogram(np.clip(u_ok, -0.5, 0.5 - 1e-12), bins=edges)
    cy = np.concatenate(([0.0], np.cumsum(cnts, dtype=float) / u_ok.size)) - 0.5; cy[0], cy[-1] = -0.5, 0.5
    return np.where(np.isfinite(x), k + np.interp(u, edges, cy), np.nan), cy
def _sat_code(s: dict[str, Any]) -> int:
    c, sl = s["camera"], s["optics"].get("saturation_level"); fs = float((1 << int(c["bit_depth"])) - 1)
    return int(round(fs)) if sl in (None, "") or float(sl) >= fs else int(apply_grey_map(float(sl),
        c.get("grey_codes") or [], c.get("grey_linear_levels") or [], full_scale=fs, dtype=np.int64))
def _prep_frame(raw: np.ndarray, sl: int, s: dict[str, Any]) -> np.ndarray:
    c, bg = s["camera"], s["optics"].get("background_by_slice_counts") or []
    lin = invert_grey_map(raw, c.get("grey_codes") or [], c.get("grey_linear_levels") or [],
                          full_scale=float((1 << int(c["bit_depth"])) - 1))
    return np.maximum(lin - (float(bg[sl]) if sl < len(bg) else float(np.median(lin))), 0.0)
def _tp_opts(tpp: dict[str, Any], *, is_3d: bool) -> dict[str, Any]:
    ks = ("noise_size", "smoothing_size", "percentile", "threshold", "preprocess", "max_iterations", "topn")
    opts: dict[str, Any] = {"engine": "python", **{k: tpp[k] for k in ks if k in tpp}}
    if is_3d and ("separation_xy" in tpp or "separation_z" in tpp):
        sxy = float(tpp.get("separation_xy", int(tpp["diameter_xy"]) + 1))
        opts["separation"] = (float(tpp.get("separation_z", int(tpp["diameter_z"]) + 1)), sxy, sxy)
    elif not is_3d and "separation_xy" in tpp: opts["separation"] = float(tpp["separation_xy"])
    return opts
def locate_frames(frames: Iterable[Any], setup: dict[str, Any], tpp: dict[str, Any],
                  *, subs: list[np.ndarray] | None = None) -> dict[str, np.ndarray]:
    d_xy, sc, opts, rows = int(tpp["diameter_xy"]), _sat_code(setup), _tp_opts(tpp, is_3d=False), []
    for i, (fidx, sl, t_s, raw) in enumerate(frames):
        if not np.any(sub := _prep_frame(raw, sl, setup) if subs is None else subs[i]): continue
        for row in tp.locate(sub, diameter=d_xy, minmass=float(tpp["minmass_2d"]), **opts).itertuples(False):
            ys, xs = _win(row, d_xy // 2, *raw.shape)
            rows.append((fidx, t_s, float(row.x), float(row.y), float(row.mass), float(sub[ys, xs].max()),
                         float(row.size), bool(np.any(raw[ys, xs] >= sc))))
    return _pack(rows, _SP_DT)
def stack_and_locate_3d(sw_i: int, ordered_raw: list[np.ndarray], ordered_sub: list[np.ndarray],
        ordered_t: np.ndarray, setup: dict[str, Any], tpp: dict[str, Any]) -> dict[str, np.ndarray]:
    nf, d_xy, sc = len(ordered_sub), int(tpp["diameter_xy"]), _sat_code(setup)
    vsub, vraw = np.stack(ordered_sub, 0), np.stack(ordered_raw, 0)
    if not np.any(vsub): return _pack([], _PT_DT)
    rn = setup["optics"].get("read_noise_counts")
    if rn not in (None, "") and float(rn) > 0: sig = float(rn)
    else:
        c = setup["camera"]; fs = float((1 << int(c["bit_depth"])) - 1)
        gc, gl = c.get("grey_codes") or [], c.get("grey_linear_levels") or []
        rs = [(l := invert_grey_map(r, gc, gl, full_scale=fs)) - float(np.median(l)) for r in ordered_raw]
        sig = max(1.4826 * float(np.median(np.abs(np.concatenate([x.ravel() for x in rs])))), 1e-6)
    dz = int(tpp["diameter_z"]) if nf > 1 else 1
    pz = 0 if nf == 1 else max(dz // 2 + 1, int(math.ceil(float(tpp.get("separation_z", dz + 1)) / 2)) + 1)
    df = tp.locate(vsub[0] if nf == 1 else np.pad(vsub, ((pz, pz), (0, 0), (0, 0)), mode="constant"),
                   diameter=d_xy if nf == 1 else (dz, d_xy, d_xy), minmass=float(tpp["minmass_3d"]),
                   **_tp_opts(tpp, is_3d=nf > 1))
    z_v = (np.zeros(len(df)) if nf == 1 else (df["z"].to_numpy(float) - pz if len(df) else np.empty(0)))
    rows, zg = [], np.arange(nf, dtype=float)
    for i, row in enumerate(df.itertuples(False)):
        if not (-0.5 <= (zv := float(z_v[i])) <= nf - 0.5): continue
        ys, xs = _win(row, d_xy // 2, vsub.shape[1], vsub.shape[2])
        lit = max(1, int(np.sum(np.max(vsub[:, ys, xs], axis=(1, 2)) > 3.0 * sig)))
        zs = slice(max(0, int(round(zv)) - 1), min(nf, int(round(zv)) + 2))
        rows.append((sw_i, float(np.interp(np.clip(zv, 0, nf - 1), zg, ordered_t)), float(row.x),
                     float(row.y), zv, float(row.mass), lit, bool(np.any(vraw[zs, ys, xs] >= sc))))
    return _pack(rows, _PT_DT)
def link_tracks(pos: dict[str, np.ndarray], meta: dict[str, Any], tpp: dict[str, Any]) -> dict[str, Any]:
    if (n := int(pos["sweep"].size)) == 0: return _pack([], _TR_DT)
    xm, ym, zm = pixels_to_meters(pos["x_px"], pos["y_px"], pos["z_sl"], meta)
    df = pd.DataFrame(dict(frame=pos["sweep"], x_m=xm, y_m=ym, z_m=zm, idx=np.arange(n, dtype=np.int64)))
    lk = tp.link(df, search_range=float(tpp["search_range_mm"]) * 1e-3, memory=int(tpp["memory_sweeps"]),
                 pos_columns=["x_m", "y_m"] if meta["planar_only"] else ["x_m", "y_m", "z_m"])
    oi = lk["idx"].to_numpy(np.int64)
    return dict(frame=pos["sweep"][oi], t_s=pos["t_s"][oi], x_px=pos["x_px"][oi], y_px=pos["y_px"][oi],
        z_sl=pos["z_sl"][oi], track_id=lk["particle"].to_numpy(np.int64), brightness=pos["brightness"][oi])
def _sweep_plan(man: dict[str, Any], setup: dict[str, Any], sr: tuple[int, int] | None) -> Any:
    sw, pl = dict(setup["sweep"]), bool(setup["benchmark"].get("planar_only"))
    _chk(pl or sw.get("slice_spacing_mm") not in (None, ""), "Non-planar setup needs slice_spacing_mm.")
    for k in ("frames_per_sweep", "sweep_pattern", "sweep_direction", "phase_offset_frames"):
        _chk(sw.get(k) not in (None, ""), f"setup.sweep.{k} is required.")
    fwd = [int(i) for i in (sw.get("forward_slice_indices") or ())] or [
        s for s in range(int(sw["frames_per_sweep"])) if s not in set(sw.get("turn_slice_indices") or ())]
    nf, fps, ph = int(man["n_frames"]), int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"])
    n_tot = max(0, (nf - ph) // fps); _chk(bool(fwd) and n_tot > 0, "Zero forward slices or sweeps.")
    s0, s1 = (0, n_tot - 1) if sr is None else sr
    _chk(0 <= s0 <= s1 < n_tot, f"sweep_range {(s0, s1)} outside 0..{n_tot - 1}.")
    plan = [(sw_i, [(f, sl) for _, f, sl in sorted(ents)]) for sw_i in range(s0, s1 + 1)
            if (ents := [(float(rk) if pl else float(inf["z_sl"]), ph + sw_i * fps + sl, sl)
                         for rk, sl in enumerate(fwd)
                         for inf in (map_raw_frame(ph + sw_i * fps + sl, nf, sw),) if inf["active"]])]
    _chk(bool(plan), "Zero active sweeps in requested sweep range."); return pl, plan
def _locate_chunk(args: tuple[Any, ...]) -> tuple[list[Any], list[Any], dict[int, np.ndarray]]:
    mp, setup, tpp, chunk = args; sp_c, pos_c, sw_t = [], [], {}
    with ingest.open_stack(mp) as st:
        for sw_i, f_sl in chunk:
            fl = [(f, sl, *st[f]) for f, sl in f_sl]
            subs = [_prep_frame(raw, sl, setup) for _, sl, _, raw in fl]
            sw_t[sw_i] = (ot := np.asarray([t for _, _, t, _ in fl], float))
            sp_c.append(locate_frames(fl, setup, tpp, subs=subs))
            pos_c.append(stack_and_locate_3d(sw_i, [raw for *_, raw in fl], subs, ot, setup, tpp))
    return sp_c, pos_c, sw_t
def run_baseline(manifest: dict[str, Any], setup: dict[str, Any], tracker: dict[str, Any], out_dir: Any, *,
                 sweep_range: tuple[int, int] | None = None, spiff_cdf: dict[str, Any] | None = None,
                 manifest_path: Path | None = None, setup_path: Path | None = None,
                 meta_manifest_path: Path | None = None) -> dict[str, Any]:
    planar, plan = _sweep_plan(manifest, setup, sweep_range)
    tpp, spp = validate_baseline_params(tracker, n_fwd=len(plan[0][1]))
    _chk(manifest_path is not None, "manifest_path is required."); assert manifest_path is not None
    nw = min(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK") or 1)), len(plan)); q, r = divmod(len(plan), nw)
    ts = [(manifest_path, setup, tpp, plan[i * q + min(i, r):(i + 1) * q + min(i + 1, r)]) for i in range(nw)]
    if nw > 1:
        with ProcessPoolExecutor(max_workers=nw) as ex: parts = list(ex.map(_locate_chunk, ts))
    else: parts = [_locate_chunk(ts[0])]
    sp = {k: np.concatenate([d[k] for sc, _, _ in parts for d in sc]) for k in _SP_DT}
    pos = {k: np.concatenate([d[k] for _, pc, _ in parts for d in pc]) for k in _PT_DT}
    sw_t, fit = {k: v for _, _, sd in parts for k, v in sd.items()}, {}
    if spp["enabled"]:
        nb, ms, zc = int(spp["n_bins"]), int(spp["min_samples"]), False
        for tgt, pf, axs in ((sp, "spots_", (("x", "x_px"), ("y", "y_px"))),
                             (pos, "", (("x", "x_px"), ("y", "y_px"), ("z", "z_sl")))):
            for ax, k in ((a, kk) for a, kk in axs if a in spp["axes"] and not (a == "z" and planar)):
                ak = f"{pf}{ax}"; _chk(spiff_cdf is None or ak in spiff_cdf, f"spiff_cdf missing axis: {ak}.")
                tgt[k], cy = apply_spiff(tgt[k], n_bins=nb, min_samples=ms, eligible_mask=~tgt["saturated"],
                                         cdf=None if spiff_cdf is None else spiff_cdf[ak])
                if cy is not None: fit[ak], zc = cy, zc or (pf == "" and ax == "z")
        if zc:
            pos["t_s"] = np.asarray([float(np.interp(np.clip(z, 0, ot.size - 1), np.arange(ot.size), ot))
                                     if (ot := sw_t.get(int(s))) is not None and ot.size > 1 else t
                                     for s, z, t in zip(pos["sweep"], pos["z_sl"], pos["t_s"])], float)
    if planar: pos["z_sl"] = np.full(pos["sweep"].size, np.nan, float)
    p_out = {k: v for k, v in pos.items() if k != "saturated"}
    m_sha, cam = manifest_identity(manifest, manifest_path), setup["camera"]; px = cam["pixel_scale_mm"]
    px_m: Any = [float(v) * 1e-3 for v in px] if isinstance(px, (list, tuple)) else float(px) * 1e-3
    cmn = dict(manifest_path=rebase_manifest_path(meta_manifest_path or manifest_path, Path.cwd(),
                                                  Path(out_dir or ".") / "spots.npz"), manifest_sha256=m_sha,
               method="baseline", setup_path=str(setup_path or Path("setup.toml")))
    u0 = dict(t_s="s", x_px="px", y_px="px", brightness="counts")
    sp_m = {**cmn, "n_frames": int(manifest["n_frames"]), "units": {**u0, "peak": "counts", "size_px": "px"}}
    pt_m = {**cmn, "planar_only": planar, "pixel_scale_m": px_m, "units": {**u0, "z_sl": "sl"},
            "slice_spacing_m": None if planar else float(setup["sweep"]["slice_spacing_mm"]) * 1e-3,
            "origin_m": [float(v) for v in (cam.get("origin_m") or (0, 0, 0))],
            "axis_signs": [int(v) for v in (cam.get("axis_signs") or (1, 1, 1))]}
    tr = link_tracks(p_out, pt_m, tpp)
    if out_dir is not None:
        (out := Path(out_dir)).mkdir(parents=True, exist_ok=True)
        for kd, mt, ar in (("spots", sp_m, sp), ("positions", pt_m, p_out), ("tracks", pt_m, tr)):
            tmp = out / f".{kd}.tmp.npz"
            try:
                np.savez_compressed(tmp, meta_json=np.array(json.dumps(mt, allow_nan=False)), **ar)
                validate_format(kd, tmp); tmp.replace(out / f"{kd}.npz")
            except Exception: tmp.unlink(missing_ok=True); raise
    return dict(spots=sp, positions=p_out, tracks=tr, spiff_cdf=fit, manifest_sha256=m_sha,
                n_sweeps=len(plan))
def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--baseline-tracker", help="Tracker TOML (default: sibling .tracker.toml).")
    p.add_argument("--baseline-sample-sweeps", type=int, default=None, help="Time N sweeps (no writes).")
    p.add_argument("--baseline-spiff-cdf", help="Optional frozen SPIFF CDF .npz path.")
preview_outputs = lambda a: ("(none — timing sample only)" if getattr(a, "baseline_sample_sweeps", None)
    is not None else "manifest.json, [frame_times.npy,] spots.npz, positions.npz, tracks.npz")
def _resolve_manifest(args: argparse.Namespace, setup: dict[str, Any], sp_p: Path, stage: Path) -> Any:
    if (inp := getattr(args, "input", None)) and Path(inp).name == "manifest.json": return (
        Path(inp), validate_format("manifest", Path(inp)), None)
    aa = inp or setup["data"]["archive_path"]; cand = resolve_local_path(aa, sp_p)
    arch = cand if cand.exists() else resolve_data_path(aa); _chk(arch.exists(), f"Missing: {aa}")
    sib = arch.parent / "manifest.json"
    if (setup["data"]["camera_file_format"] == "zip_sweep_npz" and sib.exists() and (m := validate_format(
            "manifest", sib))["source"]["files"][0]["sha256"] == file_sha256(arch)): return sib, m, None
    ns = argparse.Namespace(setup=str(sp_p), input=str(arch), out=str(stage), ingest_verify_frames=False,
                            ingest_sample_frames=None); _chk(ingest.run(ns) == 0, "Ingest failed.")
    return stage / "manifest.json", validate_format("manifest", stage / "manifest.json"), arch.resolve()
def _load_cdf(args: argparse.Namespace, tracker: dict[str, Any], tr_p: Path) -> dict[str, np.ndarray] | None:
    if cp := getattr(args, "baseline_spiff_cdf", None):
        with np.load(cp, allow_pickle=False) as d: return {k: d[k] for k in d.files}
    spp = (tracker.get("baseline") or {}).get("spiff_params") or {}
    if not (spp.get("enabled") and (rcp := spp.get("cdf_path"))): return None
    rr, sh = Path(__file__).resolve().parents[2], spp.get("cdf_sha256")
    cp_p = next((p for p in (Path(rcp), resolve_local_path(rcp, tr_p), resolve_data_path(rcp, rr))
                 if p.exists()), None)
    _chk(cp_p is not None and bool(sh), f"Frozen SPIFF CDF/sha256 missing: {rcp}"); assert cp_p is not None
    _chk(file_sha256(cp_p) == sh, "Frozen SPIFF CDF sha256 mismatch.")
    with np.load(cp_p, allow_pickle=False) as d: return {k: d[k] for k in d.files}
def run(args: argparse.Namespace) -> int:
    sp_p, nxt = Path(args.setup), f"just track --method baseline --setup {args.setup} --baseline-tracker <p>"
    try:
        setup, _ = load_setup(sp_p, required=RUN_SHEET_REQUIRED); out = Path(args.out)
        tr_p = Path(a) if (a := getattr(args, "baseline_tracker", None)) else tracker_settings_path(sp_p)
        _chk(tr_p.exists(), f"Tracker settings not found: {tr_p} (pass --baseline-tracker <path>).")
        tracker = load_tracker_settings(tr_p, allow_empty=True, require_source_manifest=False)
        cdf = _load_cdf(args, tracker, tr_p)
        with tempfile.TemporaryDirectory(prefix=".baseline_stage_") as td:
            mp, man, staged = _resolve_manifest(args, setup, sp_p, Path(td))
            if (ns := getattr(args, "baseline_sample_sweeps", None)) is not None:
                _chk(ns > 0, "--baseline-sample-sweeps must be > 0."); _, fp = _sweep_plan(man, setup, None)
                n_s, t0 = min(ns, len(fp)), time.perf_counter()
                run_baseline(man, setup, tracker, None, sweep_range=(0, n_s - 1), spiff_cdf=cdf,
                             manifest_path=mp, setup_path=sp_p); el = time.perf_counter() - t0
                proj = 3.0 * el * len(fp) / n_s; rec = int(math.ceil(proj / 300) * 300)
                print(f"BASELINE SAMPLE n_sweeps={n_s}/{len(fp)} elapsed_s={el:.3f} projected_3x_s={proj:.1f}"
                      f" recommended_time={rec // 3600:02d}:{(rec % 3600) // 60:02d}:00"); return 0
            res = run_baseline(man, setup, tracker, out, spiff_cdf=cdf, manifest_path=mp, setup_path=sp_p,
                               meta_manifest_path=(out / "manifest.json") if staged else mp)
            if staged is not None:
                m_out = dict(man, source={**man["source"], "path": os.path.relpath(staged, out.resolve())})
                if ft := man["timing"].get("frame_times_npy"): shutil.copy2(resolve_local_path(ft, mp),
                    out / Path(ft).name)
                (mo := out / "manifest.json").write_text(json.dumps(m_out, indent=2) + "\n")
                validate_format("manifest", mo)
        ntr = int(np.unique(res["tracks"]["track_id"][res["tracks"]["track_id"] >= 0]).size)
        print(f"BASELINE ok out={out} spots={res['spots']['frame'].size} positions="
              f"{res['positions']['sweep'].size} tracks={ntr}\nNext: just track --only kinematics --setup "
              f"{args.setup} --input {out / 'tracks.npz'} --out {out}"); return 0
    except Exception as exc: print(f"REFUSED [baseline]: {exc}\nNext: {nxt}"); return 2
