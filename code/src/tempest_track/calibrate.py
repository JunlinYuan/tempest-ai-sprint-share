"""Calibration CLI: camera values (Part 2b-2), motion values, first tracker settings, 100-particle scaling."""
from __future__ import annotations
import argparse, datetime, json, math, os, re, socket, subprocess, sys, tempfile
from pathlib import Path; from typing import Any; import numpy as np, tomlkit
from tempest_track._camera_response import format_spec_help as _cam_help
from tempest_track._sheet_model import format_spec_help as _sheet_help
from tempest_track._spot_optics import SPOT_OPTICS_SPEC
from tempest_track.contracts import (CALIBRATED_REQUIRED, OPTIONAL_SETUP_KEYS, RUN_SHEET_REQUIRED, SIMULATE_REQUIRED,
    file_sha256, grey_map_local_step, load_setup, load_tracker_settings, manifest_identity, pixels_to_meters,
    resolve_data_path, resolve_local_path, setup_digest, tracker_settings_path, validate_format)
from tempest_track.measures import (CAMERA_CALIBRATED_KEYS, MOTION_KEYS, OPTICS_SHAPE_KEYS, _refuse, load_tracks,
    class_layer_statistics, measure_image_and_motion, motion_statistics, tracks_grid)
from tempest_track.sweep import infer_sweep_geometry
_SWEEP_KEYS = ("sweep_pattern", "sweep_direction", "phase_offset_frames",
               "forward_slice_indices", "turn_slice_indices", "lit_slice_indices")
_SWEEP_REQ = frozenset(f"sweep.{k}" for k in _SWEEP_KEYS)
_EPILOG = ("Scaled setup (constant areal density):\n"
    "  just calibrate --scale-from=setups/15p.toml --target-count=100 --out=setups/100p.toml\n"
    "Brightness weight of the link cost (after one run with it empty):\n"
    "  just calibrate --setup=<name>.toml --brightness-from=<run>/tracks.npz\n"
    "Pass-2 link scales, brightness weight, and short-gap stitching (after one Pass-1 run):\n"
    "  just calibrate --setup=<name>.toml --link-scales-from=<run>/tracks.npz [--corrections-from=<tracker.toml>]\n"
    "  --corrections-from copies link.join_cut_tracks, refit_odds, motion_exchange_odds, edge_drop_probability and correction_scales\n"
    "    from that tracker file (the simulated 15-particle set only: setups/proposed/run_1001.tracker.toml);\n"
    "    without it, for a planar setup or without link.final_trim_px, the five are written empty (corrections off).\n"
    "  Cleanup & Pass 2: only full 3D calibrate sets depth.chain_cleanup=true and resets Pass-2/brightness keys (--scale-from,\n"
    "    --camera-response, planar keep theirs); rerun Pass 1 + --link-scales-from after full 3D recalibration or setup/tracker changes.\n"
    "Spot optics (own mode; writes optics.spot_shape_params + width law, leaves sheet/tracker intact):\n"
    "  just calibrate --spot-optics --setup=setups/15p.toml --manifest=<ingest>/manifest.json "
    "--sweep-range 0:4800 --out=.cache/15p_spot.toml --record-out=.cache/spot_record.json\n"
    "  Probe render: just render --setup=.cache/15p_spot.toml --traj=<traj.npz> --out=.cache/r1 "
    "--reference-kind=lab_run --reference-manifest=<ingest>/manifest.json\n"
    "  Planar detect check (copy one populated <setup>.tracker.toml beside both <before|after>.toml, verify identical\n"
    "    with shasum -a 256; note detect.py:62 also reads spot_shape_params.aspect_ratio from --setup):\n"
    "    just track --only detect --setup=<before|after>.toml --input=<ingest>/manifest.json --out=.cache/det_<before|after>\n"
    "  Limits: assumes no configured pixel_crosstalk; planar mode keeps log_ar_sweep_sd off (1 spot per crossing).\n"
    f"  Record JSON keys: {sorted(SPOT_OPTICS_SPEC['example_record'])}\n"
    + _cam_help()
    + "\n" + _sheet_help()
    + "\n  General order: run --camera-only then --camera-response (add --tracker-from to refresh tracker); "
    "then fit --spot-optics and --depth-model (no --tracks needed).")
def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = lambda prog: argparse.RawDescriptionHelpFormatter(prog, width=80)
    parser.epilog = _EPILOG
    parser.add_argument("--camera-only", action="store_true", help="Calibrate sweep/camera/optics only.")
    parser.add_argument("--tracks", help="Tracks for the motion values (reference CSV, tracks.npz, truth).")
    parser.add_argument("--alignment", help="lab_sweep_alignment.json (origin and axis signs).")
    parser.add_argument("--scale-from", help="Calibrated base setup to scale (own mode, with --target-count).")
    parser.add_argument("--target-count", type=int, help="Particle count of the scaled setup.")
    parser.add_argument("--brightness-from", help="A tool run's tracks.npz (link.brightness_weight empty): writes "
                        "link.brightness_weight into the tracker beside --setup (own mode).")
    parser.add_argument("--link-scales-from", help="A Pass-1 tool run's tracks.npz (Pass-2 link keys empty): writes "
                        "link.axis_scales_m, brightness_weight, young_brightness, edge_trim, identity_odds, second_search_odds and stitch_max_gap_sweeps into the tracker beside --setup (own mode).")
    parser.add_argument("--corrections-from", help="With --link-scales-from only: a tracker file whose link.join_cut_tracks, refit_odds, "
                        "motion_exchange_odds, edge_drop_probability and correction_scales are copied (without it the five are written empty).")
    parser.add_argument("--reference-camera-setup", help="Verified reference setup TOML for borrowed map.")
    parser.add_argument("--class-brightness-json", help="Optional measured class-brightness JSON (e.g. 15p).")
    parser.add_argument("--record-out", help="Output path for the measurement record JSON.")
    parser.add_argument("--sweep-range", help="Optional half-open sweep slice A:B (e.g. 0:100).")
    parser.add_argument("--spot-optics", action="store_true",
                        help="Own mode: fit optics.spot_shape_params (angle_deg, y_defocus/aspect_ratio, "
                             "log_ar_sweep_sd) from isolated spots in --manifest; needs --setup, --out (!=--setup), --record-out.")
    parser.add_argument("--camera-response", action="store_true", help="Own mode: fit camera.response_params from --manifest (--setup, --out, --record-out).")
    parser.add_argument("--depth-model", action="store_true", help="Own mode: fit optics.sheet_params + rescaled spot_flux_counts from frames alone (--setup, --manifest, --tracker-from, --out, --record-out).")
    parser.add_argument("--tracker-from", help="Source .tracker.toml (for --camera-response handoff or --depth-model).")
    parser.add_argument("--tracker-record", help="Calibration record JSON paired with --tracker-from for --depth-model (default: <tracker_stem>.json).")
    parser.add_argument("--shape-fits", action="store_true",
                        help="Also measure the optional spot width law and split sheet (optics.spot_sigma_focus_px ...).")
    parser.add_argument("--sheet-shape", action="store_true",
                        help="Diagnostic, opt-in: measure the sheet's shape per half (optics.sheet_fwhm_up_mm, "
                             "sheet_fwhm_down_mm, sheet_exponents): track depth, fit the crossing profile, repeat "
                             "until stable. It failed its Gaussian-control depth check "
                             "so check the printed rounds, convergence and "
                             "chi2/dof before using it. Its result is in the written setup and the record's "
                             "meta.sheet_shape (its rounds[0].assumed: the starting widths); the record's image holds "
                             "preliminary camera measurements. From frames and setup only: --camera-only "
                             "--sheet-shape on a calibrated setup with its tracker file.")
def preview_outputs(args: argparse.Namespace) -> str:
    if getattr(args, "camera_response", False):
        b = f"{args.out or '<out required>'}, {args.record_out or '<record-out required>'}"
        return f"{b}, {tracker_settings_path(Path(args.out))}" if (args.out and (getattr(args, "tracker_from", None) or (args.setup and tracker_settings_path(Path(args.setup)).exists()))) else b
    if getattr(args, "spot_optics", False) or getattr(args, "depth_model", False):
        return f"{args.out or '<out required>'}, {args.record_out or '<record-out required>'}"
    if getattr(args, "brightness_from", None) or getattr(args, "link_scales_from", None):
        return str(tracker_settings_path(Path(args.setup)))
    if getattr(args, "scale_from", None):
        return f"{args.out}, {tracker_settings_path(Path(args.out)) if args.out else '<out required>'}"
    out = f"{args.out or args.setup}, {args.record_out or '<record-out required>'}"
    return out if getattr(args, "camera_only", False) else (
        f"{out}, {tracker_settings_path(Path(args.out or args.setup))}")
def _git_commit() -> str:
    if v := os.environ.get("TEMPEST_GIT_COMMIT"): return v
    try:
        sh = lambda *a: subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
        return sh("rev-parse", "HEAD") + ("-dirty" if sh("status", "--porcelain") else "")
    except Exception: return "unknown"
def _refuse_skew_without_law(opt: Any) -> None:
    """A nonzero optics.spot_skew_px and a set optics.spot_sigma_focus_y_px need the spot width law; refuse when the
    shape fits left the law empty."""
    sk = (opt.get("spot_skew_px") or {}).get("value", "")
    fy = (opt.get("spot_sigma_focus_y_px") or {}).get("value", "")
    if (opt.get("spot_sigma_focus_px") or {}).get("value", "") not in ("", None):
        return
    for name, needs in (("spot_skew_px", isinstance(sk, list) and any(float(v) != 0.0 for v in sk)),
                        ("spot_sigma_focus_y_px", fy not in ("", None))):
        if needs:
            raise _refuse(f"the shape fits found no spot width law, and optics.{name} needs it",
                          f"clear optics.{name}, or calibrate on a longer window")


def _set_entry(tbl: Any, key: str, value: Any, source: str, note: str | None = None) -> None:
    val = "" if value is None else value
    if key in tbl and isinstance(tbl[key], dict):
        tbl[key]["value"], tbl[key]["source"] = val, source
        if note: tbl[key]["note"] = note
    else:
        it = tomlkit.inline_table(); it.update(value=val, source=source, note=note or ""); tbl[key] = it
def _size_class_stats(doc: Any) -> tuple[float, float, bool]:
    cls = list(doc.get("particles", {}).get("size_classes", {}).get("value") or [])
    if (n_c := sum(int(c["count"]) for c in cls)) <= 0: return 1.0, 0.0, False
    rbs = [(int(c["count"]), float(c["relative_brightness"])) for c in cls]
    ml = sum(n * math.log(b) for n, b in rbs) / n_c
    v_rb = sum(n * (math.log(b) - ml) ** 2 for n, b in rbs) / n_c
    return math.exp(ml), v_rb, any(str(c.get("relative_brightness_source", "given")) != "given" for c in cls)
# First values: one multiplier table. Assumed, to be tuned.
MULT = {"close_pass_spacings": 0.5, "window_spacings": 2.0, "window_min_sweeps": 5, "link_speed_sweeps": 4.0,
        "link_spacing": 0.45, "memory_window_fraction": 0.2, "memory_min_sweeps": 2}
LAB_TRACKS_LABEL = "public PNAS 2025 files"
_MOLAR_KG, _KB, _NA = {"argon": 39.948e-3}, 1.380649e-23, 6.02214076e23
_NOISE = ("noise_sd^2 = optics.gain_counts_per_e*median(optics.background_by_slice_counts) if optics.shot_noise"
          " + optics.read_noise_counts^2 + grey_step(camera.grey_codes, camera.grey_linear_levels)^2/12; "
          "flux_min = flux where the position bound (render.exposure_crlb at optics.spot_sigma_px) equals "
          "benchmark.scored_crlb_max_px")
_CORR = ("join_cut_tracks", "refit_odds", "motion_exchange_odds", "edge_drop_probability", "correction_scales")  # copied by --corrections-from
FORMULAS = {
    "detect.diameter_px": "max(3, 2*ceil(3*optics.spot_sigma_px)+1)",
    "detect.threshold_counts": "max(5*noise_sd, 0.35*flux_min*erf(0.5/(sqrt(2)*optics.spot_sigma_px))^2); "
                               + _NOISE,
    "detect.minmass": "max(12*noise_sd, 0.45*flux_min); " + _NOISE,
    "link.search_radius_mm": "min(4*particles.typical_speed_m_s/sweep.sweep_rate_hz*1e3, "
                             "0.45*particles.typical_spacing_mm)",
    "link.memory_sweeps": "max(2, round(0.2*benchmark.reference_window_s*sweep.sweep_rate_hz))",
    "kinematics.smoothing_window_s": "benchmark.reference_window_s",
    "kinematics.averaging_window_s": "benchmark.reference_window_s",
    "detect.split_limit_px": "4*optics.spot_sigma_px",
    "depth.join_radius_px": "5*optics.spot_sigma_px",
    "depth.join_max_spots": "max(2, ceil(optics.sheet_fwhm_mm/sweep.slice_spacing_mm)); 2 without a sheet width",
    "depth.chain_cleanup": "true (3D intra-sweep chain cleanup; planar setups skip it)",
    "link.final_trim_px": "5*optics.spot_sigma_px",
    "link.final_min_sweeps": "3 (the fewest sweeps, as an inclusive span, that give an acceleration when none is missing)",
    "link.brightness_weight": "sigma/R from a run's tool tracks: sigma the median miss of the tool's two-point "
                              "prediction over 1.538 (3D) or 1.177 (planar), or geom_mean(max(axis_scales_m, max(axis_scales_m)/3))/R with --link-scales-from",
    "link.young_brightness": "true with link.brightness_weight (--link-scales-from)",
    "link.edge_trim": "true (--link-scales-from)",
    "link.identity_odds": "20 (an exchange must be 20 times likelier than the rows as linked)",
    **{f"link.{k}": "copied by --link-scales-from from the tracker file --corrections-from names; empty without it, for a planar setup or without link.final_trim_px"
       for k in _CORR},
    "link.second_search_odds": "20 (a missed sweep is filled when the particle is 20 times likelier there than not; empty for a planar setup or without the final-track step)",
    "link.axis_scales_m": "max(1.4826*median(|miss_axis|), loc_noise_floor) over unambiguous Pass-1 links",
    "link.stitch_max_gap_sweeps": "max missing sweeps <= max(memory_sweeps, round(smoothing_window_s/dt)) keeping midpoint uncertainty under half 10th-pct spacing",
    "link.final_exchange_sweeps": "2*half_window+1 from kinematics.smoothing_window_s",
    "link.final_exchange_sd": "2.0 pooled standard deviations before encounter"}
def epstein_drag(vals: dict[str, Any], diameter_um: float) -> float:
    """Epstein drag rate in 1/s: delta * (2P / (rho d)) * sqrt(8 m_gas / (pi k_B T))."""
    ex = vals["experiment"]; gas = str(ex.get("gas") or "").lower()
    if gas not in _MOLAR_KG: raise _refuse(f"no molar mass for gas {gas!r}", "use argon (the only gas tabled)")
    return (float(ex["epstein_accommodation"]) * 2.0 * float(ex["pressure_pa"])
            / (float(vals["particles"]["density_kg_m3"]) * float(diameter_um) * 1e-6)
            * math.sqrt(8.0 * _MOLAR_KG[gas] / _NA / (math.pi * _KB * float(ex["gas_temperature_k"]))))
def detect_values(vals: dict[str, Any]) -> dict[str, Any]:
    """Three detector formulas, with their rounding."""
    from tempest_track.render import exposure_crlb
    cam, opt = vals["camera"], vals["optics"]
    sig, bg = float(opt["spot_sigma_px"]), float(np.median(opt["background_by_slice_counts"]))
    fs, gc, gl = float((1 << int(cam["bit_depth"])) - 1), cam.get("grey_codes") or (), cam.get(
        "grey_linear_levels") or ()
    gs = (lambda mu: grey_map_local_step(mu, gc, gl, full_scale=fs)) if gl else 1.0
    rn, gn, sn = float(opt["read_noise_counts"]), float(opt["gain_counts_per_e"]), bool(opt["shot_noise"])
    sd = math.sqrt((gn * bg if sn else 0.0) + rn * rn + (float(gs(bg)) if callable(gs) else 1.0) ** 2 / 12.0)
    lo, hi, tgt = 1.0, 1e6, float(vals["benchmark"]["scored_crlb_max_px"])
    for _ in range(45):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if max(exposure_crlb(m, 16, 16, 32, 32, bg, sig, rn, sn, gain=gn,
                                              grey_step=gs)) > tgt else (lo, m)
    return {"diameter_px": max(3, 2 * math.ceil(3.0 * sig) + 1),
            "threshold_counts": round(max(5.0 * sd, 0.35 * hi * math.erf(0.5 / (math.sqrt(2.0) * sig)) ** 2), 4),
            "minmass": round(max(12.0 * sd, 0.45 * hi), 4)}
def window_sweeps(spacing_mm: float, raw_speed_m_s: float, sweep_rate_hz: float) -> int:
    w = max(MULT["window_min_sweeps"], int(round(MULT["window_spacings"] * spacing_mm * 1e-3 / raw_speed_m_s
                                                 * sweep_rate_hz)))
    return w + (1 - w % 2)
def link_values(vals: dict[str, Any]) -> dict[str, Any]:
    p, rate = vals["particles"], float(vals["sweep"]["sweep_rate_hz"])
    return {"search_radius_mm": round(min(MULT["link_speed_sweeps"] * float(p["typical_speed_m_s"]) / rate * 1e3,
                                          MULT["link_spacing"] * float(p["typical_spacing_mm"])), 4),
            "memory_sweeps": max(MULT["memory_min_sweeps"], int(round(
                MULT["memory_window_fraction"] * float(vals["benchmark"]["reference_window_s"]) * rate)))}
def _planar(vals: dict[str, Any]) -> bool:
    return bool(vals["benchmark"].get("planar_only")) or vals["sweep"].get("slice_spacing_mm") in (None, "")
def baseline_values(vals: dict[str, Any], det: dict[str, Any], lnk: dict[str, Any]) -> dict[str, Any]:
    """The formula [baseline] block ("estimated"), used when no fitted or given block exists."""
    d = int(det["diameter_px"]); pl = _planar(vals)
    tpp = {"diameter_xy": d, "minmass_2d": float(det["minmass"]), "separation_xy": d - 1,
           "search_range_mm": float(lnk["search_radius_mm"]), "memory_sweeps": int(lnk["memory_sweeps"])}
    if not pl:
        dz = 2 * math.ceil(float(vals["optics"]["sheet_fwhm_mm"]) / float(vals["sweep"]["slice_spacing_mm"])) + 1
        tpp.update(diameter_z=dz, minmass_3d=2.0 * float(det["minmass"]), separation_z=(dz - 1) // 2)
    return {"trackpy_params": tpp, "spiff_params": {"enabled": True, "axes": ["x", "y"] + ([] if pl else ["z"]),
                                                    "n_bins": 32, "min_samples": 500}}
def measure_motion(t, x, *, planar_only: bool = False, reference_window_s: float | None = None,
                   reference_window_kernel: str = "savgol_poly2", window_samples: int | None = None):
    """Motion values of a full trajectory (K, N, 3); the function simulate --match looks for."""
    st = motion_statistics(t, x, np.ones(np.shape(x)[:2], dtype=bool), planar_only=planar_only,
                           reference_window_s=reference_window_s, window_samples=window_samples,
                           reference_window_kernel=reference_window_kernel)
    return {k: st.get(k) for k in ("typical_spacing_mm", "typical_speed_m_s", "depth_spread_mm")}
def _tracks_from_frames(vals: dict[str, Any], mp: Path, sr, tpp: dict[str, Any], spp: dict[str, Any]):
    """TrackPy on the sample frames: positions, their spacing, one link at 0.45 of it."""
    from tempest_track import baseline
    rate, pl = float(vals["sweep"]["sweep_rate_hz"]), _planar(vals)
    trk = {"baseline": {"trackpy_params": {**tpp, "search_range_mm": 1e-6, "memory_sweeps": 0},
                        "spiff_params": spp}}
    with tempfile.TemporaryDirectory(prefix="tempest_cal_") as td:
        res = baseline.run_baseline(validate_format("manifest", mp), vals, trk, td, manifest_path=mp,
                                    sweep_range=None if sr is None else (sr[0], sr[1] - 1))
        with np.load(Path(td) / "positions.npz", allow_pickle=False) as z: pm = json.loads(str(z["meta_json"]))
    pos = res["positions"]
    if pos["sweep"].size < 2: raise _refuse("no spots found on the sample frames", "give --tracks <tracks>")
    rank = np.arange(pos["sweep"].size) - np.searchsorted(pos["sweep"], pos["sweep"])
    grid = lambda fr, pid, d: tracks_grid(fr, pid, np.nan_to_num(np.stack(
        pixels_to_meters(d["x_px"], d["y_px"], d["z_sl"], pm), axis=1)))
    f0, x0, ok0 = grid(pos["sweep"], rank, pos)
    sp_mm = motion_statistics(f0 / rate, x0, ok0, planar_only=pl, sweep_rate_hz=rate)["typical_spacing_mm"]
    if sp_mm is None: raise _refuse("fewer than two spots per sweep on the sample frames", "give --tracks")
    tr = baseline.link_tracks(pos, pm, {"search_range_mm": MULT["link_spacing"] * sp_mm, "memory_sweeps": 0})
    fr, x, ok = grid(tr["frame"], tr["track_id"], tr)
    return {"t": fr / rate, "x": x, "valid": ok, "kind": "TrackPy on the sample frames", "sha256": "",
            "sweep_range": [int(fr[0]), int(fr[-1])]}
def _inputs(doc: Any, args: argparse.Namespace) -> dict[str, Any]:
    """The checks that need no frames, before the camera step: the tracks file and the alignment entry."""
    tp, ref = getattr(args, "tracks", None), doc["data"]["reference_tracks_path"]["value"]
    if (tp and not Path(tp).exists()) or (not tp and ref and not resolve_data_path(ref).exists()):
        raise _refuse(f"tracks file missing at {tp or resolve_data_path(ref)}", "give --tracks <tracks>")
    if not (ap := getattr(args, "alignment", None)): return {}
    name = str(doc["experiment"]["name"]["value"])
    al = json.loads(Path(ap).read_text(encoding="utf-8"))["runs"].get(name) or {}
    if al.get("status") != "matched":
        raise _refuse(f"no matched alignment entry for {name!r} in {ap}",
                      "omit --alignment or fit the registration")
    return al
def _full(doc: Any, args: argparse.Namespace, sp: Path, out_p: Path, mp: Path, sr, cam_req, strict: bool, al):
    """Drag, motion values, the window and close-pass distance, registration: written into doc."""
    vals = load_setup(out_p, required=cam_req, strict_keys=strict)[0]
    for c in doc["particles"]["size_classes"]["value"]:
        if c["drag_source"] == "computed": c["drag_coeff_s_inv"] = round(epstein_drag(vals, c["diameter_um"]), 5)
    bm, pt, rate, pl = doc["benchmark"], doc["particles"], float(vals["sweep"]["sweep_rate_hz"]), _planar(vals)
    tp = getattr(args, "tracks", None) or vals["data"].get("reference_tracks_path")
    if tp:
        trk, src = load_tracks(Path(tp) if getattr(args, "tracks", None) else resolve_data_path(tp), vals), "measured"
    else:
        det = detect_values(vals); tb = load_tracker_settings(tracker_settings_path(sp), allow_empty=True,
            require_source_manifest=False)["baseline"] if tracker_settings_path(sp).exists() else {}
        est = baseline_values(vals, det, {"search_radius_mm": 1.0, "memory_sweeps": 0})
        fit = tb.get("settings_source") in ("fitted", "provided")
        trk, src = _tracks_from_frames(vals, mp, sr, tb["trackpy_params"] if fit else est["trackpy_params"],
                                       {k: v for k, v in tb["spiff_params"].items() if not k.startswith("cdf_")}
                                       if fit else est["spiff_params"]), "estimated"
    kw = dict(planar_only=pl, sweep_rate_hz=rate)
    st0 = motion_statistics(trk["t"], trk["x"], trk["valid"], **kw)
    sp_mm, raw = st0["typical_spacing_mm"], st0["raw_speed_m_s"]
    if sp_mm is None or not raw: raise _refuse("tracks hold no pair of particles or no motion", "give --tracks")
    if (win := vals["benchmark"].get("reference_window_s")) in (None, ""):
        w = window_sweeps(sp_mm, raw, rate); win = round(w / rate, 9)
        _set_entry(bm, "reference_window_s", win, "computed", f"2 * particles.typical_spacing_mm / "
                   f"raw_speed_m_s (record: {raw:.6g} m/s) as an odd number of sweeps, at least 5: {w} sweeps")
    if not (ker := vals["benchmark"].get("reference_window_kernel")):
        ker = "savgol_poly2"; _set_entry(bm, "reference_window_kernel", ker, "assumed", "the project's kernel")
    cp = round(MULT["close_pass_spacings"] * sp_mm, 4)
    _set_entry(bm, "close_pass_distance_mm", cp, "computed", "0.5 * particles.typical_spacing_mm")
    st = motion_statistics(trk["t"], trk["x"], trk["valid"], reference_window_s=float(win),
                           reference_window_kernel=str(ker), close_pass_distance_mm=cp, **kw)
    note = (f"{trk['kind']}{' sha256=' + trk['sha256'][:12] if trk['sha256'] else ''}, sweeps "
            f"{trk['sweep_range'][0]}..{trk['sweep_range'][1]}, {st['n_particle_times']} particle-times")
    for k in ("typical_spacing_mm", "depth_spread_mm", "typical_speed_m_s", "close_pass_rate_hz"):
        _set_entry(pt, k, st[k], src, f"{_DEFS[k]}; {note}")
    lay = class_layer_statistics(trk["x"], trk["valid"], vals)   # each size class's height layer and ring
    if len(lay["rms_radius_mm"]) > 1 and all(v is not None for v in lay["rms_radius_mm"]):
        _set_entry(pt, "class_rms_radius_mm", [round(float(v), 6) for v in lay["rms_radius_mm"]], src,
                   f"{_DEFS['class_rms_radius_mm']}; {note}")
    if not pl:
        for k, d in (("class_depth_sd_mm", "depth_sd_mm"), ("class_height_sd_mm", "height_sd_mm")):
            if all(v is not None for v in lay[d]):
                _set_entry(pt, k, [round(float(v), 6) for v in lay[d]], src, f"{_DEFS[k]}; {note}")
    if al:
        nt = f"Fit to the lab tracks ({LAB_TRACKS_LABEL}; {Path(args.alignment).name})"
        _set_entry(doc["camera"], "origin_m", [float(v) for v in al["origin_m"]], "fitted", nt)
        _set_entry(doc["camera"], "axis_signs", [int(v) for v in al["axis_signs"]], "fitted", nt)
        if al.get("z_sign_supported") and doc["sweep"]["sweep_direction"]["value"] == "sweep-relative":
            _set_entry(doc["sweep"], "sweep_direction", "up", "fitted", nt)
    return ({k: st.get(k) for k in MOTION_KEYS},
            {**{k: v for k, v in st.items() if k not in MOTION_KEYS}, "source": src, "tracks_kind": trk["kind"],
             "tracks_sha256": trk["sha256"], "tracks_sweep_range": trk["sweep_range"],
             "reference_window_s": float(win), "close_pass_distance_mm": cp})
_DEFS = {"typical_spacing_mm": "mean distance to the nearest neighbour in the same sweep",
         "depth_spread_mm": "population standard deviation of depth",
         "typical_speed_m_s": "root mean square velocity relative to the cloud's mean velocity in each sweep",
         "close_pass_rate_hz": "separate encounters below benchmark.close_pass_distance_mm per second",
         "class_depth_sd_mm": ("per size class: population standard deviation of the depth of its tracks (layer "
                               "thickness); tracks put in classes by mean height (measures.class_layer_statistics)"),
         "class_height_sd_mm": "per size class: sample-weighted standard deviation of its tracks' mean heights",
         "class_rms_radius_mm": ("per size class: root mean square horizontal distance of its tracks from the "
                                 "centroid of the tracks in the same sweep; tracks put in classes by mean height")}
_TPL = Path(__file__).resolve().parents[2] / "setups" / "template.tracker.toml"
def shape_values(vals: dict[str, Any]) -> list[tuple[str, str, Any]]:
    """Spot split limit, short-chain join limits and the final-track step from the spot width and the sheet
    thickness in slices."""
    from tempest_track.depth import join_limits
    from tempest_track.detect import split_limit
    fw, dz = vals["optics"].get("sheet_fwhm_mm"), vals["sweep"].get("slice_spacing_mm")
    n = max(2, math.ceil(float(fw) / float(dz))) if fw and dz else 2  # a particle's light spans about the sheet
    return [("detect", "split_limit_px", split_limit({"sig0": float(vals["optics"]["spot_sigma_px"])})),
            ("depth", "join_radius_px", join_limits(vals)[0]), ("depth", "join_max_spots", n),
            ("link", "final_trim_px", join_limits(vals)[0]), ("link", "final_min_sweeps", 3)]
def _write_tracker(vals: dict[str, Any], base_p: Path, out_p: Path, *, full_cal: bool = False) -> None:
    """First tracker settings by the stated formulas; a fitted or given [baseline] block is left untouched."""
    tpl = base_p if base_p.exists() else _TPL
    doc = tomlkit.parse(tpl.read_text(encoding="utf-8"))
    det, lnk, win = detect_values(vals), link_values(vals), float(vals["benchmark"]["reference_window_s"])
    doc["chain"]["default_method"]["value"] = "baseline"
    doc["chain"]["source_manifest_sha256"]["value"] = vals["data"].get("source_manifest_sha256") or ""
    for sec, d in (("detect", det), ("link", lnk), ("kinematics", dict(smoothing_window_s=win,
                                                                       averaging_window_s=win))):
        for k, v in d.items(): doc[sec][k].update(value=v, formula=FORMULAS[f"{sec}.{k}"], tuned=False)
    ref = tomlkit.parse(_TPL.read_text(encoding="utf-8"))  # keys an older tracker file lacks come from the template
    for sec, k, v in shape_values(vals):
        doc.setdefault(sec, ref[sec]).setdefault(k, ref[sec][k])
        doc[sec][k].update(value=v, formula=FORMULAS[f"{sec}.{k}"], tuned=False)
    if full_cal and not _planar(vals):
        doc.setdefault("depth", ref["depth"]).setdefault("chain_cleanup", ref["depth"]["chain_cleanup"]).update(
            value=True, formula=FORMULAS["depth.chain_cleanup"], tuned=False)
        for k in ("brightness_weight", "young_brightness", "edge_trim", "identity_odds", "second_search_odds", "axis_scales_m", "stitch_max_gap_sweeps", *_CORR):
            if k in doc["link"]: doc["link"][k].update(value=ref["link"][k]["value"], formula=ref["link"][k]["formula"], tuned=False, note=ref["link"][k]["note"])
    if doc["baseline"]["settings_source"]["value"] not in ("fitted", "provided"):
        bl, nt = baseline_values(vals, det, lnk), ("formula: diameter and 2D mass from detect; depth diameter "
            "2*ceil(optics.sheet_fwhm_mm/sweep.slice_spacing_mm)+1; 3D mass twice the 2D; separations "
            "diameter-1 and (depth diameter-1)/2; link values from link")
        doc["baseline"]["settings_source"].update(value="estimated", note=nt)
        for k in ("trackpy_params", "spiff_params"): doc["baseline"][k].update(value=bl[k], note=nt)
    out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(tomlkit.dumps(doc), encoding="utf-8")
    load_tracker_settings(out_p, require_source_manifest=bool(vals["data"].get("source_manifest_sha256")))
SCALING_RULE = ("constant areal density, same layers: particles.count, optics.spots_per_lit_frame and "
                "particles.close_pass_rate_hz x N/N0; size-class counts by largest remainder; camera.width_px "
                "and camera.height_px x sqrt(N/N0), rounded up to 16 px, grown about the frame centre")
def _run_scale(args: argparse.Namespace) -> int:
    """The 100-particle rule: a calibrated base setup scaled to --target-count at constant areal density."""
    mixed = [k for k in ("manifest", "tracks", "alignment", "camera_only", "record_out", "sweep_range",
                         "reference_camera_setup", "class_brightness_json", "brightness_from", "link_scales_from",
                         "spot_optics", "camera_response", "depth_model", "tracker_from", "tracker_record") if getattr(args, k, None)]
    if mixed or not args.out or not args.target_count or args.target_count < 1:
        raise _refuse(f"--scale-from takes only --target-count and --out (got {mixed})",
                      "just calibrate --scale-from <base.toml> --target-count 100 --out <new.toml>")
    base, out_p, n = Path(args.scale_from), Path(args.out), int(args.target_count)
    doc = tomlkit.parse(base.read_text(encoding="utf-8")); vals = load_setup(base, strict_keys="simulation" in doc)[0]
    n0, cam = int(vals["particles"]["count"]), vals["camera"]; f = n / n0
    nt = f"scaled from {vals['experiment']['name']} (N0={n0}) by benchmark.scaling_rule"
    _set_entry(doc["experiment"], "name", out_p.stem, "estimated", nt)
    for k in ("archive_path", "run_sheet_path", "reference_tracks_path", "source_manifest_sha256",
              "source_archive_sha256"):
        if k in doc["data"]: doc["data"][k]["value"] = ""
    cls = doc["particles"]["size_classes"]["value"]; q = [int(c["count"]) * f for c in cls]
    cnt = [int(math.floor(v)) for v in q]
    for i in sorted(range(len(q)), key=lambda i: q[i] - cnt[i], reverse=True)[:n - sum(cnt)]: cnt[i] += 1
    for c, k in zip(cls, cnt): c["count"] = k
    doc["particles"]["size_classes"].update(source="estimated", note=nt + "; class counts by largest remainder")
    _set_entry(doc["particles"], "count", n, "estimated", nt)
    _set_entry(doc["particles"], "close_pass_rate_hz", float(vals["particles"]["close_pass_rate_hz"]) * f,
               "estimated", nt)
    _set_entry(doc["optics"], "spots_per_lit_frame", float(vals["optics"]["spots_per_lit_frame"]) * f,
               "estimated", nt)
    px = cam["pixel_scale_mm"]; pxs = px if isinstance(px, list) else [px, px]; org = list(cam["origin_m"])
    for i, k in enumerate(("width_px", "height_px")):
        new = 16 * math.ceil(int(cam[k]) * math.sqrt(f) / 16)
        org[i] = float(org[i]) - int(cam["axis_signs"][i]) * (new - int(cam[k])) / 2 * float(pxs[i]) * 1e-3
        _set_entry(doc["camera"], k, new, "estimated", nt)
    _set_entry(doc["camera"], "origin_m", org, "estimated", nt + "; shifted so the frame grows about its centre")
    _set_entry(doc["benchmark"], "scaling_rule", SCALING_RULE, "estimated", nt)
    for k in sorted(o.split(".", 1)[1] for o in OPTIONAL_SETUP_KEYS if o.startswith("particles.")):
        # per-class layer and ring targets: carried over, not measured on this experiment
        if doc["particles"].get(k) is not None and doc["particles"][k].get("value") not in ("", None, []):
            _set_entry(doc["particles"], k, list(doc["particles"][k]["value"]), "estimated",
                       f"transferred from {base.name}, not measured on this experiment; {nt}")
    for k in ("spot_shape_params", "spot_sigma_focus_y_px"):
        if doc["optics"].get(k) is not None and doc["optics"][k].get("value") not in ("", None, {}):
            _set_entry(doc["optics"], k, doc["optics"][k]["value"], "estimated",
                       f"transferred from {base.name} (same camera/focus/pixel/depth); refit if optics change; {nt}")
    if doc["camera"].get("response_params") is not None and doc["camera"]["response_params"].get("value") not in ("", None, {}):
        _set_entry(doc["camera"], "response_params", dict(doc["camera"]["response_params"]["value"]), "estimated",
                   f"transferred from {base.name} (dark_spatial_quad estimated on resized frame); refit if camera changes; {nt}")
    if doc["optics"].get("sheet_params") is not None and doc["optics"]["sheet_params"].get("value") not in ("", None, {}):
        _set_entry(doc["optics"], "sheet_params", dict(doc["optics"]["sheet_params"]["value"]), "estimated",
                   f"transferred from {base.name} (same scan geometry); refit if scan geometry changes; {nt}")
    out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(tomlkit.dumps(doc), encoding="utf-8")
    new_vals = load_setup(out_p, required=SIMULATE_REQUIRED, strict_keys="simulation" in doc)[0]
    tr_p = tracker_settings_path(out_p); tr_p.unlink(missing_ok=True)
    _write_tracker(new_vals, tr_p, tr_p)
    print(f"SCALED setup={out_p} tracker={tr_p} count={n} from={base}"); return 0
def _of_archive(sp: Path, vals: dict[str, Any], meta: dict[str, Any], tr_p: Path) -> bool:
    """True when the tracks' manifest, unchanged since linking, declares and reads (the file at its source path, as the
    frame reader opens it) the archive recorded when the setup was pinned (data.source_archive_sha256): another window
    of the same run. Files beside the setup are not consulted."""
    man_p = resolve_local_path(meta["manifest_path"], tr_p)
    if not man_p.is_file(): return False
    if not (rec := vals["data"].get("source_archive_sha256")):
        raise _refuse(f"{sp} records no data.source_archive_sha256, so {tr_p} (another window than the pinned run) "
                      "cannot be checked against the archive it was pinned on",
                      f"just calibrate --setup={sp} --manifest=<run manifest.json> --record-out=<record.json> (pins "
                      f"the run and records its archive), relink, then --brightness-from the new tracks")
    try: man = validate_format("manifest", man_p); ident = manifest_identity(man, man_p)
    except FileNotFoundError as e:  # the manifest's frame-times file
        raise _refuse(f"{man_p} reads {e.filename}, which is missing",
                      f"restore it beside the manifest, then just calibrate --setup={sp} --brightness-from={tr_p}")
    files = man["source"]["files"]
    if ident != meta["manifest_sha256"] or not files or files[0]["sha256"] != rec: return False
    arch = resolve_local_path(man["source"]["path"], man_p)
    return arch.is_file() and file_sha256(arch) == rec  # the bytes it reads, not only what it declares
def _load_cal_tracks(args: argparse.Namespace, flag: str, tr_raw: str):
    other = "link_scales_from" if flag == "--brightness-from" else "brightness_from"
    mixed = [k for k in ("manifest", "tracks", "alignment", "camera_only", "record_out", "sweep_range", "out",
                         "reference_camera_setup", "class_brightness_json", "target_count", "spot_optics",
                         "camera_response", "depth_model", "tracker_from", "tracker_record", other) if getattr(args, k, None)]
    sp, tr_p = Path(args.setup or ""), Path(tr_raw); tr_p = tr_p / "tracks.npz" if tr_p.is_dir() else tr_p
    if mixed or not sp.is_file() or not tracker_settings_path(sp).is_file() or not tr_p.is_file():
        raise _refuse(f"{flag} takes only --setup, with its tracker and the tracks present (got {mixed})", f"just calibrate --setup=<name>.toml {flag}=<run>/tracks.npz")
    tk_p = tracker_settings_path(sp); trk_cfg = load_tracker_settings(tk_p, allow_empty=True, require_source_manifest=False)
    meta, nxt = validate_format("tracks", tr_p), f"just track --method tool --setup={sp} (Pass-2 link keys empty), then {flag} its tracks.npz"
    if meta.get("method") != "tool": raise _refuse(f"{tr_p} was made by method {meta.get('method')!r}, not the tool", nxt)
    for pk in ("brightness_weight", "axis_scales_m", "stitch_max_gap_sweeps"):
        if meta.get(pk) is not None: raise _refuse(f"{tr_p} was linked with link.{pk} {meta[pk]}", nxt)
    vals = load_setup(sp, required=())[0]
    if not (src := vals["data"].get("source_manifest_sha256")):
        raise _refuse(f"{sp} has no data.source_manifest_sha256", f"just calibrate --setup={sp} --manifest=<run manifest.json> --record-out=<record.json> (pins that run), then {nxt}")
    if src != meta["manifest_sha256"] and not _of_archive(sp, vals, meta, tr_p):
        raise _refuse(f"{tr_p} is of manifest {meta['manifest_sha256'][:12]}, neither this setup's run {src[:12]} nor another window of its archive", nxt)
    if meta.get("setup_sha256") != file_sha256(sp):
        raise _refuse(f"{tr_p} was linked with setup {meta['setup_path']} at another content than {sp} now", nxt)
    if trk_cfg["link"].get("search_radius_mm") is None or not vals["sweep"].get("sweep_rate_hz"):
        raise _refuse(f"{tk_p} has no link.search_radius_mm or {sp} no sweep.sweep_rate_hz", f"just calibrate --setup={sp}")
    with np.load(tr_p, allow_pickle=False) as z: tr = {k: z[k] for k in z.files if k != "meta_json"}
    return sp, tk_p, tr_p, vals, trk_cfg, meta, tr
def _run_brightness(args: argparse.Namespace) -> int:
    """link.brightness_weight from a run's tracks (linked with the key empty), written into the tracker beside --setup."""
    from tempest_track.link import brightness_weight
    _, tk_p, tr_p, vals, trk_cfg, meta, tr = _load_cal_tracks(args, "--brightness-from", args.brightness_from)
    r_m = float(trk_cfg["link"]["search_radius_mm"]) * 1e-3
    sig, w = brightness_weight(tr, meta, r_m, 1.0 / float(vals["sweep"]["sweep_rate_hz"]))
    doc, ref = (tomlkit.parse(p.read_text(encoding="utf-8")) for p in (tk_p, _TPL))
    doc["link"].setdefault("brightness_weight", ref["link"]["brightness_weight"]).update(
        value=round(w, 4), formula=FORMULAS["link.brightness_weight"], tuned=False,
        note=f"{ref['link']['brightness_weight']['note']} Measured: sigma={sig * 1e6:.4g} um, R={r_m * 1e3:.4g} mm from {tr_p}")
    tk_p.write_text(tomlkit.dumps(doc), encoding="utf-8"); load_tracker_settings(tk_p, allow_empty=True, require_source_manifest=False)
    print(f"BRIGHTNESS WEIGHT tracker={tk_p} w={round(w, 4)} sigma_um={sig * 1e6:.4g} R_mm={r_m * 1e3:.4g} from={tr_p}"); return 0
def _run_link_scales(args: argparse.Namespace) -> int:
    """Pass-2 link.axis_scales_m, brightness_weight, young_brightness, edge_trim, identity_odds, second_search_odds and stitch_max_gap_sweeps from Pass-1 tracks."""
    from tempest_track.link import link_scales
    _, tk_p, tr_p, vals, trk_cfg, meta, tr = _load_cal_tracks(args, "--link-scales-from", args.link_scales_from)
    lcfg, r_m, dt_sw = trk_cfg["link"], float(trk_cfg["link"]["search_radius_mm"]) * 1e-3, 1.0 / float(vals["sweep"]["sweep_rate_hz"])
    sw_s = (trk_cfg.get("kinematics") or {}).get("smoothing_window_s")
    sc, w, sg, info = link_scales(tr, meta, vals, r_m, int(lcfg["memory_sweeps"]), dt_sw,
                                  smoothing_window_s=(float(sw_s) if sw_s not in (None, "") else None))
    if sc is None or w is None:
        raise _refuse(f"only {info['n_unambig']} unambiguous Pass-1 links (< 30); staying isotropic", f"run Pass 1 on a longer window or keep link.axis_scales_m empty in {tk_p}")
    doc, ref = (tomlkit.parse(p.read_text(encoding="utf-8")) for p in (tk_p, _TPL))
    _put = lambda k, v, ex="": doc["link"].setdefault(k, ref["link"][k]).update(value=v, formula=FORMULAS[f"link.{k}"], tuned=False, note=f"{ref['link'][k]['note']}{(' ' + ex) if ex else ''}")
    _put("axis_scales_m", [float(f"{v:.6g}") for v in sc], f"Measured from {tr_p} ({info['n_unambig']} unambiguous links)")
    _put("brightness_weight", round(w, 4), f"Measured: s_geom={info.get('s_geom_um', 0):.4g} um, R={r_m * 1e3:.4g} mm from {tr_p}")
    for k, v in (("young_brightness", True), ("edge_trim", True), ("identity_odds", 20), ("second_search_odds", "" if meta["planar_only"] or lcfg["final_trim_px"] is None else 20)): _put(k, v)
    if sg is not None: _put("stitch_max_gap_sweeps", int(sg), f"Measured: d10={info.get('d10_mm', 0):.3g} mm from {tr_p}")
    elif "stitch_max_gap_sweeps" in doc["link"]: doc["link"]["stitch_max_gap_sweeps"]["value"] = ""
    cf, val = getattr(args, "corrections_from", None), {k: None for k in _CORR}
    on = cf is not None and not (meta["planar_only"] or lcfg["final_trim_px"] is None)
    if cf is not None:  # the file, and the values as the linker will read them, are checked before anything is written
        from tempest_track.link import _correction_settings
        try:
            src = load_tracker_settings(Path(cf), allow_empty=True, require_source_manifest=False)["link"]
            if miss := [k for k in _CORR if k not in tomlkit.parse(Path(cf).read_text(encoding="utf-8")).get("link", {})]: raise ValueError(f"no link.{', link.'.join(miss)}")
            val = {k: src[k] for k in _CORR}
            if on: _correction_settings({**lcfg, "second_search_odds": 20, **val}, False, ())  # () stands for the frames the linker reads
        except (ValueError, OSError) as e:
            raise _refuse(f"{cf} cannot give the corrections: {e}", f"name a valid tracker file with all of link.{', link.'.join(_CORR)}") from e
    for k, v in val.items():
        if isinstance(v, dict): v = tomlkit.inline_table(); v.update(val[k])
        _put(k, "" if not on or v is None else v, f"Copied from {cf}" if on else "")
    tk_p.write_text(tomlkit.dumps(doc), encoding="utf-8"); load_tracker_settings(tk_p, allow_empty=True, require_source_manifest=False)
    print(f"LINK SCALES tracker={tk_p} scales_um={[round(v * 1e6, 2) for v in sc]} w={round(w, 4)} stitch_gap={sg} corrections={cf if on else 'empty'} from={tr_p}"); return 0
def _parse_sweep_range(spec: str | None) -> tuple[int, int] | None:
    if spec is None: return None
    if len(ps := spec.split(":")) == 2 and all(x.isdigit() for x in ps) and int(ps[1]) > int(ps[0]):
        return int(ps[0]), int(ps[1])
    raise ValueError(f"REFUSED: unavailable: invalid --sweep-range {spec!r}")
def _refuse_sheet_params(doc: Any) -> None:
    if (doc.get("optics") or {}).get("sheet_params", {}).get("value") not in ("", None, {}):
        raise _refuse("setup already has optics.sheet_params", "start from the setup saved before --depth-model or rerun calibrate --camera-only")
def _run_spot_optics(args: argparse.Namespace) -> int:
    from tempest_track._spot_calibrate import fit_spot_optics
    mixed = [k for k in ("camera_only", "tracks", "alignment", "scale_from", "target_count", "brightness_from",
                         "link_scales_from", "reference_camera_setup", "class_brightness_json", "shape_fits",
                         "sheet_shape", "camera_response", "depth_model", "tracker_from", "tracker_record") if getattr(args, k, None)]
    if mixed or not args.setup or not args.out or not args.record_out:
        raise _refuse(f"--spot-optics takes only --setup, --manifest, --out, --record-out, [--sweep-range] (got {mixed})",
                      "just calibrate --spot-optics --setup <in.toml> --manifest <manifest.json> --out <out.toml> --record-out <rec.json>")
    sp, out_p, rec_p = Path(args.setup), Path(args.out), Path(args.record_out)
    mp = Path(args.manifest) if args.manifest else (sp.parent / "manifest.json")
    if not mp.exists(): raise ValueError(f"REFUSED: unavailable: manifest missing at {mp}")
    in_paths, out_paths = {sp.resolve(), mp.resolve()}, (out_p.resolve(), rec_p.resolve())
    if out_paths[0] == out_paths[1] or any(p in in_paths for p in out_paths):
        raise _refuse("--out and --record-out must be distinct and differ from --setup and --manifest", "pass new output paths")
    sr, doc = _parse_sweep_range(getattr(args, "sweep_range", None)), tomlkit.parse(sp.read_text(encoding="utf-8"))
    _refuse_sheet_params(doc)
    strict, req = "simulation" in doc, RUN_SHEET_REQUIRED | _SWEEP_REQ | CAMERA_CALIBRATED_KEYS
    vals = load_setup(sp, required=req, strict_keys=strict)[0]
    msha = manifest_identity(validate_format("manifest", mp), mp)
    if (src_sha := vals["data"].get("source_manifest_sha256")) and src_sha != msha:
        raise _refuse(f"manifest identity {msha[:12]} != setup data.source_manifest_sha256 {src_sha[:12]}",
                      "pass the setup's pinned manifest or calibrate from a matching setup")
    writes, clears, rec = fit_spot_optics(mp, vals, msha, sweep_range=sr, planar=_planar(vals))
    nt = f"calibrate --spot-optics ({mp.name}, sweeps={sr}, n_crossings={rec['n_crossings']})"
    for k, v in writes.items(): _set_entry(doc["optics"], k, v, "measured", nt)
    to_clear = list(clears) + (["spot_skew_px", "spot_x_exponent"] if writes.get("spot_shape_params") else [])
    for k in to_clear:
        if k in doc["optics"]: _set_entry(doc["optics"], k, {} if k == "spot_shape_params" else None, "measured", f"cleared by {nt}")
    out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(tomlkit.dumps(doc), encoding="utf-8")
    validate_format("setup", out_p, required=req, strict_keys=strict)
    rec_p.parent.mkdir(parents=True, exist_ok=True); rec_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"SPOT OPTICS setup={out_p} record={rec_p} keys={sorted(writes.get('spot_shape_params', {}))}"); return 0
def _is_frames_only_setup(doc: Any, exp_sr: list[int]) -> bool:
    no_lab = lambda s, k: "lab tracks" not in str((doc.get(s) or {}).get(k, {}).get("note") or "")
    msw = lambda k: (m := re.search(r"TrackPy on the sample frames, sweeps (\d+)\.\.(\d+)", str((doc.get("particles") or {}).get(k, {}).get("note") or ""))) and exp_sr[0] <= int(m.group(1)) <= int(m.group(2)) <= exp_sr[1] - 1
    return (not (doc.get("data") or {}).get("reference_tracks_path", {}).get("value") and all(msw(k) for k in ("typical_speed_m_s", "typical_spacing_mm"))
            and all(no_lab(s, k) for s, k in (("camera", "origin_m"), ("camera", "axis_signs"), ("sweep", "sweep_direction"))))
def _parse_tracker_record(p: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    rec = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(rec, dict) or not isinstance(meta := rec.get("meta"), (dict, type(None))) or any(not isinstance((meta or {}).get(k), (dict, type(None))) for k in ("provenance", "motion")): raise ValueError("tracker record must be a JSON object")
    meta = meta or {}; return rec, meta, meta.get("provenance") or {}, meta.get("motion") or {}
def _frames_only_tracker_ok(tr_p: Path, trec_p: Path, msha: str, exp_sr: list[int]) -> bool:
    t_setup = Path(str(tr_p).removesuffix(".tracker.toml") + ".toml")
    if not trec_p.is_file() or not t_setup.is_file(): return False
    try: trec, tmeta, tprov, tmot = _parse_tracker_record(trec_p)
    except (ValueError, OSError): return False
    ok = ((trec.get("tracker_sha256") or tprov.get("tracker_sha256")) == file_sha256(tr_p) and (trec.get("manifest_sha256") or tmeta.get("manifest_sha256")) == msha and (trec.get("setup_digest") or tprov.get("setup_digest")) == setup_digest(t_setup) and (trec.get("sweep_range") == exp_sr if "sweep_range" in trec else tmeta.get("sweep_ids") == [exp_sr[0], exp_sr[1] - 1]))
    return bool(ok and (bool(trec.get("frames_only_tracker")) if "frames_only_tracker" in trec else (tmot.get("tracks_kind") == "TrackPy on the sample frames" and not tmot.get("tracks_sha256"))) and _is_frames_only_setup(tomlkit.parse(t_setup.read_text(encoding="utf-8")), exp_sr))
def _manifest_inputs(man: dict[str, Any], mp: Path) -> set[Path]:
    arch = resolve_local_path(man["source"]["path"], mp).resolve(); arch_b = arch if arch.is_dir() else arch.parent
    return {mp.resolve(), arch, *((arch_b / f["path"]).resolve() for f in (man["source"].get("files") or []) if f.get("path")),
            *({resolve_local_path(man["timing"]["frame_times_npy"], mp).resolve()} if man["timing"].get("frame_times_npy") else set())}
def _run_camera_response(args: argparse.Namespace) -> int:
    from tempest_track._camera_calibrate import fit_camera_response
    mixed = [k for k in ("camera_only", "tracks", "alignment", "scale_from", "target_count", "brightness_from", "link_scales_from", "reference_camera_setup", "class_brightness_json", "shape_fits", "sheet_shape", "spot_optics", "depth_model") if getattr(args, k, None)]
    if mixed or not args.setup or not args.out or not args.record_out: raise _refuse(f"--camera-response takes only --setup, --manifest, --out, --record-out, [--sweep-range, --tracker-from, --tracker-record] (got {mixed})", "just calibrate --camera-response --setup <in.toml> --manifest <manifest.json> --out <out.toml> --record-out <rec.json>")
    sp, out_p, rec_p = Path(args.setup), Path(args.out), Path(args.record_out); mp = Path(args.manifest) if args.manifest else (sp.parent / "manifest.json")
    if not mp.exists(): raise ValueError(f"REFUSED: unavailable: manifest missing at {mp}")
    man = validate_format("manifest", mp); tf, tr_rec_arg = getattr(args, "tracker_from", None), getattr(args, "tracker_record", None); tr_src = Path(tf) if tf else tracker_settings_path(sp)
    if tf and not tr_src.is_file(): raise _refuse(f"--tracker-from missing at {tr_src}", "pass an existing .tracker.toml")
    t_sdef, t_sset = Path(str(tr_src).removesuffix(".tracker.toml") + ".json"), Path(str(tr_src).removesuffix(".tracker.toml") + ".toml"); t_srec = Path(tr_rec_arg) if tr_rec_arg else t_sdef
    if tr_rec_arg and (not tr_src.is_file() or not t_srec.is_file()): raise _refuse(f"--tracker-record missing or has no source tracker ({t_srec})", "pass an existing --tracker-record beside --tracker-from")
    tr_out = tracker_settings_path(out_p) if tr_src.is_file() else None; in_ps = _manifest_inputs(man, mp) | {sp.resolve(), *({p.resolve() for p in (tr_src, t_srec, t_sdef, t_sset) if p.is_file()} if tr_src.is_file() else set())}
    out_ps = [out_p.resolve(), rec_p.resolve(), *([tr_out.resolve()] if tr_out is not None else [])]
    if len(set(out_ps)) != len(out_ps) or any(p in in_ps for p in out_ps): raise _refuse("--out, --record-out, and sibling tracker must be distinct from each other and inputs", "pass distinct paths")
    sr, doc = _parse_sweep_range(getattr(args, "sweep_range", None)), tomlkit.parse(sp.read_text(encoding="utf-8"))
    strict, req = "simulation" in doc, RUN_SHEET_REQUIRED | _SWEEP_REQ | CAMERA_CALIBRATED_KEYS
    vals, prov = load_setup(sp, required=req, strict_keys=strict); msha = manifest_identity(man, mp)
    if tr_out is not None and vals["benchmark"].get("reference_window_s") not in (None, ""): load_tracker_settings(tr_src, allow_empty=True, require_source_manifest=False)
    elif tf: raise _refuse("--tracker-from requires benchmark.reference_window_s", "set benchmark.reference_window_s or omit --tracker-from")
    if vals["camera"].get("response_params"): raise _refuse("setup already has camera.response_params; rerunning Step 2 would reapply calibration", "rerun calibrate --camera-only from the original pre-response setup")
    _refuse_sheet_params(doc)
    if (src_sha := vals["data"].get("source_manifest_sha256")) and src_sha != msha: raise _refuse(f"manifest identity {msha[:12]} != setup {src_sha[:12]}", "pass pinned manifest")
    sr_tok = f"{sr[0]}:{sr[1]}" if sr is not None else "all"; m_sr = re.search(r"sweeps=([0-9]+:[0-9]+|all)", str((doc["data"].get("source_manifest_sha256") or {}).get("note") or ""))
    if not m_sr or m_sr.group(1) != sr_tok: raise _refuse(f"setup handoff window ({m_sr.group(1) if m_sr else 'missing'}) != --sweep-range {sr_tok}", "run calibrate --camera-only on the same sweep window first")
    exp_sr = [sr[0], sr[1]] if sr else [0, max((int(man["n_frames"]) - int(vals["sweep"]["phase_offset_frames"])) // int(vals["sweep"]["frames_per_sweep"]), 0)]
    if tr_rec_arg:
        try: _parse_tracker_record(t_srec)
        except (ValueError, OSError) as exc: raise _refuse(f"invalid --tracker-record JSON at {t_srec}: {exc}", "pass a valid calibration record JSON")
    fo_ok = bool(tr_out is not None and vals["benchmark"].get("reference_window_s") not in (None, "") and t_sset.is_file() and setup_digest(sp) == setup_digest(t_sset) and _frames_only_tracker_ok(tr_src, t_srec, msha, exp_sr))
    cam_w, opt_w, rp, rec = fit_camera_response(mp, vals, prov, msha, sweep_range=sr, class_stats=_size_class_stats(doc)[:2])
    for sec, d in (("camera", cam_w), ("optics", opt_w)):
        for k, (v, s, n) in d.items(): _set_entry(doc[sec], k, v, s, n)
    doc["data"]["source_manifest_sha256"]["note"] = f"64-hex manifest_identity (camera_response applied on {sr_tok}; refit from original pre-response setup)"
    out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(tomlkit.dumps(doc), encoding="utf-8"); nv = load_setup(out_p, required=req, strict_keys=strict)[0]; rec["setup_digest"] = setup_digest(out_p)
    if tr_out is not None and nv["benchmark"].get("reference_window_s") not in (None, ""): _write_tracker(nv, tr_src, tr_out); rec["tracker_sha256"] = file_sha256(tr_out); rec["frames_only_tracker"] = fo_ok
    rec_p.parent.mkdir(parents=True, exist_ok=True); rec_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8"); print(f"CAMERA RESPONSE setup={out_p} record={rec_p} comb={rp['comb_bin_edges']} dark={rec['dark_mode']}"); return 0
def _run_depth_model(args: argparse.Namespace) -> int:
    from tempest_track._sheet_calibrate import fit_depth_model
    mixed = [k for k in ("camera_only", "tracks", "alignment", "scale_from", "target_count", "brightness_from", "link_scales_from", "reference_camera_setup", "class_brightness_json", "shape_fits", "sheet_shape", "spot_optics", "camera_response") if getattr(args, k, None)]
    if mixed or not args.setup or not args.out or not args.record_out or not getattr(args, "tracker_from", None): raise _refuse(f"--depth-model needs --setup, --manifest, --tracker-from, --out, --record-out (got mixed={mixed})", "just calibrate --depth-model --setup <in.toml> --manifest <manifest.json> --tracker-from <t.tracker.toml> --out <out.toml> --record-out <rec.json>")
    sp, out_p, rec_p, tr_p = Path(args.setup), Path(args.out), Path(args.record_out), Path(args.tracker_from); mp = Path(args.manifest) if args.manifest else (sp.parent / "manifest.json")
    if not mp.exists(): raise ValueError(f"REFUSED: unavailable: manifest missing at {mp}")
    if not str(tr_p).endswith(".tracker.toml") or not tr_p.is_file(): raise _refuse(f"--tracker-from must be an existing .tracker.toml (got {tr_p})", "pass a .tracker.toml written by calibrate")
    t_setup, t_sdef = Path(str(tr_p).removesuffix(".tracker.toml") + ".toml"), Path(str(tr_p).removesuffix(".tracker.toml") + ".json"); trec_p = Path(args.tracker_record) if getattr(args, "tracker_record", None) else t_sdef
    if not trec_p.is_file(): raise _refuse(f"--tracker-record missing at {trec_p}", "pass the calibration record JSON written beside --tracker-from")
    man = validate_format("manifest", mp); msha = manifest_identity(man, mp); in_ps = _manifest_inputs(man, mp) | {sp.resolve(), tr_p.resolve(), trec_p.resolve(), *({p.resolve() for p in (t_setup, t_sdef) if p.is_file()})}
    if out_p.resolve() == rec_p.resolve() or out_p.resolve() in in_ps or rec_p.resolve() in in_ps: raise _refuse("--out and --record-out must be distinct and differ from inputs", "pass new output paths")
    sr, doc = _parse_sweep_range(getattr(args, "sweep_range", None)), tomlkit.parse(sp.read_text(encoding="utf-8"))
    _refuse_sheet_params(doc); strict, req = "simulation" in doc, RUN_SHEET_REQUIRED | _SWEEP_REQ | CAMERA_CALIBRATED_KEYS
    vals = load_setup(sp, required=req, strict_keys=strict)[0]
    if (src_sha := vals["data"].get("source_manifest_sha256")) and src_sha != msha: raise _refuse(f"manifest identity {msha[:12]} != setup data.source_manifest_sha256 {src_sha[:12]}", "pass pinned manifest")
    sr_tok = f"{sr[0]}:{sr[1]}" if sr is not None else "all"; m_sr = re.search(r"(?:sweeps=|applied on )([0-9]+:[0-9]+|all)", str((doc["data"].get("source_manifest_sha256") or {}).get("note") or ""))
    if not m_sr or m_sr.group(1) != sr_tok: raise _refuse(f"setup handoff window ({m_sr.group(1) if m_sr else 'missing'}) != --sweep-range {sr_tok}", "calibrate setup and tracker on the same sweep window")
    exp_sr = [sr[0], sr[1]] if sr else [0, max((int(man["n_frames"]) - int(vals["sweep"]["phase_offset_frames"])) // int(vals["sweep"]["frames_per_sweep"]), 0)]
    if not _frames_only_tracker_ok(tr_p, trec_p, msha, exp_sr): raise _refuse("--tracker-record or companion setup failed frames-only manifest/digest/window verification", "run frames-only calibrate on the same manifest and sweep window")
    params, rec = fit_depth_model(sp, mp, tr_p, sr); u = rec["uncertainties_1sigma"]
    nt = f"fitted by calibrate --depth-model (record={rec_p}; " + ", ".join(f"{k}={params[k]:.5g}+-{'n/a' if u[k] is None else f'{u[k]:.3g}'}" for k in u) + ")"
    _set_entry(doc["optics"], "sheet_params", params, "fitted", nt)
    _set_entry(doc["optics"], "spot_flux_counts", rec["spot_flux_after_counts"], "fitted", f"rescaled by calibrate --depth-model (area_in={rec['area_in_sl']:.6g} -> area_new={rec['area_new_sl']:.6g} sl; record={rec_p})")
    out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(tomlkit.dumps(doc), encoding="utf-8"); validate_format("setup", out_p, required=req, strict_keys=strict)
    rec_p.parent.mkdir(parents=True, exist_ok=True); rec_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"DEPTH MODEL setup={out_p} record={rec_p} model={params['model']} d_cm={rec['centroid_shift_sl']:+.4f}sl"); return 0
def run(args: argparse.Namespace) -> int:
    try:
        if (cf := getattr(args, "corrections_from", None)) is not None and (not getattr(args, "link_scales_from", None) or not Path(cf).is_file()):
            raise _refuse(f"--corrections-from goes only with --link-scales-from and needs a tracker file (got {cf})",
                          "just calibrate --setup=<name>.toml --link-scales-from=<run>/tracks.npz --corrections-from=<tracker.toml>")
        if getattr(args, "scale_from", None): return _run_scale(args)
        if getattr(args, "brightness_from", None): return _run_brightness(args)
        if getattr(args, "link_scales_from", None): return _run_link_scales(args)
        if getattr(args, "spot_optics", False): return _run_spot_optics(args)
        if getattr(args, "camera_response", False): return _run_camera_response(args)
        if getattr(args, "depth_model", False): return _run_depth_model(args)
        cam_only = bool(getattr(args, "camera_only", False))
        if not args.record_out: raise _refuse("calibrate needs --record-out", "add --record-out <record.json>")
        sp = Path(args.setup); mp = Path(args.manifest) if args.manifest else (sp.parent / "manifest.json")
        if not mp.exists(): raise ValueError(f"REFUSED: unavailable: manifest missing at {mp}")
        sr = _parse_sweep_range(getattr(args, "sweep_range", None))
        doc = tomlkit.parse(sp.read_text(encoding="utf-8")); sw_tbl = doc["sweep"]
        if not cam_only or getattr(args, "shape_fits", False) or getattr(args, "sheet_shape", False): _refuse_sheet_params(doc)
        al = {} if cam_only else _inputs(doc, args)
        sw_unset = [k for k in _SWEEP_KEYS if k not in sw_tbl or sw_tbl[k]["value"] in ("", [], None)]
        inf_sw = infer_sweep_geometry(mp, sp) if sw_unset else None
        if inf_sw is not None and inf_sw.get("status") != "ok":
            raise ValueError("REFUSED: unavailable: sweep inference failed")
        rp = getattr(args, "reference_camera_setup", None)
        if rp is not None and doc["camera"].get("grey_linear_levels", {}).get("source") == "given": raise _refuse("--reference-camera-setup cannot overwrite given camera.grey_linear_levels", "omit --reference-camera-setup or clear source='given'")
        if sr is not None:
            man_d = validate_format("manifest", mp); sw_e = inf_sw["sweep"] if inf_sw is not None else {k: sw_tbl[k]["value"] for k in ("frames_per_sweep", "phase_offset_frames")}
            n_sw_m = max((int(man_d["n_frames"]) - int(sw_e["phase_offset_frames"])) // int(sw_e["frames_per_sweep"]), 0)
            if sr[0] < 0 or sr[1] <= sr[0] or sr[1] > n_sw_m: raise _refuse(f"--sweep-range {sr[0]}:{sr[1]} out of bounds for 0..{n_sw_m}", f"pass 0:{n_sw_m}")
        if rp is None:
            mi, pr = load_setup(sp, required=RUN_SHEET_REQUIRED, strict_keys="simulation" in doc)
            if pr.get("camera.grey_linear_levels") != "given": mi["camera"].update(grey_codes=[], grey_code_counts=[], grey_linear_levels=[], grey_map_rule="")
            if inf_sw is not None: mi["sweep"].update(inf_sw["sweep"])
        else: mi, pr = sp, None
        rec = measure_image_and_motion(mp, mi, sweep_range=sr, provenance=pr, reference_camera_setup=rp,
                                       shape_fits=bool(getattr(args, "shape_fits", False)))
        img, meta = rec["image"], rec["meta"]; srcs, notes = meta["sources"], meta["notes"]
        if pr and pr.get("camera.grey_linear_levels") == "given" and sum(img["grey_code_counts"]) < int(meta["n_pixels"]):
            raise _refuse(f"{int(meta['n_pixels']) - sum(img['grey_code_counts'])} pixel(s) outside given camera.grey_codes", "cover every observed code or clear source='given'")
        for k in (sw_unset if inf_sw is not None else ()):
            if k in inf_sw["sweep"]: _set_entry(sw_tbl, k, inf_sw["sweep"][k], "measured", "inferred sweep")
        sr_note = f"sweeps={sr[0]}:{sr[1]}" if sr is not None else "sweeps=all"
        _set_entry(doc["data"], "source_manifest_sha256", meta["manifest_sha256"], "measured",
                   f"64-hex manifest_identity ({sr_note})")
        if "rescaled confirmed gain" in str((doc["optics"].get("gain_counts_per_e") or {}).get("note") or ""): raise _refuse("setup carries a Step-2 rescaled confirmed gain; refitting from it would divide gain twice", "recalibrate from the original pre-response setup")
        doc["camera"].pop("response_params", None)
        if cam_only and not getattr(args, "shape_fits", False) and not getattr(args, "sheet_shape", False): doc["optics"].pop("sheet_params", None)
        _set_entry(doc["data"], "source_archive_sha256", meta["archive_sha256"], "measured",  # binds other windows
                   "SHA-256 of the camera archive the pinned manifest reads (empty before calibration)")
        g_rb, v_rb, rb_est = _size_class_stats(doc); bb = meta.get("borrowed_map_basis")
        cbj, wf = getattr(args, "class_brightness_json", None), None
        if cbj: wf = json.loads(Path(cbj).read_text())["groupings"]["gmm_height_cut"]["wing_fit_all"]
        meta["size_class_gmean_relative_brightness"], meta["size_class_var_log_rb"] = g_rb, v_rb
        if wf is not None:
            meta["class0_spot_flux_counts"] = float(wf["median_lower"])
            meta["model_pooled_spot_flux_counts"] = float(wf["median_lower"]) * g_rb
        for fq in sorted(CAMERA_CALIBRATED_KEYS - {"data.source_manifest_sha256"}):
            sec, key = fq.split(".", 1); val, src, nt = img[key], srcs.get(key, "estimated"), notes.get(key)
            if key == "spot_flux_counts" and wf is not None:
                val, src = float(wf["median_lower"]), "estimated"
                nt = (f"first-class sample median from height-split class tool (limits sensitivity to "
                      f"extreme fitted amplitudes; median_ratio={wf['median_ratio']:.4f}, "
                      f"mean_ratio={wf['mean_ratio']:.4f}; estimated LUT)")
            elif key == "spot_flux_counts" and abs(g_rb - 1.0) > 1e-9:
                val, src = float(val) / g_rb, ("estimated" if rb_est else src)
                nt = f"first-class flux = pooled / gmean_rb ({g_rb:.6f}); assumes class relative_brightness"
            elif key == "brightness_sd" and v_rb > 1e-12:
                val, src = math.sqrt(max(float(val) ** 2 - v_rb, 0.0)), ("estimated" if rb_est else src)
                nt = f"within-class log-sd = sqrt(total^2 - var_log_rb {v_rb:.6f}); assumes size_classes"
            if bb and nt and bb not in nt: nt = f"{nt}; {bb}"
            _set_entry(doc[sec], key, val, src, nt)
        if (sn := notes.get("shot_noise")) and doc["optics"].get("shot_noise", {}).get("source") != "given":
            _set_entry(doc["optics"], "shot_noise", img["shot_noise"], srcs["shot_noise"], sn)
        for key in (OPTICS_SHAPE_KEYS if getattr(args, "shape_fits", False) else ()):   # cleared when not measured
            if img.get(key) is not None or key in doc["optics"]:
                _set_entry(doc["optics"], key, img.get(key), srcs.get(key, "measured"),
                           notes.get(key) or "not measured in this calibration")
        if getattr(args, "shape_fits", False) and "sheet_exponents" in doc["optics"]:   # halves re-measured Gaussian
            _set_entry(doc["optics"], "sheet_exponents", None, "measured",
                       "cleared: the split sheet was re-measured with Gaussian halves "
                       "(calibrate --sheet-shape sets it)")
        _refuse_skew_without_law(doc["optics"])   # before writing: the input setup stays intact
        out_p = Path(args.out) if args.out else sp; out_p.parent.mkdir(parents=True, exist_ok=True)
        if getattr(args, "sheet_shape", False) and cam_only and not tracker_settings_path(sp).exists():
            raise _refuse("--sheet-shape needs the tracker file beside the setup", f"add {tracker_settings_path(sp)}")
        sheet = bool(getattr(args, "sheet_shape", False))   # --sheet-shape: any failure restores setup and tracker
        before = {p: (p.read_text(encoding="utf-8") if p.exists() else None)
                  for p in (out_p, *(() if cam_only else (tracker_settings_path(out_p),)))} if sheet else {}
        try:
            out_p.write_text(tomlkit.dumps(doc), encoding="utf-8")
            strict, cam_req = "simulation" in doc, RUN_SHEET_REQUIRED | _SWEEP_REQ | CAMERA_CALIBRATED_KEYS
            validate_format("setup", out_p, required=cam_req, strict_keys=strict)
            if not cam_only:
                rec["motion"], meta["motion"] = _full(doc, args, sp, out_p, mp, sr, cam_req, strict, al)
                meta["motion_status"] = "measured"; out_p.write_text(tomlkit.dumps(doc), encoding="utf-8")
                vals = load_setup(out_p, required=CALIBRATED_REQUIRED, strict_keys=strict)[0]
                _write_tracker(vals, tracker_settings_path(sp), tracker_settings_path(out_p), full_cal=True)
            if sheet:
                from tempest_track.depth import DEPTH_REQUIRED
                from tempest_track.sheet_shape import measure_sheet_shape
                tsp = sp if cam_only else out_p   # camera-only writes no tracker: the input setup's
                vals = load_setup(out_p, required=cam_req | DEPTH_REQUIRED, strict_keys=strict)[0]   # before detect
                sh = measure_sheet_shape(out_p, tsp, mp, vals, sweep_range=sr)
                r = sh["rounds"][-1]
                nt = (f"calibrate --sheet-shape (diagnostic): split generalized-Gaussian fit to the tracker-aligned "
                      f"crossing profile of this run's frames, {len(sh['rounds'])} rounds "
                      f"({'converged' if sh['converged'] else 'NOT converged'}), {r['n_crossings']} crossings, "
                      f"chi2/dof {r['chi2_per_dof']:.3g}, depth shift {r['shift_sl']:+.3f} sl")
                for key in ("sheet_fwhm_up_mm", "sheet_fwhm_down_mm", "sheet_exponents"):
                    _set_entry(doc["optics"], key, sh[key], "measured", nt)
                out_p.write_text(tomlkit.dumps(doc), encoding="utf-8")
                validate_format("setup", out_p, required=cam_req, strict_keys=strict); meta["sheet_shape"] = sh
                print(f"SHEET SHAPE fwhm_up_mm={sh['sheet_fwhm_up_mm']:.5f} "
                      f"fwhm_down_mm={sh['sheet_fwhm_down_mm']:.5f} "
                      f"exponents={[round(b, 4) for b in sh['sheet_exponents']]} rounds={len(sh['rounds'])} "
                      f"converged={sh['converged']} chi2_per_dof={r['chi2_per_dof']:.3g} (diagnostic; see --help)")
                if not sh["converged"]:
                    print(f"WARNING: --sheet-shape did not converge in {len(sh['rounds'])} rounds; the setup holds the "
                          "last round", file=sys.stderr)
            dig = setup_digest(out_p)
            tr_p_out = None if cam_only else tracker_settings_path(out_p)
            meta["provenance"] = {
                "command": " ".join(sys.argv), "git_commit": _git_commit(), "machine": socket.gethostname(),
                "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "hpcc_job_id": os.environ.get("SLURM_JOB_ID", ""), "setup_digest": dig,
                **({"tracker_sha256": file_sha256(tr_p_out)} if tr_p_out is not None and tr_p_out.is_file() else {}),
                **{k: meta[k] for k in ("archive_sha256", "manifest_sha256", "sweep_ids", "stride", "is_clip")}}
            rec_p = Path(args.record_out); rec_p.parent.mkdir(parents=True, exist_ok=True)
            rec_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        except BaseException:
            for p, txt in before.items():
                if txt is not None: p.write_text(txt, encoding="utf-8")
                elif p.exists(): p.unlink()
            raise
        print(f"CALIBRATED [{'camera-only' if cam_only else 'full'}] setup={out_p} record={rec_p} "
              f"digest={dig[:12]}"); return 0
    except ValueError as exc: print(str(exc), file=sys.stderr); return 2
