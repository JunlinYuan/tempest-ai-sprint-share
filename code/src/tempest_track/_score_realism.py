"""Pure realism row evaluator, path statistics, visual-review rows, and required-check gate."""

from __future__ import annotations

import json, math, re
from datetime import datetime, timezone
from typing import Any

import numpy as np

from tempest_track._score_stats import histogram_block_se

_CDENSE_RE, _SHA64_RE = re.compile(r"c_dense=(\d+)"), re.compile(r"^[0-9a-f]{64}$")
_CLASS_FLUX_RE = re.compile(r"^spot_flux_class(\d+)_counts$")
BASE_IMAGE_CHECKS = (("spot_sigma_px", "px", 0.0), ("spots_per_lit_frame", "spots/frame", 0.0),
                     ("spot_flux_counts", "counts", 0.0), ("read_noise_counts", "counts", 0.0), ("saturated_fraction", "frac", None))
VISUAL_REVIEW_IMAGE_CHECKS = ("grey_code_absent_count", "grey_code_frequency_well_sampled", "spot_footprint_2p5pct",
                              "slice_spot_flux", "slice_spots_per_frame", "spot_size_med", "spot_size_iqr", "spot_ar_med", "spot_ar_iqr")
_VR_SPECS: dict[str, tuple[float, float, str, str, str | None]] = {
    "grey_code_absent_count": (0.0, 0.0, "pixels", "exact", None),
    "grey_code_frequency_well_sampled": (0.20, 0.0, "frac", "abs", "se_block"),
    "spot_footprint_2p5pct": (0.20, 1.5, "px^2", "abs", "const"),
    "slice_spot_flux": (0.30, 0.10, "counts", "max_slice_abs", "max_target_frac"),
    "slice_spots_per_frame": (0.25, 0.10, "spots/frame", "max_slice_abs", "max_target_frac"),
    "spot_size_med": (0.25, 0.0, "px", "rel", None), "spot_size_iqr": (0.35, 0.0, "px", "abs", "split_half_iqr"),
    "spot_ar_med": (0.25, 0.0, "1", "rel", None), "spot_ar_iqr": (0.35, 0.0, "1", "abs", "split_half_iqr"),
}
_MOT_SPECS = {
    "typical_spacing_mm": ("tol_spacing", "mm"), "typical_speed_m_s": ("tol_speed", "m/s"),
    "speed_spread_m_s": ("tol_speed", "m/s"), "accel_spread_m_s2": ("tol_accel", "m/s^2"),
    "depth_spread_mm": ("tol_depth_close_pass", "mm"), "close_pass_rate_hz": ("tol_depth_close_pass", "Hz"),
}
_BASE_UNITS = {n: u for n, u, _ in BASE_IMAGE_CHECKS}
_is_num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
_is_int = lambda x: isinstance(x, int) and not isinstance(x, bool)
_close = lambda a, b: math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
_has_real_frames = lambda rk: rk in ("lab_run", "declared_setup_with_spot_ref")
format_note = lambda p, ops: (f"{s}; " if (s := p.strip().rstrip(";")) else "") + "ops=" + json.dumps(
    ops, sort_keys=True, separators=(",", ":"), allow_nan=False)

def parse_ops(note: str) -> dict[str, Any] | None:
    raw = note.rsplit("; ops=", 1)[1] if "; ops=" in note else (note[4:] if note.startswith("ops=") else "")
    try: return obj if raw and isinstance(obj := json.loads(raw), dict) else None
    except ValueError: return None

def setup_scope(setup: dict[str, Any]) -> tuple[bool, int, int | None, float]:
    planar = bool(setup["benchmark"].get("planar_only")) or setup["sweep"].get("slice_spacing_mm") in (None, "")
    scs = setup.get("particles", {}).get("size_classes") or []
    n_c, m = (len(scs) or 1), _CDENSE_RE.search(str(setup.get("camera", {}).get("grey_map_rule") or ""))
    g_rb = (math.exp(sum(int(c["count"]) * math.log(float(c["relative_brightness"])) for c in scs)
                     / sum(int(c["count"]) for c in scs)) if n_c >= 2 else 1.0)
    return planar, n_c, (int(m.group(1)) if m else None), g_rb

def required_realism_checks(
    reference_kind: str, planar_only: bool, source_kind: str, *, n_classes: int = 1, has_c_dense: bool = True,
) -> dict[str, set[str]]:
    imgs = set(_BASE_UNITS) | {"background_by_slice_counts"}
    if _has_real_frames(reference_kind):
        if n_classes == 1: imgs.add("brightness_sd_raw")
        elif n_classes >= 2 and source_kind == "simulation": imgs |= {f"spot_flux_class{c}_counts" for c in range(n_classes)}
    if reference_kind != "lab_run":
        mot = {"particle_count", "typical_spacing_mm", "typical_speed_m_s", "close_pass_rate_hz"}
        return {"motion": mot | (set() if planar_only else {"depth_spread_mm"}), "images": imgs, "subpixel_hist": set()}
    mot = {"particle_count", "typical_spacing_mm", "speed_spread_m_s", "accel_spread_m_s2", "close_pass_rate_hz"}
    hist = {"subpixel_hist_x", "subpixel_hist_y"} | ({"replay_truth_flat_x", "replay_truth_flat_y"} if source_kind == "replay" else set())
    if not planar_only: mot.add("depth_spread_mm"); hist.add("subpixel_hist_z")
    vr = set(VISUAL_REVIEW_IMAGE_CHECKS) - (set() if has_c_dense else {"grey_code_absent_count"})
    return {"motion": mot, "images": imgs | vr, "subpixel_hist": hist}

def _row_spec(cat: str, nm: str, setup: dict[str, Any], rk: str, n_c: int, g_rb: float) -> dict[str, Any] | None:
    bm, opt, par = setup["benchmark"], setup["optics"], setup["particles"]
    nsl, ti = int(setup["sweep"]["frames_per_sweep"]), float(bm["tol_image"])
    dm, di, sr = rk != "lab_run", rk == "declared_setup", rk == "declared_setup_with_spot_ref"
    mk = lambda c, r, u, fk=None, fv=0.0, st=None, mn=1: {
        "cmp": c, "rel": float(r), "unit": u, "fk": fk, "fv": float(fv), "nsl": nsl, "st": st, "min_n": mn}
    if cat == "motion":
        if nm == "particle_count": return mk("exact", 0.0, "particles", st=float(par["count"]) if dm else None)
        if nm in _MOT_SPECS:
            tk, u = _MOT_SPECS[nm]
            return mk("rel", bm[tk], u, st=float(par[nm]) if (dm and par.get(nm) is not None) else None)
    elif cat == "subpixel_hist" and nm.startswith(("subpixel_hist_", "replay_truth_flat_")):
        return mk("max_bin_abs", bm["tol_subpixel_bin"], "bin_diff", "hist", bm["tol_subpixel_bin"])
    elif cat == "images":
        if nm in _BASE_UNITS and nm != "saturated_fraction":
            use = di or (sr and nm == "spots_per_lit_frame")
            st = float(opt[nm]) * (g_rb if nm == "spot_flux_counts" else 1.0) if (use and opt.get(nm) is not None) else None
            return mk("rel", ti, _BASE_UNITS[nm], st=st)
        if nm == "saturated_fraction":
            return mk("abs", ti, "frac", "const", bm["tol_saturated_near_zero"], st=float(opt[nm]) if (di and opt.get(nm) is not None) else None)
        if nm == "background_by_slice_counts":
            return mk("max_slice_abs", ti, "counts", "const", bm["tol_background_near_zero"],
                      st=[float(x) for x in opt[nm]] if (di and opt.get(nm)) else None)
        if nm == "brightness_sd_raw": return mk("rel", ti, "1", mn=2)
        if (m := _CLASS_FLUX_RE.match(nm)) and 0 <= int(m.group(1)) < n_c: return mk("rel", ti, "counts")
        if nm in _VR_SPECS: rd, fd, u, cd, fk = _VR_SPECS[nm]; return mk(cd, rd, u, fk, fd)
    return None

def _floor_val(spec: dict[str, Any], ops: dict[str, Any] | None, tgt: float) -> float | None:
    fk = spec["fk"]
    if fk == "const": return float(spec["fv"])
    if not isinstance(ops, dict): return None
    if fk == "se_block": return 3.0 * float(v) if (_is_num(v := ops.get("se_block")) and float(v) >= 0.0) else None
    if fk == "split_half_iqr":
        if (sh := ops.get("split_half_iqr")) is None: return 0.0
        h1, h2 = ops.get("iqr_h1"), ops.get("iqr_h2")
        ok = _is_num(sh) and _is_num(h1) and _is_num(h2) and float(sh) >= 0.0
        return 3.0 * float(sh) if (ok and _close(float(sh), abs(float(h1) - float(h2)))) else None
    if fk == "max_target_frac":
        ok = _is_num(mt := ops.get("max_target")) and float(mt) >= 0.0 and abs(tgt) <= float(mt) + 1e-12
        return float(spec["fv"]) * float(mt) if ok else None
    return 0.0

def eval_realism_row(row: dict[str, Any], spec: dict[str, Any]) -> str:
    """Pure row evaluator shared by evaluate_realism and consumer gates."""
    if row.get("result") == "unavailable": return "unavailable"
    ck, vr, tr, tlr, nr = spec["cmp"], row.get("value"), row.get("target"), row.get("tolerance"), row.get("n_samples")
    if row.get("comparison") != ck or not (_is_num(vr) and _is_num(tr) and _is_num(tlr) and _is_int(nr)): return "fail"
    v, t, tol = float(vr), float(tr), float(tlr)
    if tol < 0.0 or int(nr) < int(spec["min_n"]): return "fail"
    ops, st = parse_ops(str(row.get("note") or "")), spec["st"]
    if ck in ("exact", "rel", "abs", "max_slice_abs"):
        if ck == "max_slice_abs":
            if not isinstance(ops, dict) or not _is_int(si := ops.get("slice_idx")) or not (0 <= si < spec["nsl"]): return "fail"
            if isinstance(st, list) and (si >= len(st) or not _close(t, float(st[si]))): return "fail"
        elif st is not None and not _close(t, float(st)): return "fail"
        if ck == "exact": return "pass" if (tol == 0.0 and v == t) else "fail"
        fl = 0.0 if ck == "rel" else _floor_val(spec, ops, t)
        return "pass" if (fl is not None and tol <= max(spec["rel"] * abs(t), fl) + 1e-12 and abs(v - t) <= tol + 1e-12) else "fail"
    if ck == "max_bin_abs" and t == 0.0 and v >= 0.0 and isinstance(ops, dict):
        bins, nt, n_r = ops.get("bins"), ops.get("n_tool"), ops.get("n_ref")
        if not (isinstance(bins, list) and len(bins) == 10 and _is_int(nt) and nt >= 1 and (n_r is None or (_is_int(n_r) and n_r >= 1))): return "fail"
        lg, tol0, parsed = ((nt >= 10_000) if n_r is None else (nt >= 10_000 and n_r >= 10_000)), spec["fv"], []
        for e in bins:
            if not (isinstance(e, list) and len(e) == 3 and all(_is_num(x) for x in e)): return "fail"
            db, sb, tb = float(e[0]), float(e[1]), float(e[2])
            if sb < 0.0 or tb < 0.0 or not _close(tb, tol0 if lg else max(tol0, 3.0 * sb)): return "fail"
            parsed.append((db, tb))
        bs = max(range(10), key=lambda i: abs(parsed[i][0]) - parsed[i][1])
        return "pass" if (_close(v, abs(parsed[bs][0])) and _close(tol, parsed[bs][1]) and all(abs(db) <= tb + 1e-12 for db, tb in parsed)) else "fail"
    return "fail"

def check_required_realism(
    checks: dict[str, list[dict[str, Any]]], reference_kind: str, planar_only: bool, source_kind: str, *,
    setup: dict[str, Any], visual_review: dict[str, Any] | None = None,
    manifest_sha256: str | None = None, require_visual_review: bool = False,
) -> str | None:
    """Pure producer/consumer gate re-evaluating every row with eval_realism_row."""
    _, n_c, c_d, g_rb = setup_scope(setup)
    req = required_realism_checks(reference_kind, planar_only, source_kind, n_classes=n_c, has_c_dense=(c_d is not None))
    for cat, req_names in req.items():
        seen: dict[str, str] = {}
        for row in checks.get(cat, []):
            nm = str(row.get("name", ""))
            if nm in seen: return f"realism.json has duplicate {cat} check {nm!r}"
            if (spec := _row_spec(cat, nm, setup, reference_kind, n_c, g_rb)) is None: return f"realism.json has unknown {cat} check {nm!r}"
            if (vd := eval_realism_row(row, spec)) != row.get("result"): return f"realism.json {cat}.{nm} stored result {row.get('result')!r} != {vd!r}"
            if vd == "fail": return f"realism.json contains a failing check in {cat!r}: {nm}"
            seen[nm] = vd
        if missing := [nm for nm in sorted(req_names) if seen.get(nm) != "pass"]: return f"realism.json missing passing required {cat} checks: {missing}"
    if reference_kind == "lab_run" and (require_visual_review or visual_review is not None):
        vr = visual_review
        if not isinstance(vr, dict) or not isinstance(od := vr.get("open_differences"), list): return "lab_run realism requires visual_review"
        rev, shas = str(vr.get("reviewer") or "").strip(), vr.get("reviewed_frame_sha256s")
        if vr.get("passed") is not (len(od) == 0) or not vr["passed"] or not rev or rev.lower() == "renderer" or (manifest_sha256 and vr.get("real_manifest_sha256") == manifest_sha256):
            return "lab_run visual_review passed/reviewer/manifest invariant failed"
        if not (isinstance(shas, list) and len(shas) >= 2 and len(shas) % 2 == 0 and len(set(shas)) == len(shas) and all(_SHA64_RE.match(str(s)) for s in shas)):
            return "lab_run visual_review reviewed_frame_sha256s invalid"
    return None

def _spot_count(m: dict[str, Any] | None) -> int:
    sss = ((m or {}).get("image") or {}).get("slice_spot_size")
    return sum(int(e.get("count", 0)) for e in sss if isinstance(e, dict)) if isinstance(sss, list) and sss else int(((m or {}).get("meta") or {}).get("n_spots") or 0)

def _resolve_vr_overrides(rmeas: dict[str, Any], tmeas: dict[str, Any] | None) -> dict[str, tuple[float, float]]:
    if rmeas.get("tolerances"): raise ValueError("Rendered-side 'tolerances' overrides forbidden; use real_measures['tolerances']")
    out = {k: (v[0], v[1]) for k, v in _VR_SPECS.items()}
    for k, ov in ((tmeas or {}).get("tolerances") or {}).items():
        if k not in out: continue
        dr, df = out[k]
        if _is_num(ov): rr, ff = float(ov), df
        elif isinstance(ov, dict) and _is_num(ov.get("rel", dr)) and _is_num(ov.get("abs", df)): rr, ff = float(ov.get("rel", dr)), float(ov.get("abs", df))
        else: raise ValueError(f"Invalid tolerance override for {k}: {ov!r}")
        if rr < 0.0 or ff < 0.0 or rr > dr + 1e-12 or ff > df + 1e-12: raise ValueError(f"Tolerance override for {k} exceeds default ({dr}, {df})")
        out[k] = (rr, ff)
    return out

def _unavail(nm: str, ref: str, spec: dict[str, Any], reason: str, n_s: int = 0, note: str = "") -> dict[str, Any]:
    d: dict[str, Any] = {"name": nm, "reference": ref, "value": None, "target": None, "tolerance": None,
                         "unit": spec["unit"], "comparison": spec["cmp"], "result": "unavailable", "reason": reason, "n_samples": n_s}
    return {**d, "note": note} if note else d

def _mk_row(nm: str, ref: str, val: float, tgt: float, tol: float, n_s: int, prefix: str, ops: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    row = {"name": nm, "reference": ref, "value": float(val), "target": float(tgt), "tolerance": float(tol),
           "unit": spec["unit"], "comparison": spec["cmp"], "result": "pass", "reason": "", "n_samples": int(n_s), "note": format_note(prefix, ops)}
    row["result"] = eval_realism_row(row, spec)
    return row

def _hist_entry(nm: str, ref: str, res: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    if not res["available"]: return _unavail(nm, ref, spec, res["reason"], int(res["n_samples"]), res["note"])
    diffs, ses, tols = [float(a - b) for a, b in zip(res["hist"], res["ref_hist"])], [float(x) for x in res["se"]], [float(x) for x in res["effective_tol"]]
    bs = max(range(10), key=lambda i: abs(diffs[i]) - tols[i])
    ops = {"bins": [[diffs[i], ses[i], tols[i]] for i in range(10)], "worst_bin": bs,
           "n_tool": int(res["n_tool"]), "n_ref": None if res["n_ref"] is None else int(res["n_ref"])}
    return _mk_row(nm, ref, abs(diffs[bs]), 0.0, tols[bs], int(res["n_samples"]), res["note"], ops, spec)

def _slice_row(nm: str, ref: str, vl: Any, tl: Any, r_tol: float, fl_abs: float, fl_frac: float, note: str, sw_ops: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    nsl = spec["nsl"]
    if not (isinstance(vl, (list, tuple, np.ndarray)) and isinstance(tl, (list, tuple, np.ndarray)) and len(vl) == nsl and len(tl) == nsl):
        return _unavail(nm, ref, spec, "missing or wrong-length per-slice vector")
    va, ta = np.asarray(vl, float), np.asarray(tl, float)
    mt = float(np.max(np.abs(ta))) if ta.size else 0.0
    tols = np.maximum(r_tol * np.abs(ta), fl_frac * mt if fl_frac > 0.0 else fl_abs)
    idx = int(np.argmax(np.abs(va - ta) - tols))
    return _mk_row(nm, ref, float(va[idx]), float(ta[idx]), float(tols[idx]), nsl, note,
                   {**sw_ops, "slice_idx": idx, **({"max_target": mt} if fl_frac > 0.0 else {})}, spec)

def _vr_image_rows(ri: dict[str, Any], ti: dict[str, Any], setup: dict[str, Any], c_d: int | None,
                   vt: dict[str, tuple[float, float]], sp_m: int, sw_ops: dict[str, Any], lx: dict[str, Any], sp: Any) -> list[dict[str, Any]]:
    rows, R = [], "real_lab_run"
    rc_g, lc_g, se_g = lx.get("rend_grey_counts"), lx.get("real_grey_counts"), lx.get("se_block")
    if c_d is not None:
        s_ab = sp("images", "grey_code_absent_count")
        if rc_g is None or len(rc_g) == 0: rows.append(_unavail("grey_code_absent_count", R, s_ab, "missing counts"))
        else:
            ok_c, ar = {int(c) for c in (setup["camera"].get("grey_codes") or [])}, np.asarray(rc_g, np.int64)
            rows.append(_mk_row("grey_code_absent_count", R, float(sum(int(ar[c]) for c in range(min(c_d, ar.size)) if c not in ok_c)),
                                0.0, 0.0, int(ar.sum()), "exact", {"c_dense": c_d}, s_ab))
    s_gf, rg_r = sp("images", "grey_code_frequency_well_sampled"), vt["grey_code_frequency_well_sampled"][0]
    if rc_g is None or lc_g is None or se_g is None: rows.append(_unavail("grey_code_frequency_well_sampled", R, s_gf, "missing se_block"))
    else:
        ar, al, sa = np.asarray(rc_g, float), np.asarray(lc_g, float), np.asarray(se_g, float)
        nr_p, nl_p = float(ar.sum()), float(al.sum())
        pr, pl = ar / max(nr_p, 1.0), al / max(nl_p, 1.0)
        ws = np.flatnonzero((al >= 50.0) & (pl * nr_p >= 50.0))
        if ws.size == 0: rows.append(_unavail("grey_code_frequency_well_sampled", R, s_gf, "no codes"))
        else:
            tols = np.maximum(rg_r * pl[ws], 3.0 * sa[ws]); j = int(np.argmax(np.abs(pr[ws] - pl[ws]) - tols)); cs = int(ws[j])
            og = {"code": cs, "se_block": float(sa[cs]), "n_blocks_rend": lx.get("n_blocks_rend"), "n_blocks_real": lx.get("n_blocks_real")}
            rows.append(_mk_row("grey_code_frequency_well_sampled", R, float(pr[cs]), float(pl[cs]), float(tols[j]), int(ws.size), f"rel={rg_r}, 3*se_block", og, s_gf))
    s_fp, (fp_r, fp_f), fv, ft = sp("images", "spot_footprint_2p5pct"), vt["spot_footprint_2p5pct"], ri.get("spot_footprint_2p5pct"), ti.get("spot_footprint_2p5pct")
    rows.append(_unavail("spot_footprint_2p5pct", R, s_fp, "missing measurement") if (fv is None or ft is None) else _mk_row("spot_footprint_2p5pct", R, float(fv), float(ft), max(fp_r * abs(float(ft)), fp_f), sp_m, f"rel={fp_r}, floor={fp_f}", sw_ops, s_fp))
    for snm in ("slice_spot_flux", "slice_spots_per_frame"):
        sr, sf = vt[snm]
        rows.append(_slice_row(snm, R, ri.get(snm), ti.get(snm), sr, 0.0, sf, f"rel={sr}, floor={sf}*max_k", sw_ops, sp("images", snm)))
    sar, sal, shd = ri.get("spot_size_and_axis_ratio") or {}, ti.get("spot_size_and_axis_ratio") or {}, lx.get("split_half") or {}
    for ks, nm_r in (("size_med", "spot_size_med"), ("size_iqr", "spot_size_iqr"), ("ar_med", "spot_ar_med"), ("ar_iqr", "spot_ar_iqr")):
        spec_r, iqr, rr = sp("images", nm_r), ks.endswith("_iqr"), vt[nm_r][0]
        if not (isinstance(sar, dict) and isinstance(sal, dict) and sar.get(ks) is not None and sal.get(ks) is not None):
            rows.append(_unavail(nm_r, R, spec_r, "missing measurement")); continue
        sv, stv, she = float(sar[ks]), float(sal[ks]), (shd.get(ks) if (iqr and isinstance(shd, dict)) else None)
        if iqr and isinstance(she, dict) and _is_num(she.get("split_half_iqr")): tq, oq, nq = max(rr * abs(stv), 3.0 * float(she["split_half_iqr"])), {**sw_ops, **she}, f"rel={rr}, 3*split_half_iqr"
        else: tq, oq, nq = rr * abs(stv), ({**sw_ops, "split_half_iqr": None} if iqr else sw_ops), f"{'split_half_sweeps_insufficient; ' if iqr else ''}rel={rr}"
        rows.append(_mk_row(nm_r, R, sv, stv, tq, sp_m, nq, oq, spec_r))
    return rows

def evaluate_realism(
    *, dataset_id: str, manifest_sha256: str, setup_sha256: str, dataset_sha256: str, truth_sha256: str,
    source_kind: str, reference_kind: str, setup_path: str, reference_description: str, setup: dict[str, Any],
    rendered_measures: dict[str, Any], rendered_particle_count: int, real_measures: dict[str, Any] | None = None,
    real_particle_count: float | None = None, rendered_baseline_tracks: dict[str, np.ndarray] | None = None,
    real_baseline_tracks: dict[str, np.ndarray] | None = None, replay_truth_pix: np.ndarray | None = None,
    replay_truth_in_view: np.ndarray | None = None, visual_review: dict[str, Any] | None = None,
    truth_path: str | None = None, code_revision: str = "dev", lab_extras: dict[str, Any] | None = None,
    parent_positions: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    parent_ref_positions: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Pure realism evaluator returning validated realism.json payload."""
    planar, n_cls, c_d, g_rb = setup_scope(setup)
    if planar and n_cls >= 2: raise ValueError("Planar multi-class realism evaluation is not supported")
    vt, bm, opt, par = _resolve_vr_overrides(rendered_measures, real_measures), setup["benchmark"], setup["optics"], setup["particles"]
    ti_t, ts0, tb0, tbin = float(bm["tol_image"]), float(bm["tol_saturated_near_zero"]), float(bm["tol_background_near_zero"]), float(bm["tol_subpixel_bin"])
    dt_sw, is_lab = 1.0 / float(setup["sweep"]["sweep_rate_hz"]), (reference_kind == "lab_run")
    rm, ri, rmeta = rendered_measures.get("motion"), rendered_measures["image"], rendered_measures.get("meta") or {}
    tm, ti, tmeta = (real_measures or {}).get("motion"), (real_measures or {}).get("image") or {}, (real_measures or {}).get("meta") or {}
    stat = "planar_median_clipped_top" if planar else ("3d_geometric_mean" if n_cls == 1 else "3d_pooled_geometric_mean")
    sp_r, sp_l, sw_ops = _spot_count(rendered_measures), _spot_count(real_measures), {"stat": stat, "sweeps": rmeta.get("sweep_ids")}
    sp = lambda c, n: _row_spec(c, n, setup, reference_kind, n_cls, g_rb)
    mn = lambda k, ex="": "; ".join(dict.fromkeys(str(p) for p in ((rmeta.get("notes") or {}).get(k), (tmeta.get("notes") or {}).get(k), rmeta.get("borrowed_map_basis"), tmeta.get("borrowed_map_basis"), ex) if p))

    def _mot(nm: str, ref: str, v: Any, t: Any) -> dict[str, Any]:
        sm = sp("motion", nm)
        if rm is None or (is_lab and tm is None):
            wm = "; ".join(dict.fromkeys(str(x) for x in (rmeta.get("motion_status"), tmeta.get("motion_status")) if x and x != "measured"))
            return _unavail(nm, ref, sm, wm or "motion measures unavailable")
        if v is None or t is None: return _unavail(nm, ref, sm, "missing measurement")
        rmn, tmn = rmeta.get("n_samples"), tmeta.get("n_samples")
        nr = rmn.get(nm, rendered_particle_count) if isinstance(rmn, dict) else rendered_particle_count
        dl = int(round(real_particle_count)) if real_particle_count is not None else rendered_particle_count
        nl = tmn.get(nm, dl) if isinstance(tmn, dict) else dl
        return _mk_row(nm, ref, float(v), float(t), sm["rel"] * abs(float(t)), min(int(nr), int(nl)) if is_lab else int(nr), "", {"sweeps": rmeta.get("sweep_ids")}, sm)

    ref_lbl = "real_lab_run" if is_lab else "declared_setup"
    pc_t = (None if real_particle_count is None else float(round(real_particle_count))) if is_lab else float(par["count"])
    mot_c = [_unavail("particle_count", ref_lbl, sp("motion", "particle_count"), "missing real particle count") if pc_t is None
             else _mk_row("particle_count", ref_lbl, float(rendered_particle_count), pc_t, 0.0, int(rendered_particle_count), "", {}, sp("motion", "particle_count"))]
    mks = ("typical_spacing_mm", "speed_spread_m_s", "accel_spread_m_s2", "close_pass_rate_hz") if is_lab else ("typical_spacing_mm", "typical_speed_m_s", "close_pass_rate_hz")
    mot_c.extend(_mot(nm, ref_lbl, None if rm is None else rm.get(nm), (None if tm is None else tm.get(nm)) if is_lab else par.get(nm)) for nm in mks)
    if not planar: mot_c.append(_mot("depth_spread_mm", ref_lbl, None if rm is None else rm.get("depth_spread_mm"), (None if tm is None else tm.get("depth_spread_mm")) if is_lab else par.get("depth_spread_mm")))
    elif is_lab: mot_c.append(_unavail("depth_spread_mm", ref_lbl, sp("motion", "depth_spread_mm"), "planar_only run"))
    hist_c: list[dict[str, Any]] = []
    if is_lab:
        pt, pr = parent_positions or {}, parent_ref_positions or {}
        if rendered_baseline_tracks is not None and real_baseline_tracks is not None:
            for ax, col in (("x", "x_px"), ("y", "y_px"), *(() if planar else (("z", "z_sl"),))):
                res = histogram_block_se(rendered_baseline_tracks[col], rendered_baseline_tracks["frame"], dt_sw, tbin,
                                         ref_coords=real_baseline_tracks[col], ref_sweeps=real_baseline_tracks["frame"],
                                         parent_positions=pt.get(ax), parent_ref_positions=pr.get(ax))
                hist_c.append(_hist_entry(f"subpixel_hist_{ax}", ref_lbl, res, sp("subpixel_hist", f"subpixel_hist_{ax}")))
        if source_kind == "replay" and replay_truth_pix is not None and replay_truth_in_view is not None:
            si, pi = np.nonzero(replay_truth_in_view)
            hist_c.extend(_hist_entry(f"replay_truth_flat_{ax}", "flat_1.0", histogram_block_se(replay_truth_pix[si, pi, ci], si, dt_sw, tbin),
                                      sp("subpixel_hist", f"replay_truth_flat_{ax}")) for ax, ci in (("x", 0), ("y", 1)))
        img_src = {k: (ref_lbl, ti.get(k), True) for k in (*_BASE_UNITS, "background_by_slice_counts")}
        label = "" if (visual_review and visual_review.get("passed")) else "visual review pending or open differences"
    else:
        u_sp = reference_kind == "declared_setup_with_spot_ref"
        img_src = {k: (("spot_ref_real_frames", ti.get(k), True) if (u_sp and k != "spots_per_lit_frame")
                       else (ref_lbl, (None if opt.get(k) is None else float(opt[k]) * g_rb) if k == "spot_flux_counts" else opt.get(k), False))
                   for k in (*_BASE_UNITS, "background_by_slice_counts")}
        label = "simulation only, estimated setup" if u_sp else "declared setup, no real frames"
    img_c: list[dict[str, Any]] = []
    pn = lambda a, b, two: (0 if a is None else int(a)) if not two else (0 if (a is None or b is None) else min(int(a), int(b)))
    n_map = {"spots_per_lit_frame": (rmeta.get("n_sweeps_measured"), tmeta.get("n_sweeps_measured")),
             "read_noise_counts": (rmeta.get("n_pixels"), tmeta.get("n_pixels")),
             "spot_flux_counts": (rmeta.get("brightness_sd_n") if _is_int(rmeta.get("brightness_sd_n")) else sp_r,
                                  tmeta.get("brightness_sd_n") if _is_int(tmeta.get("brightness_sd_n")) else sp_l)}
    for nm, _, fl in BASE_IMAGE_CHECKS:
        iref, itgt, two = img_src[nm]
        spec_i, ival = sp("images", nm), ri.get(nm)
        if ival is None or itgt is None: img_c.append(_unavail(nm, iref, spec_i, "missing measurement")); continue
        ex = "interim pooled 3D geometric mean stand-in" if (nm == "spot_flux_counts" and n_cls >= 2) else ""
        tv = max(ti_t * abs(float(itgt)), ts0) if fl is None else ti_t * abs(float(itgt))
        img_c.append(_mk_row(nm, iref, float(ival), float(itgt), tv, pn(*n_map.get(nm, (sp_r, sp_l)), two), mn(nm, ex), sw_ops, spec_i))
    bg_ref, bg_tgt, _ = img_src["background_by_slice_counts"]
    img_c.append(_slice_row("background_by_slice_counts", bg_ref, ri.get("background_by_slice_counts"), bg_tgt, ti_t, tb0, 0.0, mn("background_by_slice_counts"), sw_ops, sp("images", "background_by_slice_counts")))
    if _has_real_frames(reference_kind):
        bref = "real_lab_run" if is_lab else "spot_ref_real_frames"
        if n_cls == 1:
            sb, bv, bt = sp("images", "brightness_sd_raw"), rmeta.get("brightness_sd_raw"), tmeta.get("brightness_sd_raw")
            bnr, bnl = rmeta.get("brightness_sd_n"), tmeta.get("brightness_sd_n")
            img_c.append(_unavail("brightness_sd_raw", bref, sb, "missing brightness_sd_n or n < 2")
                         if (bv is None or bt is None or not (_is_int(bnr) and _is_int(bnl)) or min(bnr, bnl) < 2)
                         else _mk_row("brightness_sd_raw", bref, float(bv), float(bt), ti_t * abs(float(bt)), min(bnr, bnl), mn("brightness_sd"), sw_ops, sb))
        elif n_cls >= 2:
            rcf, tcf, rcn, tcn = ri.get("class_spot_flux_counts"), ti.get("class_spot_flux_counts"), rmeta.get("class_spot_flux_n"), tmeta.get("class_spot_flux_n")
            wc = "; ".join(dict.fromkeys(str(x) for x in (rmeta.get("class_spot_flux_reason"), tmeta.get("class_spot_flux_reason")) if x)) or "missing class_spot_flux_counts/n"
            for c in range(n_cls):
                cnm, sc = f"spot_flux_class{c}_counts", sp("images", f"spot_flux_class{c}_counts")
                if source_kind == "replay": img_c.append(_unavail(cnm, bref, sc, "not applicable: random class draw on replay ignores height"))
                elif not (all(isinstance(x, list) and len(x) > c for x in (rcf, tcf, rcn, tcn)) and _is_num(rcf[c]) and _is_num(tcf[c]) and _is_int(rcn[c]) and _is_int(tcn[c]) and min(rcn[c], tcn[c]) >= 1):
                    img_c.append(_unavail(cnm, bref, sc, wc))
                else: img_c.append(_mk_row(cnm, bref, float(rcf[c]), float(tcf[c]), ti_t * abs(float(tcf[c])), min(rcn[c], tcn[c]), f"class {c} height-split median", {**sw_ops, "class_idx": c}, sc))
    if is_lab: img_c.extend(_vr_image_rows(ri, ti, setup, c_d, vt, min(sp_r, sp_l), sw_ops, lab_extras or {}, sp))
    checks = {"motion": mot_c, "images": img_c, "subpixel_hist": hist_c}
    ok = check_required_realism(checks, reference_kind, planar, source_kind, setup=setup, visual_review=visual_review, manifest_sha256=manifest_sha256, require_visual_review=is_lab) is None
    out = {"schema_version": "1.0", "dataset_id": dataset_id, "manifest_sha256": manifest_sha256, "setup_sha256": setup_sha256, "dataset_sha256": dataset_sha256, "truth_sha256": truth_sha256, "source_kind": source_kind, "reference_kind": reference_kind, "setup_path": setup_path, "reference_description": reference_description, "label": label, "passed": bool(ok), "checks": checks, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "code_revision": code_revision}
    return {**out, **({"truth_path": truth_path} if truth_path else {}), **({"visual_review": visual_review} if visual_review is not None else {})}
