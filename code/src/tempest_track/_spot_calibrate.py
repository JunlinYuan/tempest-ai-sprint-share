"""Frame-only spot-optics calibrator reusing measures._detect_frame_spots and _spot_width_law."""
from __future__ import annotations
import math
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import least_squares
from tempest_track import measures as ms
from tempest_track._spot_optics import SPOT_OPTICS_SPEC, render_rotated_spot
from tempest_track.contracts import apply_grey_map, grey_map_local_step, invert_grey_map, map_raw_frame, validate_format
from tempest_track.ingest import open_stack

_B = SPOT_OPTICS_SPEC["bounds"]
_rec = lambda k, v, n, se, kept, rsn: {"key": k, "value": v, "n": int(n), "se": round(se, 5) if se is not None and math.isfinite(se) else None, "kept": bool(kept), "reason": rsn, "check_row_delta": None}
_jse = lambda d: math.sqrt((len(d) - 1) / len(d) * float(np.sum((d - d.mean()) ** 2))) if len(d) >= 2 else math.inf

def _fit_patch(patch: np.ndarray, theta: float | None, sig0: float) -> tuple[float, float, float] | None:
    ny, nx = patch.shape; cx, cy, fl0 = 0.5 * (nx - 1), 0.5 * (ny - 1), max(float(patch.sum()), 1.0)
    w_lo, w_hi = float(_B["fit_width_min_px"]), max(4.0, 3.0 * sig0)
    w0 = min(max(sig0, w_lo + 1e-3), w_hi - 1e-3)
    def res(p: np.ndarray) -> np.ndarray:
        m = render_rotated_spot(cx + float(p[0]), cy + float(p[1]), nx, ny, float(p[3]), float(p[4]), float(p[5]) if theta is None else theta)
        pred = np.zeros_like(patch)
        if m is not None: pred[m[0]:m[0] + m[2].shape[0], m[1]:m[1] + m[2].shape[1]] = float(p[2]) * m[2]
        return (pred - patch).ravel()
    b_th = ([-0.5 * math.pi], [0.5 * math.pi], [0.0]) if theta is None else ([], [], [])
    try: r = least_squares(res, [0.0, 0.0, fl0, w0, w0] + b_th[2], bounds=([-1.2, -1.2, 0.1 * fl0, w_lo, w_lo] + b_th[0], [1.2, 1.2, 3.0 * fl0, w_hi, w_hi] + b_th[1]), max_nfev=int(_B["max_nfev"]))
    except ValueError: return None
    sx, sy, th = float(r.x[3]), float(r.x[4]), float(r.x[5]) if theta is None else theta
    return (sy, sx, ((th + math.pi) % math.pi) - 0.5 * math.pi) if (theta is None and sy > sx) else (sx, sy, th)

def _jk_masks(sids: np.ndarray, cids: np.ndarray) -> list[np.ndarray]:
    grp = sids if np.unique(sids).size >= 4 else (cids if np.unique(cids).size >= 4 else None)
    return [] if grp is None else [~np.isin(grp, q) for q in np.array_split(np.unique(grp), 4) if q.size]

def _jk_se(vals: np.ndarray, sids: np.ndarray, cids: np.ndarray, fn: Any, wrap: float | None = None) -> float:
    d = np.asarray([v for m in _jk_masks(sids, cids) if (v := fn(vals[m])) is not None and math.isfinite(float(v))], float)
    if wrap and len(d) >= 2: d = ((d - d[0] + 0.5 * wrap) % wrap) - 0.5 * wrap
    return _jse(d)

def _cross_sd(res: np.ndarray, cids: np.ndarray, sids: np.ndarray) -> tuple[float, float, int]:
    cs = [(float(res[m].mean()), float(res[m].var(ddof=1)) / int(m.sum()), int(sids[m][0]), int(c))
          for c in np.unique(cids) if (m := cids == c).sum() >= 2]
    if len(cs) < int(_B["min_sd_crossings"]): return 0.0, math.inf, len(cs)
    ca = np.array([[t[0], t[1]] for t in cs], float)
    fn = lambda a: math.sqrt(max(float(np.var(a[:, 0], ddof=1)) - float(np.mean(a[:, 1])), 0.0)) if len(a) >= 4 else None
    val = float(fn(ca) or 0.0)
    se = _jk_se(ca, np.array([t[2] for t in cs]), np.array([t[3] for t in cs]), fn)
    return val, se, len(cs)

def _extract_spots(mp: Path, vals: dict[str, Any], sr: tuple[int, int] | None, planar: bool) -> tuple[list[dict[str, Any]], float, int, list[int]]:
    cam, sw, opt = vals["camera"], vals["sweep"], vals["optics"]
    nx, ny, bd, fps, ph = int(cam["width_px"]), int(cam["height_px"]), int(cam["bit_depth"]), int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"])
    fs, gc, gl = float((1 << bd) - 1), cam.get("grey_codes") or (), cam.get("grey_linear_levels") or ()
    lut = invert_grey_map(np.arange(int(fs) + 1), gc, gl, full_scale=fs) if gl else np.arange(int(fs) + 1, dtype=float)
    sig0, bg_sl, rn, gn, sn = float(opt["spot_sigma_px"]), [float(v) for v in opt["background_by_slice_counts"]], float(opt["read_noise_counts"]), float(opt["gain_counts_per_e"]), bool(opt["shot_noise"])
    sat_code = int(apply_grey_map(min(float(opt["saturation_level"]), float(gl[-1]) if gl else fs), gc, gl, full_scale=fs))
    sat_lv, half = float(lut[sat_code]), max(2, min(4, int(math.ceil(2.5 * sig0))))
    nf = int(validate_format("manifest", mp)["n_frames"]); n_sw = max(0, (nf - ph) // fps)
    s0, s1 = (0, n_sw) if sr is None else (max(0, sr[0]), min(n_sw, sr[1]))
    if s0 >= s1: raise ms._refuse(f"sweep range {sr} selects no complete sweeps (available 0:{n_sw})", "use --sweep-range within available sweeps")
    sids = np.unique(np.linspace(s0, s1 - 1, min(s1 - s0, 250), dtype=int)).tolist()
    raw_s, steps = [], []
    with open_stack(mp) as st:
        for sid in sids:
            sw_f: list[tuple[int, list[dict[str, Any]]]] = []
            for off in range(fps):
                f = ph + sid * fps + off
                if not (0 <= f < nf) or not (info := map_raw_frame(f, nf, sw))["active"]: continue
                bg = bg_sl[int((f - ph) % fps)]; step = float(grey_map_local_step(max(bg, 0.0), gc, gl, full_scale=fs)) if gl else 1.0
                nsd = math.sqrt((gn * max(bg, 0.0) if sn else 0.0) + rn * rn + step * step / 12.0); lin = lut[np.asarray(st[f][1])]
                sps = ms._detect_frame_spots(lin, bg, bg + max(5.0 * max(nsd, 0.5 * step), 3.0 * step, 0.008 * fs), sat_lv, nsd, step, False)[0]
                for sp in sps:
                    cx, cy = int(round(sp["x"])), int(round(sp["y"]))
                    if half <= cx < nx - half and half <= cy < ny - half: sp["patch"] = (lin[cy - half:cy + half + 1, cx - half:cx + half + 1] - bg).copy()
                zv = info.get("z_sl"); sw_f.append((0 if (planar or zv is None or not math.isfinite(float(zv))) else int(zv), sps))
            steps.extend(md for k in range(len(sw_f) - 1) for a in sw_f[k][1]
                         if (ds := [math.hypot(a["x"] - b["x"], a["y"] - b["y"]) for b in sw_f[k + 1][1]]) and (md := min(ds)) < 4.0 * sig0)
            raw_s.append((sid, sw_f))
    r_m = max(_B["match_width_mult"] * sig0, _B["match_step_mult"] * (float(np.median(steps)) if steps else 0.5 * sig0))
    r_c, out, cid = _B["compete_mult"] * r_m, [], 0
    for sid, sw_f in raw_s:
        if planar:
            for z_sl, sps in sw_f:
                for i, sp in enumerate(sps):
                    if not sp["sat"] and "patch" in sp and all(math.hypot(sp["x"] - o["x"], sp["y"] - o["y"]) >= r_c for j, o in enumerate(sps) if i != j):
                        out.append({"sid": sid, "cid": cid, "z": float(z_sl), **sp}); cid += 1
            continue
        grps: list[list[tuple[int, dict[str, Any]]]] = []
        for z_sl, sps in sorted(sw_f, key=lambda t: t[0]):
            for sp in sps:
                hits = [g for g in grps if math.hypot(g[-1][1]["x"] - sp["x"], g[-1][1]["y"] - sp["y"]) <= r_m]
                if len(hits) == 1: hits[0].append((z_sl, sp))
                elif not hits: grps.append([(z_sl, sp)])
                else: hits[0].append((z_sl, {**sp, "sat": True}))
        for g in grps:
            zs, fls = np.array([z for z, _ in g], float), np.array([max(sp["flux"], 0.0) for _, sp in g], float)
            pk = int(np.argmax(fls)) if fls.size else 0
            bracketed = len(g) >= 3 and 0 < pk < len(g) - 1 and fls[pk] > fls[0] and fls[pk] > fls[-1]
            has_bad = fls.sum() <= 0.0 or np.any(np.diff(zs) != 1.0) or any(sp["sat"] or "patch" not in sp for _, sp in g)
            crowded = any(math.hypot(sp["x"] - o["x"], sp["y"] - o["y"]) < r_c for z_i, sp in g for z_j, sj in sw_f if z_j == z_i for o in sj if o is not sp)
            if (not bracketed) or has_bad or crowded: continue
            zc = float(np.sum(zs[pk - 1:pk + 2] * fls[pk - 1:pk + 2]) / np.sum(fls[pk - 1:pk + 2]))
            out.extend({"sid": sid, "cid": cid, "z": zc, **sp} for _, sp in g); cid += 1
    return out, sig0, ny, [s0, s1]

def fit_spot_optics(manifest_path: Path, vals: dict[str, Any], msha: str, *, sweep_range: tuple[int, int] | None = None,
                    planar: bool = False) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    spots, sig0, ny, eff_sr = _extract_spots(manifest_path, vals, sweep_range, planar)
    cids_u = sorted({s["cid"] for s in spots}); min_n = int(_B["min_planar_spots"] if planar else _B["min_crossings"])
    min_w = float(_B["min_width_px"])
    rec: dict[str, Any] = {"manifest_sha256": msha, "sweep_range": eff_sr if sweep_range else None, "n_isolated_spots": len(spots),
                           "n_crossings": len(cids_u), "region_band_diagnostic": {"field_varying": False, "max_z": 0.0}, "records": []}
    def _drop(k: str, n: int, rsn: str) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
        for r in rec["records"]:
            if r["kept"]: r["kept"], r["reason"] = False, f"dropped ({rsn})"
        rec["records"].append(_rec(k, None, n, None, False, rsn)); return {}, ["spot_shape_params", "spot_sigma_focus_y_px"], rec
    if (n0 := len(spots) if planar else len(cids_u)) < min_n: return _drop("all", n0, f"below minimum count ({min_n})")
    if len(spots) > 900:
        keep_c = {cids_u[i] for i in np.linspace(0, len(cids_u) - 1, min(len(cids_u), 900 if planar else 300), dtype=int)}
        spots = [s for s in spots if s["cid"] in keep_c]
    af = [(s["sid"], s["cid"], (*f, s["z"])) for s in [spots[i] for i in np.linspace(0, len(spots) - 1, min(len(spots), 220), dtype=int)]
          if (f := _fit_patch(s["patch"], None, sig0)) is not None and f[0] > f[1] + float(_B["ang_el_min_px"])]
    def _ang2(a: np.ndarray) -> float:
        w = a[:, 0] ** 2 - a[:, 1] ** 2
        c, s = w * np.cos(2 * a[:, 2]), w * np.sin(2 * a[:, 2])
        if not planar and float(np.ptp(a[:, 3])) > 0.0:
            m = a[:, 3] < float(np.median(a[:, 3]))
            c0, s0, c1, s1 = float(c[m].sum()), float(s[m].sum()), float(c[~m].sum()), float(s[~m].sum())
            sgn = -1.0 if (c0 * c1 + s0 * s1) < 0.0 else 1.0
            C, S = c0 + sgn * c1, s0 + sgn * s1
        else:
            C, S = float(c.sum()), float(s.sum())
        return ((math.degrees(0.5 * math.atan2(S, C)) + 45.0) % 90.0) - 45.0
    if len(af) >= int(_B["min_ang_spots"]):
        af_arr = np.array([t[2] for t in af])
        ang_deg = _ang2(af_arr)
        ang_se = _jk_se(af_arr, np.array([t[0] for t in af]), np.array([t[1] for t in af]), _ang2, wrap=90.0)
    else:
        ang_deg, ang_se = 0.0, math.inf
    keep_ang = math.isfinite(ang_se) and abs(ang_deg) > _B["min_keep_z"] * ang_se
    fitted = [(s["sid"], s["cid"], s["z"], s["y"], f) for s in spots
              if (f := _fit_patch(s["patch"], math.radians(ang_deg) if keep_ang else 0.0, sig0)) is not None]
    n_fit = len(fitted) if planar else len({t[1] for t in fitted})
    if n_fit < min_n: return _drop("all", n_fit, f"below minimum fitted count ({min_n})")
    sids, cids, zs, ys = (np.array([t[i] for t in fitted]) for i in range(4))
    sxs, sys_ = np.array([t[4][0] for t in fitted]), np.array([t[4][1] for t in fitted])
    lr_all = np.log(sxs / sys_)
    ssp: dict[str, Any] = {}; writes: dict[str, Any] = {}; clears: list[str] = []
    if keep_ang: ssp["angle_deg"] = round(ang_deg, 3)
    rec["records"].append(_rec("angle_deg", round(ang_deg, 3), len(af), ang_se, keep_ang, "kept (>2 SE)" if keep_ang else "dropped (<=2 SE)"))
    if float(np.median(sxs)) < min_w or float(np.median(sys_)) < min_w:
        return _drop("aspect_ratio" if planar else "y_defocus", len(fitted), f"width below {min_w:.2f} px limit")
    if planar:
        ar_val, ar_se = float(np.median(sys_ / sxs)), _jk_se(sys_ / sxs, sids, cids, np.median)
        keep_ar = math.isfinite(ar_se) and abs(ar_val - 1.0) > _B["min_keep_z"] * ar_se
        if keep_ar: ssp["aspect_ratio"] = round(ar_val, 4); writes["spot_sigma_px"] = round(float(np.median(sxs)), 4)
        clears.append("spot_sigma_focus_y_px")
        rec["records"].append(_rec("aspect_ratio", round(ar_val, 4), len(fitted), ar_se, keep_ar, "kept (>2 SE)" if keep_ar else "dropped (<=2 SE)"))
        rec["records"].append(_rec("log_ar_sweep_sd", None, len(fitted), None, False, "off in planar mode (one observation per crossing cannot separate fit noise from crossing spread)"))
        band_vals, band_ys = lr_all, ys
    else:
        flo = float(_B["fit_width_min_px"])
        thin_depth = np.unique(np.round(zs)).size < int(_B["min_depth_levels"])
        lx, ly = (None, None) if thin_depth else (ms._spot_width_law(zs, sxs, cids, fit_lo=flo), ms._spot_width_law(zs, sys_, cids, fit_lo=flo))
        if (lx is not None and lx["s0"] < min_w) or (ly is not None and ly["s0"] < min_w):
            return _drop("y_defocus", n_fit, f"width below {min_w:.2f} px limit")
        if lx is None or ly is None:
            clears.append("spot_sigma_focus_y_px")
            rec["records"].append(_rec("y_defocus", None, n_fit, None, False, "width law unavailable (thin depth)"))
            band_vals = band_ys = None
        else:
            jk = [(rx, ry) for m in _jk_masks(sids, cids) if int(m.sum()) >= 50
                  and (rx := ms._spot_width_law(zs[m], sxs[m], cids[m], fit_lo=flo))
                  and (ry := ms._spot_width_law(zs[m], sys_[m], cids[m], fit_lo=flo))]
            ky_se = _jse(np.array([ry["k"] for _, ry in jk]))
            diff_z = max(abs(ly[k] - lx[k]) / max(_jse(np.array([ry[k] - rx[k] for rx, ry in jk])), 1e-9) for k in ("s0", "k", "zf")) if len(jk) >= 2 else 0.0
            defocus_px = max(lx["k"], ly["k"]) * float(zs.max() - zs.min())
            keep_y = defocus_px >= _B["min_defocus_span_mult"] * max(lx["s0"], ly["s0"]) and ky_se <= _B["max_slope_rel_se"] * max(ly["k"], 1e-9) and diff_z > _B["min_keep_z"]
            _hyp = lambda l: np.sqrt(l["s0"] ** 2 + (l["k"] * (zs - l["zf"])) ** 2)
            _off = lambda a, b: 0.5 * (-(a + b) + np.sqrt((a - b) ** 2 + 4.0 * sxs * sys_))
            _lres = lambda a, b, d: lr_all - np.log(np.maximum(a + d, 1e-4) / np.maximum(b + d, 1e-4))
            px_fit, py_fit = _hyp(lx), _hyp(ly)
            py_l = py_fit if keep_y else px_fit
            unc = (sxs > min_w + 0.01) & (sys_ > min_w + 0.01)
            delta = _off(px_fit, py_l)
            sh_sd = _cross_sd(delta[unc], cids[unc], sids[unc])[0]
            writes.update(spot_sigma_focus_px=round(lx["s0"], 4), spot_defocus_px_per_sl=round(lx["k"], 5),
                          spot_focus_sl=round(lx["zf"], 3), spot_sigma_sweep_sd_px=round(sh_sd, 4))
            if keep_y:
                writes["spot_sigma_focus_y_px"] = round(ly["s0"], 4)
                ssp["y_defocus"] = {"slope_px_per_sl": round(ly["k"], 5), "focus_sl": round(ly["zf"], 3)}
            else: clears.append("spot_sigma_focus_y_px")
            rec["records"].append(_rec("y_defocus", ssp.get("y_defocus"), ly["n_crossings"], ky_se, keep_y, "kept" if keep_y else "dropped (thin depth or weak slope)"))
            ar_sd, sd_se, n_cs = _cross_sd(_lres(px_fit, py_l, delta)[unc], cids[unc], sids[unc])
            keep_sd = ar_sd >= float(_B["min_log_ar_sd"]) and math.isfinite(sd_se) and ar_sd > _B["min_keep_z"] * sd_se
            if keep_sd: ssp["log_ar_sweep_sd"] = round(ar_sd, 4)
            rec["records"].append(_rec("log_ar_sweep_sd", round(ar_sd, 4), n_cs, sd_se, keep_sd, "kept (>2 SE)" if keep_sd else "dropped (<=2 SE)"))
            lr_det = _lres(px_fit, py_fit, delta if keep_y else _off(px_fit, py_fit))
            band_vals = np.array([float(lr_det[cids == c].mean()) for c in np.unique(cids)])
            band_ys = np.array([float(ys[cids == c].mean()) for c in np.unique(cids)])
    if band_vals is None or band_ys is None:
        rec["region_band_diagnostic"] = {"field_varying": False, "max_z": None, "reason": "unavailable (thin depth)"}
    else:
        m_top = band_ys < 0.5 * ny
        if m_top.sum() >= int(_B["min_band_groups"]) and (~m_top).sum() >= int(_B["min_band_groups"]):
            se_b = math.sqrt(float(band_vals[m_top].var(ddof=1)) / m_top.sum() + float(band_vals[~m_top].var(ddof=1)) / (~m_top).sum())
            rz = abs(float(band_vals[m_top].mean() - band_vals[~m_top].mean())) / max(se_b, 1e-12)
            rec["region_band_diagnostic"] = {"field_varying": rz > _B["min_keep_z"], "max_z": round(rz, 3)}
    if ssp: writes["spot_shape_params"] = ssp
    else: clears.append("spot_shape_params")
    return writes, clears, rec
