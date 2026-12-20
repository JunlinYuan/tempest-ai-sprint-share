"""Camera image and motion measurements."""
from __future__ import annotations
import csv, json, math, re, statistics, tomllib
from contextlib import nullcontext
from pathlib import Path; from typing import Any, Callable; import numpy as np
from tempest_track._score_stats import smooth_kinematics, smooth_truth_ref, sweep_close_pass_mask
from tempest_track._workers import get_cached_stack, resolve_workers, single_thread_blas, worker_pool
from tempest_track.contracts import (RUN_SHEET_REQUIRED, file_sha256, grey_map_local_step, invert_grey_map,
    load_setup, manifest_identity, map_raw_frame, pixels_to_meters, resolve_size_classes, setup_digest, validate_format)
from tempest_track.greymap import estimate_grey_map; from tempest_track.ingest import open_stack
from tempest_track.sweep import infer_sweep_geometry
__all__ = ["CAMERA_CALIBRATED_KEYS", "InsufficientSweepsError", "MOTION_KEYS", "OPTICS_SHAPE_KEYS",
           "class_layer_statistics", "load_tracks", "measure_image_and_motion", "motion_statistics", "tracks_grid"]
MOTION_MEASURES_READY = True   # the scorer calls measure_image_and_motion with tracks only when this is set
MOTION_KEYS = ("typical_spacing_mm", "depth_spread_mm", "typical_speed_m_s", "speed_spread_m_s",
               "accel_spread_m_s2", "close_pass_rate_hz", "raw_speed_m_s")
CAMERA_CALIBRATED_KEYS = frozenset({
    "data.source_manifest_sha256", "camera.grey_codes", "camera.grey_code_counts",
    "camera.grey_linear_levels", "camera.grey_map_rule", "optics.spot_shape", "optics.sheet_profile",
    "optics.sheet_fwhm_mm", "optics.spot_sigma_px", "optics.spot_flux_counts", "optics.brightness_sd",
    "optics.saturation_level", "optics.background_by_slice_counts", "optics.read_noise_counts",
    "optics.spots_per_lit_frame", "optics.saturated_fraction"})
_FWHM_TO_SIGMA, _NORM = 1.0 / 2.3548200450309493, statistics.NormalDist()
_SPARSE_RE = re.compile(r"c_dense=(\d+)")
_BOR_RE, _DIG_RE = re.compile(r"borrowed_camera_map\(ref=([^,)]+)"), re.compile(r"digest=([0-9a-f]{12})")
_ZPED_NOTE = "assumes zero dark pedestal from one informative grey-code threshold"
def _borrowed_basis(ref_id: str, ref_dig: str = "") -> str:
    d = f"digest={ref_dig[:12]}, " if ref_dig else ""
    return f"assumed common camera/export with {ref_id} ({d}estimated LUT)"
_GREY_KEYS = ("grey_codes", "grey_code_counts", "grey_linear_levels", "grey_map_rule")
_OPT_KEYS = ("spot_sigma_px", "spot_flux_counts", "brightness_sd", "sheet_fwhm_mm",
             "saturation_level", "spots_per_lit_frame", "saturated_fraction")
_UNITS = {
    "background_by_slice_counts": "counts", "read_noise_counts": "counts", "spot_sigma_px": "px",
    "spot_flux_counts": "counts", "brightness_sd": "1", "sheet_fwhm_mm": "mm", "saturation_level": "counts",
    "class_spot_flux_counts": "counts",
    "spots_per_lit_frame": "spots/frame", "saturated_fraction": "fraction", "spot_footprint_2p5pct": "px^2",
    "slice_spot_flux": "counts", "slice_spots_per_frame": "spots/frame", "slice_spot_size": "px",
    "dark_temporal_var_counts2": "counts^2"}
class InsufficientSweepsError(ValueError):
    """Raised when a sweep range has too few sweeps or spots for subset measurement."""


def _refuse(r: str, nxt: str = "check setup and manifest inputs") -> ValueError:
    return ValueError(f"REFUSED: unavailable: {r}\nNext: {nxt}")


def _refuse_insufficient(r: str, nxt: str = "check setup and manifest inputs") -> InsufficientSweepsError:
    return InsufficientSweepsError(f"REFUSED: unavailable: {r}\nNext: {nxt}")
def _load_setup_file(path: Path) -> tuple[dict[str, Any], dict[str, str], str]:
    txt = path.read_text(encoding="utf-8")
    v, p = load_setup(path, required=RUN_SHEET_REQUIRED, strict_keys="simulation" in tomllib.loads(txt))
    return v, dict(p), txt
def _verf(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x); t = 1.0 / (1.0 + 0.3275911 * ax)
    p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.sign(x) * (1.0 - p * np.exp(-ax * ax))
def _gn_fit(fn: Callable[[np.ndarray], np.ndarray], p0, lo, hi, y: np.ndarray, steps=8, lam=1e-5):
    p, k, J = np.clip(np.asarray(p0, float), lo, hi), len(p0), np.empty((y.size, len(p0)))
    for _ in range(steps):
        pred = fn(p)
        for j in range(k):
            dp = np.zeros(k); dp[j] = 1e-4; J[:, j] = (fn(p + dp) - fn(p - dp)) * 5e3
        try: delta = np.linalg.solve(J.T @ J + lam * np.eye(k), J.T @ (y - pred))
        except np.linalg.LinAlgError: return None
        p = np.clip(p + delta, lo, hi)
        if float(np.max(np.abs(delta))) < 1e-4: break
    pred = fn(p); s2 = float(np.sum((y - pred) ** 2)) / max(1, y.size - k)
    try: cd = np.maximum(np.diag(np.linalg.inv(J.T @ J + 1e-9 * np.eye(k))) * s2, 0.0)
    except np.linalg.LinAlgError: cd = np.zeros(k)
    return p, pred, cd
def _resolve_grey_map(hist, bd, vals, prov, ref_setup_path, setup_path):
    fs, cam = (1 << bd) - 1, vals["camera"]
    if ref_setup_path is not None:
        rsp = Path(ref_setup_path); rv, _, rtxt = _load_setup_file(rsp)
        rlow, rcam = rtxt.lower(), rv["camera"]
        stxt = setup_path.read_text(encoding="utf-8").lower() if (setup_path and setup_path.exists()) else ""
        bad = any(k in f"{stxt} {rlow}" for k in ("different camera", "different encoding", "incompatible"))
        has_p = (bool(vals["data"].get("run_sheet_path") and rv["data"].get("run_sheet_path"))
                 or "same camera" in stxt or "common camera" in stxt
                 or ("phantom" in stxt and "phantom" in rlow))
        if (vals["data"].get("camera_file_format") != rv["data"].get("camera_file_format")
                or bad or not has_p or int(rcam["bit_depth"]) != bd):
            raise _refuse("borrowed map requires matching bit_depth, format, and camera provenance")
        rc, occ = [int(c) for c in (rcam.get("grey_codes") or [])], np.flatnonzero(hist > 0)
        rl = [float(v) for v in (rcam.get("grey_linear_levels") or [])]
        if len(rl) < 2 or len(rc) != len(rl) or not set(int(c) for c in occ).issubset(set(rc)):
            raise _refuse("borrowed reference map missing levels or target occupies unmapped codes")
        m_cd = _SPARSE_RE.search(str(rcam.get("grey_map_rule") or ""))
        c_d = int(m_cd.group(1)) if m_cd else int(rc[max(1, len(rc) // 2)])
        c_min = int(occ[0]) if occ.size else 0
        t_lo, r_lo = {int(c) for c in occ if c_min <= c < c_d}, {c for c in rc if c_min <= c < c_d}
        if t_lo and (not t_lo.issubset(r_lo) or (len(r_lo) >= 4 and len(t_lo) / len(r_lo) < 0.7)):
            raise _refuse(f"borrowed overlap mismatch on [{c_min},{c_d}): {len(t_lo)}/{len(r_lo)}")
        dc = hist[c_d : min(fs, int(occ[-1])) + 1] if occ.size and int(occ[-1]) >= c_d else np.empty(0)
        smad = float(np.median(np.abs(np.diff(np.log1p(dc.astype(float)), 2)))) if dc.size >= 12 else 0.0
        if dc.size >= 12 and (float(np.mean(dc > 0)) < 0.85 or smad > 1.25):
            raise _refuse(f"target dense region [{c_d},{int(occ[-1])}] fails regularity (smad={smad:.3f})")
        ref_id, r_dig = str(rv["experiment"]["name"]), setup_digest(rsp)
        bb = _borrowed_basis(ref_id, r_dig)
        nt = f"borrowed from {ref_id} (digest={r_dig[:12]}, smad={smad:.4f}); {bb}"
        gn = {"grey_codes": f"borrowed code support from {ref_id} (digest={r_dig[:12]}); {bb}",
              "grey_code_counts": f"direct tally across {int(hist.sum())} pixels on {ref_id} codes",
              "grey_linear_levels": nt, "grey_map_rule": nt}
        return {"grey_codes": rc, "grey_code_counts": [int(hist[c]) for c in rc], "grey_linear_levels": rl,
                "grey_map_rule": f"borrowed_camera_map(ref={ref_id},c_dense={c_d},top=S)", "notes": gn,
                "reference_setup_digest": r_dig, "borrowed_map_basis": bb,
                "sources": {k: ("measured" if k == "grey_code_counts" else "estimated") for k in _GREY_KEYS}}
    gc = [int(c) for c in (cam.get("grey_codes") or [])]
    gl = [float(v) for v in (cam.get("grey_linear_levels") or [])]
    if len(gl) >= 2:
        rule = str(cam.get("grey_map_rule") or "plain_linear"); extra: dict[str, Any] = {}; sfx = ""
        if (bm := _BOR_RE.match(rule)):
            r_dig = ""
            if setup_path and setup_path.exists():
                raw_c = tomllib.loads(setup_path.read_text(encoding="utf-8")).get("camera", {})
                sn = " ".join(str(raw_c.get(k, {}).get("note", ""))
                              for k in ("grey_map_rule", "grey_linear_levels"))
                if (dm := _DIG_RE.search(sn)): r_dig = dm.group(1)
            bb = _borrowed_basis(bm.group(1), r_dig); extra["borrowed_map_basis"] = bb; sfx = f"; {bb}"
        return {"grey_codes": gc, "grey_code_counts": [int(hist[c]) for c in gc], "grey_linear_levels": gl,
                "grey_map_rule": rule, "notes": {k: f"reused populated map ({rule}){sfx}" for k in _GREY_KEYS}
                , "sources": {k: prov.get(f"camera.{k}", "estimated") for k in _GREY_KEYS}, **extra}
    gm = estimate_grey_map(hist, bd)
    sp_c = [c for c in gm["grey_codes"] if gm["c_dense"] is not None and c <= gm["c_dense"]]
    if gm["grey_linear_levels"] and len(sp_c) >= 2:
        g, a, b = max((sp_c[i + 1] - sp_c[i], sp_c[i], sp_c[i + 1]) for i in range(len(sp_c) - 1))
        gm["notes"]["grey_map_rule"] += f"; unit-rank dark step assumed, max dark gap {a}->{b} ({g})"
    return gm
def _measure_dark_noise(dark_hists, sum_d2, n_diff, n_eq, lut, codes, levels, fs, vals, prov):
    bgs, vpres, srcs, any_clp, zero_ped = [], [], [], False, False
    for s in range(dark_hists.shape[0]):
        sh, nd, ne = dark_hists[s], int(n_diff[s]), int(n_eq[s])
        vdp, n_tot = (float(0.5 * sum_d2[s] / nd) if nd > 0 else 0.0), int(sh.sum())
        if n_tot < 4: bgs.append(0.0); vpres.append(0.0); srcs.append("estimated"); any_clp = True; continue
        occ = np.flatnonzero(sh > 0); vs, ws = lut[occ], sh[occ].astype(float) / float(n_tot)
        ml = float(np.sum(ws * vs)); vm = float(np.sum(ws * (vs - ml) ** 2))
        stp = float(grey_map_local_step(max(ml, 0.0), codes, levels, full_scale=float(fs)))
        rat = float(np.clip(vdp / max(vm, 1e-12), 0.0, 1.0)) if nd > 0 else 1.0
        clp = (float(sh[0]) / float(n_tot)) >= 0.05; any_clp |= clp
        if not clp and nd > 0 and vdp > stp * stp: bg, vp, src = ml, max(vdp - stp**2 / 12.0, 0.0), "measured"
        elif nd > 0 and ne == nd: bg, vp, src = ml, 0.0, "estimated"
        else:
            edges = 0.5 * (vs[:-1] + vs[1:]) if vs.size >= 2 else np.array([0.5 * stp])
            cums = np.cumsum(ws[:-1]) if vs.size >= 2 else np.array([ws[0]])
            ok = (cums > 1e-4) & (cums < 1.0 - 1e-4); nok = int(ok.sum())
            if nok >= 2:
                slp, ic = np.polyfit([_NORM.inv_cdf(float(p)) for p in cums[ok]], edges[ok], 1)
                bg = max(float(ic), 0.0) if clp else ml
                vp, src = (max(float(slp), 0.0) ** 2) * rat, ("estimated" if clp else "measured")
            elif nok == 1 and clp and (z0 := _NORM.inv_cdf(float(cums[ok][0]))) > 0.1:
                bg, vp, src, zero_ped = 0.0, ((float(edges[ok][0]) / z0) ** 2) * rat, "estimated", True
            else: bg, vp, src = ml, max(vdp, 0.0), "estimated"
        bgs.append(bg); vpres.append(vp); srcs.append(src)
    bg_med, var_med = float(np.median(bgs)), float(np.median(vpres))
    step_med = float(grey_map_local_step(max(bg_med, 0.0), codes, levels, full_scale=float(fs)))
    opt = vals["optics"]; gain = float(opt.get("gain_counts_per_e") or 1.0)
    g_src = prov.get("optics.gain_counts_per_e", "estimated")
    shot_on, notes = bool(opt.get("shot_noise", True)), {}
    if shot_on and g_src == "estimated" and gain * max(bg_med, 0.0) > var_med:
        shot_out, shot_var, rn, rn_src = False, 0.0, math.sqrt(max(var_med, 0.0)), "estimated"
        notes["shot_noise"] = f"pedestal: gain*bg={gain * max(bg_med, 0.0):.3f} > var_dark_pre={var_med:.4f}"
    else:
        shot_out, shot_var = shot_on, (gain * max(bg_med, 0.0) if shot_on else 0.0)
        rn = math.sqrt(max(var_med - shot_var, 0.0))
        ok_rn = not any_clp and g_src != "estimated" and var_med > step_med**2 and "estimated" not in srcs
        rn_src = "measured" if ok_rn else "estimated"
    notes["read_noise_counts"] = f"sqrt(max(var_dark_pre={var_med:.5f} - shot_var={shot_var:.5f}, 0))"
    if zero_ped:
        notes["background_by_slice_counts"] = _ZPED_NOTE
        notes["read_noise_counts"] += f"; {_ZPED_NOTE}"
        if shot_out and bg_med == 0.0:
            notes["shot_noise"] = f"{notes['shot_noise']}; {_ZPED_NOTE}" if "shot_noise" in notes else (
                _ZPED_NOTE)
    if g_src == "estimated": notes["spot_shot_noise"] = "unvalidated while gain_counts_per_e is 'estimated'"
    return {"background_by_slice_counts": bgs, "read_noise_counts": rn, "shot_noise": shot_out,
            "dark_temporal_var_counts2": var_med, "dark_temporal_var_by_slice": vpres, "notes": notes,
            "sources": {"background_by_slice_counts": "estimated" if any_clp else "measured",
                        "read_noise_counts": rn_src, "shot_noise": "estimated" if shot_out != shot_on
                        else prov.get("optics.shot_noise", "estimated")}}
def _sheet_w(z_arr: np.ndarray, z0: float, sz: float, half_sp: float) -> np.ndarray:
    if half_sp < 1e-9: return np.exp(-0.5 * ((z_arr - z0) / sz) ** 2)
    s2 = math.sqrt(2.0) * sz
    return np.clip((math.sqrt(0.5 * math.pi) * sz / (2.0 * half_sp))
                   * (_verf((z_arr + half_sp - z0) / s2) - _verf((z_arr - half_sp - z0) / s2)), 0.0, 1.0)
def _fit_2d_gaussian(patch: np.ndarray, bg: float):
    h, w = patch.shape; yy, xx = np.mgrid[0:h, 0:w].astype(float); sub = np.maximum(patch - bg, 0.0)
    if (tot := float(sub.sum())) <= 1e-6: return None
    x0, y0 = float(np.sum(sub * xx) / tot), float(np.sum(sub * yy) / tot)
    v = 0.5 * sum(max(float(np.sum(sub * (a - c)**2) / tot) - 1 / 12, 0.09) for a, c in ((xx, x0), (yy, y0)))
    cols, rows = np.arange(w, dtype=float), np.arange(h, dtype=float)
    def _m(p):
        s2 = math.sqrt(2.0) * p[3]
        gx = 0.5 * (_verf((cols + 0.5 - p[1]) / s2) - _verf((cols - 0.5 - p[1]) / s2))
        gy = 0.5 * (_verf((rows + 0.5 - p[2]) / s2) - _verf((rows - 0.5 - p[2]) / s2))
        return (p[0] * np.outer(gy, gx) + p[4]).ravel()
    res = _gn_fit(_m, [tot, x0, y0, max(0.35, min(6.0, math.sqrt(v))), bg],
                  [1e-3, 0.0, 0.0, 0.25, -1e6], [1e9, w - 1.0, h - 1.0, 8.0, 1e6], patch.ravel(), 6, 1e-6)
    if res is None: return None
    p, pred = res[0], res[1].reshape(h, w); ss_t = float(np.sum((patch - float(patch.mean())) ** 2))
    return (float(p[3]), pred) if (ss_t > 0.0 and float(np.sum((patch - pred) ** 2)) / ss_t <= 0.35) else None
def _detect_frame_spots(lin, bg, thr, sat_lv, noise_std, step, do_fit, law_fit=False):
    h, w = lin.shape
    if h < 3 or w < 3: return [], [], [], []
    c = lin[1:-1, 1:-1]
    rs, cs = np.nonzero((c >= thr) & (c >= lin[:-2, :-2]) & (c >= lin[:-2, 1:-1]) & (c >= lin[:-2, 2:])
        & (c >= lin[1:-1, :-2]) & (c > lin[1:-1, 2:]) & (c > lin[2:, :-2]) & (c > lin[2:, 1:-1])
        & (c > lin[2:, 2:]))
    if rs.size == 0: return [], [], [], []
    rs, cs, kept, spots, res_p, sigs, fps_a = rs + 1, cs + 1, [], [], [], [], []
    for idx in np.argsort(-lin[rs, cs]):
        r0, c0 = int(rs[idx]), int(cs[idx])
        if all((r0 - kr) ** 2 + (c0 - kc) ** 2 >= 9 for kr, kc in kept): kept.append((r0, c0))
    for r0, c0 in kept:
        iso = all((r0 - kr) ** 2 + (c0 - kc) ** 2 >= 64 for kr, kc in kept if (kr, kc) != (r0, c0))
        y0, y1, x0, x1 = max(0, r0 - 4), min(h, r0 + 5), max(0, c0 - 4), min(w, c0 + 5)
        patch, (yy, xx) = lin[y0:y1, x0:x1], np.mgrid[y0:y1, x0:x1]
        d0 = (yy - r0) ** 2 + (xx - c0) ** 2; in_ap = d0 <= 20.25
        for kr, kc in ([] if iso else kept):
            if (kr, kc) != (r0, c0) and (kr - r0) ** 2 + (kc - c0) ** 2 < 81:
                in_ap &= d0 <= ((yy - kr) ** 2 + (xx - kc) ** 2)
        sub = patch - bg; flux, peak = float(np.sum(np.where(in_ap, sub, 0.0))), float(lin[r0, c0] - bg)
        sat = bool(np.any(patch[in_ap] >= sat_lv - 1e-6))
        pos = np.where(in_ap & (sub > 2.0 * max(noise_std, 0.5 * step)), sub, 0.0)
        psum, xc, yc, sz_m, ar_m = float(pos.sum()), float(c0), float(r0), None, None
        if psum > 0.0:
            xc, yc = float(np.sum(pos * xx) / psum), float(np.sum(pos * yy) / psum); dx, dy = xx - xc, yy - yc
            mxx, myy, mxy = (float(np.sum(pos * a) / psum) for a in (dx * dx, dy * dy, dx * dy))
            dc = math.sqrt(max(0.25 * (mxx - myy) ** 2 + mxy * mxy, 0.0))
            l1, l2 = max(0.5 * (mxx + myy) + dc, 1e-9), max(0.5 * (mxx + myy) - dc, 1e-9)
            sz_m, ar_m = math.sqrt(l1 + l2), math.sqrt(l1 / l2)
        fsig = None   # fitted width of an isolated unsaturated spot (do_fit: also into sigs; law_fit: spot only)
        if iso and not sat:
            if 0.025 * peak > 3.0 * max(noise_std, 1e-6):
                fps_a.append(float(np.count_nonzero(sub[in_ap] > 0.025 * peak)))
            if (do_fit or law_fit) and min(patch.shape) >= 5 and (fit := _fit_2d_gaussian(patch, bg)) is not None:
                fsig = fit[0]
                if do_fit: sigs.append(fit[0]); res_p.extend(zip(fit[1].ravel(), ((patch - fit[1]) ** 2).ravel()))
        spots.append({"x": xc, "y": yc, "flux": max(flux, 0.0), "peak": max(peak, 0.0), "sat": sat,
                      "size": sz_m, "ar": ar_m, "fsig": fsig})
    return spots, res_p, sigs, fps_a
def _height_cut(z: np.ndarray) -> tuple[float, float]:
    """Cut between the two components of a 1D Gaussian mixture on crossing height alone, and the share of
    crossings the fitted components put on the wrong side of it (the method of
    tools/measure_15p_relative_brightness.py, which stays the independent copy; start values from the heights)."""
    mu0, mu1 = float(np.percentile(z, 25)), float(np.percentile(z, 75))
    s0 = s1 = max(float(np.std(z)) * 0.5, 0.25); w0 = w1 = 0.5
    for _ in range(200):
        p0, p1 = ((w / s) * np.exp(-0.5 * ((z - m) / s) ** 2) for w, s, m in ((w0, s0, mu0), (w1, s1, mu1)))
        den = np.maximum(p0 + p1, 1e-300); r0, r1 = p0 / den, p1 / den; n0, n1 = float(r0.sum()), float(r1.sum())
        if n0 < 1.0 or n1 < 1.0: break
        w0, w1, m0, m1 = n0 / z.size, n1 / z.size, float(np.sum(r0 * z) / n0), float(np.sum(r1 * z) / n1)
        s0 = max(math.sqrt(float(np.sum(r0 * (z - m0) ** 2) / n0)), 0.05)
        s1 = max(math.sqrt(float(np.sum(r1 * (z - m1) ** 2) / n1)), 0.05)
        done = abs(m0 - mu0) < 1e-7 and abs(m1 - mu1) < 1e-7; mu0, mu1 = m0, m1
        if done: break
    if mu0 > mu1: mu0, mu1, s0, s1, w0, w1 = mu1, mu0, s1, s0, w1, w0
    grid = np.linspace(mu0, mu1, 4001)
    d = [(w / s) * np.exp(-0.5 * ((grid - m) / s) ** 2) for w, s, m in ((w0, s0, mu0), (w1, s1, mu1))]
    cut, r2 = float(grid[int(np.argmin(np.abs(d[0] - d[1])))]), math.sqrt(2.0)
    return cut, 0.5 * (w0 * math.erfc((cut - mu0) / (s0 * r2)) + w1 * math.erfc((mu1 - cut) / (s1 * r2)))
def _class_flux(z, flux, classes) -> tuple[list | None, list | None, str, float | None]:
    """Median crossing flux and crossing count per size class in setup order, classes told apart by height alone,
    then the reason and the mixture's overlap share.
    (None, None, "unavailable: ...", overlap) when the split or its labels cannot be decided."""
    fl, z = np.asarray(flux, float), np.asarray(z, float)
    if len(classes) <= 1: return [float(np.median(fl))], [int(fl.size)], "", None
    if len(classes) > 2: return None, None, "unavailable: more than two size classes", None
    n0, n1 = int(classes[0]["count"]), int(classes[1]["count"])
    if n0 == n1: return None, None, "unavailable: equal class counts (no rule for which height group is which)", None
    cut, mis = _height_cut(z); low = z < cut; n_lo, n_hi = int(low.sum()), int((~low).sum())
    if min(n_lo, n_hi) < 2: return None, None, "unavailable: a height group has fewer than two crossings", mis
    want, got = max(n0, n1) / (n0 + n1), max(n_lo, n_hi) / fl.size   # the larger group is the larger class,
    if got - 0.5 <= abs(got - want):                                 # unless its share is nearer an even split
        return None, None, f"unavailable: height-group share {got:.3f} does not match class-count share {want:.3f}", mis
    g0 = low if (n0 > n1) == (n_lo > n_hi) else ~low
    return [float(np.median(fl[g0])), float(np.median(fl[~g0]))], [int(g0.sum()), int((~g0).sum())], "", mis
OPTICS_SHAPE_KEYS = ("spot_sigma_focus_px", "spot_defocus_px_per_sl", "spot_focus_sl", "spot_sigma_sweep_sd_px",
                     "sheet_fwhm_up_mm", "sheet_fwhm_down_mm")
_FIT_LO = 0.25   # lower bound of _fit_2d_gaussian's width: fits at it are censored
def _sheet_w_split(z_arr: np.ndarray, z0: float, s_up: float, s_dn: float, half_sp: float) -> np.ndarray:
    """_sheet_w with a split sheet: d = sheet - particle; the half towards higher slice index (d < 0) has s_up."""
    d = np.asarray(z_arr, float) - z0
    if half_sp < 1e-9: return np.exp(-0.5 * (d / np.where(d < 0.0, s_up, s_dn)) ** 2)
    def gi(a, b, s):
        s2 = math.sqrt(2.0) * s
        return np.where(b > a, math.sqrt(0.5 * math.pi) * s * (_verf(b / s2) - _verf(a / s2)), 0.0)
    lo, hi = d - half_sp, d + half_sp
    return np.clip((gi(lo, np.minimum(hi, 0.0), s_up) + gi(np.maximum(lo, 0.0), hi, s_dn)) / (2.0 * half_sp), 0.0, 1.0)
def _spot_width_law(z: np.ndarray, s: np.ndarray, cid: np.ndarray, *, fit_lo: float = _FIT_LO) -> dict[str, Any] | None:
    """sigma(z) = sqrt(s0^2 + k^2 (z - z_f)^2) fitted (soft-L1 with scale 0.1 w, w the median fitted width of the clip;
    start from the best grid z_f of a linear fit of sigma^2) to the fitted widths of isolated unsaturated spots against
    the depth of their crossing; fits at the fit_lo bound are left out (censored). The SD of one width offset per
    crossing (particle and sweep) is sqrt(var of crossing-mean residuals - mean within-crossing variance / n), crossings
    with 2+ spots, |resid| < 0.6 w. Thresholds are in units of the clip's own spot width (any camera); z_f is in slices."""
    from scipy.optimize import least_squares
    ok = np.isfinite(z) & np.isfinite(s)
    cens = ok & (s <= fit_lo + 0.005); m = ok & ~cens
    if int(m.sum()) < 50: return None
    z, s, cid = z[m], s[m], cid[m]; best, w = None, float(np.median(s))
    for zf in np.arange(float(z.min()) - 8.0, float(z.max()) + 8.0, 0.25):
        A = np.column_stack([np.ones_like(z), (z - zf) ** 2]); c = np.linalg.lstsq(A, s * s, rcond=None)[0]
        if c[0] <= 0.0 or c[1] < 0.0: continue
        r = float(np.median(np.abs(np.sqrt(A @ c) - s)))
        if best is None or r < best[0]: best = (r, zf, c)
    if best is None: return None
    f = least_squares(lambda p: np.sqrt(p[0] ** 2 + (p[1] * (z - p[2])) ** 2) - s,
                      [math.sqrt(best[2][0]), math.sqrt(best[2][1]), best[1]], loss="soft_l1", f_scale=0.1 * w)
    s0, k, zf = abs(float(f.x[0])), abs(float(f.x[1])), float(f.x[2])
    r = s - np.sqrt(s0 * s0 + (k * (z - zf)) ** 2); use = np.abs(r) < 0.6 * w
    mu, wv = [], []
    for c in np.unique(cid[use]):
        rc = r[use & (cid == c)]
        if rc.size >= 2: mu.append(float(rc.mean())); wv.append(float(rc.var(ddof=1)) / rc.size)
    sd = math.sqrt(max(float(np.var(mu, ddof=1)) - float(np.mean(wv)), 0.0)) if len(mu) >= 10 else 0.0
    return {"s0": s0, "k": k, "zf": zf, "sd": sd, "n_spots": int(m.sum()), "n_crossings": len(mu),
            "censored_share": float(cens.sum()) / max(int(ok.sum()), 1), "resid_mad": float(np.median(np.abs(r)))}
def _optics_sweep_chunk(task: tuple[Any, ...]) -> tuple[dict[int, list[Any]], list[float], list[float], list[float]]:
    items, direc, r_m2, half_sp, fps, n_fwd, shape_fits = task
    fits_part, fwhms_part, f1_part, f2_part = {}, [], [], []
    for sw_id, lst in items:
        asc, grps = (direc in ("up", "sweep-relative") or (direc == "up_first") == (sw_id % 2 == 0)), []
        for _, z_sl, sps in sorted(lst, key=lambda t: t[1]):
            for sp in sps:
                b = min((g for g in grps if (g[0] - sp["x"])**2 + (g[1] - sp["y"])**2 <= r_m2),
                        key=lambda g: (g[0] - sp["x"])**2 + (g[1] - sp["y"])**2, default=None)
                if b is None: grps.append([sp["x"], sp["y"], [z_sl], [sp["flux"]], [sp["sat"]], [sp.get("fsig")]])
                else: b[2].append(z_sl); b[3].append(sp["flux"]); b[4].append(sp["sat"]); b[5].append(sp.get("fsig"))
        row = []
        for gx, gy, gzs, gfl, gsat, gfs in grps:
            zs, fl, sat = np.asarray(gzs, float), np.asarray(gfl, float), np.asarray(gsat, bool)
            use = ~sat; n_u = int(use.sum()); zu, fu = zs[use], fl[use]
            if n_u == 1 and float(fu[0]) > 0.0: f1_part.append(float(fu[0])); continue
            if n_u == 2 and float(fu.min()) > 0.0 and abs(float(zu[1] - zu[0])) == 1.0:
                if float(fu.min() / fu.max()) >= 0.45: f2_part.append(0.5 * float(fu.sum()))
                continue
            if n_u < 3 or float(fu.max()) <= 0.0: continue
            wa = np.maximum(fl, 0.0); ws = max(float(wa.sum()), 1e-9); z0 = float(np.sum(zs * wa) / ws)
            sz0 = float(np.clip(math.sqrt(max(float(np.sum(wa * (zs - z0)**2) / ws), 0.04)), 0.15, 8.0))
            fit = _gn_fit(lambda p: math.exp(p[0]) * _sheet_w(zu, p[1], math.exp(p[2]), half_sp),
                          [math.log(max(float(fu.max()), 1.0)), z0, math.log(sz0)],
                          [-2.0, float(zs.min()) - 1.5, math.log(0.10)],
                          [20.0, float(zs.max()) + 1.5, math.log(12.0)], fu, steps=8)
            if fit is None: continue
            p, pred, cd = fit; ss_t, sz = float(np.sum((fu - float(fu.mean()))**2)), math.exp(float(p[2]))
            if ss_t <= 0.0 or float(np.sum((fu - pred)**2)) / ss_t > 0.25 or sz < 0.10: continue
            fw = sz / _FWHM_TO_SIGMA; t_f = sw_id * fps + (float(p[1]) if asc else max(0.0, n_fwd - 1 - p[1]))
            halves = None
            if shape_fits and n_u >= 5:   # split sheet: the half towards higher slice index and the other half
                fs2 = _gn_fit(lambda q: math.exp(q[0]) * _sheet_w_split(
                                 zu, q[1], math.exp(q[2]), math.exp(q[3]), half_sp),
                             [float(p[0]), float(p[1]), float(p[2]), float(p[2])],
                             [-2.0, float(zs.min()) - 1.5, math.log(0.10), math.log(0.10)],
                             [20.0, float(zs.max()) + 1.5, math.log(12.0), math.log(12.0)], fu, steps=10)
                if fs2 is not None and float(np.sum((fu - fs2[1]) ** 2)) / ss_t <= 0.25:
                    halves = (math.exp(float(fs2[0][2])), math.exp(float(fs2[0][3])))
            row.append((gx, gy, float(p[1]), math.exp(float(p[0])), fw, float(cd[0]), t_f,
                        [float(v) for v in gfs if v is not None], halves))
            fwhms_part.append(fw)
        fits_part[sw_id] = row
    return fits_part, fwhms_part, f1_part, f2_part
def _measure_optics(sweep_spots, sigs, vals, sw, n_lit_fwd, n_fwd_spots, n_fwd_sat, fs, hist, *,
                    shape_fits: bool = False, pool: Any = None, n_workers: int = 1):
    if n_fwd_spots == 0: raise _refuse_insufficient("zero spots detected across lit forward frames")
    dz_mm, cam, cls = sw.get("slice_spacing_mm"), vals["camera"], vals.get("particles", {}).get("size_classes") or []
    planar = bool(vals.get("benchmark", {}).get("planar_only")) or dz_mm in (None, "")
    half_sp = 0.5 * (float(cam["exposure_us"]) * 1e-6) * float(cam["frame_rate_hz"])
    s_fb = [sp["size"] / math.sqrt(2.0) for lst in sweep_spots.values() for _, _, sps in lst
            for sp in sps if sp["size"] is not None] or [1.0]
    sig_px = float(np.median(sigs)) if sigs else float(np.median(s_fb))
    base = {"spot_sigma_px": sig_px, "saturation_level": float(fs),
            "spots_per_lit_frame": n_fwd_spots / max(n_lit_fwd, 1),
            "saturated_fraction": n_fwd_sat / max(n_fwd_spots, 1)}
    bsrc = {"spot_sigma_px": "measured" if sigs else "estimated", "spots_per_lit_frame": "measured",
            "saturation_level": "measured" if hist[fs] > 0 else "estimated", "saturated_fraction": "measured"}
    if planar:
        by_sl: dict[int, list[tuple[float, bool]]] = {}
        for lst in sweep_spots.values():
            for sl, _, sps in lst:
                by_sl.setdefault(sl, []).extend((sp["flux"], sp["sat"]) for sp in sps if sp["flux"] > 0)
        if not by_sl:
            raise _refuse_insufficient("planar median unavailable: no positive-flux spots")
        best = max(by_sl, key=lambda k: float(np.median([f for f, _ in by_sl[k]])))
        pairs = by_sl[best]; n_p, n_clp = len(pairs), sum(1 for _, s in pairs if s)
        if n_p == 0 or 2 * n_clp >= n_p:
            raise _refuse_insufficient(f"planar median unavailable: {n_clp}/{n_p} spots clip on slice {best}")
        rk = [f for f, _ in sorted(pairs, key=lambda p: (p[1], p[0]))]
        med_fl = rk[n_p // 2] if n_p % 2 else 0.5 * (rk[n_p // 2 - 1] + rk[n_p // 2])
        fl = np.asarray([f for f, _ in pairs], float)
        bs = float(np.std(np.log(fl), ddof=1)) if n_p >= 2 else 0.0
        csh, one = n_clp / n_p, len(cls) <= 1
        cfr = "" if one else "unavailable: planar run with several size classes (no height to split by)"
        psrc = {**bsrc, "spot_flux_counts": "estimated", "brightness_sd": "estimated",
                "sheet_fwhm_mm": "estimated"}
        return {**base, "spot_flux_counts": float(med_fl), "sheet_fwhm_mm": None, "brightness_sd": bs,
                "sources": psrc, "class_spot_flux_counts": [float(med_fl)] if one else None,
                "meta_extra": {"brightness_sd_raw": bs, "planar_clipped_share": csh, "brightness_sd_n": n_p,
                               "class_spot_flux_n": [n_p] if one else None, "class_spot_flux_reason": cfr},
                "notes": {
                    "spot_flux_counts": (f"planar sample median on slice {best} (assumes clipped spots hold "
                                         f"highest ranks; clipped_share={csh:.4f})"),
                    "brightness_sd": (f"untrimmed sample SD (n-1) of log summed brightness on slice {best}; "
                                      f"clipped_share={csh:.4f} (clipping can bias observed log SD)")}}
    r_m2, fps = max(3.0, 2.5 * sig_px) ** 2, int(sw["frames_per_sweep"])
    n_fwd, direc = len(sw.get("forward_slice_indices") or []) or fps, str(sw.get("sweep_direction") or "up")
    items = sorted(sweep_spots.items())
    if pool is None or n_workers <= 1 or len(items) <= 1:
        fits_by_sw, all_fwhms, f1, f2 = _optics_sweep_chunk((items, direc, r_m2, half_sp, fps, n_fwd, shape_fits))
    else:
        nc = min(n_workers, len(items)); q, r = divmod(len(items), nc)
        tasks = [(items[i * q + min(i, r):(i + 1) * q + min(i + 1, r)], direc, r_m2, half_sp, fps, n_fwd, shape_fits)
                 for i in range(nc)]
        fits_by_sw, all_fwhms, f1, f2 = {}, [], [], []
        for fp, fwp, f1p, f2p in pool.map(_optics_sweep_chunk, tasks):
            fits_by_sw.update(fp); all_fwhms.extend(fwp); f1.extend(f1p); f2.extend(f2p)
    if not all_fwhms:
        if len(f1) < 2 or len(f2) < 2: raise _refuse_insufficient("3D sheet_fwhm_mm unresolved: no multi-slice crossings")
        a_e, m1 = float(np.percentile(f1, 75)), max(float(np.median(f1)), 1e-9)
        r = float(np.clip(np.median(f2) / max(a_e, 1e-9), 0.01, 0.92))
        fw = math.sqrt(max(0.125 / -math.log(r) - (2 * half_sp)**2 / 12, 0.02)) / _FWHM_TO_SIGMA
        fits_by_sw[0], all_fwhms = [(0.0, 0.0, 0.0, v * a_e / m1, fw, 0.0, 0.0) for v in f1], [fw]
    rho_max, sw_ids, kept = min(0.35, 0.25 * max(float(np.median(all_fwhms)), 0.8)), sorted(fits_by_sw), []
    for idx, sw_id in enumerate(sw_ids):
        prev = fits_by_sw.get(sw_ids[idx - 1], []) if idx > 0 and sw_ids[idx - 1] == sw_id - 1 else []
        for t in fits_by_sw[sw_id]:
            if prev:
                mp = min(prev, key=lambda q: (q[0] - t[0])**2 + (q[1] - t[1])**2)
                if ((mp[0] - t[0])**2 + (mp[1] - t[1])**2 <= max(36.0, 16.0 * sig_px**2)
                        and abs(t[2] - mp[2]) / max(1.0, abs(t[6] - mp[6])) > rho_max): continue
            kept.append(t)
    kept = kept or [t for r in fits_by_sw.values() for t in r]
    kf0, kfwhm, kvl = [t[3] for t in kept], [t[4] for t in kept], [t[5] for t in kept]
    lf = np.log(np.asarray(kf0, float)); sd_raw = float(np.std(lf, ddof=1)) if lf.size >= 2 else 0.0
    mfw, mvl = float(np.median(kfwhm)), float(np.median(kvl)) if kvl else 0.0
    cf, cn, cfr, cov = _class_flux([t[2] for t in kept], kf0, cls)
    shape: dict[str, Any] = {"values": {}, "sources": {}, "notes": {}, "meta": {}}
    if shape_fits:
        full = [t for t in kept if len(t) > 8]
        zz = np.asarray([t[2] for t in full for _ in t[7]], float)
        ss = np.asarray([v for t in full for v in t[7]], float)
        cc = np.asarray([i for i, t in enumerate(full) for _ in t[7]], int)
        law = _spot_width_law(zz, ss, cc) if zz.size else None
        if law is not None:
            shape["values"].update(spot_sigma_focus_px=law["s0"], spot_defocus_px_per_sl=law["k"],
                                   spot_focus_sl=law["zf"], spot_sigma_sweep_sd_px=law["sd"])
            nt = (f"spot width law sigma(z)=sqrt(s0^2+k^2(z-z_f)^2) fitted (soft-L1) to {law['n_spots']} isolated "
                  f"unsaturated spot widths against their crossing depth z (slices); "
                  f"{law['censored_share']:.3f} of fits at the 0.25 px bound left out, so s0 is an upper bound; "
                  f"residual MAD {law['resid_mad']:.4f} px")
            shape["notes"].update({k: nt for k in ("spot_sigma_focus_px", "spot_defocus_px_per_sl", "spot_focus_sl")})
            shape["notes"]["spot_sigma_sweep_sd_px"] = (
                f"SD of one width offset per crossing: sqrt(var of crossing-mean residuals - mean within-crossing "
                f"variance/n) over {law['n_crossings']} crossings with 2+ fitted spots")
            shape["meta"]["spot_width_law"] = law
        hv = [t[8] for t in full if t[8] is not None]
        if len(hv) >= 20:
            su, sd_ = float(np.median([h[0] for h in hv])), float(np.median([h[1] for h in hv]))
            shape["values"].update(sheet_fwhm_up_mm=su / _FWHM_TO_SIGMA * float(dz_mm),
                                   sheet_fwhm_down_mm=sd_ / _FWHM_TO_SIGMA * float(dz_mm))
            shape["notes"].update({k: (f"median of per-crossing split-Gaussian sheet fits (half towards higher slice "
                                       f"index: sigma {su:.3f} sl; other half {sd_:.3f} sl; {len(hv)} crossings with "
                                       f"5+ unsaturated members) as the FWHM of a full Gaussian of that width")
                                   for k in ("sheet_fwhm_up_mm", "sheet_fwhm_down_mm")})
        shape["sources"] = {k: "measured" for k in shape["values"]}
    return {**base, "spot_flux_counts": float(np.exp(np.mean(lf))), "sheet_fwhm_mm": mfw * float(dz_mm),
            "brightness_sd": math.sqrt(max(sd_raw * sd_raw - mvl, 0.0)),
            "class_spot_flux_counts": cf, "shape": shape["values"],
            "meta_extra": {"brightness_sd_raw": sd_raw, "brightness_fit_var_median": mvl,
                           "brightness_sd_n": int(lf.size), "class_spot_flux_n": cn, "class_spot_flux_reason": cfr,
                           "class_spot_flux_overlap": cov, **shape["meta"]},
            "sources": {**bsrc, "spot_flux_counts": "measured", "brightness_sd": "measured",
                        "sheet_fwhm_mm": "measured", **shape["sources"]},
            "notes": {"sheet_fwhm_mm": f"median FWHM {mfw:.3f} sl (rho_max={rho_max:.3f}, n={len(kfwhm)})",
                      "spot_flux_counts": f"3D pre-saturation geometric mean ({len(kf0)} 3D wing crossings)",
                      "brightness_sd": (f"fit-noise-corrected untrimmed log SD (n-1) over {len(kf0)} 3D wing "
                                        f"crossings (raw={sd_raw:.6f}, median_fit_var={mvl:.6f})"), **shape["notes"]}}
def _measure_visual_review(raw_hist, sl_fl, sl_cn, sl_sz, sl_blk, fp_a, all_sz, all_ar, rps, fs):
    tot_px, med = max(int(raw_hist.sum()), 1), lambda a: float(np.median(a))
    iqr = lambda a: float(np.percentile(a, 75) - np.percentile(a, 25))
    s_ar = {"size_med": med(all_sz), "size_iqr": iqr(all_sz), "ar_med": med(all_ar),
            "ar_iqr": iqr(all_ar)} if all_sz and all_ar else None
    s_size = [{"med": med(v), "iqr": iqr(v), "count": len(v)} if v else {"med": None, "iqr": None, "count": 0}
              for v in sl_sz]
    _sub = lambda ps: ps[:: max(1, len(ps) // 20)][:20]
    blocks = [{"block": int(b), "slices": {str(sl): {"sizes": [round(p[0], 4) for p in _sub(ps)],
        "log_peaks": [round(p[1], 4) for p in _sub(ps)]} for sl, ps in sorted(sl_blk[b].items()) if ps}}
        for b in sorted(sl_blk) if sl_blk[b]]
    pa, edges = (np.asarray(rps, float) if rps else np.empty((0, 2))), np.linspace(0.0, float(fs), 6)
    bins_out = [{"lo": float(lo), "hi": float(hi), "mean_var": float(np.mean(pa[m, 1])), "n": int(m.sum())}
                for lo, hi in zip(edges[:-1], edges[1:])
                if pa.size and int((m := (pa[:, 0] >= lo) & (pa[:, 0] < hi)).sum()) >= 5]
    return ({"grey_code_frequency": [float(c) / tot_px for c in raw_hist.tolist()],
             "spot_footprint_2p5pct": med(fp_a) if fp_a else None, "spot_size_and_axis_ratio": s_ar,
             "slice_spot_flux": [float(np.mean(v)) if v else 0.0 for v in sl_fl],
             "slice_spots_per_frame": [float(np.mean(v)) if v else 0.0 for v in sl_cn],
             "slice_spot_size": s_size},
            {"slice_spot_size_blocks": blocks, "bright_spot_residual_var": bins_out})
def _rms(vec: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(vec * vec, axis=-1)))) if vec.size else 0.0
def _smooth_particles_chunk(
    task: tuple[list[int], np.ndarray, np.ndarray, float, str, float],
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    p_idxs, pos_sub, ok_sub, dt, kernel, win = task
    return [(p, *smooth_kinematics(pos_sub[:, i, :], dt, kernel, win, valid_mask=ok_sub[:, i]))
            for i, p in enumerate(p_idxs)]
def _close_pass_chunk(
    task: tuple[np.ndarray, np.ndarray, float],
) -> tuple[int, set[tuple[int, int]], set[tuple[int, int]]]:
    xyz_c, ok_c, d_cp_m = task
    enc, first_p, prev_p = 0, None, set()
    for s in range(xyz_c.shape[0]):
        cur, vis = set(), np.flatnonzero(ok_c[s])
        for a_i in range(len(vis)):
            i = int(vis[a_i])
            for b_i in range(a_i + 1, len(vis)):
                j = int(vis[b_i])
                if float(np.linalg.norm(xyz_c[s, i] - xyz_c[s, j])) < d_cp_m:
                    cur.add((i, j))
        if first_p is None:
            first_p = cur
        enc += len(cur - prev_p)
        prev_p = cur
    return enc, (first_p if first_p is not None else set()), prev_p
def motion_statistics(t, x, valid, *, planar_only: bool, sweep_rate_hz: float | None = None,
                      reference_window_s: float | None = None, reference_window_kernel: str = "savgol_poly2",
                      window_samples: int | None = None, close_pass_distance_mm: float | None = None,
                      v=None, a=None, _pool: Any = None, _n_workers: int = 1) -> dict[str, Any]:
    """The one definition of every motion statistic.

    x: (K, N, 3) metres on the sweep clock; valid: (K, N). Planar runs use x and y with depth zero.
    Without a window only the window-free statistics are returned; v and a (already smoothed) are used as
    given. Velocity and acceleration count particle-times with a complete centred window, no bridging.
    """
    pos, ok = np.array(x, dtype=float), np.asarray(valid, dtype=bool)
    k_len, n = ok.shape
    if planar_only: pos[:, :, 2] = 0.0
    pos[~ok] = np.nan
    dt = 1.0 / float(sweep_rate_hz) if sweep_rate_hz else float((t[-1] - t[0]) / max(k_len - 1, 1))
    nn, step = [], max(1, int(2e6 // max(n * n, 1)))   # sweeps per block: bounded memory for many tracks
    for lo in range(0, k_len, step):
        blk = pos[lo:lo + step]; d = np.sqrt(np.sum((blk[:, :, None, :] - blk[:, None, :, :]) ** 2, axis=-1))
        d[:, np.arange(n), np.arange(n)] = np.nan; d = np.where(np.isnan(d), np.inf, d).min(axis=-1)
        nn.append(d[np.isfinite(d)])
    nn = np.concatenate(nn) if nn else np.empty(0)
    step_ok = ok[1:] & ok[:-1]; disp = np.where(step_ok[:, :, None], pos[1:] - pos[:-1], np.nan)
    with np.errstate(invalid="ignore"):
        rel = disp - np.nansum(disp, axis=1, keepdims=True) / np.maximum(step_ok.sum(axis=1), 1)[:, None, None]
    out: dict[str, Any] = {
        "particle_count": float(np.median(ok.sum(axis=1))) if k_len else 0.0, "n_sweeps": int(k_len),
        "n_particle_times": int(ok.sum()), "duration_s": k_len * dt,
        "typical_spacing_mm": float(np.mean(nn) * 1e3) if nn.size else None,
        "depth_spread_mm": None if planar_only else float(np.std(pos[:, :, 2][ok]) * 1e3),
        "raw_speed_m_s": _rms(rel[step_ok]) / dt if step_ok.any() else None}
    xyz0 = np.where(ok[:, :, None], pos, 0.0)
    if v is not None and a is not None:
        vel, acc = np.array(v, dtype=float), np.array(a, dtype=float)
        if planar_only: vel[:, :, 2] = acc[:, :, 2] = 0.0
        elig = ok & np.all(np.isfinite(vel), axis=-1) & np.all(np.isfinite(acc), axis=-1)
    elif reference_window_s or window_samples:
        win = float(window_samples) * dt if window_samples else float(reference_window_s)
        if _pool is not None and _n_workers > 1 and n > 1 and k_len * n >= 20_000:
            nc = min(_n_workers, n); q, r = divmod(n, nc)
            ptasks = [
                (list(range(i * q + min(i, r), (i + 1) * q + min(i + 1, r))),
                 xyz0[:, i * q + min(i, r):(i + 1) * q + min(i + 1, r), :],
                 ok[:, i * q + min(i, r):(i + 1) * q + min(i + 1, r)],
                 dt, reference_window_kernel, win)
                for i in range(nc)]
            vel, acc = np.full_like(xyz0, np.nan), np.full_like(xyz0, np.nan)
            elig = np.zeros_like(ok, dtype=bool)
            for part in _pool.map(_smooth_particles_chunk, ptasks):
                for p, vp, ap, ep in part:
                    vel[:, p, :], acc[:, p, :], elig[:, p] = vp, ap, ep
        else:
            with single_thread_blas():
                vel, acc, elig = smooth_truth_ref({"xyz": xyz0, "in_view": ok}, dt, reference_window_kernel, win)
    else: return out
    if not elig.any(): raise _refuse("fewer sweeps than the reference window", "give more sweeps or --tracks")
    with np.errstate(invalid="ignore"):
        cloud = np.nansum(np.where(elig[:, :, None], vel, np.nan), axis=1, keepdims=True) / np.maximum(
            elig.sum(axis=1), 1)[:, None, None]
    va, aa = vel[elig], acc[elig]
    out.update(typical_speed_m_s=_rms((vel - cloud)[elig]), speed_spread_m_s=_rms(va - va.mean(axis=0)),
               accel_spread_m_s2=_rms(aa - aa.mean(axis=0)), n_eligible=int(elig.sum()))
    if close_pass_distance_mm:
        d_cp_m = float(close_pass_distance_mm) * 1e-3
        if _pool is not None and _n_workers > 1 and k_len >= 1000 and n >= 2:
            nc = min(_n_workers, k_len); q, r = divmod(k_len, nc)
            ctasks = [(xyz0[i * q + min(i, r):(i + 1) * q + min(i + 1, r)],
                       ok[i * q + min(i, r):(i + 1) * q + min(i + 1, r)], d_cp_m)
                      for i in range(nc)]
            enc, prev_last = 0, set()
            for c_enc, first_p, last_p in _pool.map(_close_pass_chunk, ctasks):
                enc += c_enc - len(prev_last & first_p)
                prev_last = last_p
        else:
            _, enc = sweep_close_pass_mask(xyz0, ok, d_cp_m)
        out.update(close_pass_rate_hz=enc / out["duration_s"], n_encounters=int(enc))
    return out
def class_layer_statistics(x, valid, vals: dict[str, Any], labels=None) -> dict[str, list[float | None]]:
    """Height layer and ring of each size class. labels (one size class per track column; a simulation's true
    size_class) sets the classes; without labels, tracks go to classes by mean height: the class whose model
    equilibrium (simulate: m0 - m_c / q_c, times g / k_z, above the trap centre) is lowest takes the lowest tracks,
    in proportion to its particle count, each track weighted by its samples. Per class, in mm: depth_sd_mm
    (population SD of every depth sample of its tracks: the layer's thickness), height_sd_mm (sample-weighted SD of
    the tracks' mean heights), within_sd_mm (root of the sample-weighted mean of each track's depth variance; so
    depth_sd^2 = height_sd^2 + within_sd^2), rms_radius_mm (root mean square horizontal distance of its samples from
    the centroid of all tracks visible in the same sweep). x: (K, N, 3) metres, depth = x[..., 2]."""
    sc = resolve_size_classes(vals, require_drag=False)
    m0, cnt = float(sc["class_mass_kg"][0]), np.asarray(sc["class_count"], float)
    order = np.argsort([m0 - float(m) / float(q) for m, q in zip(sc["class_mass_kg"], sc["class_charge_factor"])],
                       kind="stable")
    ok, xa = np.asarray(valid, dtype=bool), np.asarray(x, dtype=float); z = np.where(ok, xa[:, :, 2], np.nan)
    keep = ok.sum(axis=0) > 0; z, n_s = z[:, keep], ok.sum(axis=0)[keep].astype(float)
    with np.errstate(invalid="ignore"): mz = np.nanmean(z, axis=0)
    n_vis = np.maximum(ok.sum(axis=1, keepdims=True), 1)
    cen = np.sum(np.where(ok[:, :, None], xa[:, :, :2], 0.0), axis=1, keepdims=True) / n_vis[:, :, None]
    r2 = np.where(ok, np.sum((xa[:, :, :2] - cen) ** 2, axis=2), np.nan)[:, keep]
    if labels is not None:
        lab = np.asarray(labels, dtype=int)
        if lab.shape != (ok.shape[1],) or bool(np.any((lab < 0) | (lab >= cnt.size))):
            raise ValueError(f"labels need one size class in 0..{cnt.size - 1} per track column ({ok.shape[1]})")
        cls_of = lab[keep]
    else:
        ids = np.argsort(mz, kind="stable"); share = (np.cumsum(n_s[ids]) - 0.5 * n_s[ids]) / max(n_s.sum(), 1.0)
        cls_of = np.empty(ids.size, dtype=int)
        cls_of[ids] = order[np.minimum(np.searchsorted(np.cumsum(cnt[order]) / cnt.sum(), share, side="right"),
                                       order.size - 1)]
    out: dict[str, list[float | None]] = {"depth_sd_mm": [], "height_sd_mm": [], "within_sd_mm": [],
                                          "rms_radius_mm": [], "n_tracks": []}
    for c in range(cnt.size):
        sel = cls_of == c; zc = z[:, sel]
        if not sel.any():
            for k in ("depth_sd_mm", "height_sd_mm", "within_sd_mm", "rms_radius_mm"): out[k].append(None)
            out["n_tracks"].append(0); continue
        var_i = np.array([float(np.var(v[np.isfinite(v)])) for v in zc.T])
        out["depth_sd_mm"].append(float(np.std(zc[np.isfinite(zc)]) * 1e3))
        w_s = n_s[sel] / n_s[sel].sum()   # sample-weighted, so depth_sd^2 = height_sd^2 + within_sd^2 exactly
        out["height_sd_mm"].append(float(math.sqrt(float(np.sum(w_s * (mz[sel] - np.sum(w_s * mz[sel])) ** 2))) * 1e3))
        out["within_sd_mm"].append(float(math.sqrt(float(np.sum(n_s[sel] * var_i) / n_s[sel].sum())) * 1e3))
        out["rms_radius_mm"].append(float(math.sqrt(float(np.nanmean(r2[:, sel]))) * 1e3))
        out["n_tracks"].append(int(sel.sum()))
    return out
def tracks_grid(frame, pid, xyz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame, (ids, col) = np.asarray(frame, dtype=np.int64), np.unique(pid, return_inverse=True)
    f0, k_len = int(frame.min()), int(frame.max() - frame.min()) + 1
    x, ok = np.zeros((k_len, ids.size, 3)), np.zeros((k_len, ids.size), dtype=bool)
    x[frame - f0, col], ok[frame - f0, col] = xyz, True
    return np.arange(f0, f0 + k_len, dtype=float), x, ok
def load_tracks(tracks_path: Path | str, vals: dict[str, Any]) -> dict[str, Any]:
    """Read a whole tracks file: reference_tracks.csv, tracks.npz or a render truth (<bundle>_truth.npz)."""
    tp, rate, v, a = Path(tracks_path), float(vals["sweep"]["sweep_rate_hz"]), None, None
    nxt = "give reference_tracks.csv, tracks.npz or a render truth <bundle>_truth.npz"
    if not tp.exists(): raise _refuse(f"tracks file missing at {tp}", nxt)
    if tp.suffix == ".csv":
        if (vals["data"].get("reference_tracks_frame") or "sweep") != "sweep":
            raise _refuse("reference tracks indexed by camera frame", "give tracks indexed by sweep")
        m = 1.0 if vals["data"].get("reference_tracks_units") == "m" else 1e-3
        with tp.open(encoding="utf-8") as fh:
            rows = [(int(float(r["frame"])), int(float(r["particle"])), float(r["x"]) * m, float(r["y"]) * m,
                     float(r["z"] or "nan") * m) for r in csv.DictReader(fh)]
        arr = np.asarray(rows, dtype=float)
        if arr.size == 0: raise _refuse(f"empty tracks file {tp}", nxt)
        fr, x, ok = tracks_grid(arr[:, 0], arr[:, 1], np.nan_to_num(arr[:, 2:5]))
        kind = "reference_tracks.csv"
    elif tp.suffix == ".npz":
        with np.load(tp, allow_pickle=False) as z:
            if "track_id" in z.files:
                meta, keep = json.loads(str(z["meta_json"])), z["track_id"] >= 0
                if not keep.any(): raise _refuse(f"no tracks in {tp}", nxt)
                xyz = np.stack(pixels_to_meters(z["x_px"][keep], z["y_px"][keep], z["z_sl"][keep], meta), axis=1)
                fr, x, ok = tracks_grid(z["frame"][keep], z["track_id"][keep], np.nan_to_num(xyz))
                kind = "tracks.npz"
            elif {"xyz", "in_view", "v", "a"}.issubset(z.files):
                x, ok, v, a = z["xyz"], z["in_view"].astype(bool), z["v"], z["a"]
                fr, kind = np.arange(x.shape[0], dtype=float), "render truth"
            else: raise _refuse(f"unsupported tracks file {tp}", nxt)
    else: raise _refuse(f"unsupported tracks file {tp}", nxt)
    return {"t": fr / rate, "x": x, "valid": ok, "v": v, "a": a, "kind": kind, "sha256": file_sha256(tp),
            "sweep_range": [int(fr[0]), int(fr[-1])]}
def _motion_from_tracks(tracks_path, vals: dict[str, Any], already_smoothed: bool, *,
                        _pool: Any = None, _n_workers: int = 1):
    bm, trk = vals["benchmark"], load_tracks(tracks_path, vals)
    if not bm.get("reference_window_s") or not bm.get("close_pass_distance_mm"):
        raise _refuse("motion needs benchmark.reference_window_s and close_pass_distance_mm",
                      "just calibrate --setup <setup> --tracks <tracks> (fills both)")
    if already_smoothed and trk["v"] is None:
        raise _refuse("already_smoothed needs a truth file with saved v and a", "pass a render truth")
    planar = bool(bm.get("planar_only")) or vals["sweep"].get("slice_spacing_mm") in (None, "")
    st = motion_statistics(trk["t"], trk["x"], trk["valid"], planar_only=planar,
                           sweep_rate_hz=float(vals["sweep"]["sweep_rate_hz"]),
                           reference_window_s=float(bm["reference_window_s"]),
                           reference_window_kernel=str(bm.get("reference_window_kernel") or "savgol_poly2"),
                           close_pass_distance_mm=float(bm["close_pass_distance_mm"]),
                           v=trk["v"] if already_smoothed else None, a=trk["a"] if already_smoothed else None,
                           _pool=_pool, _n_workers=_n_workers)
    return ({k: st.get(k) for k in MOTION_KEYS},
            {**{k: v for k, v in st.items() if k not in MOTION_KEYS}, "tracks_kind": trk["kind"],
             "tracks_sha256": trk["sha256"], "tracks_sweep_range": trk["sweep_range"],
             "already_smoothed": bool(already_smoothed)})
def _hist_chunk(task: tuple[Path, list[int], int, int, int]) -> tuple[np.ndarray, int]:
    mp, sw_chunk, phase, fps, fs = task
    raw_hist, n_px = np.zeros(fs + 1, dtype=np.int64), 0
    st = get_cached_stack(mp)
    for s_id in sw_chunk:
        for off in range(fps):
            arr = np.asarray(st[phase + s_id * fps + off][1])
            if not np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
                raise _refuse(f"integer frames required, got dtype={arr.dtype}")
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) > fs):
                raise _refuse(f"pixels outside 0..{fs}")
            raw_hist += np.bincount(arr.ravel(), minlength=fs + 1); n_px += int(arr.size)
    return raw_hist, n_px
def _pilot_chunk(task: tuple[Path, list[int], int, int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    mp, pilot_sids, phase, fps, lut = task
    p_bgs, p_stds = np.zeros(fps), np.zeros(fps)
    st_p = get_cached_stack(mp)
    for off in range(fps):
        smp = np.concatenate([lut[np.asarray(st_p[phase + s * fps + off][1]).ravel()] for s in pilot_sids])
        q50 = float(np.median(smp)); p_stds[off] = max(1.4826 * float(np.median(np.abs(smp - q50))), 0.5)
        dk0 = smp[smp <= q50 + 5.0 * p_stds[off]]; p_bgs[off] = float(np.mean(dk0)) if dk0.size else q50
    return p_bgs, p_stds
def _erode_dark(lin: np.ndarray, thr: float) -> np.ndarray:
    dk = lin < thr
    if min(dk.shape) >= 3:
        er = dk.copy()
        er[1:-1, 1:-1] &= dk[:-2, 1:-1] & dk[2:, 1:-1] & dk[1:-1, :-2] & dk[1:-1, 2:]
        dk = er
    return dk
def _sweep_measure_chunk(task: tuple[Any, ...]) -> dict[str, Any]:
    (mp, start_idx, sw_chunk, prev_sid, sw, n_frames, phase, fps, fs,
     p_bgs, p_stds, gc, gl, lut, f_st, c_st, b_sz, shape_fits) = task
    dk_h = np.zeros((fps, fs + 1), dtype=np.int64)
    d2_rows = np.zeros((len(sw_chunk), fps), dtype=float)
    n_d, n_eq = np.zeros(fps, dtype=np.int64), np.zeros(fps, dtype=np.int64)
    prev_r, prev_d, prev_s = ([None] * fps for _ in range(3))
    sl_fl, sl_cn, sl_sz = ([[] for _ in range(fps)] for _ in range(3))
    sl_blk: dict[int, dict[int, list[tuple[float, float]]]] = {}
    sw_sp: dict[int, list[Any]] = {}
    sigs, fp_a, all_sz, all_ar, rps = [], [], [], [], []
    n_lf = n_fs = n_sat = 0
    stps = [float(grey_map_local_step(max(p_bgs[off], 0.0), gc, gl, full_scale=fs)) for off in range(fps)]
    thrs = [p_bgs[off] + max(5.0 * max(p_stds[off], 0.5 * stps[off]), 3.0 * stps[off], 0.008 * fs)
            for off in range(fps)]
    st = get_cached_stack(mp)
    if prev_sid is not None:
        pbase = phase + prev_sid * fps
        for off in range(fps):
            raw = np.asarray(st[pbase + off][1])
            prev_r[off], prev_d[off], prev_s[off] = raw, _erode_dark(lut[raw], thrs[off]), prev_sid
    for local_i, s_id in enumerate(sw_chunk):
        idx_s = start_idx + local_i
        base, bid, sw_l = phase + s_id * fps, idx_s // b_sz, []
        do_fit, keep_cr = (idx_s % f_st == 0), (c_st == 1 or (idx_s % c_st) in (0, 1))
        for off in range(fps):
            f_idx = base + off; info, raw = map_raw_frame(f_idx, n_frames, sw), np.asarray(st[f_idx][1])
            lin, stp, thr = lut[raw], stps[off], thrs[off]
            dk = _erode_dark(lin, thr)
            if np.any(dk): dk_h[off] += np.bincount(raw[dk], minlength=fs + 1)
            if prev_r[off] is not None and prev_s[off] == s_id - 1 and np.any(both := dk & prev_d[off]):
                diff = lin[both] - lut[prev_r[off][both]]
                d2_rows[local_i, off] = float(np.dot(diff, diff))
                n_d[off] += int(diff.size); n_eq[off] += int((raw[both] == prev_r[off][both]).sum())
            prev_r[off], prev_d[off], prev_s[off] = raw, dk, s_id
            act = info["active"]
            sps, rp, sg, fa = _detect_frame_spots(
                lin, p_bgs[off], thr, float(fs), p_stds[off], stp, do_fit and act,
                law_fit=bool(shape_fits and act and keep_cr))
            sl_fl[off].append(float(sum(x["flux"] for x in sps))); sl_cn[off].append(len(sps))
            b_d = sl_blk.setdefault(bid, {}).setdefault(off, [])
            for x in sps:
                if x["size"] is not None:
                    sl_sz[off].append(x["size"])
                    if not x["sat"] and x["peak"] > 0.0: b_d.append((x["size"], math.log(x["peak"])))
            if act:
                n_lf += int(bool(sps)); n_fs += len(sps); n_sat += sum(1 for x in sps if x["sat"])
                sigs.extend(sg); fp_a.extend(fa); rps.extend(rp)
                all_sz.extend(x["size"] for x in sps if x["size"] is not None)
                all_ar.extend(x["ar"] for x in sps if x["ar"] is not None)
                if sps and keep_cr:
                    sw_l.append((off, 0.0 if math.isnan(info["z_sl"]) else float(info["z_sl"]), sps))
        if keep_cr: sw_sp[s_id] = sw_l
    return {"dk_h": dk_h, "d2_rows": d2_rows, "n_d": n_d, "n_eq": n_eq, "sl_fl": sl_fl, "sl_cn": sl_cn,
            "sl_sz": sl_sz, "sl_blk": sl_blk, "sw_sp": sw_sp, "sigs": sigs, "fp_a": fp_a, "all_sz": all_sz,
            "all_ar": all_ar, "rps": rps, "n_lf": n_lf, "n_fs": n_fs, "n_sat": n_sat}
def measure_image_and_motion(manifest_path: Path | str, setup: Path | str | dict[str, Any], *,
    max_sweeps: int | None = None, stride: int = 1, sweep_range: tuple[int, int] | None = None,
    provenance: dict[str, str] | None = None, reference_camera_setup: Path | str | None = None,
    tracks_path: Path | str | None = None, already_smoothed: bool = False, shape_fits: bool = False,
    workers: int | None = 1, _pool: Any = None):
    """Measure camera and visual-review properties from integer archive frames; with tracks_path, motion. With
    shape_fits (calibrate), also the optional spot width law and split sheet (OPTICS_SHAPE_KEYS) from crossings."""
    if already_smoothed and tracks_path is None: raise _refuse("already_smoothed needs tracks_path")
    nw = resolve_workers(workers)
    mp = Path(manifest_path); man = validate_format("manifest", mp)
    if isinstance(setup, (str, Path)): sp = Path(setup); vals, prov, _ = _load_setup_file(sp)
    elif isinstance(setup, dict): vals, prov, sp = setup, dict(provenance or {}), None
    else: raise _refuse(f"setup must be Path or dict, got {type(setup).__name__}")
    opt = vals.get("optics", {})
    shape, prof = str(opt.get("spot_shape") or "gaussian"), str(opt.get("sheet_profile") or "gaussian")
    if shape != "gaussian" or prof != "gaussian": raise _refuse(f"unsupported {shape!r}/{prof!r}")
    bd, sw, fs = int(man["image"]["bit_depth"]), dict(vals["sweep"]), (1 << int(man["image"]["bit_depth"]))-1
    if any(sw.get(k) in (None, "", []) for k in (
            "sweep_pattern", "sweep_direction", "phase_offset_frames", "forward_slice_indices")):
        if sp is None or (inf := infer_sweep_geometry(mp, sp)).get("status") != "ok":
            raise _refuse("incomplete [sweep] section or sweep inference failed")
        sw.update(inf["sweep"])
    fps, phase, n_frames = int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"]), int(man["n_frames"])
    fn, ms_n = max(0, (n_frames - phase) // fps), (int(max_sweeps) if max_sweeps else None)
    lo, hi = (0, fn) if sweep_range is None else (max(0, int(sweep_range[0])), min(fn, int(sweep_range[1])))
    if not (sw_ids := list(range(lo, hi, max(1, int(stride))))[:ms_n]): raise _refuse_insufficient("empty sweep range")
    f_st, c_st = max(1, len(sw_ids) // 20), max(1, len(sw_ids) // 150)
    b_sz = max(1, len(sw_ids) // max(min(len(sw_ids), 40), 1))
    if nw == 1 or len(sw_ids) <= 1:
        raw_hist, n_px = np.zeros(fs + 1, dtype=np.int64), 0
        with single_thread_blas():
            with open_stack(mp) as st:
                for s_id in sw_ids:
                    for off in range(fps):
                        arr = np.asarray(st[phase + s_id * fps + off][1])
                        if not np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
                            raise _refuse(f"integer frames required, got dtype={arr.dtype}")
                        if arr.size and (int(arr.min()) < 0 or int(arr.max()) > fs):
                            raise _refuse(f"pixels outside 0..{fs}")
                        raw_hist += np.bincount(arr.ravel(), minlength=fs + 1); n_px += int(arr.size)
                gmap = _resolve_grey_map(raw_hist, bd, vals, prov, reference_camera_setup, sp)
                gc, gl = gmap["grey_codes"], gmap["grey_linear_levels"]
                lut = (invert_grey_map(np.arange(fs + 1), gc, gl, full_scale=float(fs))
                       if len(gl) >= 2 else np.arange(fs + 1, dtype=float))
                p_bgs, p_stds = np.zeros(fps), np.zeros(fps)
                for off in range(fps):
                    smp = np.concatenate([lut[np.asarray(st[phase + s * fps + off][1]).ravel()]
                                          for s in sw_ids[: min(3, len(sw_ids))]])
                    q50 = float(np.median(smp)); p_stds[off] = max(1.4826 * float(np.median(np.abs(smp - q50))), 0.5)
                    dk0 = smp[smp <= q50 + 5.0 * p_stds[off]]; p_bgs[off] = float(np.mean(dk0)) if dk0.size else q50
                dk_h, s_d2 = np.zeros((fps, fs + 1), dtype=np.int64), np.zeros(fps)
                n_d, n_eq = np.zeros(fps, dtype=np.int64), np.zeros(fps, dtype=np.int64)
                prev_r, prev_d, prev_s = ([None] * fps for _ in range(3))
                sl_fl, sl_cn, sl_sz = ([[] for _ in range(fps)] for _ in range(3))
                sl_blk, sw_sp, sigs, fp_a, all_sz, all_ar, rps = {}, {}, [], [], [], [], []
                n_lf = n_fs = n_sat = 0
                for idx_s, s_id in enumerate(sw_ids):
                    base, bid, sw_l = phase + s_id * fps, idx_s // b_sz, []
                    do_fit, keep_cr = (idx_s % f_st == 0), (c_st == 1 or (idx_s % c_st) in (0, 1))
                    for off in range(fps):
                        f_idx = base + off; info, raw = map_raw_frame(f_idx, n_frames, sw), np.asarray(st[f_idx][1])
                        lin = lut[raw]; stp = float(grey_map_local_step(max(p_bgs[off], 0.0), gc, gl, full_scale=fs))
                        thr = p_bgs[off] + max(5.0 * max(p_stds[off], 0.5 * stp), 3.0 * stp, 0.008 * fs)
                        dk = _erode_dark(lin, thr)
                        if np.any(dk): dk_h[off] += np.bincount(raw[dk], minlength=fs + 1)
                        if prev_r[off] is not None and prev_s[off] == s_id - 1 and np.any(both := dk & prev_d[off]):
                            diff = lin[both] - lut[prev_r[off][both]]; s_d2[off] += float(np.dot(diff, diff))
                            n_d[off] += int(diff.size); n_eq[off] += int((raw[both] == prev_r[off][both]).sum())
                        prev_r[off], prev_d[off], prev_s[off] = raw, dk, s_id
                        act = info["active"]
                        sps, rp, sg, fa = _detect_frame_spots(
                            lin, p_bgs[off], thr, float(fs), p_stds[off], stp, do_fit and act,
                            law_fit=bool(shape_fits and act and keep_cr))
                        sl_fl[off].append(float(sum(x["flux"] for x in sps))); sl_cn[off].append(len(sps))
                        b_d = sl_blk.setdefault(bid, {}).setdefault(off, [])
                        for x in sps:
                            if x["size"] is not None:
                                sl_sz[off].append(x["size"])
                                if not x["sat"] and x["peak"] > 0.0: b_d.append((x["size"], math.log(x["peak"])))
                        if act:
                            n_lf += int(bool(sps)); n_fs += len(sps); n_sat += sum(1 for x in sps if x["sat"])
                            sigs.extend(sg); fp_a.extend(fa); rps.extend(rp)
                            all_sz.extend(x["size"] for x in sps if x["size"] is not None)
                            all_ar.extend(x["ar"] for x in sps if x["ar"] is not None)
                            if sps and keep_cr:
                                sw_l.append((off, 0.0 if math.isnan(info["z_sl"]) else float(info["z_sl"]), sps))
                    if keep_cr: sw_sp[s_id] = sw_l
            dark = _measure_dark_noise(dk_h, s_d2, n_d, n_eq, lut, gc, gl, fs, vals, prov)
            optics = _measure_optics(sw_sp, sigs, vals, sw, n_lf, n_fs, n_sat, fs, raw_hist, shape_fits=shape_fits)
    else:
        nc = min(nw, len(sw_ids)); q, r = divmod(len(sw_ids), nc)
        bounds = [(i * q + min(i, r), (i + 1) * q + min(i + 1, r)) for i in range(nc)]
        pool_ctx = nullcontext(_pool) if _pool is not None else worker_pool(nc)
        with pool_ctx as pool:
            raw_hist, n_px = np.zeros(fs + 1, dtype=np.int64), 0
            for h_p, n_p in pool.map(_hist_chunk, [(mp, sw_ids[a:b], phase, fps, fs) for a, b in bounds]):
                raw_hist += h_p; n_px += n_p
            gmap = _resolve_grey_map(raw_hist, bd, vals, prov, reference_camera_setup, sp)
            gc, gl = gmap["grey_codes"], gmap["grey_linear_levels"]
            lut = (invert_grey_map(np.arange(fs + 1), gc, gl, full_scale=float(fs))
                   if len(gl) >= 2 else np.arange(fs + 1, dtype=float))
            p_bgs, p_stds = pool.submit(_pilot_chunk, (mp, sw_ids[: min(3, len(sw_ids))], phase, fps, lut)).result()
            p2_tasks = [
                (mp, a, sw_ids[a:b], sw_ids[a - 1] if (a > 0 and sw_ids[a - 1] == sw_ids[a] - 1) else None,
                 sw, n_frames, phase, fps, fs, p_bgs, p_stds, gc, gl, lut, f_st, c_st, b_sz, shape_fits)
                for a, b in bounds]
            dk_h, s_d2 = np.zeros((fps, fs + 1), dtype=np.int64), np.zeros(fps)
            n_d, n_eq = np.zeros(fps, dtype=np.int64), np.zeros(fps, dtype=np.int64)
            sl_fl, sl_cn, sl_sz = ([[] for _ in range(fps)] for _ in range(3))
            sl_blk, sw_sp, sigs, fp_a, all_sz, all_ar, rps = {}, {}, [], [], [], [], []
            n_lf = n_fs = n_sat = 0
            for part in pool.map(_sweep_measure_chunk, p2_tasks):
                dk_h += part["dk_h"]; n_d += part["n_d"]; n_eq += part["n_eq"]
                for row_d2 in part["d2_rows"]: s_d2 += row_d2
                for off in range(fps):
                    sl_fl[off].extend(part["sl_fl"][off]); sl_cn[off].extend(part["sl_cn"][off])
                    sl_sz[off].extend(part["sl_sz"][off])
                for bid, od in part["sl_blk"].items():
                    dst = sl_blk.setdefault(bid, {})
                    for off, lst in od.items(): dst.setdefault(off, []).extend(lst)
                sw_sp.update(part["sw_sp"]); n_lf += part["n_lf"]; n_fs += part["n_fs"]; n_sat += part["n_sat"]
                sigs.extend(part["sigs"]); fp_a.extend(part["fp_a"]); all_sz.extend(part["all_sz"])
                all_ar.extend(part["all_ar"]); rps.extend(part["rps"])
            dark = _measure_dark_noise(dk_h, s_d2, n_d, n_eq, lut, gc, gl, fs, vals, prov)
            optics = _measure_optics(sw_sp, sigs, vals, sw, n_lf, n_fs, n_sat, fs, raw_hist,
                                     shape_fits=shape_fits, pool=pool, n_workers=nw)
            motion_p = _motion_from_tracks(tracks_path, vals, already_smoothed, _pool=pool, _n_workers=nw) if tracks_path is not None else None
    vis, aux = _measure_visual_review(raw_hist, sl_fl, sl_cn, sl_sz, sl_blk, fp_a, all_sz, all_ar, rps, fs)
    image = {**{k: gmap[k] for k in _GREY_KEYS}, "spot_shape": shape, "sheet_profile": prof,
             **{k: dark[k] for k in ("background_by_slice_counts", "read_noise_counts", "shot_noise")},
             **{k: optics[k] for k in _OPT_KEYS}, "class_spot_flux_counts": optics["class_spot_flux_counts"], **vis}
    image.update(optics.get("shape") or {})
    sources = {**gmap["sources"], **dark["sources"], **optics["sources"],
               "spot_shape": prov.get("optics.spot_shape") or "estimated",
               "sheet_profile": prov.get("optics.sheet_profile") or "estimated"}
    notes = {**gmap.get("notes", {}), **dark["notes"], **optics["notes"]}
    if bb := gmap.get("borrowed_map_basis"):
        for k in ("background_by_slice_counts", "read_noise_counts", "shot_noise", *_OPT_KEYS):
            if k != "sheet_fwhm_mm" or optics["sheet_fwhm_mm"] is not None:
                notes[k] = f"{notes[k]}; {bb}" if k in notes else bb
    af = str(man["source"]["files"][0]["sha256"]) if man["source"]["files"] else ""
    meta = {"units": dict(_UNITS), "n_pixels": n_px, **aux, "archive_sha256": af,
            "dark_temporal_var_counts2": dark["dark_temporal_var_counts2"],
            "dark_temporal_var_by_slice": dark["dark_temporal_var_by_slice"],
            "manifest_sha256": manifest_identity(man, mp), "manifest_n_frames": n_frames,
            "full_archive_n_sweeps": fn, "n_sweeps_measured": len(sw_ids), "stride": int(stride),
            "sweep_ids": [sw_ids[0], sw_ids[-1]], "is_clip": len(sw_ids) < fn or int(stride) != 1,
            "sources": sources, "notes": notes, "motion_status": "no tracks given",
            **optics.get("meta_extra", {}),
            **{k: gmap[k] for k in ("reference_setup_digest", "borrowed_map_basis") if k in gmap}}
    motion = None
    if tracks_path is not None:
        if nw > 1 and len(sw_ids) > 1:
            assert motion_p is not None
            motion, meta["motion"] = motion_p
        else:
            motion, meta["motion"] = _motion_from_tracks(tracks_path, vals, already_smoothed)
        meta["motion_status"] = "measured"
    return {"image": image, "motion": motion, "meta": meta}
