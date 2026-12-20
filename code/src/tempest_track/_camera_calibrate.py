"""Frame-only camera response calibration: bright shoulder, dark spatial/slice/FPN, local comb, optics refresh."""
from __future__ import annotations
import math, statistics
from pathlib import Path
from typing import Any
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.special import erfc
from tempest_track import measures as ms
from tempest_track._camera_response import CAMERA_RESPONSE_SPEC, apply_shoulder_inverse, build_forward_edges, build_local_comb_weights
from tempest_track.contracts import grey_map_local_step, invert_grey_map, map_raw_frame
from tempest_track.greymap import estimate_grey_map
from tempest_track.ingest import open_stack
_B, _NORM = CAMERA_RESPONSE_SPEC["bounds"], statistics.NormalDist()
_phi, _quad_A = (lambda z: 0.5 * erfc(-np.asarray(z, dtype=float) / math.sqrt(2.0))), (lambda x, y: np.column_stack([np.ones_like(x), x, x * x, y, y * y, x * y]))
def _bisect(lo: float, hi: float, n: int, pred) -> float:
    for _ in range(n): mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if pred(mid) else (lo, mid)
    return 0.5 * (lo + hi)
def _fit_kappa(hist: np.ndarray, codes: np.ndarray, levels: np.ndarray, fs: int) -> float:
    hf = hist.astype(float)
    if hf[fs] < float(_B["sat_min_top_pixels"]): return 0.0
    l0 = invert_grey_map(np.arange(fs + 1), codes.tolist(), levels.tolist(), full_scale=float(fs))
    def _ratio(lv: np.ndarray) -> float:
        lt, ed = float(lv[fs]), np.linspace(0.15 * float(lv[fs]), float(lv[fs - 1]), 14)
        pts = [(0.5 * (a + b), float(hf[m].sum()) / (b - a)) for a, b in zip(ed[:-1], ed[1:]) if int((m := (lv >= a) & (lv < b) & (np.arange(fs + 1) < fs)).sum()) >= 2 and hf[m].sum() > 0]
        if len(pts) < 3: return 0.0
        la, pa = np.asarray([p[0] for p in pts]), np.asarray([p[1] for p in pts]); mk = la >= 0.25 * lt; s = mk if int(mk.sum()) >= 3 else slice(None); slp, ic = np.polyfit(la[s], np.log(pa[s]), 1)
        return (math.exp(ic + slp * lt) / (-slp)) / max(float(hf[fs]), 1.0) if slp < -1e-6 else 0.0
    return 0.0 if _ratio(l0) <= 1.0 else _bisect(0.0, float(_B["kappa_max"]), 40, lambda m: _ratio((1.0 + m) * float(fs) * apply_shoulder_inverse(l0 / float(fs), m)) > 1.0)
def _fit_dark(dk: dict[str, Any], lut: np.ndarray, bw_lut: np.ndarray, ny: int, nx: int, fps: int, rn_fb: float) -> tuple[dict[str, Any], str]:
    dh, sd2, nd = dk["dark_hist_sl"], dk["sum_d2_sl"], dk["n_diff_sl"]; dh_tot = dh.sum(axis=0); n_tot = int(dh_tot.sum())
    fb = {"temporal_read_noise_counts": round(rn_fb, 6), "fpn_sigma_counts": 0.0, "dark_spatial_quad": [], "dark_slice_offsets": []}
    if n_tot < 100: return fb, "measures_fallback"
    med_lin = float(lut[int(np.searchsorted(np.cumsum(dh_tot) / n_tot, 0.5))])
    Y, X = np.meshgrid((np.arange(ny, dtype=float) + 0.5) / ny - 0.5, (np.arange(nx, dtype=float) + 0.5) / nx - 0.5, indexing="ij")
    if med_lin >= float(_B["unclipped_dark_min_median"]) and float(dh_tot[0]) / n_tot < float(_B["unclipped_max_zero_frac"]):
        qv = (bw_lut * bw_lut) / 12.0; v_sl = [max(0.5 * float(sd2[s]) / max(int(nd[s]), 1) - float(dh[s] @ qv) / max(int(dh[s].sum()), 1), 0.0) for s in range(fps) if int(nd[s]) > 0]; sig_t = math.sqrt(float(np.median(v_sl))) if v_sl else rn_fb
        cnt = dk["px_dk_cnt"]; ok = cnt >= 4
        if int(ok.sum()) < 24: return {**fb, "temporal_read_noise_counts": round(sig_t, 6)}, "unclipped_measures_fallback"
        m_px, w_px, A = dk["px_dk_sum"][ok] / cnt[ok], np.sqrt(cnt[ok].astype(float)), _quad_A(X[ok], Y[ok]); beta = np.linalg.lstsq(A * w_px[:, None], m_px * w_px, rcond=None)[0]
        var_fpn = max(float(np.mean((m_px - A @ beta) ** 2)) - (sig_t * sig_t) * float(np.mean(1.0 / cnt[ok])), 0.0); sl_m = np.array([float(dk["dk_sl_sum"][s] / max(int(dk["dk_sl_cnt"][s]), 1)) for s in range(fps)])
        return {"temporal_read_noise_counts": round(sig_t, 6), "fpn_sigma_counts": round(math.sqrt(var_fpn), 6), "dark_spatial_quad": [round(float(v), 6) for v in beta], "dark_slice_offsets": [round(float(v), 6) for v in (sl_m - float(np.median(sl_m)))]}, "unclipped_direct"
    p_sl = np.array([float(dh[s, 1:].sum()) / max(int(dh[s].sum()), 1) for s in range(fps)]); p_med = float(np.median(p_sl))
    if float(dh_tot[1:].sum()) / n_tot < float(_B["dark_min_pos_rate"]) or p_med < float(_B["dark_min_pos_rate"]): return fb, "inactive_low_rate"
    if p_med > 0.45: return fb, "partial_clip_measures_fallback"
    occ = np.flatnonzero(dh_tot > 0); c1 = int(occ[occ > 0][0]) if np.any(occ > 0) else 1; edge0 = 0.5 * (float(lut[0]) + float(lut[c1])); sig_tot = edge0 / max(_NORM.inv_cdf(1.0 - p_med), 0.2)
    re_e, ce_e = np.linspace(0, ny, 5, dtype=int), np.linspace(0, nx, 7, dtype=int)
    rows = [(0.5 * (ce_e[j] + ce_e[j + 1]) / nx - 0.5, 0.5 * (re_e[i] + re_e[i + 1]) / ny - 0.5, edge0 - _NORM.inv_cdf(1.0 - min(max((p_ij + 0.5) / max(c_ij + 1.0, 1.0), 1e-6), 0.45)) * sig_tot, math.sqrt(max(p_ij, 1.0))) for i in range(4) for j in range(6) for c_ij, p_ij in [(int(dk["px_dk_cnt"][re_e[i]:re_e[i+1], ce_e[j]:ce_e[j+1]].sum()), int(dk["px_dk_pos"][re_e[i]:re_e[i+1], ce_e[j]:ce_e[j+1]].sum()))]]
    xa, ya, da, wa = (np.asarray([r[k] for r in rows]) for k in range(4)); beta = np.linalg.lstsq(_quad_A(xa, ya) * wa[:, None], da * wa, rcond=None)[0]; d_raw = beta[1] * X + beta[2] * X * X + beta[3] * Y + beta[4] * Y * Y + beta[5] * X * Y
    jensen = lambda fld, pt: _bisect(-8.0 * sig_tot, 8.0 * sig_tot, 44, lambda m: float(np.mean(_phi((fld + m - edge0) / sig_tot))) < pt)
    shift0 = jensen(d_raw, p_med); d_field = d_raw + shift0; s_sl = [jensen(d_field, min(max(float(p_sl[s]), 1e-6), 0.45)) for s in range(fps)]
    vdp = np.array([0.5 * float(sd2[s]) / max(int(nd[s]), 1) for s in range(fps)]); vm = np.array([float(np.sum((w := dh[s] / max(int(dh[s].sum()), 1)) * (lut - float(w @ lut)) ** 2)) for s in range(fps)])
    rat_med = float(np.median(np.clip(vdp / np.maximum(vm, 1e-12), 0.0, 1.0))); gh_x, gh_w = np.polynomial.hermite.hermgauss(21); gh_z, gh_p, d_sub = gh_x * math.sqrt(2.0), gh_w / math.sqrt(math.pi), d_field[::4, ::4].ravel()
    def _rat(rho: float) -> float:
        st = sig_tot / math.sqrt(1.0 + rho * rho); px = _phi((d_sub[:, None] + rho * st * gh_z[None, :] - edge0) / st); ep, ep2 = float(np.mean(px @ gh_p)), float(np.mean((px * px) @ gh_p)); return max(ep - ep2, 0.0) / max(ep * (1.0 - ep), 1e-12)
    rho_opt = 0.0 if _rat(0.0) <= rat_med else _bisect(0.0, 5.0, 32, lambda m: _rat(m) > rat_med); sig_t = sig_tot / math.sqrt(1.0 + rho_opt * rho_opt)
    return {"temporal_read_noise_counts": round(sig_t, 6), "fpn_sigma_counts": round(rho_opt * sig_t, 6), "dark_spatial_quad": [round(float(v), 6) for v in (shift0, *beta[1:])], "dark_slice_offsets": [round(float(v), 6) for v in s_sl]}, "clipped_tail"
def _wing_iv(pairs: list[tuple[float, float]]) -> list[float] | None:
    if len(pairs) < 20: return None
    arr = np.asarray(pairs, dtype=float); qs = np.quantile(arr[:, 0], np.linspace(0.0, 1.0, 5))
    vs = [0.5 * float(np.mean(arr[m, 1] ** 2)) / max(float(np.mean(arr[m, 0])), 1e-6) for a, b in zip(qs[:-1], qs[1:]) if int((m := (arr[:, 0] >= a) & (arr[:, 0] <= b)).sum()) >= 5]
    return [round(min(vs), 3), round(max(vs), 3)] if vs else None
def fit_camera_response(manifest_path: Path, vals: dict[str, Any], prov: dict[str, str], msha: str, *, sweep_range: tuple[int, int] | None = None, class_stats: tuple[float, float] = (1.0, 0.0)):
    cam, sw, opt = vals["camera"], vals["sweep"], vals["optics"]
    bd, fs, ny, nx, fps, phase = int(cam["bit_depth"]), (1 << int(cam["bit_depth"])) - 1, int(cam["height_px"]), int(cam["width_px"]), int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"])
    gc_in, gl_in = cam.get("grey_codes") or [], cam.get("grey_linear_levels") or []; given_map = prov.get("camera.grey_linear_levels") == "given" and bool(gl_in)
    lut_in = invert_grey_map(np.arange(fs + 1), gc_in, gl_in, full_scale=float(fs)) if gl_in else np.arange(fs + 1, dtype=float)
    bg_sl, rn_in = [float(v) for v in (opt.get("background_by_slice_counts") or [0.0] * fps)], float(opt["read_noise_counts"])
    gn_in, sn_in = (1.0 if opt.get("gain_counts_per_e") in (None, "") else float(opt["gain_counts_per_e"])), bool(opt.get("shot_noise", True))
    stps = [float(grey_map_local_step(max(bg_sl[k], 0.0), gc_in, gl_in, full_scale=float(fs))) if gl_in else 1.0 for k in range(fps)]
    thrs = [bg_sl[k] + max(5.0 * max(math.sqrt((gn_in * max(bg_sl[k], 0.0) if sn_in else 0.0) + rn_in ** 2 + stps[k] ** 2 / 12.0), 0.5 * stps[k]), 3.0 * stps[k], 0.008 * fs) for k in range(fps)]
    hist, dark_hist_sl = np.zeros(fs + 1, dtype=np.int64), np.zeros((fps, fs + 1), dtype=np.int64)
    px_cnt, px_pos, px_sum = np.zeros((ny, nx), dtype=np.int32), np.zeros((ny, nx), dtype=np.int32), np.zeros((ny, nx), dtype=np.float64)
    sd2_in, nd_in, sym_x, sym_y, prev_lin, prev_dk = np.zeros(fps, dtype=np.float64), np.zeros(fps, dtype=np.int64), [], [], [None] * fps, [None] * fps
    with open_stack(manifest_path) as st:
        nf = len(st); n_sw_tot = max((nf - phase) // fps, 0)
        if sweep_range is not None and (sweep_range[0] < 0 or sweep_range[1] <= sweep_range[0] or sweep_range[1] > n_sw_tot): raise ValueError(f"REFUSED: unavailable: --sweep-range {sweep_range[0]}:{sweep_range[1]} out of bounds for 0..{n_sw_tot}\nNext: pass 0:{n_sw_tot}.")
        s0, s1 = (0, n_sw_tot) if sweep_range is None else sweep_range
        if s1 <= s0: raise ValueError("REFUSED: unavailable: empty sweep range\nNext: check manifest length and phase_offset_frames.")
        sw_list = list(range(s0, s1, max(1, (s1 - s0) // int(_B["max_sweeps_sample"])))); n_blk = min(8, max(len(sw_list) // 4, 1)); blk_hists = [np.zeros(fs + 1, dtype=np.int64) for _ in range(n_blk)]
        for idx_s, sw_i in enumerate(sw_list):
            bi = min((idx_s * n_blk) // max(len(sw_list), 1), n_blk - 1)
            for off in range(fps):
                fi = phase + sw_i * fps + off; raw = np.asarray(st[fi][1]); bc = np.bincount(raw.ravel(), minlength=fs + 1); hist += bc; blk_hists[bi] += bc; lin = lut_in[raw]; dk = ms._erode_dark(lin, thrs[off])
                if np.any(dk):
                    dark_hist_sl[off] += np.bincount(raw[dk], minlength=fs + 1); px_cnt[dk] += 1; px_pos[dk & (raw > 0)] += 1; px_sum[dk] += lin[dk]
                    if prev_lin[off] is not None and prev_dk[off] is not None and np.any(both := dk & prev_dk[off]): d = lin[both] - prev_lin[off][both]; sd2_in[off] += float(np.sum(d * d)); nd_in[off] += int(both.sum())
                prev_lin[off], prev_dk[off] = lin, dk
                if map_raw_frame(fi, nf, sw)["active"] and len(sym_x) < int(_B["max_wing_pairs"]):
                    for y, x in zip(*np.where((lin == maximum_filter(lin, size=5)) & (lin >= max(thrs[off], 5.0)))):
                        if 3 <= y < ny - 3 and 3 <= x < nx - 3 and int(raw[y, x]) < fs:
                            p3 = lin[y-1:y+2, x-1:x+2]; s3 = float(p3.sum())
                            if s3 > float(_B["wing_min_sum"]) and abs((p3[:, 2].sum() - p3[:, 0].sum()) / s3) < float(_B["wing_sym_tol"]) and abs((p3[2, :].sum() - p3[0, :].sum()) / s3) < float(_B["wing_sym_tol"]):
                                for (a, b), dst in (((p3[1, 0], p3[1, 2]), sym_x), ((p3[0, 1], p3[2, 1]), sym_y)):
                                    if (m := 0.5 * (float(a) + float(b))) >= 3.0: dst.append((m, float(a) - float(b)))
    if given_map: codes_arr, gl_new_list, rule_new, kappa, codes_old, gl_old = np.asarray(gc_in, dtype=np.int64), list(gl_in), str(cam["grey_map_rule"]), 0.0, np.asarray(gc_in, dtype=np.int64), np.asarray(gl_in, dtype=float)
    else:
        hist_s1 = np.zeros(fs + 1, dtype=np.int64)
        for c, n in zip(gc_in, cam.get("grey_code_counts") or []): hist_s1[int(c)] = int(n)
        hist_fit = hist_s1 if int(hist_s1.sum()) >= int(hist.sum()) else hist; gm = estimate_grey_map(hist_fit, bd); c_d = gm["c_dense"]
        codes_old, gl_old = (np.asarray(gm["grey_codes"], dtype=np.int64), np.asarray(gm["grey_linear_levels"], dtype=float)) if gm["grey_linear_levels"] else (np.arange(fs + 1, dtype=np.int64), np.arange(fs + 1, dtype=float))
        kappa = _fit_kappa(hist_fit, codes_old, gl_old, fs)
        if kappa > 1e-6:
            gl_n = float(fs) * apply_shoulder_inverse(gl_old / float(fs), kappa); gl_n[0], gl_n[-1] = 0.0, float(fs)
            codes_arr, gl_new_list, rule_new = codes_old, [round(float(v), 6) for v in gl_n.tolist()], (f"camera_response(c_dense={c_d},top={fs})" if c_d is not None else f"camera_response(top={fs})")
        else: codes_arr, gl_new_list, rule_new = np.asarray(gm["grey_codes"], dtype=np.int64), [round(float(v), 6) for v in gm["grey_linear_levels"]], str(gm["grey_map_rule"])
    lut_new = invert_grey_map(np.arange(fs + 1), codes_arr.tolist(), gl_new_list, full_scale=float(fs)) if gl_new_list else np.arange(fs + 1, dtype=float)
    vals_ref = {k: (dict(v) if isinstance(v, dict) else v) for k, v in vals.items()}
    vals_ref["camera"].update(grey_codes=codes_arr.tolist(), grey_code_counts=[int(hist[c]) for c in codes_arr], grey_linear_levels=gl_new_list, grey_map_rule=rule_new)
    ref_rec = ms.measure_image_and_motion(manifest_path, vals_ref, sweep_range=(s0, s1)); img_ref = ref_rec["image"]
    if (given_map or gl_new_list) and sum(img_ref["grey_code_counts"]) < int(ref_rec["meta"]["n_pixels"]): raise ValueError(f"REFUSED: unavailable: {int(ref_rec['meta']['n_pixels']) - sum(img_ref['grey_code_counts'])} pixel(s) outside camera.grey_codes\nNext: cover every observed code or rerun calibrate --camera-only on the same window.")
    if not gl_new_list: codes_arr, counts_new = np.asarray(img_ref["grey_codes"], dtype=np.int64), [int(c) for c in img_ref["grey_code_counts"]]
    else: counts_new = [int(c) for c in img_ref["grey_code_counts"]]
    n_full = np.zeros(fs + 1, dtype=float); n_full[codes_arr] = counts_new
    c_lat, n_lat = (codes_arr, np.asarray(counts_new, dtype=float)) if gl_new_list else (np.arange(fs + 1, dtype=np.int64), n_full)
    w_comb, st_i, en_obs = build_local_comb_weights(c_lat, n_lat, fs); dh_tot = dark_hist_sl.sum(axis=0)
    devs = [(abs(float(w_comb[i]) - 1.0), abs(n_lat[i] - (ec := n_lat[i] / max(float(w_comb[i]), 1e-6))) / math.sqrt(max(ec, 1.0))) for i in range(st_i, en_obs) if n_lat[i] >= int(_B["comb_min_count"]) and dh_tot[int(c_lat[i])] <= 0.5 * max(int(hist[int(c_lat[i])]), 1)]
    comb_on = bool(devs and max(d[0] for d in devs) > float(_B["comb_min_dev"]) and max(d[1] for d in devs) > float(_B["comb_min_se"]))
    sd2_n, nd_n, px_sum_n = sd2_in, nd_in, px_sum
    if not np.allclose(lut_new, lut_in, atol=1e-9, rtol=0.0):
        sd2_n, nd_n, px_sum_n, p_l, p_d = np.zeros(fps, dtype=np.float64), np.zeros(fps, dtype=np.int64), np.zeros((ny, nx), dtype=np.float64), [None] * fps, [None] * fps
        with open_stack(manifest_path) as st:
            for sw_i in sw_list:
                for off in range(fps):
                    raw = np.asarray(st[phase + sw_i * fps + off][1]); ln = lut_new[raw]; dk = ms._erode_dark(lut_in[raw], thrs[off])
                    if np.any(dk):
                        px_sum_n[dk] += ln[dk]
                        if p_l[off] is not None and p_d[off] is not None and np.any(both := dk & p_d[off]): d = ln[both] - p_l[off][both]; sd2_n[off] += float(np.sum(d * d)); nd_n[off] += int(both.sum())
                    p_l[off], p_d[off] = ln, dk
    dk_pkg = {"dark_hist_sl": dark_hist_sl, "sum_d2_sl": sd2_n, "n_diff_sl": nd_n, "px_dk_cnt": px_cnt, "px_dk_pos": px_pos, "px_dk_sum": px_sum_n, "dk_sl_sum": dark_hist_sl.astype(float) @ lut_new, "dk_sl_cnt": dark_hist_sl.sum(axis=1)}
    bw_lut = np.ones(fs + 1, dtype=float); bw_lut[c_lat] = build_forward_edges(c_lat, np.asarray(gl_new_list, dtype=float) if gl_new_list else np.arange(fs + 1, dtype=float), w_comb if comb_on else None, float(fs), st_i, en_obs)[1]
    dk_p, dark_mode = _fit_dark(dk_pkg, lut_new, bw_lut, ny, nx, fps, float(img_ref["read_noise_counts"]))
    resp = {"comb_bin_edges": "full" if comb_on else "off", "shot_noise_model": "gamma", **dk_p}
    g_src = str(prov.get("optics.gain_counts_per_e") or "estimated"); g_rescaled = g_src in ("given", "measured") and kappa > 1e-6; g_new = gn_in / (1.0 + kappa) if g_rescaled else gn_in
    wx, wy = _wing_iv(sym_x), _wing_iv(sym_y); g_rb, v_rb = class_stats
    nt = f"calibrate --camera-response (kappa={kappa:.4f}, comb={resp['comb_bin_edges']}, dark={dark_mode}, sweeps={s0}:{s1})"; top_cnt = int(n_full[fs]); sat_ok = top_cnt >= int(_B["sat_min_top_pixels"])
    cam_w = {"grey_code_counts": (counts_new, "measured", nt), "response_params": (resp, "fitted", nt), **({} if given_map else {"grey_codes": (codes_arr.tolist(), "measured", nt), "grey_linear_levels": (gl_new_list, "estimated", nt), "grey_map_rule": (rule_new, "estimated", nt)})}
    opt_w = {**{k: (float(img_ref[k]), "measured", nt) for k in ("spot_sigma_px", "read_noise_counts", "spots_per_lit_frame", "saturated_fraction")}, "background_by_slice_counts": (list(img_ref["background_by_slice_counts"]), "measured", nt),
             "spot_flux_counts": (float(img_ref["spot_flux_counts"]) / g_rb, "estimated" if abs(g_rb - 1.0) > 1e-9 else "measured", nt), "brightness_sd": (math.sqrt(max(float(img_ref["brightness_sd"]) ** 2 - v_rb, 0.0)), "estimated" if v_rb > 1e-12 else "measured", nt),
             **({} if prov.get("optics.shot_noise") == "given" else {"shot_noise": (True, "assumed", "active spot shot noise (photon-transfer curve decides)")}),
             **({} if (g_src == "given" and not g_rescaled) else {"gain_counts_per_e": (round(g_new, 6) if g_rescaled else gn_in, g_src, f"{'rescaled confirmed gain' if g_rescaled else 'unconfirmed gain (photon-transfer curve decides)'}; wing var/mean x={wx} y={wy}")}),
             "saturation_level": (float(fs), "measured" if sat_ok else "estimated", f"pile-up confirmed ({top_cnt} px at {fs})" if sat_ok else "no saturation pile-up observed; unconfirmed")}
    blk_k = [_fit_kappa(bh, codes_old, gl_old, fs) for bh in blk_hists] if not given_map else [0.0]
    rec = {"manifest_sha256": msha, "sweep_range": [s0, s1], "sweeps_sampled": len(sw_list), "kappa": round(kappa, 5), "kappa_block_sd": round(float(np.std(blk_k, ddof=1)) if len(blk_k) > 1 else 0.0, 5), "comb_bin_edges": resp["comb_bin_edges"], "comb_max_dev": round(max((d[0] for d in devs), default=0.0), 4), "comb_max_se": round(max((d[1] for d in devs), default=0.0), 2), "dark_mode": dark_mode, "temporal_read_noise_counts": resp["temporal_read_noise_counts"], "fpn_sigma_counts": resp["fpn_sigma_counts"], "gain_counts_per_e": (round(g_new, 6) if g_rescaled else gn_in), "gain_source": g_src, "wing_var_to_mean_x": wx, "wing_var_to_mean_y": wy, "saturation_confirmed": sat_ok, "top_code_pixels": top_cnt, "cutoffs": dict(_B)}
    return cam_w, opt_w, resp, rec
