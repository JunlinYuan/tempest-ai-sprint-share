"""Intra-sweep spot grouping and depth/lit-time estimation (`positions.npz`)."""
from __future__ import annotations

import argparse, json, math, zipfile
from pathlib import Path; from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar
from tempest_track._sheet_model import (SheetModel, parse_sheet_model, sheet_model_weight,
                                         sheet_model_weight_uncentered_array)
from tempest_track._workers import map_pool, resolve_workers
from tempest_track.contracts import (grey_map_local_step, load_setup, load_tracker_settings, map_raw_frame,
                                     rebase_manifest_path, tracker_settings_path, validate_format)
from tempest_track.render import FWHM_TO_SIGMA, sheet_exponents, sheet_exposure_weight

DEPTH_REQUIRED = frozenset({
    "camera.bit_depth", "camera.pixel_scale_mm", "camera.frame_rate_hz", "camera.exposure_us",
    "camera.origin_m", "camera.axis_signs", "camera.grey_codes", "camera.grey_code_counts",
    "camera.grey_linear_levels", "camera.grey_map_rule", "sweep.frames_per_sweep", "sweep.sweep_pattern",
    "sweep.sweep_direction", "sweep.phase_offset_frames", "sweep.forward_slice_indices",
    "sweep.turn_slice_indices", "optics.spot_sigma_px", "optics.background_by_slice_counts",
    "optics.read_noise_counts", "optics.shot_noise", "optics.gain_counts_per_e",
    "particles.typical_speed_m_s", "benchmark.planar_only",
})
POS_UNITS = {"t_s": "s", "x_px": "px", "y_px": "px", "z_sl": "sl", "brightness": "counts"}
_SPOT_KEYS = ("frame", "t_s", "x_px", "y_px", "brightness", "peak", "size_px", "saturated")
_COLS = (("sweep", np.int64), ("t_s", np.float64), ("x_px", np.float64), ("y_px", np.float64),
         ("z_sl", np.float64), ("brightness", np.float64), ("n_slices", np.int64))
def _chk(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def preview_outputs(args: argparse.Namespace) -> str: return str(Path(args.out) / "positions.npz")
def _px_m(cam: dict[str, Any]) -> np.ndarray:
    px = cam["pixel_scale_mm"]
    return np.asarray(px if isinstance(px, (list, tuple)) else (px, px), float) * 1e-3
def sheet_halves_sl(vals: dict[str, Any]) -> tuple[float, float] | None:
    """(sigma of the sheet half towards higher slice index, sigma of the other half) in slices, from the optional
    optics.sheet_fwhm_up_mm and sheet_fwhm_down_mm (the renderer's split sheet, measured by calibrate --shape-fits);
    None when they are absent: the depth fit then uses the symmetric sheet of optics.sheet_fwhm_mm."""
    up, dn = (vals["optics"].get(k) for k in ("sheet_fwhm_up_mm", "sheet_fwhm_down_mm"))
    if up in (None, "") or dn in (None, ""): return None
    dz = float(vals["sweep"]["slice_spacing_mm"])
    return float(up) / dz * FWHM_TO_SIGMA, float(dn) / dz * FWHM_TO_SIGMA
def depth_sheet_vals(vals: dict[str, Any], trk_depth: dict[str, Any] | None) -> dict[str, Any]:
    """The setup values the depth fit uses: with tracker [depth] symmetric_sheet true, without the setup's split sheet
    and exponents (optics.sheet_fwhm_up_mm, sheet_fwhm_down_mm, sheet_exponents), so the fit uses the symmetric sheet of
    optics.sheet_fwhm_mm; the renderer reads only the setup and keeps them. Otherwise vals unchanged."""
    if not (trk_depth or {}).get("symmetric_sheet"): return vals
    drop = ("sheet_fwhm_up_mm", "sheet_fwhm_down_mm", "sheet_exponents")
    return {**vals, "optics": {k: v for k, v in vals["optics"].items() if k not in drop}}
def _sheet_model_for(vals: dict[str, Any], planar: bool, n_fwd: int) -> SheetModel | None:
    if vals["optics"].get("sheet_params") in (None, "", {}):
        return None
    _chk(not planar, "optics.sheet_params needs 3D depth: set benchmark.planar_only = false and sweep.slice_spacing_mm")
    return parse_sheet_model(vals["optics"], float(vals["sweep"]["slice_spacing_mm"]), n_fwd)

def _validate_inputs(spots: dict[str, np.ndarray], spots_meta: dict[str, Any], vals: dict[str, Any],
                     ) -> tuple[bool, float | None, str | None, float, float]:
    cam, sw, opt = vals["camera"], vals["sweep"], vals["optics"]
    planar, fps = bool(vals["benchmark"]["planar_only"]), int(sw["frames_per_sweep"])
    fwd, turn = [int(i) for i in sw["forward_slice_indices"]], [int(i) for i in sw["turn_slice_indices"]]
    _chk(bool(fwd) and len(set(fwd)) == len(fwd) and all(0 <= i < fps for i in fwd)
         and not (set(fwd) & set(turn)), "invalid sweep.forward_slice_indices")
    bg = opt["background_by_slice_counts"]
    _chk(bool(bg) and len(bg) == fps and all(math.isfinite(float(v)) for v in bg),
         f"background_by_slice_counts must have {fps} finite values")
    dz, fwhm, prof = sw.get("slice_spacing_mm"), opt.get("sheet_fwhm_mm"), opt.get("sheet_profile")
    has_w = (not planar) or (dz is not None and fwhm is not None)
    _chk(not has_w or (dz is not None and float(dz) > 0 and fwhm is not None and float(fwhm) > 0
         and prof in ("gaussian", "tophat")), "valid slice_spacing_mm, sheet_fwhm_mm, sheet_profile")
    halves = [opt.get(k) not in (None, "") for k in ("sheet_fwhm_up_mm", "sheet_fwhm_down_mm")]
    _chk(halves[0] == halves[1] and (not halves[0] or (not planar and prof == "gaussian")),
         "optics.sheet_fwhm_up_mm and sheet_fwhm_down_mm go together, with depth and a gaussian sheet")
    fs = float((1 << int(cam["bit_depth"])) - 1)
    grey_map_local_step(0.0, cam["grey_codes"], cam["grey_linear_levels"], full_scale=fs)
    _chk(len({len(np.asarray(spots[k])) for k in _SPOT_KEYS}) == 1, "spots arrays length mismatch")
    nf, fr = int(spots_meta["n_frames"]), np.asarray(spots["frame"])
    _chk(not fr.size or (0 <= int(np.min(fr)) and int(np.max(fr)) < nf), f"frame outside [0, {nf - 1}]")
    for k in ("t_s", "x_px", "y_px", "brightness", "peak", "size_px"):
        a = np.asarray(spots[k], float); a = a[~np.isnan(a)] if k == "size_px" else a  # NaN: not measured
        _chk(not a.size or (bool(np.all(np.isfinite(a))) and (k[0] in "txy" or float(np.min(a)) >= 0)),
             f"spots.{k} contains invalid values")
    duty = 0.0 if len(fwd) <= 1 else float(cam["exposure_us"]) * 1e-6 * float(cam["frame_rate_hz"])
    return planar, (float(fwhm) / float(dz) if has_w else None), (prof if has_w else None), duty, fs
def _spot_variances(idxs: np.ndarray, sls: np.ndarray, spots: dict[str, np.ndarray],
                    vals: dict[str, Any], fs: float) -> tuple[np.ndarray, np.ndarray]:
    cam, opt = vals["camera"], vals["optics"]
    gc, gl = cam["grey_codes"], cam["grey_linear_levels"]
    g_sh = float(opt["gain_counts_per_e"]) * float(bool(opt["shot_noise"]))
    bg = np.maximum(np.asarray(opt["background_by_slice_counts"], float)[sls], 0.0)
    b = np.maximum(np.asarray(spots["brightness"][idxs], float), 0.0)
    sig = np.fmax(np.asarray(spots["size_px"][idxs], float), float(opt["spot_sigma_px"]))  # NaN -> setup size
    n_eff, s_bg = 4.0 * math.pi * sig * sig, grey_map_local_step(bg, gc, gl, full_scale=fs)
    s_pk = grey_map_local_step(bg + np.maximum(spots["peak"][idxs].astype(float), 0.0), gc, gl, full_scale=fs)
    v_pix = g_sh * bg + float(opt["read_noise_counts"]) ** 2 + (s_bg * s_bg) / 12.0
    v_pk, bp = np.maximum(0.0, (s_pk * s_pk - s_bg * s_bg) / 12.0), np.maximum(b, 1e-6)
    return (np.maximum(g_sh * b + n_eff * v_pix + v_pk, 1e-6),
            np.maximum((sig * sig) * (g_sh * bp + 2.0 * n_eff * v_pix + v_pk) / (bp * bp), 1e-12))
def group_active_spots(spots: dict[str, np.ndarray], n_frames: int, sweep_cfg: dict[str, Any],
                       ) -> tuple[dict[int, dict[int, list[int]]], dict[int, tuple[int, float, int]]]:
    """Map spots to active forward slices per sweep and verify monotonic slice timestamps."""
    rk_of = {int(sl): r for r, sl in enumerate(sweep_cfg["forward_slice_indices"])}
    ts, fc, by_sw, info_i = np.asarray(spots["t_s"], float), {}, {}, {}
    for i, f in enumerate(np.asarray(spots["frame"], np.int64).tolist()):
        if (inf := fc.setdefault(f, map_raw_frame(f, n_frames, sweep_cfg)))["active"]:
            sw_i, sl_i = int(inf["sweep"]), int(inf["slice_idx"])
            by_sw.setdefault(sw_i, {}).setdefault(rk_of[sl_i], []).append(i)
            info_i[i] = (rk_of[sl_i], float(inf["z_sl"]), sl_i)
    prev: float | None = None
    for sw_i in sorted(by_sw):
        for rk in sorted(by_sw[sw_i]):
            t_r = ts[by_sw[sw_i][rk]]
            _chk(float(np.ptp(t_r)) <= 1e-9 and (prev is None or float(t_r[0]) > prev),
                 f"sweep {sw_i} has inconsistent or non-monotonic slice timestamps")
            prev = float(t_r[0])
    return by_sw, info_i
def _split_valley(ch: list[int], spots: dict[str, np.ndarray], info_i: dict[int, tuple[int, float, int]],
                  vb: np.ndarray, fwhm_sl: float | None) -> list[np.ndarray]:
    idxs = np.asarray(ch, np.int64)
    if len(ch) < 5:
        return [idxs]
    rks = np.asarray([info_i[i][0] for i in ch], float)
    bs, sats = np.asarray(spots["brightness"][idxs], float), np.asarray(spots["saturated"][idxs], bool)
    sep, best = max(2.0, float(fwhm_sl) if fwhm_sl else 2.0), (1.0, -1, 0, 0)
    for k in range(2, len(ch) - 2):
        if not sats[k]:
            il, ir = int(np.argmax(bs[:k])), k + 1 + int(np.argmax(bs[k + 1:]))
            pm = min(float(bs[il]), float(bs[ir]))
            if (pm > 0 and (rks[ir] - rks[il]) >= sep and (rat := float(bs[k]) / pm) < min(0.35, best[0])
                    and (pm - float(bs[k])) > 4.0 * math.sqrt(float(vb[ch[k]]))):
                best = (rat, k, il, ir)
    if best[1] < 0:
        return [idxs]
    cut = best[1] + int(abs(rks[best[1]] - rks[best[2]]) <= abs(rks[best[1]] - rks[best[3]]))
    return _split_valley(ch[:cut], spots, info_i, vb, fwhm_sl) + _split_valley(
        ch[cut:], spots, info_i, vb, fwhm_sl)


def _sweep_drift_xy(chains: list[list[int]], info_i: dict[int, tuple[int, float, int]], xy: np.ndarray) -> np.ndarray:
    by_ch = [[xy[b] - xy[a] for a, b in zip(ch, ch[1:]) if info_i[b][0] - info_i[a][0] == 1] for ch in chains]
    steps = [s for ch_s in by_ch for s in ch_s]
    return np.median(np.asarray(steps, float), axis=0) if sum(bool(c) for c in by_ch) >= 3 and len(steps) >= 6 else np.zeros(2, float)


def _drop_wing_duplicates(chains: list[list[int]], spots: dict[str, np.ndarray], info_i: dict[int, tuple[int, float, int]],
                          vals: dict[str, Any], vb: np.ndarray, xy: np.ndarray, lim: float, n_max: int,
                          fwhm_sl: float | None, prof: str | None, duty: float, n_fwd: int,
                          sm: SheetModel | None = None) -> list[list[int]]:
    opt, scs = vals["optics"], vals.get("particles", {}).get("size_classes") or []
    rel = [float(c.get("relative_brightness", 1.0)) for c in scs]
    r_min = (min(rel) / max(rel)) if rel and max(rel) > 0 else 1.0
    sd_b, sd_c_raw = float(opt.get("brightness_sd") or 0.0), opt.get("brightness_crossing_sd") or ()
    sd_c = max((float(x) for x in sd_c_raw), default=0.0) if isinstance(sd_c_raw, (list, tuple)) else float(sd_c_raw)
    sd2, sig_xy, bs, sats, sz = 2.0 * (sd_b * sd_b + sd_c * sd_c), float(opt["spot_sigma_px"]), np.asarray(spots["brightness"], float), np.asarray(spots["saturated"], bool), np.asarray(spots["size_px"], float)
    maps, h_fit, halves, betas, sig_z, hd, keep = [{info_i[i][0]: i for i in ch} for ch in chains], {}, sheet_halves_sl(vals), sheet_exponents(opt), (fwhm_sl * FWHM_TO_SIGMA if fwhm_sl else 1.0), 0.5 * duty, [True] * len(chains)
    def _host_b(h: int, hj: int) -> float:
        bh = float(bs[hj])
        if not sats[hj] or fwhm_sl is None or prof is None: return bh
        if h not in h_fit:
            idx = np.asarray(chains[h], np.int64)
            h_fit[h] = (_profile_fit(np.asarray([info_i[int(i)][1] for i in idx], float), bs[idx], sats[idx], vb[idx], fwhm_sl, prof, duty, n_fwd, halves, betas, sm) if int(np.sum(~sats[idx])) >= 2 else None)
        if (fit := h_fit[h]) is None: return bh
        zc = float(info_i[hj][1])
        w = (sheet_model_weight(fit[0], fit[0], zc - hd, zc + hd, sm) if sm is not None
             else sheet_exposure_weight(fit[0], fit[0], zc - hd, zc + hd, sig_z, fwhm_sl, prof, sigma_up=(halves[0] if halves else None), sigma_down=(halves[1] if halves else None), betas=betas))
        return max(bh, fit[1] * w)
    for c, ch in enumerate(chains):
        if not (1 <= len(ch) <= n_max) or bool(np.any(sats[ch])): continue
        if len(ch) >= 3 and any(float(bs[ch[k]]) > float(bs[ch[k - 1]]) + 2.0 * math.sqrt(float(vb[ch[k]] + vb[ch[k - 1]]))
                                and float(bs[ch[k]]) > float(bs[ch[k + 1]]) + 2.0 * math.sqrt(float(vb[ch[k]] + vb[ch[k + 1]]))
                                for k in range(1, len(ch) - 1)):
            continue
        cm = maps[c]
        if any(h != c and len(chains[h]) > len(ch) and set(cm).issubset(hm) and all(
                float(np.hypot(*(xy[ci] - xy[hm[r]]))) < max(lim, 4.5 * max(sig_xy, float(sz[hm[r]]) if math.isfinite(float(sz[hm[r]])) else sig_xy))
                and (bh := _host_b(h, hm[r])) > 0 and (float(bs[ci]) <= 0 or math.log(float(bs[ci])) < math.log(bh) + math.log(r_min) - 3.0 * math.sqrt(sd2 + float(vb[ci]) / (float(bs[ci]) ** 2) + float(vb[hm[r]]) / (bh * bh)))
                for r, ci in cm.items()) for h, hm in enumerate(maps)):
            keep[c] = False
    return [ch for ch, k in zip(chains, keep) if k]
def _join_axial_tails(chains: list[list[int]], info_i: dict[int, tuple[int, float, int]], xy: np.ndarray, bs: np.ndarray,
                      sats: np.ndarray, vb: np.ndarray, lim: float, n_max: int, fwhm_sl: float | None, sig_xy: float,
                      *, sat_tail: bool = True) -> list[list[int]]:
    rk, chains, apart, tgap, plim = (lambda i: info_i[i][0]), [list(ch) for ch in chains], set(), (max(2, int(math.ceil(1.6 * fwhm_sl))) if fwhm_sl else 2), min(lim, 2.0 * sig_xy)
    while True:
        by_c = {}
        for c, ch in enumerate(chains):
            if not ch or len(ch) > n_max or apart.intersection(ch): continue
            ends = []
            for d, o in enumerate(chains):
                if d == c or not o: continue
                g_pre, g_post = rk(o[0]) - rk(ch[-1]), rk(ch[0]) - rk(o[-1])
                a, b, cf = (ch[-1], o[0], ch[0]) if 2 <= g_pre <= tgap else ((ch[0], o[-1], ch[-1]) if 2 <= g_post <= tgap else (-1, -1, -1))
                if a < 0 or (dd := float(np.hypot(*(xy[a] - xy[b])))) >= lim: continue
                end_sat = sat_tail and bool(np.any(sats[o])) and not bool(np.any(sats[ch])) and bool(sats[b]) and not bool(sats[a])
                dim_ok = float(np.max(bs[ch])) < 0.85 * float(np.max(bs[o])) and (end_sat or float(bs[a]) <= float(bs[b]) + 3.0 * math.sqrt(float(vb[a] + vb[b])))
                if len(o) > len(ch) and dim_ok and (len(ch) < 2 or float(bs[cf]) <= float(bs[a]) + 3.0 * math.sqrt(float(vb[cf] + vb[a]))):
                    ends.append((-len(ch), dd, min(ch), min(o), c, d, False))
                elif len(ch) == 1 and len(o) <= n_max and dd < plim and dim_ok and (not sats[a]):
                    ends.append((0 if len(o) == 1 else -1, dd, min(ch[0], o[0]), max(ch[0], o[0]), c, d, True))
            if len(ends) == 1: by_c[c] = ends[0]
            elif ends: apart.update(ch)
        cand = [e[:6] for c, e in by_c.items()
                if (not e[6] or (not apart.intersection(chains[e[5]]) and (e[5] not in by_c or by_c[e[5]][5] == c)))
                and (len(chains[e[5]]) > len(chains[c]) or float(np.max(bs[chains[e[5]]])) > float(np.max(bs[chains[c]])) or c < e[5])]
        if not cand: return [ch for ch in chains if ch]
        *_, c, d = min(cand); chains[d], chains[c] = sorted(chains[d] + chains[c], key=rk), []
def _split_chains(ch: list[int], spots: dict[str, np.ndarray], info_i: dict[int, tuple[int, float, int]], vb: np.ndarray,
                  vxy: np.ndarray, xy: np.ndarray, ts: np.ndarray, vals: dict[str, Any], fwhm_sl: float | None, drift_xy: np.ndarray, *, do_dip: bool, do_jump: bool, sat_dip: bool = True) -> list[np.ndarray]:
    idxs, n = np.asarray(ch, np.int64), len(ch)
    min_dip, min_jmp = (max(5, int(math.ceil(2.5 * fwhm_sl))) if fwhm_sl else 5), (max(4, int(math.ceil(3.0 * fwhm_sl))) if fwhm_sl else 4)
    if n < min(min_dip, min_jmp): return [idxs]
    rks, bs, sats, cut = np.asarray([info_i[i][0] for i in ch], float), np.asarray(spots["brightness"][idxs], float), np.asarray(spots["saturated"][idxs], bool), -1
    if do_dip and n >= min_dip:
        sep, best = max(2.0, float(fwhm_sl) if fwhm_sl else 2.0), (1.0, -1)
        for k in range(1, n - 1):
            if sats[k]: continue
            il, ir = int(np.argmax(bs[:k])), k + 1 + int(np.argmax(bs[k + 1:]))
            c_k, pm = k + int(abs(rks[k] - rks[il]) <= abs(rks[k] - rks[ir])), min(float(bs[il]), float(bs[ir]))
            sat_pk = sat_dip and (bool(sats[il]) if bs[il] <= bs[ir] else bool(sats[ir]))
            lim_r = 0.92 if sat_pk else (0.80 if sat_dip else 0.70)
            if 2 <= c_k <= n - 2 and pm > 0 and (rks[ir] - rks[il]) >= sep and (rat := float(bs[k]) / pm) < min(lim_r, best[0]) and (pm - float(bs[k])) > 4.0 * math.sqrt(float(vb[ch[k]]) + min(float(vb[ch[il]]), float(vb[ch[ir]]))):
                best = (rat, c_k)
        cut = best[1]
    if cut < 0 and do_jump and n >= min_jmp:
        sig_xy, vt_xy = float(vals["optics"]["spot_sigma_px"]), float(vals["particles"]["typical_speed_m_s"]) / _px_m(vals["camera"])
        tc, p, w = ts[idxs], xy[idxs] - drift_xy[None, :] * (rks - rks[0])[:, None], 1.0 / np.maximum(vxy[idxs], (0.10 * sig_xy) ** 2)
        t0, p0 = float(w @ tc) / float(np.sum(w)), (w @ p) / float(np.sum(w))
        dt = tc - t0; denom = float((w * dt) @ dt)
        vel = np.clip(((w * dt) @ (p - p0)) / denom, -4.5 * vt_xy, 4.5 * vt_xy) if denom > 1e-18 else np.zeros(2)
        chi_lin, best_j = float(np.sum(w * np.sum((p - (p0 + dt[:, None] * vel[None, :])) ** 2, axis=1))), (0.0, -1)
        for k in range(2, n - 1):
            wl, wr = w[:k], w[k:]; swl, swr = float(np.sum(wl)), float(np.sum(wr)); mul, mur = (wl @ p[:k]) / swl, (wr @ p[k:]) / swr
            allow = np.maximum(sig_xy, 4.0 * math.sqrt(1.0 / swl + 1.0 / swr) + 4.5 * vt_xy * max(float(tc[k] - tc[k - 1]), 1e-12))
            chi_2 = float(np.sum(wl * np.sum((p[:k] - mul) ** 2, axis=1)) + np.sum(wr * np.sum((p[k:] - mur) ** 2, axis=1)))
            if float(np.linalg.norm((mur - mul) / allow)) > 1.0 and chi_lin > chi_2 + 25.0 and chi_2 < 0.35 * chi_lin and (chi_lin - chi_2) > best_j[0]: best_j = (chi_lin - chi_2, k)
        cut = best_j[1]
    if cut < 0: return [idxs]
    return (_split_chains(ch[:cut], spots, info_i, vb, vxy, xy, ts, vals, fwhm_sl, drift_xy, do_dip=do_dip, do_jump=do_jump, sat_dip=sat_dip)
            + _split_chains(ch[cut:], spots, info_i, vb, vxy, xy, ts, vals, fwhm_sl, drift_xy, do_dip=do_dip, do_jump=do_jump, sat_dip=sat_dip))
def join_max_spots(trk: dict[str, Any] | None = None) -> int:
    """Longest chain, in spots, joined to a chain end: tracker [depth] join_max_spots, else 2 (the value before it)."""
    n = (trk or {}).get("join_max_spots"); return int(n) if n is not None else 2

def join_limits(vals: dict[str, Any], trk: dict[str, Any] | None = None) -> tuple[float, int]:
    """(lateral radius px, longest chain in spots) for joining a short chain to a chain end: tracker [depth]
    join_radius_px and join_max_spots, else 5 spot widths and 2 spots (the values before these settings)."""
    r = (trk or {}).get("join_radius_px")
    return (float(r) if r is not None else 5.0 * float(vals["optics"]["spot_sigma_px"]), join_max_spots(trk))
def match_sweep_chains(rmap: dict[int, list[int]], spots: dict[str, np.ndarray],
                       info_i: dict[int, tuple[int, float, int]], vals: dict[str, Any], *,
                       full_scale: float, fwhm_sl: float | None,
                       join: tuple[float, int] | None = None,
                       cleanup_flags: tuple[str, ...] = (), prof: str | None = None,
                       duty: float = 0.0, n_fwd: int = 0, sm: SheetModel | None = None) -> list[np.ndarray]:
    """Match active spots across forward slices of one sweep into ordered spot-index chains."""
    vt, sig_xy = float(vals["particles"]["typical_speed_m_s"]), float(vals["optics"]["spot_sigma_px"])
    vt_xy, mgap = vt / _px_m(vals["camera"]), max(1, int(math.floor(0.5 * fwhm_sl))) if fwhm_sl else 1
    ai = np.asarray([i for rk in sorted(rmap) for i in rmap[rk]], np.int64)
    vb_all, vxy_all = np.ones(len(spots["frame"])), np.ones(len(spots["frame"]))
    vb_all[ai], vxy_all[ai] = _spot_variances(
        ai, np.asarray([info_i[int(i)][2] for i in ai], np.int64), spots, vals, full_scale)
    ts, xy = np.asarray(spots["t_s"], float), np.column_stack([spots["x_px"], spots["y_px"]]).astype(float)
    chains: list[list[int]] = []
    for rk in sorted(rmap):
        cur = rmap[rk]
        act = [ci for ci, ch in enumerate(chains) if 1 <= rk - info_i[ch[-1]][0] <= mgap + 1]
        if not act:
            chains.extend([i] for i in cur); continue
        ci_a, tc, cost = np.asarray(cur, np.int64), float(ts[cur[0]]), np.full((len(act), len(cur)), 1e6)
        for row, ci in enumerate(act):
            ch, last = chains[ci], chains[ci][-1]
            dt, pred = tc - float(ts[last]), xy[last]
            if len(ch) >= 3 and vt > 0:
                t_c, p_c = ts[ch], xy[ch]; t0, p0 = float(np.mean(t_c)), np.mean(p_c, axis=0)
                dt_c = t_c - t0
                vel = np.clip((dt_c @ (p_c - p0)) / float(dt_c @ dt_c), -5 * vt_xy, 5 * vt_xy)
                pred = p0 + vel * (tc - t0)
            loc = np.maximum(sig_xy, 4.0 * np.sqrt(vxy_all[last] + vxy_all[ci_a]))[:, None]
            dn = np.linalg.norm((xy[ci_a] - pred) / (loc + 4.5 * dt * vt_xy[None, :]), axis=1)
            cost[row] = np.where(dn <= 1.0, dn, 1e6)
        ri, cj = linear_sum_assignment(cost)
        used = {c_j for r_i, c_j in zip(ri.tolist(), cj.tolist())
                if cost[r_i, c_j] <= 1.0 and not chains[act[r_i]].append(cur[c_j])}
        chains.extend([sp_i] for sj, sp_i in enumerate(cur) if sj not in used)
    jlim, jmax = join or join_limits(vals)
    if "dup" in cleanup_flags:
        chains = _drop_wing_duplicates(chains, spots, info_i, vals, vb_all, xy, jlim, jmax, fwhm_sl, prof, duty, n_fwd, sm)
    chains = _join_short_chains(chains, info_i, xy, jlim, jmax)
    if "tail" in cleanup_flags:
        chains = _join_axial_tails(chains, info_i, xy, np.asarray(spots["brightness"], float),
                                   np.asarray(spots["saturated"], bool), vb_all, jlim, jmax, fwhm_sl, sig_xy,
                                   sat_tail=("nosat_tail" not in cleanup_flags))
    if "dip" in cleanup_flags or "jump" in cleanup_flags:
        drift = _sweep_drift_xy(chains, info_i, xy)
        return [sub for ch in chains for sub in _split_chains(
            ch, spots, info_i, vb_all, vxy_all, xy, ts, vals, fwhm_sl, drift,
            do_dip=("dip" in cleanup_flags), do_jump=("jump" in cleanup_flags),
            sat_dip=("nosat_dip" not in cleanup_flags))]
    return [sub for ch in chains for sub in _split_valley(ch, spots, info_i, vb_all, fwhm_sl)]
def _join_short_chains(chains: list[list[int]], info_i: dict[int, tuple[int, float, int]], xy: np.ndarray,
                       lim: float, n_max: int) -> list[list[int]]:
    """A chain of at most `n_max` spots in the slice just before or after a longer chain's end, its end spot within
    `lim` px laterally, is that particle's light the matching gate missed: join it. A short chain near two or more
    such ends may be a separate particle seen in few slices, so it stays apart for the rest of the sweep, even after
    other joins move those ends. One join at a time, chosen over all candidates (longer short chains first, then the
    nearest, then the lowest spot index), until none is left, so the result does not depend on chain order."""
    rk, chains, apart = (lambda i: info_i[i][0]), [list(ch) for ch in chains], set()
    while True:
        cand = []
        for c, ch in enumerate(chains):
            if not ch or len(ch) > n_max or apart.intersection(ch):
                continue
            ends = []
            for d, o in enumerate(chains):
                if d == c or len(o) <= len(ch):
                    continue
                a, b = ((ch[-1], o[0]) if rk(o[0]) - rk(ch[-1]) == 1
                        else (ch[0], o[-1]) if rk(ch[0]) - rk(o[-1]) == 1 else (-1, -1))
                if a >= 0 and (dd := float(np.hypot(*(xy[a] - xy[b])))) < lim:
                    ends.append((-len(ch), dd, min(ch), min(o), c, d))
            if len(ends) == 1:
                cand.extend(ends)
            elif ends:
                apart.update(ch)
        if not cand:
            return [ch for ch in chains if ch]
        *_, c, d = min(cand)
        chains[d], chains[c] = sorted(chains[d] + chains[c], key=rk), []
def _profile_fit(coords: np.ndarray, bs: np.ndarray, sats: np.ndarray, var_b: np.ndarray,
                 fwhm_sl: float, prof: str, duty: float, n_fwd: int,
                 halves: tuple[float, float] | None = None,
                 betas: tuple[float, float] | None = None,
                 sm: SheetModel | None = None) -> tuple[float, float]:
    sig_z, hd, unsat = fwhm_sl * FWHM_TO_SIGMA, 0.5 * duty, ~sats
    bu, vu, bs_s, vs, has_sat = bs[unsat], var_b[unsat], bs[sats], var_b[sats], bool(sats.any())
    su, sd = halves if halves is not None else (None, None)  # split sheet (sheet_halves_sl), or the symmetric one
    def _sheet_w(c: np.ndarray, c0: float | np.ndarray) -> np.ndarray:
        return sheet_model_weight_uncentered_array((c - hd) - c0 + sm.d_cm, (c + hd) - c0 + sm.d_cm, sm)
    def _eval_w(w: np.ndarray) -> tuple[float, float]:
        wu, ws = w[unsat], w[sats]
        s_wb, s_ww = float(np.sum(wu * bu / vu)), float(np.sum(wu * wu / vu))
        a = max(0.0, s_wb / s_ww) if s_ww > 1e-18 else 0.0
        _ls = lambda av: float(np.sum((bu - av * wu) ** 2 / vu)
                               + np.sum(np.maximum(0.0, bs_s - av * ws) ** 2 / vs))
        if has_sat and bool(np.any(a * ws < bs_s)):
            rat = np.divide(bs_s, ws, out=np.full_like(bs_s, np.inf), where=ws > 1e-12) if sm is not None else np.where(ws > 1e-12, bs_s / ws, np.inf)
            order, bc = np.argsort(rat), math.inf
            for m in range(len(order) + 1):
                act = order[m:]
                if (den := s_ww + float(np.sum(ws[act] ** 2 / vs[act]))) > 1e-18:
                    at = max(0.0, (s_wb + float(np.sum(ws[act] * bs_s[act] / vs[act]))) / den)
                    if (cv := _ls(at)) < bc:
                        bc, a = cv, at
        return _ls(a), a
    def _obj(c0: float) -> tuple[float, float]:
        w = (_sheet_w(coords, c0) if sm is not None else np.array(
            [sheet_exposure_weight(c0, c0, float(c) - hd, float(c) + hd, sig_z, fwhm_sl, prof,
                                   sigma_up=su, sigma_down=sd, betas=betas) for c in coords], float))
        return _eval_w(w)
    mg = (max(1.0, 0.5 * fwhm_sl, 0.5 * (sm.h_up + sm.h_down)) + abs(sm.d_cm)) if sm is not None else max(1.0, 0.5 * fwhm_sl)
    lo, hi = max(-0.5, float(np.min(coords)) - mg), min(float(n_fwd) - 0.5, float(np.max(coords)) + mg)
    grid = np.linspace(lo, hi, max(41, int(math.ceil((hi - lo) / 0.05)) + 1))
    if sm is not None:
        W = _sheet_w(coords[None, :], grid[:, None])
        if not has_sat:
            s_wb, s_ww = (W * (bs / var_b)).sum(1), (W * W / var_b).sum(1)
            a = np.maximum(0.0, np.divide(s_wb, s_ww, out=np.zeros_like(s_ww), where=s_ww > 1e-18))
            gv = (((bs - a[:, None] * W) ** 2) / var_b).sum(1)
        else:
            gv = np.array([_eval_w(W[g])[0] for g in range(len(grid))], float)
    else:
        gv = np.array([_obj(float(g))[0] for g in grid], float)
    flat = np.flatnonzero(gv <= float(np.min(gv)) + 1e-12 * max(1.0, float(np.min(gv))))
    if sm is None and flat.size > 1 and int(flat[-1] - flat[0]) == flat.size - 1 and prof == "tophat":
        cb = 0.5 * (float(grid[flat[0]]) + float(grid[flat[-1]]))
    else:
        ib = int(flat[len(flat) // 2])
        bnds = (float(grid[max(0, ib - 1)]), float(grid[min(len(grid) - 1, ib + 1)]))
        cb = float(minimize_scalar(lambda z: _obj(float(z))[0], method="bounded",
                                   bounds=bnds, options={"xatol": 1e-6}).x)
    return cb, _obj(cb)[1]
def estimate_chain_position(idxs: np.ndarray, spots: dict[str, np.ndarray],
                            info_i: dict[int, tuple[int, float, int]], vals: dict[str, Any], *, planar: bool,
                            fwhm_sl: float | None, prof: str | None, duty: float, full_scale: float,
                            n_fwd: int, sweep_ct: tuple[np.ndarray, np.ndarray] | None = None,
                            sm: SheetModel | None = None) -> dict[str, float | int]:
    """Estimate (t_s, x_px, y_px, z_sl, brightness, n_slices) for one ordered spot chain."""
    ts, bs = np.asarray(spots["t_s"][idxs], float), np.asarray(spots["brightness"][idxs], float)
    xy = np.column_stack([spots["x_px"][idxs], spots["y_px"][idxs]]).astype(float)
    sats = np.asarray(spots["saturated"][idxs], bool)
    coords = np.asarray([info_i[int(i)][0 if planar else 1] for i in idxs], float)
    if idxs.size == 1:
        return {"t_s": float(ts[0]), "x_px": float(xy[0, 0]), "y_px": float(xy[0, 1]), "n_slices": 1,
                "z_sl": float("nan") if planar else float(coords[0]), "brightness": float(bs[0])}
    var_b, var_xy = _spot_variances(
        idxs, np.asarray([info_i[int(i)][2] for i in idxs], np.int64), spots, vals, full_scale)
    unsat, a_est = ~sats, float(np.max(bs))
    c0 = float(np.sum(bs * coords) / np.sum(bs)) if float(np.sum(bs)) > 0 else float(np.mean(coords))
    if fwhm_sl is not None and prof is not None and int(np.sum(unsat)) >= 2:
        if (sm is not None or prof != "tophat" or not sats.any() or (float(np.min(coords[unsat])) < float(np.min(coords[sats]))
                and float(np.max(coords[unsat])) > float(np.max(coords[sats])))):
            c0, a_est = _profile_fit(coords, bs, sats, var_b, fwhm_sl, prof, duty, n_fwd, sheet_halves_sl(vals),
                                     sheet_exponents(vals["optics"]), sm)  # None (Gaussian halves) when absent, empty or [2, 2]
    elif planar and int(np.sum(unsat)) >= 3:
        k = int((up := np.flatnonzero(unsat))[int(np.argmax(bs[up]))])
        if 0 < k < idxs.size - 1 and unsat[k - 1] and unsat[k + 1] and bool(np.all(bs[k - 1:k + 2] > 0)):
            p = np.polyfit(coords[k - 1:k + 2], np.log(bs[k - 1:k + 2]), 2)
            if p[0] < -1e-9 and coords[k - 1] <= (rv := float(-p[1] / (2.0 * p[0]))) <= coords[k + 1]:
                c0, a_est = rv, float(math.exp(float(np.polyval(p, rv))))
    cr, tr = sweep_ct if sweep_ct is not None else (coords, ts)
    oc = np.argsort(cr); cs, to = cr[oc], tr[oc]; j0, j1 = (0, 1) if c0 < cs[0] else (-2, -1)
    t_lit = (float(np.interp(c0, cs, to)) if cs[0] <= c0 <= cs[-1]
             else float(to[j0] + (to[j1] - to[j0]) / (cs[j1] - cs[j0]) * (c0 - cs[j0])))
    w, vt = 1.0 / var_xy, float(vals["particles"]["typical_speed_m_s"])
    if vt <= 0.0:
        xy_lit = (w @ xy) / float(np.sum(w))
    else:
        dt_s, dt = max(float(ts[-1] - ts[0]), 1e-12), ts - t_lit
        sv = np.maximum(vt / _px_m(vals["camera"]), np.abs(xy[-1] - xy[0]) / dt_s)
        s0, s1, s2r = float(np.sum(w)), float(w @ dt), float(w @ (dt * dt)) + 1.0 / (sv * sv)
        xy_lit = (s2r * (w @ xy) - s1 * ((w * dt) @ xy)) / (s0 * s2r - s1 * s1)
    return {"t_s": t_lit, "x_px": float(xy_lit[0]), "y_px": float(xy_lit[1]), "n_slices": int(idxs.size),
            "z_sl": float("nan") if planar else float(c0), "brightness": float(a_est)}
def _depth_chunk(task: tuple[Any, ...]) -> list[tuple[int, float, float, float, float, float, int]]:
    sw_ids, by_sw, spots, info_i, setup_vals, planar, fwhm_sl, prof, duty, fs, n_fwd, join, cflags, sm = task
    rows: list[tuple[int, float, float, float, float, float, int]] = []
    for sw_i in sw_ids:
        rks = sorted(by_sw[sw_i])
        sw_ct = (np.array([info_i[by_sw[sw_i][r][0]][0 if planar else 1] for r in rks], float),
                 np.array([spots["t_s"][by_sw[sw_i][r][0]] for r in rks], float))
        for ch in match_sweep_chains(by_sw[sw_i], spots, info_i, setup_vals, full_scale=fs, fwhm_sl=fwhm_sl,
                                     join=join, cleanup_flags=cflags, prof=prof, duty=duty, n_fwd=n_fwd, sm=sm):
            e = estimate_chain_position(
                ch, spots, info_i, setup_vals, planar=planar, fwhm_sl=fwhm_sl, prof=prof, duty=duty,
                full_scale=fs, n_fwd=n_fwd, sweep_ct=sw_ct, sm=sm)
            rows.append((sw_i, float(e["t_s"]), float(e["x_px"]), float(e["y_px"]), float(e["z_sl"]),
                         float(e["brightness"]), int(e["n_slices"])))
    return rows
def depth_from_spots(spots: dict[str, np.ndarray], spots_meta: dict[str, Any], setup_vals: dict[str, Any], *,
                     setup_path: str | Path = "", method: str = "tool", workers: int | None = 1,
                     tracker_sheet: bool = True, chain_cleanup: bool | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Group spots per sweep and return (positions_arrays, positions_meta_json). tracker_sheet False ignores the
    tracker's [depth] symmetric_sheet (calibrate --sheet-shape sets the sheet itself)."""
    nw = resolve_workers(workers)
    tp = tracker_settings_path(Path(setup_path)) if setup_path else None
    trk = load_tracker_settings(tp, allow_empty=True, require_source_manifest=False) if tp and tp.exists() else {}
    if tracker_sheet: setup_vals = depth_sheet_vals(setup_vals, trk.get("depth"))
    planar, fwhm_sl, prof, duty, fs = _validate_inputs(spots, spots_meta, setup_vals)
    cam, sw = setup_vals["camera"], setup_vals["sweep"]
    n_fwd = len(sw["forward_slice_indices"])
    sm = _sheet_model_for(setup_vals, planar, n_fwd)
    join = join_limits(setup_vals, trk.get("depth"))
    en = bool((trk.get("depth") or {}).get("chain_cleanup", False)) if chain_cleanup is None else bool(chain_cleanup)
    cflags = () if (planar or not en) else ("dup", "dip", "jump", "tail")
    by_sw, info_i = group_active_spots(spots, int(spots_meta["n_frames"]), sw)
    sw_ids = sorted(by_sw)
    if nw == 1 or len(sw_ids) <= 1:
        rows = _depth_chunk((sw_ids, by_sw, spots, info_i, setup_vals, planar, fwhm_sl, prof, duty, fs, n_fwd, join, cflags, sm))
    else:
        nw = min(nw, len(sw_ids)); q, r = divmod(len(sw_ids), nw)
        tasks = []
        for c in range(nw):
            swc = sw_ids[c * q + min(c, r):(c + 1) * q + min(c + 1, r)]
            idxs = [i for sw_i in swc for rk in sorted(by_sw[sw_i]) for i in by_sw[sw_i][rk]]
            rmap_idx = {old: new for new, old in enumerate(idxs)}
            iarr = np.asarray(idxs, np.int64)
            s_spots = {k: np.asarray(spots[k])[iarr] for k in _SPOT_KEYS}
            s_by_sw = {sw_i: {rk: [rmap_idx[i] for i in lst] for rk, lst in by_sw[sw_i].items()} for sw_i in swc}
            s_info = {rmap_idx[i]: info_i[i] for i in idxs}
            tasks.append((swc, s_by_sw, s_spots, s_info, setup_vals, planar, fwhm_sl, prof, duty, fs, n_fwd, join, cflags, sm))
        rows = [row for part in map_pool(_depth_chunk, tasks, nw) for row in part]
    rows.sort()
    px = cam["pixel_scale_mm"]
    px_m: Any = [float(v) * 1e-3 for v in px] if isinstance(px, (list, tuple)) else float(px) * 1e-3
    meta = {"manifest_path": str(spots_meta["manifest_path"]), "method": str(method),
            "manifest_sha256": str(spots_meta["manifest_sha256"]), "planar_only": planar,
            "units": dict(POS_UNITS), "pixel_scale_m": px_m,
            "setup_path": str(setup_path or spots_meta["setup_path"]),
            "slice_spacing_m": None if planar else float(sw["slice_spacing_mm"]) * 1e-3,
            "origin_m": [float(v) for v in cam["origin_m"]],
            "axis_signs": [int(v) for v in cam["axis_signs"]]}
    return {c: np.array([r[j] for r in rows], dt) for j, (c, dt) in enumerate(_COLS)}, meta
def run(args: argparse.Namespace) -> int:
    if not getattr(args, "input", None):
        print("REFUSED [depth]: Missing --input.\nNext: just track --only depth --preview"); return 2
    sp, ip, od = Path(args.setup), Path(args.input), Path(args.out)
    try:
        nw = resolve_workers(getattr(args, "workers", None))
        vals, _ = load_setup(sp, required=DEPTH_REQUIRED); sm = validate_format("spots", ip)
        with np.load(ip, allow_pickle=False) as d:
            spots = {k: d[k] for k in d.files if k != "meta_json"}
        arrs, meta = depth_from_spots(spots, sm, vals, setup_path=sp, method=getattr(args, "method", "tool"),
                                      workers=nw)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(f"REFUSED [depth]: {exc}\nNext: just track --only depth --setup {sp} --preview"); return 2
    od.mkdir(parents=True, exist_ok=True); op = od / "positions.npz"
    meta["manifest_path"] = rebase_manifest_path(meta["manifest_path"], ip.parent, op)
    np.savez_compressed(op, **arrs, meta_json=np.array(json.dumps(meta)))
    validate_format("positions", op); return 0
