"""Particle linker: TrackPy predictive Linker in physical SI coordinates."""
from __future__ import annotations
import argparse, contextlib, json, math, os, tempfile
from collections import deque
from pathlib import Path
from typing import Any
import numpy as np, trackpy as tp
from trackpy.linking.linking import Linker
from trackpy.linking.subnetlinker import subnet_linker_numba
from trackpy.linking.utils import SubnetOversizeException
from tempest_track import _link_frames, _link_motion, contracts as C
from tempest_track._second_search import SecondSearch, looker
from tempest_track.depth import join_max_spots
from tempest_track.render import FWHM_TO_SIGMA

TRACK_UNITS = {"t_s": "s", "x_px": "px", "y_px": "px", "z_sl": "sl", "brightness": "counts"}
_META_KEYS = ("manifest_path", "manifest_sha256", "setup_path", "pixel_scale_m", "slice_spacing_m")
_ADAPTIVE_STOP_FRAC, _ADAPTIVE_STEP = 0.2, 0.95
def _chk(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _px_pair(px: Any, s: float = 1.0) -> tuple[float, float]:
    return (float(px[0]) * s, float(px[1]) * s) if isinstance(px, (list, tuple)) else (float(px) * s,) * 2
def _refuse(reason: str, next_cmd: str) -> int:
    print(f"REFUSED [link]: {reason}\nNext: {next_cmd}"); return 2
def preview_outputs(args: argparse.Namespace) -> str: return str(Path(args.out) / "tracks.npz")

def _validate(pos: dict[str, np.ndarray], meta: dict[str, Any],
              setup: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, float, int, float]:
    cam, sw, bm = setup["camera"], setup["sweep"], setup["benchmark"]
    _chk(cam.get("origin_m") is not None and cam.get("axis_signs") is not None
         and bm.get("planar_only") is not None, "Setup missing origin_m, axis_signs, or planar_only")
    dz_mm, sr, mem = sw.get("slice_spacing_mm"), cfg.get("search_radius_mm"), cfg.get("memory_sweeps")
    planar = bool(bm["planar_only"]) or (dz_mm is None)
    _chk(sr is not None and not isinstance(sr, bool) and math.isfinite(float(sr)) and float(sr) > 0,
         "link.search_radius_mm must be finite > 0")
    _chk(mem is not None and not isinstance(mem, bool) and isinstance(mem, (int, np.integer))
         and int(mem) >= 0, "link.memory_sweeps must be integer >= 0")
    _chk(bool(meta["planar_only"]) == planar, f"planar_only mismatch: {meta['planar_only']} != {planar}")
    _chk(bool(np.allclose(_px_pair(meta["pixel_scale_m"]), _px_pair(cam["pixel_scale_mm"], 1e-3),
                          rtol=1e-6, atol=1e-12)), "positions.npz pixel_scale_m != setup")
    pdz = meta.get("slice_spacing_m")
    dz_eq = dz_mm is not None and pdz is not None and math.isclose(
        float(pdz), float(dz_mm) * 1e-3, rel_tol=1e-6, abs_tol=1e-12)
    _chk((pdz is None or dz_eq) if planar else dz_eq, "positions.npz slice_spacing_m != setup")
    _chk(bool(np.allclose(meta["origin_m"], cam["origin_m"], rtol=1e-6, atol=1e-12)), "origin_m != setup")
    _chk(list(meta["axis_signs"]) == list(cam["axis_signs"]), "axis_signs != setup")
    sa, za = np.asarray(pos["sweep"]), np.asarray(pos["z_sl"], float)
    _chk(np.issubdtype(sa.dtype, np.integer) and (not sa.size or int(sa.min()) >= 0), "sweep int>=0")
    _chk(all(np.all(np.isfinite(np.asarray(pos[k], float))) for k in ("t_s", "x_px", "y_px")), "bad xy/t")
    _chk(bool(np.all(np.isnan(za))) if planar else bool(np.all(np.isfinite(za))), "bad z_sl finiteness")
    return planar, float(sr) * 1e-3, int(mem), 1.0 / float(sw["sweep_rate_hz"])

class _BoundedLinker(Linker):
    """b_weight > 0: a candidate's cost is R sqrt((d/R)^2 + (w (b - b_track) / s_track)^2), b_track and s_track the
    median and robust scatter of the track's recent brightness (b_stat). When axis_scales is given, d is ranked in
    uniform meters scaled by min(s_eff)/s_eff (s_eff = max(axis_scales, max(axis_scales)/3), so spatial d <= d_p <= cur)
    while search, prediction cap, and adaptive stop stay in unscaled meters; raw steps above step_sweeps * R are
    allowed only when velocity predicts within 0.5 * R and raw step stays within (step_sweeps + 0.5) * R."""
    def __init__(self, *, vel_map: dict[int, np.ndarray], dt_sweep: float, b_stat: dict[int, tuple[float, float]]
                 | None = None, b_weight: float = 0.0, axis_scales: np.ndarray | None = None,
                 relax_raw_cap: bool = True, **kw: Any) -> None:
        self._vel_map, self._dt_sweep = vel_map, float(dt_sweep)
        self._b_stat, self._w = b_stat if b_stat is not None else {}, float(b_weight)
        self._svec = None
        if axis_scales is not None:
            s_eff = np.maximum(axis_scales, float(np.max(axis_scales)) / 3.0)
            self._svec = float(np.min(s_eff)) / s_eff
        self._relax_cap = bool(relax_raw_cap and axis_scales is not None)
        super().__init__(**kw)
    def assign_links(self) -> tuple[list[Any], list[Any]]:
        sr = float(self.search_range[0]) if np.ndim(self.search_range) else float(self.search_range)
        spl, dpl = [], []
        for src_set, dst_set in self.subnets:
            keep_s, keep_d, phys_d, cost_m = set(), set(), {}, {}
            for sp in src_set:
                v, t0 = self._vel_map.get(int(sp.track.id)), float(sp.extra_data["t_s"])
                st = self._b_stat.get(int(sp.track.id)) if self._w > 0 else None
                cands = []
                for dp, _ in sp.forward_cands:
                    step_sw = int(dp.t - sp.t)
                    raw_d = float(np.linalg.norm(dp.pos - sp.pos))
                    dt = float(dp.extra_data["t_s"]) - t0
                    dt_e = dt if dt > 0 else step_sw * self._dt_sweep
                    diff = dp.pos - (sp.pos if v is None else sp.pos + v * dt_e)
                    d_p = float(np.linalg.norm(diff))
                    if raw_d > step_sw * sr and not (self._relax_cap and v is not None and d_p <= 0.5 * sr and raw_d <= (step_sw + 0.5) * sr):
                        continue
                    if d_p <= sr:
                        d_c = float(np.linalg.norm(diff * self._svec)) if self._svec is not None else d_p
                        if st is not None:
                            d_c = sr * math.hypot(d_c / sr, self._w * (float(dp.extra_data["b"]) - st[0]) / st[1])
                        phys_d[(sp, dp)] = d_p; cands.append((dp, d_c))
                sp.forward_cands = sorted(cands, key=lambda p: p[1])
                if sp.forward_cands:
                    cost_m[sp] = list(sp.forward_cands); keep_s.add(sp); keep_d.update(dp for dp, _ in sp.forward_cands)
                else: spl.append(sp); dpl.append(None)
            for dp in dst_set - keep_d: spl.append(None); dpl.append(dp)
            if not keep_s: continue
            if self._svec is None:
                null = self.search_range if self._w <= 0 else max([sr] + [d for s_ in keep_s for _, d in s_.forward_cands]) * (1 + 1e-9)
                sn_s, sn_d = self.subnet_linker(keep_s, keep_d, null); spl.extend(sn_s); dpl.extend(sn_d); continue
            def _solve(ss: set[Any], dd: set[Any], cur: float) -> tuple[list[Any], list[Any]]:
                for s_ in ss: s_.forward_cands = [(dp, dc) for dp, dc in cost_m[s_] if phys_d[(s_, dp)] <= cur]
                act_s = {s_ for s_ in ss if s_.forward_cands}
                act_d = {dp for s_ in act_s for dp, _ in s_.forward_cands}
                os_, od_ = [s_ for s_ in ss if s_ not in act_s] + [None] * len(dd - act_d), [None] * len(ss - act_s) + list(dd - act_d)
                if not act_s: return os_, od_
                null = cur if self._w <= 0 else max([cur] + [d for s_ in act_s for _, d in s_.forward_cands]) * (1 + 1e-9)
                try:
                    ns, nd = subnet_linker_numba(act_s, act_d, null, max_size=self.MAX_SUB_NET_SIZE)
                    return os_ + list(ns), od_ + list(nd)
                except SubnetOversizeException:
                    if (nxt := cur * _ADAPTIVE_STEP) < sr * _ADAPTIVE_STOP_FRAC: raise
                    adj = {s_: [dp for dp, _ in cost_m[s_] if phys_d[(s_, dp)] <= nxt] for s_ in act_s}
                    vis_s, vis_d = set(), set()
                    for s0 in list(act_s):
                        if s0 in vis_s: continue
                        cs, cd, q = {s0}, set(), [s0]
                        while q:
                            for dp in adj[q.pop()]:
                                if dp not in cd:
                                    cd.add(dp)
                                    for s2 in act_s - cs:
                                        if dp in adj[s2]: cs.add(s2); q.append(s2)
                        vis_s |= cs; vis_d |= cd; ns, nd = _solve(cs, cd, nxt); os_.extend(ns); od_.extend(nd)
                    for dp in act_d - vis_d: os_.append(None); od_.append(dp)
                    return os_, od_
            sn_s, sn_d = _solve(keep_s, keep_d, sr); spl.extend(sn_s); dpl.extend(sn_d)
        spl.extend(self.subnets.lost); dpl.extend([None] * len(self.subnets.lost))
        return spl, dpl

def brightness_window(kin_cfg: dict[str, Any], setup: dict[str, Any]) -> int:
    """Length of a track's brightness history for link.brightness_weight: the last 2 hw + 1 observations (hw the
    kinematics half window in sweeps); across a bridged gap they span more sweeps."""
    win = kin_cfg.get("smoothing_window_s")
    _chk(win is not None, "link.brightness_weight needs kinematics.smoothing_window_s")
    return 2 * max(1, int(round(float(win) * float(setup["sweep"]["sweep_rate_hz"]))) // 2) + 1

def _robust(a: np.ndarray) -> tuple[float, float]:
    med = float(np.median(a)); return med, 1.4826 * float(np.median(np.abs(a - med)))

def brightness_weight(tracks: dict[str, np.ndarray], meta: dict[str, Any], sr_m: float,
                      dt_sw: float) -> tuple[float, float]:
    """Calibration of link.brightness_weight from a run's tracks linked with the key empty: sigma, the tool's per-axis
    prediction scale, is the median miss of the linker's own prediction (_predictions: the velocity from the last two
    observations, capped at R per sweep) of each track's third and later observations, divided by 1.538 in 3D or 1.177
    planar (the median length of a normal miss in those dimensions, in units of its per-axis sigma); w = sigma / R, so
    the link cost sigma sqrt((d / sigma)^2 + ((b - b_track) / s_track)^2) weighs distance and brightness each in its
    own noise. Returns (sigma in m, w)."""
    sw, tid, t = np.asarray(tracks["frame"]), np.asarray(tracks["track_id"]), np.asarray(tracks["t_s"], float)
    xm, ym, zm = C.pixels_to_meters(tracks["x_px"], tracks["y_px"], tracks["z_sl"], meta)
    pts = np.column_stack([xm, ym] if meta["planar_only"] else [xm, ym, zm]); miss = []
    for k in np.unique(tid):
        r = np.flatnonzero(tid == k); r = r[np.argsort(sw[r], kind="stable")]
        pred = _predictions(pts[r], t[r], sw[r], dt_sw, sr_m / dt_sw)
        miss += [float(np.linalg.norm(pts[r[j]] - pred[j])) for j in range(2, r.size)]
    _chk(bool(miss), "brightness_weight: no track with 3 positions")
    sigma = float(np.median(miss)) / (1.177 if meta["planar_only"] else 1.538)
    _chk(sigma > 0, "brightness_weight: every prediction miss is zero")
    return sigma, sigma / sr_m

def _pre_stitch_stats(sw: np.ndarray, t: np.ndarray, pts: np.ndarray, tid: np.ndarray, dt_sw: float, sr_m: float,
                      by_sw: dict[int, np.ndarray] | None = None, stride: int = 1
                      ) -> tuple[np.ndarray | None, np.ndarray | None, int, list[np.ndarray], list[np.ndarray]]:
    miss, umiss, umiss_eq, acc = [], [], [], []
    for k in np.unique(tid):
        r = np.flatnonzero(tid == k); r = r[np.argsort(sw[r], kind="stable")]
        if r.size < 3: continue
        pr, tr, sr_r = pts[r], t[r], sw[r]; pred = _predictions(pr, tr, sr_r, dt_sw, sr_m / dt_sw)
        for j in range(2, r.size):
            d_abs = np.abs(pr[j] - pred[j]); miss.append(d_abs)
            if by_sw is not None and int(np.sum(np.linalg.norm(by_sw[int(sr_r[j])] - pred[j], axis=1) <= sr_m)) == 1:
                umiss.append(d_abs)
                if sr_r[j] - sr_r[j - 1] == 1 and sr_r[j - 1] - sr_r[j - 2] == 1: umiss_eq.append(d_abs)
        for j in range(stride, r.size - stride):
            if sr_r[j] - sr_r[j - stride] == stride and sr_r[j + stride] - sr_r[j] == stride and (dt1 := float(tr[j] - tr[j - stride])) > 0 and (dt2 := float(tr[j + stride] - tr[j])) > 0:
                acc.append(((pr[j + stride] - pr[j]) / dt2 - (pr[j] - pr[j - stride]) / dt1) / (0.5 * (dt1 + dt2)))
    if len(acc) < 30 or not miss: return None, None, len(acc), umiss, umiss_eq
    aa = np.asarray(acc, float)
    return 1.4826 * np.median(np.asarray(miss, float), axis=0), 1.4826 * np.median(np.abs(aa - np.median(aa, axis=0)), axis=0), len(acc), umiss, umiss_eq
def _loc_noise_floor(setup: dict[str, Any], planar: bool) -> np.ndarray:
    cam, opt = setup["camera"], setup["optics"]
    px_m, sig, b = np.asarray(_px_pair(cam["pixel_scale_mm"], 1e-3), float), float(opt["spot_sigma_px"]), max(float(opt.get("spot_flux_counts") or 100.0), 1.0)
    bg, g_sh, rn = max(float(np.median(np.asarray(opt.get("background_by_slice_counts") or [0.0], float))), 0.0), float(opt.get("gain_counts_per_e") or 1.0) * float(bool(opt.get("shot_noise", True))), float(opt.get("read_noise_counts") or 0.0)
    gc, gl = cam.get("grey_codes") or [], cam.get("grey_linear_levels") or []
    gs = float(C.grey_map_local_step(bg, gc, gl, full_scale=float((1 << int(cam.get("bit_depth") or 8)) - 1))) if gc else 1.0
    s_xy = max(math.sqrt(max(sig * sig * (g_sh * b + 8.0 * math.pi * sig * sig * (g_sh * bg + rn * rn + gs * gs / 12.0)) / (b * b), 0.0)), 0.01 * sig)
    if planar: return s_xy * px_m
    s_z = float(opt["sheet_fwhm_mm"]) * 1e-3 * FWHM_TO_SIGMA
    return np.array([s_xy * px_m[0], s_xy * px_m[1], max(s_z * s_xy / max(sig, 1e-6), 0.01 * s_z)], float)
def link_scales(tracks: dict[str, np.ndarray], meta: dict[str, Any], setup: dict[str, Any],
                sr_m: float, mem: int, dt_sw: float, *, smoothing_window_s: float | None = None
                ) -> tuple[list[float] | None, float | None, int | None, dict[str, Any]]:
    """Calibrate Pass-2 axis_scales_m (physical scales floored by localization noise), brightness_weight
    (geom_mean(max(scales, max(scales)/3))/R), and stitch_max_gap_sweeps (up to dynamical window) from Pass-1 tracks."""
    sw, tid, t = np.asarray(tracks["frame"], np.int64), np.asarray(tracks["track_id"], np.int64), np.asarray(tracks["t_s"], float)
    xm, ym, zm = C.pixels_to_meters(tracks["x_px"], tracks["y_px"], tracks["z_sl"], meta); planar = bool(meta["planar_only"])
    pts = np.column_stack([xm, ym] if planar else [xm, ym, zm]); by_sw = {s: pts[sw == s] for s in np.unique(sw).tolist()}
    _, a_sd2, n_acc, umiss, umiss_eq = _pre_stitch_stats(sw, t, pts, tid, dt_sw, sr_m, by_sw, stride=2)
    info: dict[str, Any] = {"n_unambig": len(umiss), "n_acc": n_acc}
    if len(umiss) < 30: return None, None, None, info
    fl = _loc_noise_floor(setup, planar)
    sc = np.maximum(1.4826 * np.median(np.asarray(umiss, float), axis=0), fl)
    s_eff = np.maximum(sc, float(np.max(sc)) / 3.0)
    s_geom = float(np.prod(s_eff) ** (1.0 / s_eff.size)); info["s_geom_um"] = s_geom * 1e6
    nn_d = [d for p_s in by_sw.values() if p_s.shape[0] >= 2 for d in np.min(
        np.where(np.eye(p_s.shape[0], dtype=bool), math.inf, np.linalg.norm(p_s[:, None, :] - p_s[None, :, :], axis=2)), axis=1).tolist()]
    sg: int | None = None; info["n_nn"] = len(nn_d)
    if len(nn_d) >= 30 and a_sd2 is not None:
        d10 = float(np.percentile(nn_d, 10)); info["d10_mm"] = d10 * 1e3
        sc_eq = 1.4826 * np.median(np.asarray(umiss_eq if len(umiss_eq) >= 30 else umiss, float), axis=0)
        sc_loc = np.maximum(sc_eq / math.sqrt(6.0), fl)
        win_s = float(smoothing_window_s or (setup.get("benchmark") or {}).get("reference_window_s") or 0.0)
        g_max = max(mem, int(round(win_s / dt_sw))) if win_s > 0 else mem
        for g in range(g_max + 1):
            if float(np.linalg.norm(np.sqrt((2.0 + (g + 1) ** 2) * sc_loc ** 2 + (0.125 * a_sd2 * ((g + 1) * dt_sw) ** 2) ** 2))) < 0.5 * d10: sg = g
            else: break
    return [float(v) for v in sc], s_geom / sr_m, sg, info
def _stitch_tracks(tr: dict[str, np.ndarray], coords: np.ndarray, dt_sw: float, sr_m: float, max_gap: int,
                   scales: np.ndarray | None = None, b_window: int | None = None) -> np.ndarray:
    """Single-pass short-gap stitching across 0..max_gap missing sweeps with measured velocities, midpoint/accel/brightness checks, and 2:1 margin."""
    sw, t, br, tid = tr["frame"], np.asarray(tr["t_s"], float), np.asarray(tr["brightness"], float), tr["track_id"].copy()
    sig_m, a_sd, _, _, _ = _pre_stitch_stats(sw, t, coords, tid, dt_sw, sr_m)
    if sig_m is None or a_sd is None: return tid
    sig_pos = np.maximum(sig_m, np.maximum(scales, float(np.max(scales)) / 3.0) if scales is not None else np.full_like(sig_m, 1e-4 * sr_m))
    rows = {int(k): (r := np.flatnonzero(tid == k))[np.argsort(sw[r], kind="stable")] for k in np.unique(tid)}
    bw, g_vec = max(3, int(b_window or 11)), 3.0 * math.sqrt(coords.shape[1])
    rb = [st[1] / abs(st[0]) for r in rows.values() if r.size >= 3 and abs((st := _robust(br[r]))[0]) > 1e-9]
    rel_b = float(np.median(rb)) if rb else 0.0
    def _end(r: np.ndarray, right: bool):
        if r.size < 2: return None
        i0, i1 = (int(r[0]), int(r[1])) if right else (int(r[-2]), int(r[-1]))
        if (dt_e := float(t[i1] - t[i0])) < 0.5 * dt_sw and r.size >= 3:
            i0, i1 = (int(r[0]), int(r[2])) if right else (int(r[-3]), int(r[-1])); dt_e = float(t[i1] - t[i0])
        if dt_e <= 1e-12: return None
        ei = int(r[0] if right else r[-1]); bm, bs = _robust(br[r[:min(r.size, bw)]] if right else br[r[-min(r.size, bw):]])
        return int(sw[ei]), float(t[ei]), 0.5 * float(t[i0] + t[i1]), coords[ei], (coords[i1] - coords[i0]) / dt_e, 2.0 * (sig_pos * sig_pos) / (dt_e * dt_e), bm, max(bs, rel_b * abs(bm))
    L_ends, R_ends = {k: f for k, r in rows.items() if (f := _end(r, False)) is not None}, {k: f for k, r in rows.items() if (f := _end(r, True)) is not None}
    by_L: dict[int, list[tuple[float, int, bool]]] = {}; by_R: dict[int, list[tuple[float, int, bool]]] = {}
    for kl, (sl, tl, tvl, pl, vl, vvl, bl, bsl) in L_ends.items():
        for kr, (sr_i, tr_i, tvr, pr, vr, vvr, br_v, bsr) in R_ends.items():
            if kl == kr or not (1 <= sr_i - sl <= max_gap + 1): continue
            dt, dtv, gap = tr_i - tl, tvr - tvl, sr_i - sl - 1
            if dt <= 0 or dtv <= 0 or float(np.linalg.norm(pr - pl)) > (gap + 1) * 2.0 * sr_m: continue
            a_imp = (vr - vl) / dtv; d_acc = float(np.linalg.norm(a_imp / np.maximum(np.sqrt((vvl + vvr) / (dtv * dtv) + a_sd ** 2), 1e-12)))
            v_mid = 0.5 * ((vl + a_imp * (tl - tvl)) + (vr - a_imp * (tvr - tr_i)))
            d_pos = float(np.linalg.norm(((pr - pl) - v_mid * dt) / np.maximum(np.sqrt(2.0 * sig_pos ** 2 + (0.5 * dt) ** 2 * (vvl + vvr) + (0.25 * a_sd * dt * dt) ** 2), 1e-12)))
            b_den = math.hypot(bsl, bsr); d_b = 0.0 if abs(br_v - bl) <= 1e-12 else (abs(br_v - bl) / b_den if b_den > 0 else math.inf)
            sc, ok = math.sqrt(d_pos * d_pos + d_acc * d_acc + d_b * d_b), (d_pos <= g_vec and d_acc <= g_vec and d_b <= 4.0)
            by_L.setdefault(kl, []).append((sc, kr, ok)); by_R.setdefault(kr, []).append((sc, kl, ok))
    for lst in (*by_L.values(), *by_R.values()): lst.sort(key=lambda x: x[0])
    pairs = sorted((lst[0][0], kl, kr) for kl, lst in by_L.items() if lst[0][2] and by_R[kr := lst[0][1]][0][1] == kl
                   and (len(lst) == 1 or lst[0][0] < 0.5 * lst[1][0]) and (len(by_R[kr]) == 1 or lst[0][0] < 0.5 * by_R[kr][1][0]))
    parent, sw_sets = {k: k for k in rows}, {k: set(sw[r].tolist()) for k, r in rows.items()}
    def _find(x: int) -> int:
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for _, kl, kr in pairs:
        if (rl := _find(kl)) != (rr := _find(kr)) and not (sw_sets[rl] & sw_sets[rr]):
            parent[rr] = rl; sw_sets[rl] |= sw_sets[rr]
    for k in rows:
        if (rt := _find(k)) != k: tid[tid == k] = rt
    return tid


def link_positions(positions: dict[str, np.ndarray], pos_meta: dict[str, Any], setup: dict[str, Any],
                   link_cfg: dict[str, Any], sweep_range: tuple[int, int] | None = None, b_window: int | None = None,
                   trim_dz_sl: float | None = None, *, relax_raw_cap: bool = True, look: tuple[Any, ...] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Link per-sweep positions into tracks with consecutive 0-based IDs in input row order. sweep_range: the run's
    first and last complete sweep, for the final-track step (default: the first and last sweep with a position).
    b_window: observations of brightness history (brightness_window), needed when link.brightness_weight > 0.
    link.young_brightness: a track too young for a brightness scatter of its own (fewer than 3 observations) uses the
    median relative scatter of the run's tracks so far, so a dim one-sweep duplicate beside a particle cannot take that
    particle's next, much brighter position for free.
    trim_dz_sl: depth gap (slices) within which the final-track trim counts a position as a duplicate (default: the
    depth join's longest chain, depth.join_max_spots).
    look: what link.second_search_odds needs to read the frames again (_second_search.looker)."""
    planar, sr_m, mem, dt_sw = _validate(positions, pos_meta, setup, link_cfg)
    w_b = float(link_cfg.get("brightness_weight") or 0.0)
    _chk(w_b <= 0 or (b_window is not None and b_window >= 3), "link.brightness_weight needs b_window >= 3")
    dims = 2 if planar else 3
    raw_sc, scales = link_cfg.get("axis_scales_m"), None
    if raw_sc not in (None, "", []):
        _chk(isinstance(raw_sc, (list, tuple, np.ndarray)) and len(raw_sc) == dims
             and all(not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0 for v in raw_sc),
             f"link.axis_scales_m must have {dims} finite values > 0")
        scales = np.asarray(raw_sc, float)
    if (odds := link_cfg.get("second_search_odds")) is not None:
        _chk(float(odds) >= 1 and look is not None and not planar and w_b > 0 and link_cfg.get("final_trim_px") is not None,
             "link.second_search_odds must be at least 1 and needs depth, the frames, link.brightness_weight and link.final_trim_px")
    corrections = _correction_settings(link_cfg, planar, look)
    raw_sg, stitch_gap = link_cfg.get("stitch_max_gap_sweeps"), None
    if raw_sg not in (None, ""):
        _chk(not isinstance(raw_sg, bool) and isinstance(raw_sg, (int, np.integer)) and int(raw_sg) >= 0,
             "link.stitch_max_gap_sweeps must be integer >= 0")
        stitch_gap = int(raw_sg)
    sw, br = np.asarray(positions["sweep"], np.int64), np.asarray(positions["brightness"])
    t_s, x_px, y_px, z_sl = (np.asarray(positions[k], float) for k in ("t_s", "x_px", "y_px", "z_sl"))
    m = int(sw.shape[0])
    meta = {**{k: pos_meta[k] for k in _META_KEYS}, "method": "tool", "units": dict(TRACK_UNITS),
            "planar_only": planar, "origin_m": list(pos_meta["origin_m"]),
            "axis_signs": list(pos_meta["axis_signs"])}
    if w_b > 0: meta["brightness_weight"] = w_b  # tracks made with the term record it; calibrate refuses them
    if scales is not None: meta["axis_scales_m"] = [float(v) for v in scales]
    if stitch_gap is not None: meta["stitch_max_gap_sweeps"] = stitch_gap
    if m == 0:
        return {"frame": sw, "t_s": t_s, "x_px": x_px, "y_px": y_px, "z_sl": z_sl,
                "track_id": np.empty(0, np.int64), "brightness": br}, meta
    xm, ym, zm = C.pixels_to_meters(x_px, y_px, z_sl, pos_meta)
    coords = np.column_stack([xm, ym]) if planar else np.column_stack([xm, ym, zm])
    v_max, hist, vel, b_hist, b_stat, b_rel = sr_m / dt_sw, {}, {}, {}, {}, {}
    young: dict[int, float] = {}  # b_rel: each track's last scatter / median; young: median of the tracks without one
    pred = lambda t1, ps: [p.pos if (v := vel.get(int(p.track.id))) is None
                           else p.pos + v * ((int(t1) - int(p.t)) * dt_sw) for p in ps]
    tp.quiet()
    linker = _BoundedLinker(vel_map=vel, dt_sweep=dt_sw, b_stat=b_stat, b_weight=w_b, axis_scales=scales,
                            relax_raw_cap=relax_raw_cap, search_range=sr_m, memory=mem, predictor=pred,
                            adaptive_stop=_ADAPTIVE_STOP_FRAC * sr_m, adaptive_step=_ADAPTIVE_STEP)
    by_sw: dict[int, list[int]] = {}
    for i, sv in enumerate(sw.tolist()): by_sw.setdefault(sv, []).append(i)
    raw_ids, s_min, s_max = np.empty(m, np.int64), int(sw.min()), int(sw.max())
    for s in range(s_min, s_max + 1):
        idxs = by_sw.get(s)
        c_sw, t_sw = (coords[idxs], t_s[idxs]) if idxs else (np.empty((0, dims)), np.empty(0))
        ext = {"t_s": t_sw} if w_b <= 0 else {"t_s": t_sw, "b": br[idxs].astype(float) if idxs else np.empty(0)}
        (linker.init_level if s == s_min else linker.next_level)(c_sw, s, extra_data=ext)
        if idxs:
            pids = np.asarray(linker.particle_ids, np.int64); raw_ids[idxs] = pids
            if w_b > 0:
                for pid, bv in zip(pids.tolist(), br[idxs].tolist()):
                    (bq := b_hist.setdefault(pid, deque(maxlen=b_window))).append(float(bv))
                    st = _robust(np.asarray(bq)); [d.pop(pid, None) for d in (b_stat, b_rel, young)]
                    if len(bq) >= 3 and st[1] > 0:
                        b_stat[pid] = st
                        if st[0] > 0: b_rel[pid] = st[1] / st[0]
                    elif st[0] > 0: young[pid] = st[0]
                if link_cfg.get("young_brightness"):  # after the whole sweep (no row order in it), tracks in a gap too
                    [b_stat.pop(k, None) for k in young]
                    if b_rel: rel = float(np.median(list(b_rel.values()))); b_stat.update({k: (b, rel * b) for k, b in young.items()})
            for pid, pos_i, tv in zip(pids.tolist(), c_sw, t_sw.tolist()):
                dq = hist.setdefault(pid, deque(maxlen=2))
                if not dq: dq.append((pos_i, tv)); continue
                if tv - dq[-1][1] <= 0: continue
                if (vn := _velocity(dq, pos_i, tv, dt_sw, v_max)) is not None: vel[pid] = vn
                dq.append((pos_i, tv))
    id_map, tid = {}, np.empty(m, np.int64)
    for i in np.lexsort((np.arange(m), sw)): tid[i] = id_map.setdefault(int(raw_ids[i]), len(id_map))
    out = {"frame": sw, "t_s": t_s, "x_px": x_px, "y_px": y_px, "z_sl": z_sl, "track_id": tid, "brightness": br}
    if link_cfg.get("edge_trim"):
        keep = _in_frame(out, setup, b_window)
        out, coords = {k: v[keep] for k, v in out.items()}, coords[keep]
    if link_cfg.get("final_trim_px") is None and stitch_gap is None: return out, meta
    if link_cfg.get("final_trim_px") is None:
        out["track_id"] = _stitch_tracks(out, coords, dt_sw, sr_m, stitch_gap, scales, b_window)
    else:
        keep = _trim_ends(out, float(link_cfg["final_trim_px"]),
                          None if planar else float(trim_dz_sl if trim_dz_sl is not None else join_max_spots()))
        out, coords_k = {k: v[keep] for k, v in out.items()}, coords[keep]
        out["track_id"] = _merge_interleaved(out, coords_k, sr_m, mem, dt_sw)
        if stitch_gap is not None:
            out["track_id"] = _stitch_tracks(out, coords_k, dt_sw, sr_m, stitch_gap, scales, b_window)
        k_min = int(link_cfg.get("final_min_sweeps") or 1)
        ids, inv = np.unique(out["track_id"], return_inverse=True)
        lo, hi = np.full(ids.size, s_max), np.full(ids.size, s_min)
        np.minimum.at(lo, inv, out["frame"]); np.maximum.at(hi, inv, out["frame"])
        e0, e1 = sweep_range or (s_min, s_max)
        keep = ((hi - lo + 1 >= k_min) | (lo == e0) | (hi == e1))[inv]
        out, coords_k = {k: v[keep] for k, v in out.items()}, coords_k[keep]
        if odds is not None:
            ss = SecondSearch(out, *look, b_window); meta["second_search_filled"] = ss.run(float(odds)); out = ss.tracks()
            coords_k = np.column_stack(C.pixels_to_meters(out["x_px"], out["y_px"], out["z_sl"], pos_meta))
        if link_cfg.get("final_exchange_sweeps") is not None:
            _chk(link_cfg.get("final_exchange_sd") is not None, "link.final_exchange_sweeps needs link.final_exchange_sd")
            out["track_id"] = _exchange(out, coords_k, sr_m, mem, int(link_cfg["final_exchange_sweeps"]),
                                        float(link_cfg["final_exchange_sd"]), planar,
                                        int(link_cfg.get("final_exchange_min_signals") or 1))
        if link_cfg.get("identity_odds") is not None:
            _chk(w_b > 0 and float(link_cfg["identity_odds"]) >= 1, "link.identity_odds must be at least 1 and needs link.brightness_weight")
            out["track_id"] = _untangle(out, coords_k, sr_m, mem, b_window, float(link_cfg["identity_odds"]), stitch_gap or 0)
    out = _number_tracks(out)
    if corrections:
        out = _number_tracks(_correct(out, pos_meta, setup, corrections, link_cfg["correction_scales"], look, dt_sw,
                                      (sweep_range[1] if sweep_range else int(sw.max())) + 1, b_window))
    return out, meta


def _number_tracks(tr: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Track IDs 0, 1, ... in order of each track's first row (by sweep, then by row)."""
    id_map, tid = {}, np.empty(tr["frame"].size, np.int64)
    for i in np.lexsort((np.arange(tid.size), tr["frame"])):
        tid[i] = id_map.setdefault(int(tr["track_id"][i]), len(id_map))
    return {**tr, "track_id": tid}


# The corrections after linking:
# setting -> entries of link.correction_scales it reads. They run in this order.
_CORRECTIONS = {"join_cut_tracks": ("inside_px", "cut_brightness_log"), "refit_odds": _link_frames.REFIT_KEYS, "motion_exchange_odds": _link_motion.EXCHANGE_KEYS,
                "edge_drop_probability": _link_frames.EDGE_KEYS}
_SCALE_LENGTHS = {"spot_log_width_px": 2, "row_noise": 3, "motion_row_noise": 3, "prediction_floor": 3, "move_min": 3, "pair_ranges_mm": 0}  # 0: one or more


def _correction_settings(link_cfg: dict[str, Any], planar: bool, look: tuple[Any, ...] | None) -> dict[str, Any]:
    """The corrections switched on, after checking their values, prerequisites and the entries of link.correction_scales they read."""
    on = {k: v for k in _CORRECTIONS if (v := link_cfg.get(k)) is not None and v is not False}
    if not on:
        return on
    names = ", ".join(f"link.{k}" for k in on)
    _chk(on.get("join_cut_tracks", True) is True, "link.join_cut_tracks must be true or empty")
    _chk(all(float(on[k]) >= 1 for k in ("refit_odds", "motion_exchange_odds") if k in on), "link.refit_odds and link.motion_exchange_odds must be at least 1")
    _chk("edge_drop_probability" not in on or 0 < float(on["edge_drop_probability"]) < 1, "link.edge_drop_probability must lie between 0 and 1")
    _chk(not planar and link_cfg.get("final_trim_px") is not None, f"{names} need depth and link.final_trim_px")
    _chk(not ({"refit_odds", "edge_drop_probability"} & set(on)) or (link_cfg.get("second_search_odds") is not None and look is not None),
         "link.refit_odds and link.edge_drop_probability need link.second_search_odds and the frames")
    sc = link_cfg.get("correction_scales") or {}
    need = sorted({e for k in on for e in _CORRECTIONS[k]})
    _chk(not (miss := [e for e in need if e not in sc]), f"link.correction_scales misses {', '.join(miss)}, read by {names}")
    for e in need:
        n, v = _SCALE_LENGTHS.get(e), sc[e]
        vals = [v] if n is None else list(v) if isinstance(v, (list, tuple)) else []
        ok = len(vals) == n if n else len(vals) >= 1
        ok = ok and all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) for x in vals)
        ok = ok and (vals[0] < vals[1] if e == "spot_log_width_px" else all(x > 0 for x in vals))
        ok = ok and (e != "pair_ranges_mm" or all(a < b for a, b in zip(vals, vals[1:])))
        _chk(ok, f"link.correction_scales.{e} must be " + {2: "two numbers, the smaller first", 3: "three numbers above 0", 0: "numbers above 0, rising"}.get(n, "a number above 0"))
    return on


def _correct(tr: dict[str, np.ndarray], pos_meta: dict[str, Any], setup: dict[str, Any], on: dict[str, Any], scales: dict[str, Any],
             look: tuple[Any, ...] | None, dt_sw: float, n_sweeps: int, b_window: int | None) -> dict[str, np.ndarray]:
    """The corrections switched on, in order: cut tracks joined, odd rows refitted in the frames, exchanges tested with predicted paths, edge rows dropped."""
    if "join_cut_tracks" in on:
        tr = _join_cut_tracks(tr, pos_meta, int(setup["camera"]["width_px"]), int(setup["camera"]["height_px"]), scales)
    if "refit_odds" in on:
        tr = _link_frames.refit_odd_rows(tr, pos_meta, look, dt_sw, n_sweeps, float(on["refit_odds"]), scales)
    if "motion_exchange_odds" in on:
        tr = _link_motion.exchange_by_motion(tr, pos_meta, dt_sw, n_sweeps, float(on["motion_exchange_odds"]), scales)
    if "edge_drop_probability" in on:
        tr = _link_frames.drop_edge_rows(tr, pos_meta, look, dt_sw, n_sweeps, b_window, float(on["edge_drop_probability"]), scales)
    return tr


def _join_cut_tracks(tr: dict[str, np.ndarray], pos_meta: dict[str, Any], width_px: int, height_px: int, scales: dict[str, Any], reach: int = 2) -> dict[str, np.ndarray]:
    """Step 1 of the corrections (link.join_cut_tracks): one particle whose track was cut on one spot. Piece b continues piece a when b starts between
    reach - 1 sweeps before and reach + 1 sweeps after a ends, both ends lie at least inside_px inside the image, the path through the cut bends no more
    than 6 times the run's bend scatter (with 0.5 added per row left out: up to 2 rows at the end of a and the start of b may be dropped to smooth
    it) and the brightness levels on both sides agree within cut_brightness_log (log). Pieces of at least 5 rows; the cheapest joins first, each piece
    end used once. Rows doubled at the cut are left to the refit. Unchanged when no track has 60 rows."""
    if not _link_motion.learnable(tr):
        return tr
    x, y = np.asarray(tr["x_px"]), np.asarray(tr["y_px"])
    inner = np.minimum.reduce([x + 0.5, width_px - 0.5 - x, y + 0.5, height_px - 0.5 - y])
    X = 1e3 * np.column_stack(C.pixels_to_meters(tr["x_px"], tr["y_px"], tr["z_sl"], pos_meta))  # mm
    in_px, lb_tol = float(scales["inside_px"]), float(scales["cut_brightness_log"])
    sw, tid = np.asarray(tr["frame"]), np.asarray(tr["track_id"]).copy()
    lb = np.log(np.maximum(np.asarray(tr["brightness"], float), 1.0))
    keep = np.ones(sw.size, bool)
    rows = {int(k): (lambda r: r[np.argsort(sw[r])])(np.flatnonzero(tid == k)) for k in np.unique(tid)}

    def bend(r: np.ndarray) -> np.ndarray:
        v = np.diff(X[r], axis=0) / np.diff(sw[r])[:, None]
        return np.diff(v, axis=0) / (0.5 * (sw[r][2:] - sw[r][:-2]))[:, None]

    sa = 1.4826 * np.median(np.abs(np.concatenate([bend(r) for r in rows.values() if r.size > 20])), axis=0)
    cand = []
    for a, ra in rows.items():
        for b, rb in rows.items():
            if a == b or ra.size < 5 or rb.size < 5:
                continue
            e, s = sw[ra[-1]], sw[rb[0]]
            if not -reach < s - e <= reach + 1 or min(inner[ra[-1]], inner[rb[0]]) < in_px:
                continue
            best = None
            for i in range(0, 3):  # rows left out at the end of a and at the start of b
                for j in range(0, 3):
                    p, q = ra[:ra.size - i][-4:], rb[j:][:4]
                    if sw[q[0]] <= sw[p[-1]] or sw[q[0]] - sw[p[-1]] > reach + 2:
                        continue
                    c = float(np.abs(bend(np.r_[p, q]) / sa).max()) + 0.5 * (i + j)
                    if best is None or c < best[0]:
                        best = (c, i, j)
            if best and best[0] < 6 and abs(np.median(lb[ra[-15:-1]]) - np.median(lb[rb[1:15]])) < lb_tol:
                cand.append((*best, a, b))
    used_a, to = set(), {}
    for c, i, j, a, b in sorted(cand):
        if a in used_a or b in to:
            continue
        used_a.add(a)
        to[b] = a
        keep[rows[a][rows[a].size - i:]] = False
        keep[rows[b][:j]] = False
    for b in to:
        a = to[b]
        while a in to:
            a = to[a]
        tid[rows[b]] = a
    return {**{k: np.asarray(v)[keep] for k, v in tr.items()}, "track_id": tid[keep]}

def _in_frame(tr: dict[str, np.ndarray], setup: dict[str, Any], b_window: int | None) -> np.ndarray:
    """Kept rows after dropping positions of particles whose centre has left the frame while their spot still lights its
    edge rows. The detector cannot place a centre outside the frame, so it pins it to the edge (within 0.001 px); and a
    centre on the edge leaves half of its light on the sensor, so a position within 3 spot sigmas of the edge with less
    than half its track's brightness is one outside. A track's brightness is the median of its b_window observations
    nearest in time at least 3 spot sigmas inside the frame; with fewer than 3 of them only pinned positions are dropped."""
    cam, rim = setup["camera"], 3.0 * float(setup["optics"]["spot_sigma_px"]); x, y, br = (np.asarray(tr[k], float) for k in ("x_px", "y_px", "brightness"))
    d = np.minimum.reduce([x + 0.5, float(cam["width_px"]) - 0.5 - x, y + 0.5, float(cam["height_px"]) - 0.5 - y])
    keep = d > 1e-3
    for k in np.unique(tr["track_id"][(d < rim) & keep]):
        own = np.flatnonzero(tr["track_id"] == k); inner = own[d[own] >= rim]
        if inner.size < 3: continue
        for i in own[(d[own] < rim) & keep[own]]:
            near = inner[np.argsort(np.abs(tr["frame"][inner] - tr["frame"][i]), kind="stable")][:b_window or inner.size]
            keep[i] = br[i] >= 0.5 * float(np.median(br[near]))
    return keep

def _trim_ends(tr: dict[str, np.ndarray], d_px: float, dz_sl: float | None = None) -> np.ndarray:
    """Kept rows after dropping, one at a time, a piece's first or last position that lies within d_px laterally (and,
    with depth, within dz_sl slices in depth) of another piece's position in the same sweep: the shorter piece's first,
    then the later start, then the higher id."""
    sw, tid, x, y, z = tr["frame"], tr["track_id"], tr["x_px"], tr["y_px"], tr["z_sl"]
    keep, by_sw = np.ones(sw.size, bool), {}
    rows = {int(t): sorted(np.flatnonzero(tid == t).tolist(), key=lambda i: sw[i]) for t in np.unique(tid)}
    for i, s in enumerate(sw.tolist()): by_sw.setdefault(s, set()).add(i)
    def near(i: int) -> float:
        o = [j for j in by_sw[int(sw[i])] if tid[j] != tid[i] and (dz_sl is None or abs(z[j] - z[i]) <= dz_sl)]
        return float(np.min(np.hypot(x[o] - x[i], y[o] - y[i]))) if o else math.inf
    while True:
        cand = [(len(rr), -int(sw[rr[0]]), -t, i) for t, rr in rows.items() if rr
                for i in {rr[0], rr[-1]} if near(i) < d_px]
        if not cand: return keep
        *_, t_neg, i = min(cand)
        keep[i] = False; rows[-t_neg].remove(i); by_sw[int(sw[i])].discard(i)

def _exchange(tr: dict[str, np.ndarray], coords: np.ndarray, sr_m: float, mem: int, win: int, sd_min: float,
              planar: bool, min_signals: int = 1) -> np.ndarray:
    """Track ids after the identity check at encounters, in time order on the ids already corrected: an encounter
    is a run of sweeps in which two tracks come within the search radius laterally (runs at most mem + 1 sweeps
    apart are one); each track's depth (not planar) and brightness are averaged over `win` sweeps before it and after
    it, mem sweeps left out either side; a signal votes when the two tracks' means before differ by at least sd_min
    pooled standard deviations, for the exchange when the after-means fit the exchanged tracks better; when every
    vote (at least one) is for the exchange, the two tracks exchange their rows from the sweep in the encounter
    that leaves both smoothest (least summed squared second difference of position over consecutive sweeps there).
    At least min_signals signals must vote. A window with fewer than half its sweeps observed on either track leaves
    the encounter as linked."""
    sw, tid = tr["frame"], tr["track_id"].copy()
    sig = [np.asarray(tr["brightness"], float)] + ([] if planar else [np.asarray(tr["z_sl"], float)])
    def rows(k: int) -> np.ndarray:
        r = np.flatnonzero(tid == k); return r[np.argsort(sw[r], kind="stable")]
    def encounters() -> list[tuple[int, int, int, int]]:  # (first sweep, track, track, last sweep), in time order
        enc: list[list[int]] = []
        for a in np.unique(tid).tolist():
            for b in np.unique(tid).tolist():
                if b <= a: continue
                ra, rb = rows(a), rows(b); at = dict(zip(sw[rb].tolist(), rb.tolist()))
                for s in [int(sw[i]) for i in ra if (j := at.get(int(sw[i]))) is not None
                          and float(np.linalg.norm(coords[i, :2] - coords[j, :2])) < sr_m]:
                    if enc and enc[-1][2:] == [a, b] and s - enc[-1][1] <= mem + 1: enc[-1][1] = s
                    else: enc.append([s, s, a, b])
        return sorted((e0, a, b, e1) for e0, e1, a, b in enc)
    todo = encounters()
    while todo:
        s0, a, b, s1 = todo.pop(0); done = (s0, a, b)
        ra, rb = rows(a), rows(b)
        win_r = {(k, w): r[(sw[r] >= lo) & (sw[r] < hi)] for k, r in ((a, ra), (b, rb))
                 for w, (lo, hi) in (("b", (s0 - mem - win, s0 - mem)), ("a", (s1 + mem + 1, s1 + mem + 1 + win)))}
        if min(v.size for v in win_r.values()) < max(2, (win + 1) // 2): continue
        votes = []
        for x in sig:
            mu = {k: float(np.mean(x[v])) for k, v in win_r.items()}
            sd = float(np.sqrt(np.mean([np.var(x[v], ddof=1) for v in win_r.values()])))
            if mu[(a, "b")] == mu[(b, "b")] or abs(mu[(a, "b")] - mu[(b, "b")]) < sd_min * sd: continue
            votes.append(abs(mu[(a, "a")] - mu[(b, "b")]) + abs(mu[(b, "a")] - mu[(a, "b")])
                         < abs(mu[(a, "a")] - mu[(a, "b")]) + abs(mu[(b, "a")] - mu[(b, "b")]))
        if len(votes) < max(1, min_signals) or not all(votes): continue
        def rough(c: int) -> float:
            tot = 0.0
            for p, q in ((ra, rb), (rb, ra)):
                r = np.concatenate([p[sw[p] < c], q[sw[q] >= c]]); r = r[(sw[r] >= s0 - mem) & (sw[r] <= s1 + mem)]
                r = r[np.argsort(sw[r], kind="stable")]
                tot += sum(float(np.sum((coords[r[k + 1]] - 2 * coords[r[k]] + coords[r[k - 1]]) ** 2))
                           for k in range(1, r.size - 1) if sw[r[k + 1]] - sw[r[k - 1]] == 2)
            return tot
        c = min(range(s0, s1 + 2), key=lambda c: (rough(c), c))
        ma, mb = (tid == a) & (sw >= c), (tid == b) & (sw >= c)
        tid[ma], tid[mb] = b, a
        todo = [e for e in encounters() if e[:3] > done]  # the rest, found again on the corrected ids
    return tid

def _untangle(tr: dict[str, np.ndarray], coords: np.ndarray, sr_m: float, mem: int, win: int, odds: float,
              gap: int = 0) -> np.ndarray:
    """Track ids after the identity check at close passes, in time order. After every repair the passes are found again
    on the corrected ids, and each is judged once in the form it then has, so at the end every pass stands judged. A pass is a run of
    sweeps in which two tracks come within the search radius (runs at most mem + 1 sweeps apart are one). Two repairs, each
    made when it is at least `odds` times likelier than the rows as linked: the two tracks exchange their rows from one
    sweep in the pass on, judged by each track's median log brightness over 4 win sweeps before against after the pass
    and by how smooth both paths are; or they exchange them for at most mem + 1 sweeps inside the pass, judged by
    the paths and each observation's brightness. Every noise is a median over the run's own tracks, away from the passes for
    the paths and single brightness values; these two terms are Student-t with 4 degrees of freedom, so one bad position
    cannot decide. A brightness that is not positive, or too few observations, leaves the rows as linked."""
    sw, tid = np.asarray(tr["frame"]) - int(np.min(tr["frame"], initial=0)), np.asarray(tr["track_id"]).copy()
    ids, k = np.unique(tid, return_inverse=True); n, K, W, lim = int(sw.max(initial=0)) + 1, ids.size, 4 * win, math.log(odds)
    row = np.full((K, n), -1); row[k, sw] = np.arange(sw.size)
    br = np.append(np.asarray(tr["brightness"], float), np.nan); lb = np.log(np.where(br > 0, br, np.nan)); X = np.vstack([coords, np.full(coords.shape[1], np.nan)])
    def passes() -> list[tuple[int, float, int, int, int]]:  # (first sweep, least distance, track, track, last sweep)
        out = []
        for a in range(K - 1):
            d = np.linalg.norm(X[row[a + 1:]] - X[row[a]], axis=2); near = d < sr_m
            for j in np.flatnonzero(near.any(axis=1)):
                s = np.flatnonzero(near[j])
                out += [(int(g[0]), float(d[j, g].min()), a, a + 1 + int(j), int(g[-1])) for g in np.split(s, np.flatnonzero(np.diff(s) > mem + 1) + 1)]
        return sorted(out)
    def bend(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # acceleration per sweep^2 over three observations, their sweeps
        s = np.flatnonzero(r >= 0)
        if s.size < 3: return np.empty((0, X.shape[1])), np.empty((0, 3), int)
        v = np.diff(X[r[s]], axis=0) / np.diff(s)[:, None]; return np.diff(v, axis=0) / (0.5 * (s[2:] - s[:-2]))[:, None], np.column_stack([s[:-2], s[1:-1], s[2:]])
    def level(t: int, lo: int, hi: int) -> float:
        r = row[t, max(lo, 0):max(hi, 0)]; r = r[r >= 0]; return float(np.median(lb[r])) if r.size >= 5 else math.nan
    busy = np.zeros((K, n), bool)
    for s0, _, a, b, s1 in passes(): busy[[a, b], s0:s1 + 1] = True
    quiet = [(v[~busy[t, s].any(axis=1)], np.diff(lb[row[t]])[~(busy[t, 1:] | busy[t, :-1])]) for t in range(K) for v, s in [bend(row[t])]]
    step = [level(t, c + mem, c + mem + W) - level(t, c - W, c) for t in range(K) for c in range(W, n - W, win) if not busy[t, c - mem:c + 2 * mem].any()]
    acc, one, step = np.concatenate([q[0] for q in quiet] or [np.empty((0, X.shape[1]))]), np.concatenate([q[1] for q in quiet] or [np.empty(0)]), [v for v in step if v == v]
    if len(acc) < 30 or len(step) < 30: return tid
    s_acc, s_one, s_step = 1.4826 * np.median(np.abs(acc), axis=0), 1.0484 * float(np.nanmedian(np.abs(one))), 1.4826 * float(np.median(np.abs(step)))
    if not (np.all(s_acc > 0) and s_one > 0 and s_step > 0): return tid
    nu = 0.5 * (4 + X.shape[1])
    def cost(ra: np.ndarray, rb: np.ndarray, mid: tuple[float, float] | None) -> float:  # mid: the tracks' brightness levels
        c = 0.0
        for r, m in zip((ra, rb), mid or (None, None)):
            c += nu * float(np.sum(np.log1p(np.sum((bend(r)[0] / s_acc) ** 2, axis=1) / 4)))
            if m is not None: c += 2.5 * float(np.sum(np.log1p(((lb[r[r >= 0]] - m) / s_one) ** 2 / 4)))
        return c
    def swapped(a: int, b: int, lo: int, hi: int, c1: int, c2: int) -> tuple[np.ndarray, np.ndarray]:
        ra, rb = row[a, lo:hi].copy(), row[b, lo:hi].copy(); w = slice(max(c1 - lo, 0), max(c2 - lo, 0)); ra[w], rb[w] = rb[w].copy(), ra[w].copy(); return ra, rb
    todo, seen, pad = passes(), set(), 2 * (max(mem, gap) + 1)  # pad: holds two observations either side
    while todo:
        s0, _, a, b, s1 = todo.pop(0); lo, hi, far = max(s0 - pad, 0), min(s1 + pad + 1, n), slice(max(s0 - W - pad, 0), s1 + W + pad + 1)
        if (form := (s0, s1, *sorted((row[a, far].tobytes(), row[b, far].tobytes())))) in seen: continue
        seen.add(form); A0, B0, A1, B1 = level(a, s0 - W, s0), level(b, s0 - W, s0), level(a, s1 + 1, s1 + 1 + W), level(b, s1 + 1, s1 + 1 + W)
        if not math.isnan(A0 + B0 + A1 + B1):
            gain = ((A1 - A0) ** 2 + (B1 - B0) ** 2 - (A1 - B0) ** 2 - (B1 - A0) ** 2) / (2 * s_step ** 2); keep = cost(row[a, lo:hi], row[b, lo:hi], None)
            path, c = min((cost(*swapped(a, b, lo, hi, c, hi), None), c) for c in range(s0, s1 + 2))
            if gain + keep - path > lim: row[a, c:], row[b, c:] = row[b, c:].copy(), row[a, c:].copy(); todo = passes(); continue
        mid = tuple(float(np.nanmedian(lb[r])) for r in (row[a, max(s0 - W, 0):s1 + W + 1], row[b, max(s0 - W, 0):s1 + W + 1]))
        path, c1, c2 = min((cost(*swapped(a, b, lo, hi, c1, c2), mid), c1, c2) for c1 in range(s0, s1 + 1) for c2 in range(c1 + 1, min(c1 + mem, s1) + 2))
        if cost(row[a, lo:hi], row[b, lo:hi], mid) - path > lim: row[a, c1:c2], row[b, c1:c2] = row[b, c1:c2].copy(), row[a, c1:c2].copy(); todo = passes()
    t, s = np.nonzero(row >= 0); tid[row[t, s]] = ids[t]
    return tid

def _velocity(dq: deque, pos_i: np.ndarray, tv: float, dt_sw: float, v_max: float) -> np.ndarray | None:
    """The linker's track velocity on appending (pos_i, tv) to the track's last two observations dq (oldest first,
    tv after the last): from the last observation, or across a step shorter than half a sweep from the older one,
    capped at v_max; None keeps the previous velocity."""
    dt1 = tv - dq[-1][1]
    vn = ((pos_i - dq[-1][0]) / dt1 if dt1 >= 0.5 * dt_sw else (
        (pos_i - dq[0][0]) / (tv - dq[0][1]) if (len(dq) == 2 and tv > dq[0][1]) else None))
    if vn is None: return None
    return vn * (v_max / spd) if (spd := float(np.linalg.norm(vn))) > v_max else vn

def _predictions(pts: np.ndarray, t: np.ndarray, sw: np.ndarray, dt_sw: float, v_max: float) -> list[Any]:
    """The linker's prediction of each observation of one track from those before it (rows in sweep order), as its
    gate computes it: the last position moved by the track's velocity (_velocity; none yet: not moved) over the elapsed
    time, or over the elapsed sweeps at the nominal period when the time does not increase. None for the first."""
    dq, v, out = deque(maxlen=2), None, [None]
    for k in range(len(t)):
        if k:
            dt = (t[k] - t[k - 1]) if t[k] > t[k - 1] else (sw[k] - sw[k - 1]) * dt_sw
            out.append(pts[k - 1] if v is None else pts[k - 1] + v * dt)
        if dq and t[k] - dq[-1][1] <= 0: continue
        if dq and (vn := _velocity(dq, pts[k], t[k], dt_sw, v_max)) is not None: v = vn
        dq.append((pts[k], t[k]))
    return out

def _merge_interleaved(tr: dict[str, np.ndarray], coords: np.ndarray, sr_m: float, mem: int,
                       dt_sw: float) -> np.ndarray:
    """Track ids after merging, one pair at a time (smallest overlap first), pieces A and B where B starts inside A's
    span (ending after it, or inside it: a piece in a gap A bridges), the overlap is at most `mem` sweeps, they share
    no sweep, every link of the merged track is at most mem + 1 sweeps long, merging lowers the linker's own cost (the
    merged track's summed squared link lengths below those of A and B plus one unlinked start, which costs the search
    radius squared, the linker's no-link cost), and every link the merge creates passes the linker's prediction gate:
    within the search radius of the merged track's motion prediction (its last position moved by the linker's
    velocity from its observations so far). The linker's cap on the raw step (the search radius per sweep) is not
    applied."""
    sw, t, tid = tr["frame"], np.asarray(tr["t_s"], float), tr["track_id"].copy()
    cost = lambda seq: float(np.sum((coords[seq[1:]] - coords[seq[:-1]]) ** 2))
    def gated(seq: np.ndarray, own: set[tuple[int, int]]) -> bool:
        pred, s = _predictions(coords[seq], t[seq], sw[seq], dt_sw, sr_m / dt_sw), seq.tolist()
        return all(float(np.linalg.norm(coords[s[k]] - pred[k])) <= sr_m for k in range(1, len(s))
                   if (s[k - 1], s[k]) not in own)
    while True:
        rows = {int(k): (r := np.flatnonzero(tid == k))[np.argsort(sw[r], kind="stable")] for k in np.unique(tid)}
        span, sets, cand = {t: (int(sw[r[0]]), int(sw[r[-1]])) for t, r in rows.items()}, {}, []
        for a, (a0, a1) in span.items():
            for b, (b0, b1) in span.items():
                if not a0 < b0 <= a1 or (ov := min(a1, b1) - b0 + 1) > mem: continue
                if sets.setdefault(a, set(sw[rows[a]].tolist())) & sets.setdefault(b, set(sw[rows[b]].tolist())):
                    continue
                seq = np.concatenate([rows[a], rows[b]]); seq = seq[np.argsort(sw[seq], kind="stable")]
                own = {(int(u), int(w)) for r in (rows[a], rows[b]) for u, w in zip(r[:-1], r[1:])}
                if (np.all(np.diff(sw[seq]) <= mem + 1) and cost(seq) < cost(rows[a]) + cost(rows[b]) + sr_m ** 2
                        and gated(seq, own)):
                    cand.append((ov, a, b))
        if not cand: return tid
        _, a, b = min(cand); tid[tid == b] = a

def run(args: argparse.Namespace) -> int:
    pos_p: Path | None = None; tmp: Path | None = None
    setup_s, tp_s = str(getattr(args, "setup", "") or ""), "tracker.toml"
    try:
        raw, out_s = getattr(args, "input", None), getattr(args, "out", None)
        _chk(bool(raw) and bool(setup_s) and bool(out_s), "Missing --input, --setup, or --out")
        setup_p, out_p = Path(setup_s), Path(out_s) / "tracks.npz"
        tp_p = C.tracker_settings_path(setup_p); tp_s = str(tp_p)
        pos_p = Path(raw) / "positions.npz" if Path(raw).is_dir() else Path(raw)
        _chk(pos_p.exists() and setup_p.exists() and tp_p.exists(),
             f"Missing input/setup/tracker: {pos_p}, {setup_p}, {tp_p}")
        pmeta = C.validate_format("positions", pos_p)
        setup, _ = C.load_setup(setup_p, required=C.RUN_SHEET_REQUIRED)
        trk = C.load_tracker_settings(tp_p, allow_empty=True, require_source_manifest=False); lcfg = trk["link"]
        bw = (brightness_window(trk["kinematics"], setup)
              if (float(lcfg.get("brightness_weight") or 0) > 0 or lcfg.get("stitch_max_gap_sweeps") not in (None, "")) else None)
        with np.load(pos_p, allow_pickle=False) as d: parrs = {k: d[k] for k in d.files if k != "meta_json"}
        rng, man_p = None, C.resolve_local_path(pmeta["manifest_path"], pos_p)
        if lcfg.get("final_trim_px") is not None:  # the run's complete sweeps, as contracts.map_raw_frame numbers them
            n_sw = (int(C.validate_format("manifest", man_p)["n_frames"]) - int(setup["sweep"]["phase_offset_frames"])
                    ) // int(setup["sweep"]["frames_per_sweep"])
            rng = (0, n_sw - 1)
        if lcfg.get("second_search_odds") is not None:
            _chk(C.manifest_identity(C.validate_format("manifest", man_p), man_p) == pmeta["manifest_sha256"], f"{man_p} is not the manifest of these positions")
        with (looker(setup_p, man_p, setup, trk.get("depth")) if lcfg.get("second_search_odds") is not None else contextlib.nullcontext()) as look:
            tracks, tmeta = link_positions(parrs, pmeta, setup, lcfg, rng, bw, join_max_spots(trk.get("depth")), look=look)
        tmeta["setup_path"], tmeta["setup_sha256"] = str(setup_p), C.file_sha256(setup_p)
        _chk(C.resolve_local_path(mp := tmeta["manifest_path"], pos_p).exists(),
             f"Unresolved manifest_path {mp} from {pos_p}")
        tmeta["manifest_path"] = C.rebase_manifest_path(mp, pos_p.parent, out_p)
        if tracks["frame"].size > 1:
            oi = np.lexsort((tracks["frame"], tracks["track_id"]))
            _chk(not bool(np.any((tracks["track_id"][oi][1:] == tracks["track_id"][oi][:-1])
                                 & (tracks["frame"][oi][1:] <= tracks["frame"][oi][:-1]))), "Dup sweep")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tn = tempfile.mkstemp(dir=out_p.parent, prefix=".tracks.", suffix=".tmp.npz")
        os.close(fd); tmp = Path(tn)
        np.savez(tmp, **tracks, meta_json=np.asarray(json.dumps(tmeta)))
        C.validate_format("tracks", tmp); tmp.replace(out_p); tmp = None
    except SubnetOversizeException as exc:
        return _refuse(f"Subnet oversize: {exc}", f"Lower radius in {tp_s}")
    except Exception as exc:
        return _refuse(str(exc), f"Check {pos_p or 'input'}, {setup_s or 'setup'}, {tp_s}")
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)
    return 0
