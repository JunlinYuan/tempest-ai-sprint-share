"""Fit general light-sheet depth profile and sawtooth return sweep from real camera frames alone."""
from __future__ import annotations
import math, tomllib; from pathlib import Path; from typing import Any
import numpy as np; from scipy.optimize import least_squares
from tempest_track._sheet_model import (BETA_BOUNDS, CUTOFF_BOUNDS, SHEET_METHOD_SETTINGS as _MS, TURN_SCALE_BOUNDS, WIDTH_SL_BOUNDS, SheetModel, build_sheet_model, sheet_model_weight_uncentered_array, validate_sheet_params)
from tempest_track._workers import map_pool, resolve_workers; from tempest_track.ingest import open_stack
from tempest_track.contracts import RUN_SHEET_REQUIRED, load_setup, load_tracker_settings, manifest_identity, setup_digest, validate_format
from tempest_track.measures import _refuse; from tempest_track.render import sheet_span; from tempest_track.sheet_shape import ISO_WIN, bin_profile, crossing_windows, measure_ring_window
def _turn_worker(task: tuple[Any, ...]) -> list[tuple[int, int, float, int]]:
    cfg, n_frames, sw_tasks, half = task; from tempest_track.detect import prepare_frame; out: list[tuple[int, int, float, int]] = []
    with open_stack(cfg["manifest_path"]) as st:
        for f_idx, queries in sw_tasks:
            if 0 <= f_idx < n_frames: sub, sat, _ = prepare_frame(np.asarray(st[f_idx][1]), f_idx, cfg); out.extend((c_i, j_i, r[0], s_adj) for c_i, j_i, xt, yt, s_adj in queries if (r := measure_ring_window(sub, sat, xt, yt, half)) is not None and not r[1])
    return out
_SPEC = {"sym_gaussian": ((0, 6), ("width", "shift")), "split_gaussian": ((0, 1, 6), ("width_up", "width_down", "shift")), "split_gg": ((0, 1, 2, 3, 6), ("width_up", "width_down", "beta_up", "beta_down", "shift")), "split_gg_quartic": ((0, 1, 2, 3, 4, 5, 6), ("width_up", "width_down", "beta_up", "beta_down", "cutoff_up", "cutoff_down", "shift"))}
_FULL_LO, _FULL_HI = [WIDTH_SL_BOUNDS[0], WIDTH_SL_BOUNDS[0], BETA_BOUNDS[0], BETA_BOUNDS[0], CUTOFF_BOUNDS[0], CUTOFF_BOUNDS[0], _MS["shift_sl_bounds"][0]], [WIDTH_SL_BOUNDS[1], WIDTH_SL_BOUNDS[1], BETA_BOUNDS[1], BETA_BOUNDS[1], CUTOFF_BOUNDS[1], CUTOFF_BOUNDS[1], _MS["shift_sl_bounds"][1]]
def _unpack(name: str, q: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
    v = [0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0]
    for idx, val in zip(_SPEC[name][0], q): v[idx] = float(val)
    return (v[0], v[0] if name == "sym_gaussian" else v[1], v[2], v[3], v[4], v[5], v[6])
def _bounds(name: str) -> tuple[list[float], list[float], tuple[str, ...]]: idx, labels = _SPEC[name]; return [_FULL_LO[i] for i in idx], [_FULL_HI[i] for i in idx], labels
def _pack(name: str, prev: list[float]) -> list[float]: v = [0.5 * (prev[0] + prev[1]), 0.5 * (prev[0] + prev[1]), *prev[2:]] if name == "sym_gaussian" else prev; return [v[i] for i in _SPEC[name][0]]
def _fit_one_fwd(name: str, d: np.ndarray, hd: float, b_idx: np.ndarray, ub: np.ndarray, cnt: np.ndarray, sqrt_obs: np.ndarray, nb: int, x0: list[float], *, tol: float = 1e-6, max_nfev: int = 80) -> tuple[np.ndarray, float, float, list[str]]:
    lo, hi, labels = _bounds(name); m = float(_MS["interior_margin"]); valid = b_idx >= 0; bv, cnt_u, n_bins = b_idx[valid], np.maximum(cnt[ub], 1), int(ub.size)
    def _res(q: np.ndarray) -> np.ndarray:
        hu, hdn, bu, bd, qu, qd, sh = _unpack(name, q)
        pw = sheet_model_weight_uncentered_array(d - sh - hd, d - sh + hd, build_sheet_model(hu, hdn, bu, bd, qu, qd, model=name))
        pw /= np.maximum(pw.sum(axis=1, keepdims=True), 1e-300)
        return sqrt_obs - np.sqrt(np.maximum(np.bincount(bv, weights=pw[valid], minlength=nb)[ub] / cnt_u, 0.0))
    opt = least_squares(_res, np.clip(np.asarray(x0, float), np.add(lo, 1e-4), np.subtract(hi, 1e-4)), bounds=(lo, hi), ftol=tol, xtol=tol, gtol=tol, max_nfev=max_nfev)
    rss = float(np.sum(opt.fun * opt.fun)); bic = n_bins * math.log(max(rss / n_bins, 1e-300)) + len(lo) * math.log(n_bins)
    hits = [f"{lbl}:{'hi' if v >= b - m else 'lo'}" for v, a, b, lbl in zip(opt.x, lo, hi, labels) if (v >= b - m if lbl.startswith("cutoff_") else (v <= a + m or v >= b - m))]
    if name == "split_gg_quartic" and (uo := _unpack(name, opt.x))[4] < m and uo[5] < m: hits.append("cutoff_both:lo")
    return opt.x, math.sqrt(rss / n_bins), bic, hits
def _refine_zz_peak(w_obs: np.ndarray, zc: np.ndarray, zz: np.ndarray, hd: float, sm: SheetModel, n_fwd: int) -> np.ndarray:
    z = zz.copy()
    for half_s, npt in ((0.5, 41), (0.05, 25), (0.005, 25)):
        offs = np.linspace(-half_s, half_s, npt); dg = zc[:, None, :] - (z[:, None] + offs[None, :])[:, :, None]
        pw = sheet_model_weight_uncentered_array(dg - hd, dg + hd, sm); pw /= np.maximum(pw.sum(axis=2, keepdims=True), 1e-300)
        z = np.clip(z + offs[np.argmin(np.sum((w_obs[:, None, :] - pw) ** 2, axis=2), axis=1)], 0.0, float(n_fwd - 1))
    return z
def _check_geometry(sw_fit: dict[str, Any], sw_out: dict[str, Any]) -> None:
    if sw_fit["sweep_pattern"] == "triangle" and sw_fit["sweep_direction"] == "sweep-relative": raise _refuse("sweep.sweep_direction='sweep-relative' is invalid on triangle scans", "set up_first or down_first")
    dz_f, dz_o, df, do = float(sw_fit["slice_spacing_mm"]), float(sw_out.get("slice_spacing_mm") or 0.0), str(sw_fit["sweep_direction"]), str(sw_out["sweep_direction"])
    dir_ok = (df == do) or (sw_fit["sweep_pattern"] == "sawtooth" and {df, do} <= {"up", "sweep-relative"})
    same = (dz_o > 0.0 and abs(dz_f - dz_o) <= 1e-9 * max(dz_f, dz_o) and sw_fit["sweep_pattern"] == sw_out["sweep_pattern"]
            and int(sw_fit["frames_per_sweep"]) == int(sw_out["frames_per_sweep"]) and int(sw_fit["phase_offset_frames"]) == int(sw_out["phase_offset_frames"])
            and [int(i) for i in sw_fit["forward_slice_indices"]] == [int(i) for i in sw_out["forward_slice_indices"]]
            and [int(i) for i in sw_fit["turn_slice_indices"]] == [int(i) for i in sw_out["turn_slice_indices"]] and dir_ok)
    if not same: raise _refuse("tracker setup scan geometry does not match target setup", "fit from matching scan geometry")
def _fit_turn(t_c: np.ndarray, t_j: np.ndarray, t_z: np.ndarray, t_w: np.ndarray, t_efwd: np.ndarray, sw_fit: dict[str, Any], dt_f: float, half_e: float, fwd: list[int], turn_order: list[int], sm: SheetModel, turn_bin_sl: float, n_fwd: int, x0: tuple[float, float] = (1.0, 0.0)) -> tuple[tuple[float, float], float | None, float | None, str | None]:
    if t_z.size == 0: return (1.0, 0.0), None, None, "no_turn_observations"
    groups: dict[tuple[int, int], list[int]] = {}
    for k, (j, z) in enumerate(zip(t_j, t_z)): groups.setdefault((int(j), int(math.floor(float(z) / turn_bin_sl))), []).append(k)
    kept = [np.asarray(ix, dtype=np.int64) for ix in groups.values() if len(ix) >= int(_MS["min_turn_bin_samples"])]
    if not kept: return (1.0, 0.0), None, None, "insufficient_turn_bins"
    obs_m = np.array([float(np.mean(t_w[ix])) for ix in kept], dtype=np.float64)
    def _res(ts: float, tsh: float) -> np.ndarray:
        za, zb = np.empty(len(turn_order)), np.empty(len(turn_order))
        for j, sl in enumerate(turn_order):
            sp = sheet_span({"reason": "turn", "active": False, "sweep": 0, "slice_idx": sl}, sw_fit, dt_f, half_e, fwd, turn_order, turn_scale=ts, turn_shift=tsh); assert sp is not None; za[j], zb[j] = sp
        pw = sheet_model_weight_uncentered_array(za[t_j] - t_z + sm.d_cm, zb[t_j] - t_z + sm.d_cm, sm) / np.maximum(t_efwd, 1e-12)
        return np.array([float(np.mean(pw[ix])) for ix in kept], dtype=np.float64) - obs_m
    nom = float(np.sqrt(np.mean(_res(1.0, 0.0) ** 2)))
    if len(np.unique(t_c)) < int(_MS["min_turn_crossings"]) or len(kept) < int(_MS["min_turn_bins"]): return (1.0, 0.0), nom, None, "insufficient_turn_samples"
    lo, hi = [TURN_SCALE_BOUNDS[0], -float(n_fwd)], [TURN_SCALE_BOUNDS[1], float(n_fwd)]
    r = least_squares(lambda q: _res(float(q[0]), float(q[1])), np.clip(x0, np.add(lo, 1e-4), np.subtract(hi, 1e-4)), bounds=(lo, hi), ftol=1e-6, xtol=1e-6, gtol=1e-6, max_nfev=80)
    fit, m = float(np.sqrt(np.mean(r.fun * r.fun))), float(_MS["interior_margin"])
    if any(v <= a + m or v >= b - m for v, a, b in zip(r.x, lo, hi)): return (1.0, 0.0), nom, fit, "turn_bound_hit"
    if fit > (1.0 - float(_MS["turn_rmse_min_drop"])) * nom: return (1.0, 0.0), nom, fit, "turn_rmse_drop_below_10pct"
    return (float(r.x[0]), float(r.x[1])), nom, fit, None
def _chunk_map(fn: Any, items: list[Any], args_pre: tuple[Any, ...], args_post: tuple[Any, ...], nw: int) -> list[Any]:
    if not items: return []
    n_ch = max(1, min(nw, len(items) // 8 or 1)); q, rr = divmod(len(items), n_ch)
    tasks = [(*args_pre, items[j * q + min(j, rr):(j + 1) * q + min(j + 1, rr)], *args_post) for j in range(n_ch)]
    return [row for part in ([fn(tasks[0])] if n_ch == 1 else map_pool(fn, tasks, n_ch)) for row in part]
def fit_depth_model(setup_path: Path, manifest_path: Path, tracker_path: Path, sweep_range: tuple[int, int] | None, *, workers: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit general light-sheet profile + sawtooth return sweep strictly from frames and tracker's setup."""
    from tempest_track.depth import depth_from_spots; from tempest_track.detect import detect_stack, load_detect_inputs
    if not str(tracker_path).endswith(".tracker.toml"): raise _refuse(f"--tracker-from must end with .tracker.toml (got {tracker_path})", "pass a .tracker.toml")
    t_setup = Path(str(tracker_path).removesuffix(".tracker.toml") + ".toml")
    if not t_setup.is_file(): raise _refuse(f"companion setup missing beside --tracker-from: {t_setup}", "keep <name>.toml beside <name>.tracker.toml")
    raw_fit, raw_out = tomllib.loads(t_setup.read_text("utf-8")), tomllib.loads(setup_path.read_text("utf-8"))
    vals_fit, prov_fit = load_setup(t_setup, required=RUN_SHEET_REQUIRED, strict_keys="simulation" in raw_fit)
    vals_out, _ = load_setup(setup_path, required=RUN_SHEET_REQUIRED, strict_keys="simulation" in raw_out)
    sw_fit, cam_fit, opt_fit = vals_fit["sweep"], vals_fit["camera"], vals_fit["optics"]
    if vals_fit.get("benchmark", {}).get("planar_only") or sw_fit.get("slice_spacing_mm") in (None, ""): raise _refuse("planar or missing sweep.slice_spacing_mm", "supply sweep.slice_spacing_mm")
    _check_geometry(sw_fit, vals_out["sweep"]); nw, dz = resolve_workers(workers), float(sw_fit["slice_spacing_mm"])
    cfg, man = load_detect_inputs(t_setup, manifest_path, tracker_p=tracker_path), validate_format("manifest", manifest_path)
    msha, n_frames, fps, phase = manifest_identity(man, manifest_path), int(man["n_frames"]), int(sw_fit["frames_per_sweep"]), int(sw_fit["phase_offset_frames"])
    s0, s1 = sweep_range or (0, max(0, (n_frames - phase) // fps)); fwd, turn = [int(i) for i in sw_fit["forward_slice_indices"]], [int(i) for i in sw_fit["turn_slice_indices"]]
    n_fwd, turn_order, h0 = len(fwd), sorted(i for i in turn if i > max(fwd)) + sorted(i for i in turn if i < min(fwd)), 0.5 * float(opt_fit["sheet_fwhm_mm"]) / dz
    fit_range, bin_w, end_sl = min(max(3.5 * h0, 1.5), 0.45 * (n_fwd - 1)), min(max(0.25 * h0, 0.125), 0.5), min(max(3.0 * h0, 1.5), 0.25 * (n_fwd - 1))
    if fit_range < 3.0 * bin_w: raise _refuse(f"sweep too short for depth model (fit_range={fit_range:.3f} < 3*bin_width={3*bin_w:.3f})", "use a longer sweep or legacy sheet")
    nh = math.ceil(1.4 * fit_range / bin_w); edges = np.round(np.arange(-nh, nh + 1) * bin_w, 10); cen, nb = 0.5 * (edges[:-1] + edges[1:]), edges.size - 1
    spots = detect_stack(cfg, workers=nw, frame_range=(phase + s0 * fps, phase + s1 * fps))
    pos, _ = depth_from_spots(spots, {"n_frames": n_frames, "manifest_path": str(manifest_path), "manifest_sha256": msha, "setup_path": str(t_setup)}, vals_fit, setup_path=t_setup, workers=nw, tracker_sheet=False)
    trk = load_tracker_settings(tracker_path, allow_empty=True, require_source_manifest=False); half = int(trk["detect"]["diameter_px"]) // 2; iso_px = ISO_WIN * (2 * half + 1)
    sw_i, xp, yp, zp = (np.asarray(pos[c]) for c in ("sweep", "x_px", "y_px", "z_sl")); all_by: dict[int, list[tuple[int, float, float, float]]] = {}
    for i in range(sw_i.size): all_by.setdefault(int(sw_i[i]), []).append((i, float(xp[i]), float(yp[i]), float(zp[i])))
    iso = [t for s, r in sorted(all_by.items()) if (t := (s, [(i, a, b) for i, a, b, _ in r if sum(math.hypot(a - a2, b - b2) < iso_px for _, a2, b2, _ in r) == 1]))[1]]
    got = _chunk_map(crossing_windows, iso, (cfg, sw_fit, n_frames), (half,), nw)
    sel = [(s, i, float(xp[i]), float(yp[i]), float(zp[i]), fl, zc) for s, i, fl, zc, sat in got if not sat and fl.sum() > 0.0 and end_sl <= float(zp[i]) <= n_fwd - 1 - end_sl]
    if len(sel) < int(_MS["min_crossings"]): raise _refuse(f"only {len(sel)} isolated crossings (< {int(_MS['min_crossings'])})", "use a longer sweep window or legacy sheet")
    sel_sw, zz0, fl, zc = np.array([t[0] for t in sel], np.int64), np.array([t[4] for t in sel], float), np.array([t[5] for t in sel], float), np.array([t[6] for t in sel], float)
    zz, dt_f, half_e = zz0.copy(), 1.0 / float(cam_fit["frame_rate_hz"]), 0.5 * float(cam_fit["exposure_us"]) * 1e-6; hd, w_obs, min_side = half_e / dt_f, fl / fl.sum(axis=1, keepdims=True), int(_MS["min_bins_per_side"])
    for rd, m_list in enumerate((("sym_gaussian", "split_gaussian"), ("sym_gaussian", "split_gaussian", "split_gg"), ("sym_gaussian", "split_gaussian", "split_gg"), ("sym_gaussian", "split_gaussian", "split_gg", "split_gg_quartic"))):
        d = zc - zz[:, None]; b_idx, use, obs_m, _ = bin_profile(w_obs, d, edges=edges, fit_range=fit_range, min_n=int(_MS["min_bin_samples"]))
        n_up, n_dn = int(np.sum(use & (cen < 0.0))), int(np.sum(use & (cen >= 0.0)))
        if n_up < min_side or n_dn < min_side: raise _refuse(f"insufficient populated bins (up={n_up}, down={n_dn})", "use a longer sweep window")
        ub, cnt = np.flatnonzero(use), np.bincount(b_idx[b_idx >= 0], minlength=nb); sqrt_obs = np.sqrt(np.maximum(obs_m[ub], 0.0))
        bic_by, bhits, skipped, best, prev = {}, {}, [], None, [h0, h0, 2.0, 2.0, 0.05, 0.05, 0.0]
        for name in m_list:
            if ub.size <= len(_bounds(name)[0]): skipped.append(name); continue
            xf, rf, bf, hits = _fit_one_fwd(name, d, hd, b_idx, ub, cnt, sqrt_obs, nb, _pack(name, prev), tol=1e-6 if rd == 3 else 1e-5, max_nfev=80 if rd == 3 else 50)
            bic_by[name], bhits[name] = round(bf, 6), hits
            if not hits and (best is None or bf < best["bic"]):
                u = _unpack(name, xf); prev = [u[0], u[1], u[2], u[3], max(u[4], 0.05), max(u[5], 0.05), u[6]]; best = {"name": name, "x": xf, "u": u, "rmse": rf, "bic": bf}
        if best is None: raise _refuse(f"no nested sheet model stayed strictly interior (bound_hits={bhits})", "check setup slice_spacing_mm or use legacy sheet")
        if rd < 3: zz = _refine_zz_peak(w_obs, zc, zz + best["u"][6], hd, build_sheet_model(*best["u"][:6], model=best["name"]), n_fwd)
    hu, hdn, bu, bd, qu, qd, sh_fit = best["u"]; sm_fwd = build_sheet_model(hu, hdn, bu, bd, qu, qd, model=best["name"]); zz_c, turn_bin_sl = zz + sh_fit + sm_fwd.d_cm, min(max(0.75 * (hu + hdn), 0.5), 2.0)
    ts_fit, tsh_fit, t_nom, t_fit, t_skip, n_tc, t_c_a, t_j_a, t_sw_a, t_adj_a, t_z_a, t_w_a = 1.0, 0.0, None, None, None, 0, np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0)
    if sw_fit["sweep_pattern"] == "sawtooth" and turn_order:
        px_v = cam_fit["pixel_scale_mm"]; px_x, px_y = (float(px_v[0]), float(px_v[1])) if isinstance(px_v, list) else (float(px_v), float(px_v))
        max_mm = float(trk["link"]["search_radius_mm"]) if trk["link"].get("search_radius_mm") else 4.0 * (2 * half + 1) * min(px_x, px_y)
        asc, fwd_idx, by_f = str(sw_fit["sweep_direction"]) != "down", np.arange(n_fwd, dtype=float), {}
        sl_at = lambda zv: float(np.interp(zv if asc else (n_fwd - 1.0 - zv), fwd_idx, fwd))
        for c_i, (s, p_i, x0_c, y0_c, z0_c, _, _) in enumerate(sel):
            t_s = phase + s * fps + sl_at(z0_c)
            for j, sl_t in enumerate(turn_order):
                if not (neigh := all_by.get(s_adj := (s - 1 if sl_t < min(fwd) else s + 1))): continue
                dists = [math.hypot((a - x0_c) * px_x, (b - y0_c) * px_y) for _, a, b, _ in neigh]
                if dists[k_min := int(np.argmin(dists))] > max_mm: continue
                adj_i, xa, ya, za = neigh[k_min]; t_adj, t_t = phase + s_adj * fps + sl_at(za), phase + s * fps + sl_t
                if abs(t_adj - t_s) < 1e-9: continue
                al = (t_t - t_s) / (t_adj - t_s); xt, yt = x0_c + al * (xa - x0_c), y0_c + al * (ya - y0_c)
                if not (any(math.hypot(xt - a, yt - b) < iso_px for pi_, a, b, _ in all_by[s] if pi_ != p_i) or any(math.hypot(xt - a, yt - b) < iso_px for pi_, a, b, _ in neigh if pi_ != adj_i)): by_f.setdefault(t_t, []).append((c_i, j, xt, yt, s_adj))
        if (t_rows := _chunk_map(_turn_worker, sorted(by_f.items()), (cfg, n_frames), (half,), nw)):
            t_c_a, t_j_a, t_adj_a = np.array([r[0] for r in t_rows], np.int64), np.array([r[1] for r in t_rows], np.int64), np.array([r[3] for r in t_rows], np.int64)
            t_sw_a, t_z_a, t_w_a, n_tc = sel_sw[t_c_a], zz_c[t_c_a], np.array([r[2] for r in t_rows]) / fl[t_c_a].sum(axis=1), int(len(np.unique(t_c_a)))
            t_ef = sheet_model_weight_uncentered_array(zc[t_c_a] - t_z_a[:, None] + sm_fwd.d_cm - hd, zc[t_c_a] - t_z_a[:, None] + sm_fwd.d_cm + hd, sm_fwd).sum(axis=1)
            (ts_fit, tsh_fit), t_nom, t_fit, t_skip = _fit_turn(t_c_a, t_j_a, t_z_a, t_w_a, t_ef, sw_fit, dt_f, half_e, fwd, turn_order, sm_fwd, turn_bin_sl, n_fwd)
        else: t_skip = "no_turn_observations"
    else: t_skip = "no_sawtooth_turn_slices"
    blk_s, t_blk, t_blk_a, jk_f, jk_t = np.minimum(((sel_sw - s0) * 8) // max(s1 - s0, 1), 7), (np.minimum(((t_sw_a - s0) * 8) // max(s1 - s0, 1), 7) if t_sw_a.size else np.empty(0, np.int64)), (np.minimum(((t_adj_a - s0) * 8) // max(s1 - s0, 1), 7) if t_adj_a.size else np.empty(0, np.int64)), [], []
    for b in range(8):
        has_f, t_rm = bool(np.any(blk_s == b)), ((t_blk == b) | (t_blk_a == b)) if t_sw_a.size else np.empty(0, bool)
        if has_f:
            if int((mk := blk_s != b).sum()) < int(_MS["min_crossings"]) // 2: continue
            zb, xb, hb = zz0[mk], list(best["x"]), []
            for jrd in range(2):
                db = zc[mk] - zb[:, None]; bi, us, om, _ = bin_profile(w_obs[mk], db, edges=edges, fit_range=fit_range, min_n=int(_MS["min_bin_samples"]))
                if int(np.sum(us & (cen < 0.0))) < min_side or int(np.sum(us & (cen >= 0.0))) < min_side or (ubu := np.flatnonzero(us)).size <= len(best["x"]): hb = ["bins"]; break
                xb, _, _, hb = _fit_one_fwd(best["name"], db, hd, bi, ubu, np.bincount(bi[bi >= 0], minlength=nb), np.sqrt(np.maximum(om[ubu], 0.0)), nb, xb, tol=1e-5, max_nfev=60)
                if hb: break
                if jrd == 0: u_j = _unpack(best["name"], xb); zb = _refine_zz_peak(w_obs[mk], zc[mk], zb + u_j[6], hd, build_sheet_model(*u_j[:6], model=best["name"]), n_fwd)
            if hb: continue
            ub_p = _unpack(best["name"], xb); jk_f.append(ub_p[:6]); sm_b = build_sheet_model(*ub_p[:6], model=best["name"]); zmap = np.empty_like(zz); zmap[mk] = zb
        else: ub_p, sm_b, zmap = best["u"], sm_fwd, zz
        if t_skip is None and np.any(t_rm) and int((mt := ~t_rm).sum()) >= int(_MS["min_turn_crossings"]) // 2:
            tz_b = zmap[t_c_a[mt]] + ub_p[6] + sm_b.d_cm; ef_b = sheet_model_weight_uncentered_array(zc[t_c_a[mt]] - tz_b[:, None] + sm_b.d_cm - hd, zc[t_c_a[mt]] - tz_b[:, None] + sm_b.d_cm + hd, sm_b).sum(axis=1)
            if (tb := _fit_turn(t_c_a[mt], t_j_a[mt], tz_b, t_w_a[mt], ef_b, sw_fit, dt_f, half_e, fwd, turn_order, sm_b, min(max(0.75 * (ub_p[0] + ub_p[1]), 0.5), 2.0), n_fwd, (ts_fit, tsh_fit)))[3] is None: jk_t.append(tb[0])
    _jse = lambda a, k: (round(math.sqrt((len(a) - 1) / len(a) * float(np.sum((a - np.mean(a)) ** 2))) * k, 6) if len(a) >= 2 else None)
    jf, jt = (np.asarray(jk_f, float) if jk_f else np.zeros((0, 6))), (np.asarray(jk_t, float) if jk_t else np.zeros((0, 2)))
    unc = dict(width_up_mm=_jse(jf[:, 0], dz), width_down_mm=_jse(jf[:, 1], dz), beta_up=_jse(jf[:, 2], 1.0), beta_down=_jse(jf[:, 3], 1.0), cutoff_up=_jse(jf[:, 4], 1.0), cutoff_down=_jse(jf[:, 5], 1.0), turn_span_scale=_jse(jt[:, 0], 1.0), turn_center_shift_sl=_jse(jt[:, 1], 1.0))
    params = validate_sheet_params(dict(model=best["name"], width_up_mm=round(hu * dz, 6), width_down_mm=round(hdn * dz, 6), beta_up=round(bu, 5), beta_down=round(bd, 5), cutoff_up=round(qu, 5), cutoff_down=round(qd, 5), turn_span_scale=round(ts_fit, 5), turn_center_shift_sl=round(tsh_fit, 5)), n_fwd, dz)
    sm_out = build_sheet_model(params["width_up_mm"] / dz, params["width_down_mm"] / dz, params["beta_up"], params["beta_down"], params["cutoff_up"], params["cutoff_down"], model=params["model"], turn_scale=params["turn_span_scale"], turn_shift=params["turn_center_shift_sl"])
    oo = vals_out["optics"]; fu, fd, be = oo.get("sheet_fwhm_up_mm"), oo.get("sheet_fwhm_down_mm"), oo.get("sheet_exponents"); bu_o, bd_o = (float(be[0]), float(be[1])) if (fu is not None and fd is not None and be) else (2.0, 2.0)
    a_in, f_before = (float(oo["sheet_fwhm_mm"]) / dz if oo.get("sheet_profile") == "tophat" else build_sheet_model(0.5 * float(fu or oo["sheet_fwhm_mm"]) / dz, 0.5 * float(fd or oo["sheet_fwhm_mm"]) / dz, bu_o, bd_o).area_sl), float(oo["spot_flux_counts"])
    return params, {"source_manifest_sha256": msha, "sweep_range": [s0, s1] if sweep_range is not None else None, "fit_sweep_direction": str(sw_fit["sweep_direction"]), "tracker_setup_digest": setup_digest(t_setup), "slice_spacing_mm": dz, "slice_spacing_source": str(prov_fit.get("sweep.slice_spacing_mm", "")), "slice_spacing_note": str(raw_fit.get("sweep", {}).get("slice_spacing_mm", {}).get("note", "")), "model": best["name"], "params": params, "width_up_sl": round(params["width_up_mm"] / dz, 6), "width_down_sl": round(params["width_down_mm"] / dz, 6), "uncertainties_1sigma": unc, "jackknife_n_fwd": len(jk_f), "jackknife_n_turn": len(jk_t), "bound_hits": bhits, "skipped_insufficient_bins": skipped, "fit_nuisance_shift_sl": round(sh_fit, 6), "n_crossings": int(len(sel)), "n_turn_crossings": int(n_tc), "n_bins_up": n_up, "n_bins_down": n_dn, "turn_window_half_px": half, "turn_bin_sl": round(turn_bin_sl, 5), "turn_fit_skipped_reason": t_skip, "bic_by_model": bic_by, "sqrt_rmse": round(float(best["rmse"]), 6), "turn_rmse_nominal": None if t_nom is None else round(t_nom, 6), "turn_rmse_fitted": None if t_fit is None else round(t_fit, 6), "area_in_sl": round(a_in, 6), "area_new_sl": round(sm_out.area_sl, 6), "centroid_shift_sl": round(sm_out.d_cm, 6), "spot_flux_before_counts": round(f_before, 4), "spot_flux_after_counts": round(f_before * (a_in / sm_out.area_sl), 4)}
