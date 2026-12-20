"""Sub-pixel spot detection with grey-map inversion, pixel-locking and saturation correction."""
from __future__ import annotations
import argparse, json, math, warnings, zipfile; from pathlib import Path; from typing import Any
import numpy as np, trackpy as tp; from scipy.ndimage import label as cc_label
from scipy.optimize import least_squares; from scipy.special import erf
from tempest_track._workers import map_pool, resolve_workers
from tempest_track.contracts import (apply_grey_map, grey_map_local_step, invert_grey_map, load_setup,
    load_tracker_settings, manifest_identity, rebase_manifest_path, tracker_settings_path, validate_format)
from tempest_track.ingest import open_stack
DETECT_REQUIRED = frozenset({"camera.width_px", "camera.height_px", "camera.bit_depth", "camera.grey_codes",
    "camera.grey_code_counts", "camera.grey_linear_levels", "camera.grey_map_rule", "sweep.frames_per_sweep",
    "sweep.phase_offset_frames", "optics.spot_sigma_px", "optics.spot_shape", "optics.spot_shape_params",
    "optics.saturation_level", "optics.background_by_slice_counts", "optics.read_noise_counts",
    "optics.shot_noise", "optics.gain_counts_per_e"})
_UNITS = {"t_s": "s", "x_px": "px", "y_px": "px", "brightness": "counts", "peak": "counts", "size_px": "px"}
_SQRT2, _INV_S2PI, _CONN8 = math.sqrt(2.0), 1.0 / math.sqrt(2.0 * math.pi), np.ones((3, 3), int)
def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--detect-no-grey-invert", action="store_true",
                        help="Skip camera grey-level map inversion (raw-code control).")
def preview_outputs(args: argparse.Namespace) -> str:
    sp, out = Path(args.setup), Path(args.out)
    inp = Path(args.input) if getattr(args, "input", None) else Path("(missing)")
    mode = "raw_code_control" if getattr(args, "detect_no_grey_invert", False) else "linear_inverted"
    return (f"inputs=[manifest={inp}, setup={sp}, tracker={tracker_settings_path(sp)}, mode={mode}] "
            f"outputs=[{out / 'spots.npz'}, {out / 'detect_summary.json'}]")
def _chk(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
def _idx(v: float, n: int) -> int: return min(max(int(round(v)), 0), n - 1)
def _win(r0: int, c0: int, h: int, ny: int, nx: int) -> tuple[slice, slice]:
    return slice(max(0, r0 - h), min(ny, r0 + h + 1)), slice(max(0, c0 - h), min(nx, c0 + h + 1))
def _pix_var(mu: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    gc, gl = (cfg["g_codes"], cfg["g_levels"]) if cfg["has_map"] else ((), ())
    st = grey_map_local_step(mu, gc, gl, full_scale=cfg["full_scale"])
    return np.maximum((cfg["gain"] * mu if cfg["shot_n"] else 0.0) + cfg["read_n"] ** 2 + st * st / 12, 1e-12)
def load_detect_inputs(setup_p: Path, manifest_p: Path, *, no_grey_invert: bool = False,
                       tracker_p: Path | None = None) -> dict[str, Any]:
    """Validate and assemble scoped setup, tracker (beside the setup unless tracker_p), and manifest parameters."""
    setup, tpath = load_setup(setup_p, required=DETECT_REQUIRED)[0], tracker_p or tracker_settings_path(setup_p)
    _chk(tpath.exists(), f"Missing side-by-side tracker settings file: {tpath}")
    det = load_tracker_settings(tpath, allow_empty=True, require_source_manifest=False)["detect"]
    man = validate_format("manifest", manifest_p)
    cam, sw, opt, im = setup["camera"], setup["sweep"], setup["optics"], man["image"]
    nx, ny, bd = int(cam["width_px"]), int(cam["height_px"]), int(cam["bit_depth"])
    _chk((int(im["width_px"]), int(im["height_px"]), int(im["bit_depth"])) == (nx, ny, bd),
         f"Manifest image {im} != setup camera ({nx}x{ny}, {bd}-bit)")
    fps, phase, sig0 = int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"]), opt["spot_sigma_px"]
    bg = [float(v) for v in (opt["background_by_slice_counts"] or ())]
    _chk(len(bg) == fps, f"background_by_slice_counts len {len(bg)} != frames_per_sweep ({fps})")
    diam, thr, mm = det.get("diameter_px"), det.get("threshold_counts"), det.get("minmass")
    _chk(_num(sig0) and float(sig0) > 0.0, "optics.spot_sigma_px must be a finite positive scalar")
    _chk(isinstance(diam, int) and not isinstance(diam, bool) and diam >= 3 and diam % 2 == 1,
         f"detect.diameter_px must be odd int >= 3, got {diam!r}")
    _chk(_num(thr) and float(thr) > 0.0, f"detect.threshold_counts must be > 0, got {thr!r}")
    _chk(_num(mm) and float(mm) >= 0.0, f"detect.minmass must be >= 0, got {mm!r}")
    gc, gcc, gl = (list(cam.get(k) or ()) for k in ("grey_codes", "grey_code_counts", "grey_linear_levels"))
    _chk(not gcc or len(gcc) == len(gc), "camera.grey_code_counts len != camera.grey_codes len")
    fs, has_map = float((1 << bd) - 1), bool(gl)
    sat_code = int(apply_grey_map(min(float(opt["saturation_level"]), float(gl[-1]) if has_map else fs),
                                  gc, gl, full_scale=fs))
    ar = float((opt.get("spot_shape_params") or {}).get("aspect_ratio", 1.0))
    _chk(_num(ar) and ar > 0.0, f"spot_shape_params.aspect_ratio must be > 0, got {ar!r}")
    return dict(setup_path=setup_p, tracker_path=tpath, manifest_path=manifest_p, manifest=man,
                manifest_sha256=manifest_identity(man, manifest_p), nx=nx, ny=ny, bit_depth=bd,
                full_scale=fs, fps=fps, phase=phase, bg=bg, sig0=float(sig0), aspect=max(ar, 1.0 / ar),
                diam=int(diam), thr=float(thr), minmass=float(mm), split_px=det.get("split_limit_px"),
                read_n=float(opt["read_noise_counts"]),
                shot_n=bool(opt["shot_noise"]), gain=float(opt["gain_counts_per_e"]), g_codes=gc,
                g_levels=gl, has_map=has_map, no_grey_invert=bool(no_grey_invert), sat_code=sat_code)
def prepare_frame(img: np.ndarray, f_idx: int, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Validate 2D integer frame, compute sat_mask, linearize (unless raw control), subtract bg."""
    _chk(img.ndim == 2 and img.shape == (cfg["ny"], cfg["nx"]), f"Frame {f_idx} shape mismatch")
    _chk(np.issubdtype(img.dtype, np.integer), f"Frame {f_idx} dtype {img.dtype} not integer")
    s_int = int(cfg["full_scale"])
    _chk(int(img.min()) >= 0 and int(img.max()) <= s_int, f"Frame {f_idx} outside [0, {s_int}]")
    bg_s, sat_mask = cfg["bg"][(f_idx - cfg["phase"]) % cfg["fps"]], img >= cfg["sat_code"]
    gc, gl, fs = cfg["g_codes"], cfg["g_levels"], cfg["full_scale"]
    if cfg["has_map"] and not cfg["no_grey_invert"]:
        lin, bg_val = invert_grey_map(img, gc, gl, full_scale=fs), bg_s
    else:
        lin = img.astype(np.float64)
        bg_val = float(apply_grey_map(bg_s, gc, gl, full_scale=fs)) if cfg["has_map"] else bg_s
    return lin - bg_val, sat_mask, bg_val
def split_limit(cfg: dict[str, Any]) -> float:
    """Two maxima closer than this (px) in one frame are one spot: tracker detect.split_limit_px, else 4 spot widths."""
    return float(cfg["split_px"]) if cfg.get("split_px") is not None else 4.0 * cfg["sig0"]
def find_candidates(sub: np.ndarray, sat_mask: np.ndarray, cfg: dict[str, Any]
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate candidates via TrackPy, enforce physical peak/mass cuts, merge saturated plateaus."""
    ny, nx, diam, sig0 = cfg["ny"], cfg["nx"], cfg["diam"], cfg["sig0"]
    pad, pos = diam // 2, np.maximum(sub, 0.0)
    top = max(cfg["full_scale"], float(pos.max()) if pos.size else 1.0)
    scale = min(16.0, (2**31 - 1) / max(1.0, (top + 1.0) * diam * diam))
    seed = np.where(pos >= cfg["thr"], np.maximum(np.rint(pos * scale), 2.0), 0.0).astype(np.int32)
    padded = np.pad(seed, pad, mode="constant"); padded[0, 0] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); tp.quiet()
        df = tp.locate(padded, diameter=diam, minmass=0.0, separation=max(1, int(1.5 * sig0)),
                       preprocess=False, percentile=0, characterize=False)
    if len(df) == 0: return np.empty(0), np.empty(0), np.empty(0)
    yy, xx = np.mgrid[-pad:pad + 1, -pad:pad + 1]; disk = (xx * xx + yy * yy) <= (0.5 * diam) ** 2
    d_area, cands = float(disk.sum()), []
    for x0, y0 in zip(df["x"].to_numpy(float) - pad, df["y"].to_numpy(float) - pad):
        if not (-0.5 <= x0 <= nx - 0.5 and -0.5 <= y0 <= ny - 0.5): continue
        c0, r0 = _idx(x0, nx), _idx(y0, ny)
        if (pk := float(pos[_win(r0, c0, 1, ny, nx)].max())) < cfg["thr"]: continue
        rs, cs = _win(r0, c0, pad, ny, nx)
        sm = disk[rs.start - r0 + pad:rs.stop - r0 + pad, cs.start - c0 + pad:cs.stop - c0 + pad]
        if (mass := float(pos[rs, cs][sm].sum())) >= cfg["minmass"] * (float(sm.sum()) / d_area):
            cands.append((x0, y0, pk, mass))
    if not cands: return np.empty(0), np.empty(0), np.empty(0)
    cands.sort(key=lambda t: (t[2], t[3]), reverse=True)
    lbl, dup_r, kept = cc_label(sat_mask, structure=_CONN8)[0], max(1.1, split_limit(cfg)), []
    for x0, y0, _, mass in cands:
        lb = int(lbl[_idx(y0, ny), _idx(x0, nx)])
        if lb > 0:
            if any(kl == lb for _, _, _, kl in kept): continue
            rr, cc = np.where(lbl == lb); x0, y0 = float(cc.mean()), float(rr.mean())
        elif any(math.hypot(x0 - kx, y0 - ky) < dup_r for kx, ky, _, _ in kept): continue
        kept.append((x0, y0, mass, lb))
    return tuple(np.array([k[i] for k in kept], float) for i in range(3))  # type: ignore
def _erf_eval(p: np.ndarray, cols: np.ndarray, rows: np.ndarray, k: int, sig0: float, fw: bool
              ) -> tuple[np.ndarray, np.ndarray]:
    np_, mod = (4 if fw else 3), np.zeros((rows.size, cols.size), float)
    jac = np.zeros((rows.size * cols.size, np_ * k), float)
    for j in range(k):
        xj, yj, fj, sj = p[np_ * j], p[np_ * j + 1], p[np_ * j + 2], (p[np_ * j + 3] if fw else sig0)
        ax, bx, ay, by = ((cols - 0.5 - xj) / sj, (cols + 0.5 - xj) / sj,
                          (rows - 0.5 - yj) / sj, (rows + 0.5 - yj) / sj)
        gx, gy = 0.5 * (erf(bx / _SQRT2) - erf(ax / _SQRT2)), 0.5 * (erf(by / _SQRT2) - erf(ay / _SQRT2))
        ea, eb, ec, ed = (np.exp(-0.5 * t * t) for t in (ax, bx, ay, by))
        inv, psf = _INV_S2PI / sj, np.outer(gy, gx); mod += fj * psf
        jac[:, np_ * j] = (fj * np.outer(gy, inv * (ea - eb))).ravel()
        jac[:, np_ * j + 1] = (fj * np.outer(inv * (ec - ed), gx)).ravel(); jac[:, np_ * j + 2] = psf.ravel()
        if fw:
            jac[:, np_ * j + 3] = (fj * (np.outer(gy, inv * (ax * ea - bx * eb))
                                         + np.outer(inv * (ay * ec - by * ed), gx))).ravel()
    return mod, jac
def _solve_cluster(patch: np.ndarray, unsat: np.ndarray, cols: np.ndarray, rows: np.ndarray, bg_val: float,
                   xs0: list[float], ys0: list[float], ms0: list[float], cfg: dict[str, Any], fw: bool
                   ) -> tuple[bool, np.ndarray, np.ndarray, float]:
    k, np_, sig0, um, y_obs = len(xs0), (4 if fw else 3), cfg["sig0"], unsat.ravel(), patch[unsat]
    if int(um.sum()) < np_ * k: return False, np.empty(0), np.empty(0), math.inf
    sb, fmax = max(1.5, 2.5 * sig0), max(1e7, 50.0 * cfg["full_scale"] * cfg["diam"] ** 2)
    p0, lb, ub = [], [], []
    for x0, y0, m0 in zip(xs0, ys0, ms0):
        # a split seed may step past the frame edge: start it on the edge (a seed inside the frame is unchanged)
        x0, y0 = min(max(x0, -0.5), cfg["nx"] - 0.5), min(max(y0, -0.5), cfg["ny"] - 0.5)
        p0.extend([x0, y0, max(m0, cfg["thr"]), *([sig0] if fw else [])])
        lb.extend([max(-0.5, x0 - sb), max(-0.5, y0 - sb), 1e-3, *([0.4 * sig0] if fw else [])])
        ub.extend([min(cfg["nx"] - 0.5, x0 + sb), min(cfg["ny"] - 0.5, y0 + sb), fmax]
                  + ([2.5 * sig0] if fw else []))
    def _lsq(init: np.ndarray, w: np.ndarray | None, nf: int) -> Any:
        ww = 1.0 if w is None else w
        fn = lambda q: (_erf_eval(q, cols, rows, k, sig0, fw)[0].ravel()[um] - y_obs) * ww
        jc = lambda q: _erf_eval(q, cols, rows, k, sig0, fw)[1][um] * (1.0 if w is None else w[:, None])
        return least_squares(fn, init, jac=jc, bounds=(lb, ub), max_nfev=nf)
    sol, w = _lsq(np.asarray(p0, float), None, 30), None; p = sol.x
    if sol.success and not cfg["no_grey_invert"]:
        for _ in range(2):
            m = np.maximum(_erf_eval(p, cols, rows, k, sig0, fw)[0].ravel()[um] + bg_val, 0.0)
            w = 1.0 / np.sqrt(_pix_var(m, cfg)); sol = _lsq(p, w, 25); p = sol.x if sol.success else p
    mod, jac = _erf_eval(p, cols, rows, k, sig0, fw)
    jw = jac[um] if w is None else jac[um] * w[:, None]; cn = np.linalg.norm(jw, axis=0)
    sv = np.linalg.svd(jw / np.where(cn > 0, cn, 1.0), compute_uv=False)
    ok = bool(sol.success and np.all(cn > 1e-9) and sv[-1] > 0.0 and sv[0] / sv[-1] <= 1e4
              and all(p[np_ * j + 2] < 0.9 * fmax for j in range(k)))
    res = mod.ravel()[um] - y_obs
    return ok, p, mod, float(np.sum((res if w is None else res * w) ** 2))
def refine_frame(sub: np.ndarray, sat_mask: np.ndarray, bg_val: float, xs: np.ndarray, ys: np.ndarray,
                 ms: np.ndarray, cfg: dict[str, Any], *, free_width: bool = True,
                 stats: dict[str, int] | None = None) -> tuple[np.ndarray, ...]:
    """Refine candidate clusters via masked pixel-integrated Gaussian WLS with fallback."""
    ny, nx, sig0, asp = cfg["ny"], cfg["nx"], cfg["sig0"], cfg["aspect"]
    rc, half = max(1, int(math.ceil(sig0))), max(2, int(math.ceil(3.5 * sig0 * asp)))
    r_cl, attr_r = max(2.0 * rc, 4.5 * sig0 * asp), max(rc + 0.5, 2.5 * sig0 * asp)
    used, out, dmin = np.zeros(xs.size, bool), ([], [], [], [], [], [], []), max(1.4, split_limit(cfg))
    for i in range(xs.size):
        if used[i]: continue
        grp, q = [i], [i]; used[i] = True
        while q:
            u = q.pop()
            for v in range(xs.size):
                if not used[v] and math.hypot(xs[u] - xs[v], ys[u] - ys[v]) <= r_cl:
                    used[v] = True; grp.append(v); q.append(v)
        gxs, gys, gms = xs[grp].tolist(), ys[grp].tolist(), ms[grp].tolist()
        c0m, c1m = max(0, int(math.floor(min(gxs))) - half), min(nx - 1, int(math.ceil(max(gxs))) + half)
        r0m, r1m = max(0, int(math.floor(min(gys))) - half), min(ny - 1, int(math.ceil(max(gys))) + half)
        patch, sm = sub[r0m:r1m + 1, c0m:c1m + 1], sat_mask[r0m:r1m + 1, c0m:c1m + 1]
        unsat, cols = ~sm, np.arange(c0m, c1m + 1, dtype=float)
        rows, any_sat, k = np.arange(r0m, r1m + 1, dtype=float), bool(sm.any()), len(grp)
        fw = bool(free_width and not any_sat and k == 1)
        ok, p, mod, rss = _solve_cluster(patch, unsat, cols, rows, bg_val, gxs, gys, gms, cfg, fw)
        if int(unsat.sum()) >= 3 * (k + 1) and (any_sat or asp <= 1.2):
            resid = patch - mod if (ok and mod.size) else patch
            ri, ci = np.unravel_index(int(np.argmax(np.where(unsat, resid, -np.inf))), patch.shape)
            pkr = float(resid[ri, ci])
            mu_r = np.array([max((float(mod[ri, ci]) if ok and mod.size else 0.0) + bg_val, 0.0)])
            sd_r = 0.0 if cfg["no_grey_invert"] else 5.0 * math.sqrt(float(_pix_var(mu_r, cfg)[0]))
            if pkr > max(cfg["thr"], sd_r):
                if k == 1:
                    cx0, cy0 = (float(p[0]), float(p[1])) if ok else (gxs[0], gys[0])
                    fl0 = float(p[2]) if ok else max(float(np.maximum(patch, 0).sum()), cfg["minmass"])
                    dx, dy = float(cols[ci]) - cx0, float(rows[ri]) - cy0
                    dn = max(math.hypot(dx, dy), 1e-6); ux, uy = dx / dn, dy / dn
                    stp = max(0.7 * sig0, 0.45 * dn); sms = [0.5 * fl0] * 2
                    sxs, sys_ = [cx0 - stp * ux, cx0 + stp * ux], [cy0 - stp * uy, cy0 + stp * uy]
                else:
                    sxs, sys_ = [*gxs, float(cols[ci])], [*gys, float(rows[ri])]
                    sms = [*gms, max(pkr, cfg["minmass"])]
                ok2, p2, m2, r2 = _solve_cluster(patch, unsat, cols, rows, bg_val, sxs, sys_, sms, cfg, False)
                pts = [(p2[3 * j], p2[3 * j + 1]) for j in range(k + 1)] if ok2 else []
                if (ok2 and r2 < (0.7 if any_sat else 0.4) * rss
                        and all(p2[3 * j + 2] >= cfg["minmass"] for j in range(k + 1))
                        and min(math.hypot(a[0] - b[0], a[1] - b[1])
                                for ia, a in enumerate(pts) for b in pts[ia + 1:]) >= dmin):
                    ok, p, mod, k, fw = ok2, p2, m2, k + 1, False
        np_, sat_rc, sat_a = (4 if fw else 3), np.argwhere(sm), [False] * k
        if ok:
            fxs = [float(p[np_ * j]) for j in range(k)]; fys = [float(p[np_ * j + 1]) for j in range(k)]
            ffl = [float(p[np_ * j + 2]) for j in range(k)]
            fsz = [float(p[np_ * j + 3]) if fw else math.nan for j in range(k)]
        else:
            if stats is not None:
                stats["fallbacks"] = stats.get("fallbacks", 0) + 1
                stats["sat_fallbacks"] = stats.get("sat_fallbacks", 0) + int(any_sat)
            fxs, fys, fsz = list(gxs), list(gys), [math.nan] * k
            ffl = [float(np.maximum(patch, 0).sum()) / k] * k
        for rr, cc in sat_rc:
            ds = [math.hypot(cols[cc] - fxs[j], rows[rr] - fys[j]) for j in range(k)]
            if ds[(jm := int(np.argmin(ds)))] <= attr_r: sat_a[jm] = True
        for j in range(k):
            pk = float(sub[_win(_idx(fys[j], ny), _idx(fxs[j], nx), rc, ny, nx)].max())
            if pk <= 0.0 or (ok and ffl[j] < max(0.25 * cfg["minmass"], cfg["thr"])): continue  # no light
            tag = (i, float(np.hypot(xs[grp] - fxs[j], ys[grp] - fys[j]).min()))
            sz_v, st = math.nan if sat_a[j] or k > 1 or not ok else fsz[j], sat_a[j] or not ok and any_sat
            for lst, v in zip(out, (fxs[j], fys[j], ffl[j], pk, sz_v, st, tag)): lst.append(v)
    P, T, keep = np.asarray(out[0]) + 1j * np.asarray(out[1]), out[6], []  # a spot is not written if a kept spot
    for a in sorted(range(len(T)), key=lambda q: T[q][1]):  # of another window lies within the split limit
        if not (any(T[b][0] != T[a][0] and abs(P[a] - P[b]) < dmin for b in keep)): keep.append(a)
    return tuple(np.asarray(a, bool if i == 5 else float)[sorted(keep)] for i, a in enumerate(out[:6]))
_KEYS = ("frame", "t_s", "x_px", "y_px", "brightness", "peak", "size_px", "saturated")
_DTS = {"frame": np.int64, "saturated": np.bool_}
def _detect_chunk(task: tuple[dict[str, Any], int, int, bool]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    cfg, start, stop, free_width = task
    cols: dict[str, list[np.ndarray]] = {k: [] for k in _KEYS}
    cstats: dict[str, int] = {}
    with open_stack(cfg["manifest_path"]) as stack:
        for f_idx in range(start, stop):
            t_s, img = stack[f_idx]
            sub, sm, bg_val = prepare_frame(img, f_idx, cfg); cx, cy, cm = find_candidates(sub, sm, cfg)
            rx, ry, rb, rpk, rsz, rsat = refine_frame(
                sub, sm, bg_val, cx, cy, cm, cfg, free_width=free_width, stats=cstats)
            if rx.size:
                o = np.lexsort((rx, ry))
                for k, v in zip(_KEYS, (np.full(rx.size, f_idx, np.int64), np.full(rx.size, float(t_s)),
                                        rx[o], ry[o], rb[o], rpk[o], rsz[o], rsat[o])): cols[k].append(v)
    return {k: (np.concatenate(v).astype(_DTS.get(k, np.float64)) if v
                else np.empty(0, _DTS.get(k, np.float64))) for k, v in cols.items()}, cstats
def detect_stack(cfg: dict[str, Any], *, free_width: bool = True, stats: dict[str, int] | None = None,
                 workers: int | None = 1, frame_range: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
    """Run detect over every frame in manifest_path (forward, turn, and partial sweeps), or frames [a, b)."""
    nw, n_all = resolve_workers(workers), int(cfg["manifest"]["n_frames"])
    f0, f1 = (0, n_all) if frame_range is None else (max(0, frame_range[0]), min(n_all, frame_range[1]))
    n_frames = max(0, f1 - f0)
    if nw == 1 or n_frames <= 1:
        arrs, cstats = _detect_chunk((cfg, f0, f0 + n_frames, free_width))
        if stats is not None:
            for k, v in cstats.items(): stats[k] = stats.get(k, 0) + v
        return arrs
    nw = min(nw, n_frames); q, r = divmod(n_frames, nw)
    tasks = [(cfg, f0 + i * q + min(i, r), f0 + (i + 1) * q + min(i + 1, r), free_width) for i in range(nw)]
    parts = map_pool(_detect_chunk, tasks, nw)
    if stats is not None:
        for _, cs in parts:
            for k, v in cs.items(): stats[k] = stats.get(k, 0) + v
    return {k: (np.concatenate([p[k] for p, _ in parts if p[k].size]).astype(_DTS.get(k, np.float64))
                if any(p[k].size for p, _ in parts) else np.empty(0, _DTS.get(k, np.float64))) for k in _KEYS}
def write_spots(out_path: Path, spots: dict[str, np.ndarray], cfg: dict[str, Any]) -> None:
    """Atomically write and contract-validate spots.npz."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"manifest_path": rebase_manifest_path(cfg["manifest_path"], Path.cwd(), out_path),
            "manifest_sha256": cfg["manifest_sha256"], "method": "tool", "setup_path": str(cfg["setup_path"]),
            "units": dict(_UNITS), "n_frames": int(cfg["manifest"]["n_frames"])}
    tmp = out_path.with_name(f".{out_path.name}.tmp.npz")
    try:
        np.savez_compressed(tmp, meta_json=np.array(json.dumps(meta)), **spots)
        validate_format("spots", tmp); tmp.replace(out_path)
    except Exception: tmp.unlink(missing_ok=True); raise
def run(args: argparse.Namespace) -> int:
    def _ref(reason: str, nxt: str) -> int: print(f"REFUSED [detect]: {reason}\nNext: {nxt}"); return 2
    if not getattr(args, "input", None):
        return _ref("Missing --input manifest.json.", "just track --only detect --preview")
    sp, mp, out = Path(args.setup), Path(args.input), Path(args.out)
    try:
        nw = resolve_workers(getattr(args, "workers", None))
        cfg = load_detect_inputs(sp, mp, no_grey_invert=bool(getattr(args, "detect_no_grey_invert", False)))
        stats: dict[str, int] = {}; spots = detect_stack(cfg, stats=stats, workers=nw); sp_out = out / "spots.npz"
        write_spots(sp_out, spots, cfg); fb, sfb = stats.get("fallbacks", 0), stats.get("sat_fallbacks", 0)
        js = {"spots_path": str(sp_out), "n_frames": int(cfg["manifest"]["n_frames"]),
              "n_spots": int(spots["frame"].size), "n_saturated": int(spots["saturated"].sum()),
              "fallbacks": fb, "sat_fallbacks": sfb}
        (out / "detect_summary.json").write_text(json.dumps(js, indent=2) + "\n", encoding="utf-8")
        print(f"DETECT ok spots={js['n_spots']} saturated={js['n_saturated']} "
              f"fallbacks={fb} sat_fallbacks={sfb} out={sp_out}")
    except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile) as exc:
        return _ref(str(exc), f"just calibrate --setup {sp} --manifest {mp} --out {sp}")
    return 0
