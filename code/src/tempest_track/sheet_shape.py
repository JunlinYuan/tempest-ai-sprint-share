"""The light sheet's shape from a run's own frames (calibrate --sheet-shape).

Each round tracks depth with the current split sheet, measures every isolated particle's background-subtracted window
sum in each forward frame of its sweep (background: the mean of a ring around the window, which removes the dark
floor a median leaves where the camera clips noise at zero), normalises each crossing by its total, and fits a
split generalized Gaussian exp(-|d / w|^beta) per side (half-width at half maximum and exponent free, plus a
depth shift) to the mean profile against d = frame depth - particle depth, using each crossing's own depth and the
exposure average. The next round tracks with the fitted sheet; it stops when both FWHM move by less than
TOL_FWHM_MM and both exponents by less than TOL_BETA, or after MAX_ROUNDS.
Inputs: the frames, the setup and its tracker."""
from __future__ import annotations
import functools, math
from pathlib import Path
from typing import Any
import numpy as np
from tempest_track._workers import map_pool, resolve_workers
from tempest_track.contracts import load_tracker_settings, map_raw_frame, tracker_settings_path
from tempest_track.ingest import open_stack

TOL_FWHM_MM, TOL_BETA, MAX_ROUNDS = 0.0002, 0.002, 6
EDGES = np.round(np.arange(-4.5, 4.5001, 0.25), 10)   # slices; bins used within +-FIT_RANGE with >= MIN_N values
FIT_RANGE, MIN_N, END_SL, ISO_WIN, N_SUB, MIN_CROSSINGS, MATCH_PX = 3.0, 50, 3.0, 1.5, 16, 200, 0.5
RING_GAP, RING_PX = 1, 2   # background ring: RING_PX wide, RING_GAP px outside the window
_LN2 = math.log(2.0)


def _gg_exposure(d: np.ndarray, hd: float, p: np.ndarray) -> np.ndarray:
    """Mean of exp(-|t / w|^beta) (w_up, beta_up for t < 0; the other half for t >= 0) over t in [d - hd, d + hd]."""
    wu, bu, wd, bd = p
    t = d[..., None] + hd * (2.0 * (np.arange(N_SUB) + 0.5) / N_SUB - 1.0)
    a = np.abs(t)
    return np.exp(-np.where(t < 0.0, (a / wu) ** bu, (a / wd) ** bd)).mean(axis=-1)


@functools.lru_cache(maxsize=16)
def _ring_mask(half: int) -> tuple[int, int, np.ndarray]:
    R, a, g = half + RING_GAP + RING_PX, (2 * half + 1) ** 2, RING_PX
    ring = np.ones((2 * R + 1, 2 * R + 1), bool); ring[g:2 * R + 1 - g, g:2 * R + 1 - g] = False
    return R, a, ring


def measure_ring_window(sub: np.ndarray, sat: np.ndarray, x: float, y: float, half: int) -> tuple[float, bool] | None:
    """Ring-subtracted window flux and saturation flag at (x, y); None when the ring hits the frame edge."""
    R, a, ring = _ring_mask(half); ny, nx = sub.shape; c, r = int(round(x)), int(round(y))
    if r < R or c < R or r >= ny - R or c >= nx - R: return None
    b = sub[r - R:r + R + 1, c - R:c + R + 1]
    return float(b[R - half:R + half + 1, R - half:R + half + 1].sum() - a * b[ring].mean()), bool(sat[r - half:r + half + 1, c - half:c + half + 1].any())


def crossing_windows(task: tuple[Any, ...]) -> list[tuple[int, int, np.ndarray, np.ndarray, bool]]:
    """Per (sweep, position index): forward-frame window sums, their frame depths, and whether any pixel saturates."""
    cfg, sweep_cfg, n_frames, sweeps, half = task
    from tempest_track.detect import prepare_frame
    fwd, out = [int(i) for i in sweep_cfg["forward_slice_indices"]], []
    with open_stack(cfg["manifest_path"]) as st:
        for s, rows in sweeps:
            frames = [int(sweep_cfg["phase_offset_frames"]) + s * cfg["fps"] + sl for sl in fwd]
            if frames[-1] >= n_frames: continue
            prep, zc = [], []
            for f in frames:
                m = map_raw_frame(f, n_frames, sweep_cfg)
                if not m["active"] or m["sweep"] != s: break
                sub, sat, _ = prepare_frame(np.asarray(st[f][1]), f, cfg); prep.append((sub, sat)); zc.append(m["z_sl"])
            if len(prep) != len(frames): continue
            for i, x, y in rows:
                ms = [measure_ring_window(sub, sat, x, y, half) for sub, sat in prep]
                if not any(m is None for m in ms): out.append((s, i, np.array([m[0] for m in ms]), np.asarray(zc, float), any(m[1] for m in ms)))
    return out


def bin_profile(
    w: np.ndarray, d: np.ndarray, *, edges: np.ndarray = EDGES, fit_range: float = FIT_RANGE, min_n: int = MIN_N,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bin index of every (crossing, frame) value, and per used bin the mean, its SE and the count."""
    nb = edges.size - 1; b = np.digitize(d.ravel(), edges) - 1; v = w.ravel()
    ok = (b >= 0) & (b < nb); n = np.bincount(b[ok], minlength=nb)
    s1, s2 = np.bincount(b[ok], v[ok], nb), np.bincount(b[ok], v[ok] ** 2, nb)
    cen = 0.5 * (edges[:-1] + edges[1:]); use = (n >= min_n) & (np.abs(cen) <= fit_range)
    m = np.where(n > 0, s1 / np.maximum(n, 1), np.nan)
    var = np.where(n > 1, (s2 - n * m * m) / np.maximum(n - 1, 1), np.nan)
    return np.where(ok, b, -1).reshape(d.shape), use, m, np.sqrt(np.maximum(var, 0.0) / np.maximum(n, 1))


def fit_profile(w: np.ndarray, zc: np.ndarray, z: np.ndarray, hd: float,
                start: tuple[float, float, float, float]) -> dict[str, Any]:
    """Fit (half-width up, beta up, half-width down, beta down) in slices and a depth shift to the normalised
    window sums w (crossings x frames) at frame depths zc for particles at depths z; hd: half the exposure, slices."""
    from scipy.optimize import least_squares
    d = zc - z[:, None]
    b, use, m, se = bin_profile(w, d)
    nb = EDGES.size - 1; ub = np.flatnonzero(use); cnt = np.bincount(b[b >= 0], minlength=nb)
    def model(q: np.ndarray) -> np.ndarray:
        hu, bu, hdn, bd, sh = q
        p = np.array([hu / _LN2 ** (1.0 / bu), bu, hdn / _LN2 ** (1.0 / bd), bd])
        pw = _gg_exposure(d - sh, hd, p); pw = pw / np.maximum(pw.sum(axis=1, keepdims=True), 1e-300)
        return (np.bincount(b[b >= 0], pw[b >= 0], nb) / np.maximum(cnt, 1))[ub]
    res = lambda q: (model(q) - m[ub]) / np.maximum(se[ub], 1e-6)
    lo, hi = [0.2, 0.8, 0.2, 0.8, -1.0], [4.0, 6.0, 4.0, 6.0, 1.0]
    x0 = np.clip([start[0], start[1], start[2], start[3], 0.0], np.add(lo, 1e-6), np.subtract(hi, 1e-6))
    r = least_squares(res, x0, bounds=(lo, hi))
    dof = max(1, ub.size - 5); chi2 = 2.0 * float(r.cost) / dof
    try: se_p = np.sqrt(np.diag(np.linalg.inv(r.jac.T @ r.jac)) * max(1.0, chi2))
    except np.linalg.LinAlgError: se_p = np.full(5, np.nan)
    keys = ("hwhm_up_sl", "beta_up", "hwhm_down_sl", "beta_down", "shift_sl")
    return {**{k: float(v) for k, v in zip(keys, r.x)}, **{f"{k}_se": float(v) for k, v in zip(keys, se_p)},
            "chi2_per_dof": chi2, "n_bins": int(ub.size), "n_crossings": int(z.size)}


def measure_sheet_shape(setup_path: Path, tracker_setup_path: Path, manifest_path: Path, vals: dict[str, Any], *,
                        sweep_range: tuple[int, int] | None = None, workers: int | None = None) -> dict[str, Any]:
    """Iterate depth and the profile fit from the split sheet in vals (Gaussian halves to start); returns the
    measured sheet_fwhm_up_mm, sheet_fwhm_down_mm, sheet_exponents and the record of every round."""
    from tempest_track.depth import depth_from_spots
    from tempest_track.detect import detect_stack, load_detect_inputs
    nw = resolve_workers(workers)
    cfg = load_detect_inputs(setup_path, manifest_path, tracker_p=tracker_settings_path(tracker_setup_path))
    sw, opt, cam = vals["sweep"], vals["optics"], vals["camera"]
    if vals.get("benchmark", {}).get("planar_only") or sw.get("slice_spacing_mm") in (None, "") \
            or opt.get("sheet_profile") != "gaussian":
        raise ValueError("REFUSED: unavailable: --sheet-shape needs depth (slices) and a gaussian sheet")
    n_frames, fps, phase, dz = int(cfg["manifest"]["n_frames"]), int(sw["frames_per_sweep"]), \
        int(sw["phase_offset_frames"]), float(sw["slice_spacing_mm"])
    s0, s1 = sweep_range or (0, max(0, (n_frames - phase) // fps))
    spots = detect_stack(cfg, workers=nw, frame_range=(phase + s0 * fps, phase + s1 * fps))
    meta = {"n_frames": n_frames, "manifest_path": str(manifest_path), "manifest_sha256": cfg["manifest_sha256"],
            "setup_path": str(setup_path)}
    half = int(load_tracker_settings(tracker_settings_path(tracker_setup_path), allow_empty=True,
                                     require_source_manifest=False)["detect"]["diameter_px"]) // 2
    hd = 0.5 * float(cam["exposure_us"]) * 1e-6 * float(cam["frame_rate_hz"])
    n_fwd = len(sw["forward_slice_indices"])
    up = opt.get("sheet_fwhm_up_mm") or opt["sheet_fwhm_mm"]; dn = opt.get("sheet_fwhm_down_mm") or opt["sheet_fwhm_mm"]
    cur = (float(up), 2.0, float(dn), 2.0); rounds: list[dict[str, Any]] = []; win = None; converged = False
    for k in range(MAX_ROUNDS):
        v = {**vals, "optics": {**opt, "sheet_fwhm_up_mm": cur[0], "sheet_fwhm_down_mm": cur[2],
                                "sheet_exponents": [cur[1], cur[3]]}}
        pos, _ = depth_from_spots(spots, meta, v, setup_path=tracker_setup_path, workers=nw, tracker_sheet=False)
        sw_i, x, y, z = (np.asarray(pos[c]) for c in ("sweep", "x_px", "y_px", "z_sl"))
        if win is None:   # window sums once, on the first round's isolated positions
            by: dict[int, list[tuple[int, float, float]]] = {}
            for i in range(sw_i.size): by.setdefault(int(sw_i[i]), []).append((i, float(x[i]), float(y[i])))
            iso = [(s, [(i, a, b) for i, a, b in r if sum(math.hypot(a - a2, b - b2) < ISO_WIN * (2 * half + 1)
                                                          for _, a2, b2 in r) == 1]) for s, r in sorted(by.items())]
            iso = [t for t in iso if t[1]]; q, rr = divmod(len(iso), max(1, min(nw, len(iso))))
            parts = [iso[j * q + min(j, rr):(j + 1) * q + min(j + 1, rr)] for j in range(max(1, min(nw, len(iso))))]
            got = [row for part in map_pool(crossing_windows, [(cfg, sw, n_frames, p, half) for p in parts], len(parts))
                   for row in part]
            win = [(s, float(x[i]), float(y[i]), fl, zc) for s, i, fl, zc, sat in got if not sat and fl.sum() > 0.0]
        # the crossings stay those of the first round; each takes the depth of the nearest position in its sweep
        at: dict[int, list[int]] = {}
        for i in range(sw_i.size): at.setdefault(int(sw_i[i]), []).append(i)
        sel = []
        for s, x0, y0, fl, zc in win:
            js = at.get(s, [])
            if not js: continue
            dd = np.hypot(x[js] - x0, y[js] - y0); j = js[int(np.argmin(dd))]
            if float(dd.min()) <= MATCH_PX and END_SL <= z[j] <= n_fwd - 1 - END_SL: sel.append((fl, zc, float(z[j])))
        if len(sel) < MIN_CROSSINGS:
            raise ValueError(f"REFUSED: insufficient: --sheet-shape kept {len(sel)} crossings (< {MIN_CROSSINGS})")
        fl = np.array([t[0] for t in sel]); zc = np.array([t[1] for t in sel]); zz = np.array([t[2] for t in sel])
        f = fit_profile(fl / fl.sum(axis=1, keepdims=True), zc, zz, hd,
                        (0.5 * cur[0] / dz, cur[1], 0.5 * cur[2] / dz, cur[3]))
        new = (2.0 * f["hwhm_up_sl"] * dz, f["beta_up"], 2.0 * f["hwhm_down_sl"] * dz, f["beta_down"])
        rounds.append({"round": k + 1, "assumed": list(cur), **f, "sheet_fwhm_up_mm": new[0],
                       "sheet_fwhm_down_mm": new[2], "sheet_exponents": [new[1], new[3]]})
        step = (abs(new[0] - cur[0]), abs(new[1] - cur[1]), abs(new[2] - cur[2]), abs(new[3] - cur[3]))
        cur = new
        if max(step[0], step[2]) < TOL_FWHM_MM and max(step[1], step[3]) < TOL_BETA:
            converged = True; break
    return {"sheet_fwhm_up_mm": cur[0], "sheet_fwhm_down_mm": cur[2], "sheet_exponents": [cur[1], cur[3]],
            "converged": converged, "rounds": rounds, "sweep_range": [s0, s1], "n_spots": int(spots["frame"].size)}
