"""Frame-derived camera response: spec, validator, forward bin edges, and shared render/CRLB step."""
from __future__ import annotations
import math
from typing import Any
import numpy as np

CAMERA_RESPONSE_SPEC: dict[str, Any] = {
    "keys": {"comb_bin_edges": "Rolling 9-code local bin-width weights from grey_code_counts ('off'|'full').", "shot_noise_model": "Spot shot-noise draw ('gamma' continuous stand-in).",
             "temporal_read_noise_counts": "Per-frame Gaussian read noise SD in linear counts (>=0).", "fpn_sigma_counts": "Static per-pixel Gaussian dark offset SD (>=0; seed (seed,37)).",
             "dark_spatial_quad": "Empty or 6 floats [c0,a_x,b_x,a_y,b_y,c_xy] on centered [-0.5,0.5] coords.", "dark_slice_offsets": "Empty or length frames_per_sweep per-slice dark offsets."},
    "bounds": {"comb_window": 9, "comb_fit_window": 11, "comb_block": 12, "comb_min_count": 50, "comb_min_dev": 0.15, "comb_min_se": 5.0,
               "dark_min_pos_rate": 1e-4, "sat_min_top_pixels": 100, "kappa_max": 2.0, "unclipped_dark_min_median": 0.5, "unclipped_max_zero_frac": 0.01,
               "max_sweeps_sample": 400, "max_wing_pairs": 4000, "wing_sym_tol": 0.08, "wing_min_sum": 10.0},
}
_KEYS, _B = frozenset(CAMERA_RESPONSE_SPEC["keys"]), CAMERA_RESPONSE_SPEC["bounds"]
_num = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v))
def format_spec_help() -> str:
    ks = "\n".join(f"  - {k}: {v}" for k, v in CAMERA_RESPONSE_SPEC["keys"].items())
    return (f"Camera response (camera.response_params; omit the table to keep response off; calibrate writes it when fitted):\n{ks}\n"
            f"  Cutoffs: comb(|w-1|>{_B['comb_min_dev']}, >{_B['comb_min_se']} SE, n>={_B['comb_min_count']}), sat_top>={_B['sat_min_top_pixels']} px, dark_pos>={_B['dark_min_pos_rate']:.0e}.\n"
            "  Two-step: calibrate --camera-only --sweep-range A:B -> calibrate --camera-response --sweep-range A:B.")
def validate_response_params(raw: Any, fps: int | None = None) -> str | None:
    if raw in (None, "", {}): return None
    if not isinstance(raw, dict): return "camera.response_params must be a table"
    if extra := set(raw) - _KEYS: return f"Unknown camera.response_params keys: {sorted(extra)}"
    if (cb := raw.get("comb_bin_edges", "off")) not in ("off", "full"): return f"comb_bin_edges invalid: {cb!r}"
    if (sm := raw.get("shot_noise_model", "gamma")) != "gamma": return f"shot_noise_model invalid: {sm!r}"
    for k in ("temporal_read_noise_counts", "fpn_sigma_counts"):
        if not (_num(v := raw.get(k, 0.0)) and float(v) >= 0.0): return f"camera.response_params.{k} must be >= 0"
    dq, ds = raw.get("dark_spatial_quad", []), raw.get("dark_slice_offsets", [])
    if not (isinstance(dq, (list, tuple)) and len(dq) in (0, 6) and all(_num(v) for v in dq)): return "dark_spatial_quad needs 0 or 6 finite numbers"
    if not (isinstance(ds, (list, tuple)) and all(_num(v) for v in ds) and (not ds or fps is None or len(ds) == fps)): return f"dark_slice_offsets needs 0 or {fps} finite numbers"
    return None
def apply_shoulder_inverse(u: np.ndarray, kappa: float) -> np.ndarray:
    xc = np.clip(np.asarray(u, dtype=float), 0.0, 1.0); return xc if kappa <= 1e-9 else xc / np.maximum(1.0 + kappa - kappa * xc, 1e-9)
def build_local_comb_weights(codes: np.ndarray, counts: np.ndarray, full_scale: int) -> tuple[np.ndarray, int, int]:
    k, w, cnts = len(codes), np.ones(len(codes), dtype=float), np.asarray(counts, dtype=float)
    if k < 4: return w, 1, k
    pos_i = np.flatnonzero(cnts > 0); max_obs = int(codes[pos_i[-1]]) if pos_i.size else int(codes[-1])
    st_i, en_i = (2 if float(cnts[1]) > 5.0 * max(float(cnts[2]), 1.0) else 1), (k - 1 if int(codes[-1]) == full_scale else k)
    en_obs = min(en_i, int(np.searchsorted(codes, max_obs, side="right")))
    raw_w, fh, nh = np.ones(k, dtype=float), int(_B["comb_fit_window"]) // 2, int(_B["comb_window"]) // 2
    for i in range(st_i, en_obs):
        idx = np.arange(max(st_i, i - fh), min(en_obs, i + fh + 1)); pos = cnts[idx] > 0
        if int(pos.sum()) < 3: sm = max(float(np.mean(cnts[idx])), 1.0)
        else:
            lx, ly = idx[pos].astype(float) - float(i), np.log(cnts[idx][pos])
            A = np.vander(lx, 3 if int(pos.sum()) >= 5 else 2); p = np.linalg.lstsq(A, ly, rcond=None)[0]
            for _ in range(3):
                res = ly - A @ p; wt = np.sqrt(1.0 / np.maximum(np.abs(res) / (1.5 * max(1.4826 * float(np.median(np.abs(res - np.median(res)))), 0.15)), 1.0))
                p = np.linalg.lstsq(A * wt[:, None], ly * wt, rcond=None)[0]
            sm = math.exp(float(p[-1]))
        raw_w[i] = 1.0 if sm <= 0.0 else (0.0 if (cnts[i] == 0.0 and sm >= 30.0) else (cnts[i] + 5.0) / (sm + 5.0))
    for i in range(st_i, en_obs): w[i] = raw_w[i] / max(float(np.mean(raw_w[max(st_i, i - nh) : min(en_obs, i + nh + 1)])), 1e-6)
    return w, st_i, en_obs
def build_forward_edges(codes: np.ndarray, levels: np.ndarray, w_comb: np.ndarray | None, full_scale: float, st_i: int = 1, en_obs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    e_sm = np.concatenate(([0.0], 0.5 * (levels[:-1] + levels[1:]), [full_scale])); w_sm = np.maximum(np.diff(e_sm), 1e-9)
    if w_comb is None: return e_sm, w_sm
    widths, blk, lim = w_sm.copy(), int(_B["comb_block"]), min(len(codes) - 1, en_obs if en_obs is not None else len(codes) - 1)
    for b0 in range(st_i, lim, blk):
        b1 = min(lim, b0 + blk); wr = w_sm[b0:b1] * np.maximum(w_comb[b0:b1], 0.0)
        if (sr := float(wr.sum())) > 0.0: widths[b0:b1] = wr * (float(w_sm[b0:b1].sum()) / sr)
    edges = np.concatenate(([0.0], np.cumsum(widths))); edges[-1] = full_scale
    return edges, widths
def parse_camera_response(cam: dict[str, Any], opt: dict[str, Any], fps: int, ny: int, nx: int, full_scale: float, *, seed: int | None = None) -> dict[str, Any] | None:
    if not (raw := cam.get("response_params")): return None
    if err := validate_response_params(raw, fps=fps): raise ValueError(err)
    fs_i, gc, gn, gl = int(round(full_scale)), cam.get("grey_codes") or [], cam.get("grey_code_counts") or [], cam.get("grey_linear_levels") or []
    codes_arr, levels_arr = (np.asarray(gc, dtype=np.int64), np.asarray(gl, dtype=float)) if gl else (np.arange(fs_i + 1, dtype=np.int64), np.arange(fs_i + 1, dtype=float))
    counts_arr = (np.asarray(gn, dtype=float) if len(gn) == len(gc) else np.ones(len(gc))) if gl else np.zeros(fs_i + 1, dtype=float)
    if not gl:
        for c, n in zip(gc, gn):
            if 0 <= int(c) <= fs_i: counts_arr[int(c)] = float(n)
    comb = str(raw.get("comb_bin_edges", "off"))
    w_c, st_i, en_obs = build_local_comb_weights(codes_arr, counts_arr, fs_i) if comb == "full" else (None, 1, len(codes_arr) - 1)
    edges, widths = build_forward_edges(codes_arr, levels_arr, w_c, full_scale, st_i, en_obs)
    dq, ds, fpn_sd = [float(v) for v in raw.get("dark_spatial_quad", [])], [float(v) for v in raw.get("dark_slice_offsets", [])], float(raw.get("fpn_sigma_counts", 0.0))
    Y, X = np.meshgrid((np.arange(ny, dtype=float) + 0.5) / ny - 0.5, (np.arange(nx, dtype=float) + 0.5) / nx - 0.5, indexing="ij") if dq else (None, None)
    d_field = (dq[0] + dq[1] * X + dq[2] * X * X + dq[3] * Y + dq[4] * Y * Y + dq[5] * X * Y) if dq else None
    return {"codes_arr": codes_arr, "inner_edges": edges[1:-1], "bin_widths": np.maximum(widths, 1e-6), "full_scale": full_scale, "comb_bin_edges": comb,
            "shot_noise_model": "gamma", "temporal_rn": float(raw.get("temporal_read_noise_counts", float(opt.get("read_noise_counts", 0.0)))),
            "fpn_sigma": fpn_sd, "d_field": d_field, "s_sl": np.asarray(ds, dtype=float) if ds else None, "use_dark_fields": bool(dq or ds),
            "fpn": np.random.default_rng([int(seed), 37]).normal(0.0, fpn_sd, size=(ny, nx)) if (seed is not None and fpn_sd > 0.0) else None}
def active_code_width(mu: np.ndarray | float, cr: dict[str, Any]) -> np.ndarray: return cr["bin_widths"][np.searchsorted(cr["inner_edges"], np.clip(np.asarray(mu, dtype=float), 0.0, cr["full_scale"]), side="left")]
def active_crlb_bg(cr: dict[str, Any], bg_fb: float, rows: np.ndarray, cols: np.ndarray, sl_bg: int | None) -> np.ndarray | float: return bg_fb if not cr["use_dark_fields"] else ((cr["d_field"][rows[:, None], cols[None, :]] if cr["d_field"] is not None else 0.0) + (float(cr["s_sl"][sl_bg]) if (cr["s_sl"] is not None and sl_bg is not None) else 0.0))
def active_crlb_variance(spot_mu: np.ndarray, mu_alone: np.ndarray, cr: dict[str, Any], gain: float, shot_n: bool, noise: bool) -> np.ndarray:
    w = active_code_width(mu_alone, cr); return (gain * np.maximum(spot_mu, 0.0) if (shot_n and noise) else 0.0) + ((cr["temporal_rn"] ** 2 + cr["fpn_sigma"] ** 2) if noise else 0.0) + (w * w) / 12.0
def apply_camera_frame(sig: np.ndarray, sl_bg: int, bg_fb: float, f: int, seed: int, cr: dict[str, Any], gain: float, shot_n: bool, noise: bool, top: float, dtype: Any) -> np.ndarray:
    img, rng_f = np.asarray(sig, dtype=np.float64).copy(), (np.random.default_rng([int(seed), 31, int(f)]) if noise else None)
    if noise and shot_n and rng_f is not None:
        out = np.zeros_like(img)
        if np.any(pos := img > 1e-9): out[pos] = gain * rng_f.gamma(img[pos] / gain, 1.0)
        img = out
    img += ((cr["d_field"] if cr["d_field"] is not None else 0.0) + (float(cr["s_sl"][sl_bg]) if cr["s_sl"] is not None else 0.0)) if cr["use_dark_fields"] else float(bg_fb)
    if noise and rng_f is not None: img = img + (cr["fpn"] if cr["fpn"] is not None else 0.0) + (rng_f.normal(0.0, cr["temporal_rn"], img.shape) if cr["temporal_rn"] > 0.0 else 0.0)
    return cr["codes_arr"][np.searchsorted(cr["inner_edges"], np.clip(img, 0.0, top), side="left")].astype(dtype)
