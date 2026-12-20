"""Rotated 2D Gaussian spot optics: spec, validator, and shared pixel/sensitivity model."""
from __future__ import annotations
import logging, math
from typing import Any
import numpy as np
from numpy.polynomial.legendre import leggauss

_LOG = logging.getLogger("tempest_track.render")
SPOT_OPTICS_SPEC: dict[str, Any] = {
    "keys": {
        "angle_deg": "Fixed tilt deg [-90, 90] rotating both orthogonal width axes.",
        "y_defocus": "3D vertical defocus {slope_px_per_sl >= 0, focus_sl} paired with optics.spot_sigma_focus_y_px.",
        "aspect_ratio": "Planar vertical-to-horizontal width ratio (> 0); mutually exclusive with y_defocus.",
        "log_ar_sweep_sd": "Crossing-to-crossing SD of log(sigma_x/sigma_y) (>= 0); seed (run_seed, 19, pid, sweep).",
    },
    "bounds": {
        "min_width_px": 0.20, "switch_width_px": 0.45, "fit_width_min_px": 0.12, "max_nfev": 35,
        "min_crossings": 20, "min_planar_spots": 50, "min_ang_spots": 12, "min_band_groups": 10,
        "min_sd_crossings": 10, "min_log_ar_sd": 0.02, "ang_el_min_px": 0.02, "match_width_mult": 3.0, "match_step_mult": 1.5,
        "compete_mult": 2.0, "min_depth_levels": 3, "min_defocus_span_mult": 0.25, "max_slope_rel_se": 0.5, "min_keep_z": 2.0,
    },
    "example_record": {
        "manifest_sha256": "<64-hex>", "sweep_range": [0, 4800], "n_isolated_spots": 1200, "n_crossings": 300,
        "region_band_diagnostic": {"field_varying": False, "max_z": 0.6},
        "records": [{"key": "angle_deg", "value": 42.0, "n": 300, "se": 1.2, "kept": True,
                     "reason": "kept (>2 SE)", "check_row_delta": None}],
    },
}
_GL: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_KEYS, _B = frozenset(SPOT_OPTICS_SPEC["keys"]), SPOT_OPTICS_SPEC["bounds"]
_MIN_W, _SW_W = float(_B["min_width_px"]), float(_B["switch_width_px"])
_num = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v))

def rotated_half(sx: float, sy: float) -> int:
    return int(math.ceil(4.0 * max(sx, sy))) + 1

def spot_window(xp: float, yp: float, half: int, nx: int, ny: int, pad: int = 0, dtype: Any = None) -> tuple[int, int, np.ndarray, np.ndarray] | None:
    c, r = int(round(xp)), int(round(yp))
    cols = np.arange(max(c - half - pad, 0), min(c + half + pad + 1, nx), dtype=dtype)
    rows = np.arange(max(r - half - pad, 0), min(r + half + pad + 1, ny), dtype=dtype)
    return (c, r, cols, rows) if (cols.size and rows.size) else None

def format_spec_help() -> str:
    ks = "\n".join(f"  - {k}: {v}" for k, v in SPOT_OPTICS_SPEC["keys"].items())
    return (f"Spot optics (optics.spot_shape_params; empty keeps legacy path):\n{ks}\n"
            f"  Bounds: min_width={_MIN_W} px, switch={_SW_W} px (6x6/10x10), "
            f"min_crossings={_B['min_crossings']}, min_planar_spots={_B['min_planar_spots']}, keep>{_B['min_keep_z']} SE.")

def parse_spot_optics(opt: dict[str, Any], law: tuple[float, float, float, float] | None, sk: Any, xb: Any) -> dict[str, Any] | None:
    raw = opt.get("spot_shape_params")
    if not raw: return None
    if not isinstance(raw, dict): raise ValueError("optics.spot_shape_params must be a table")
    if extra := set(raw) - _KEYS: raise ValueError(f"Unknown optics.spot_shape_params keys: {sorted(extra)}")
    if sk is not None or xb is not None: raise ValueError("Active spot_skew_px/spot_x_exponent conflict with spot_shape_params")
    if "y_defocus" in raw and "aspect_ratio" in raw: raise ValueError("y_defocus and aspect_ratio are mutually exclusive")
    ang, ar, sd = raw.get("angle_deg", 0.0), raw.get("aspect_ratio"), raw.get("log_ar_sweep_sd", 0.0)
    if not (_num(ang) and -90.0 <= float(ang) <= 90.0): raise ValueError(f"angle_deg must be in [-90, 90], got {ang!r}")
    if ar is not None and not (_num(ar) and float(ar) > 0.0): raise ValueError(f"aspect_ratio must be > 0, got {ar!r}")
    if not (_num(sd) and float(sd) >= 0.0): raise ValueError(f"log_ar_sweep_sd must be >= 0, got {sd!r}")
    yd, s0y_r = raw.get("y_defocus"), opt.get("spot_sigma_focus_y_px")
    s0y = float(s0y_r) if _num(s0y_r) and float(s0y_r) > 0.0 else None
    if s0y is not None and yd is None:
        raise ValueError("optics.spot_sigma_focus_y_px requires y_defocus when spot_shape_params is non-empty")
    ky = zfy = None
    if yd is not None:
        if law is None or s0y is None: raise ValueError("y_defocus requires spot width law and optics.spot_sigma_focus_y_px")
        if not (isinstance(yd, dict) and set(yd) == {"slope_px_per_sl", "focus_sl"} and _num(yd["slope_px_per_sl"])
                and float(yd["slope_px_per_sl"]) >= 0.0 and _num(yd["focus_sl"])):
            raise ValueError(f"y_defocus invalid: {yd!r}")
        ky, zfy = float(yd["slope_px_per_sl"]), float(yd["focus_sl"])
    return {"angle_rad": math.radians(float(ang)), "s0y": s0y, "ky": ky, "zfy": zfy,
            "aspect_ratio": None if ar is None else float(ar), "log_ar_sweep_sd": float(sd)}

def spot_shape_for_crossing(so: dict[str, Any], law: tuple[float, float, float, float] | None, sig_xy: float, z_sl: float,
                            off_i: float, run_seed: int, pid: int, sweep_idx: int, clamp_hits: list[int] | None = None) -> tuple[str, float, float, float]:
    sx = (math.sqrt(law[0] ** 2 + (law[1] * (z_sl - law[2])) ** 2) + off_i) if law is not None else float(sig_xy)
    if so["ky"] is not None: sy = math.sqrt(so["s0y"] ** 2 + (so["ky"] * (z_sl - so["zfy"])) ** 2) + off_i
    elif so["aspect_ratio"] is not None: sy = sx * so["aspect_ratio"]
    else: sy = sx
    if so["log_ar_sweep_sd"] > 0.0:
        fac = math.exp(0.5 * float(np.random.default_rng([int(run_seed), 19, int(pid), int(sweep_idx)]).normal(0.0, so["log_ar_sweep_sd"])))
        sx, sy = sx * fac, sy / fac
    if (sx < _MIN_W or sy < _MIN_W) and clamp_hits is not None: clamp_hits[0] += 1
    return ("rot2d", max(sx, _MIN_W), max(sy, _MIN_W), so["angle_rad"])

def log_clamp_hits(n_hits: int) -> None:
    if n_hits > 0: _LOG.warning("spot_shape_params clamped %d spot(s) to %.2f px minimum width", n_hits, _MIN_W)

def render_rotated_spot(xp: float, yp: float, nx: int, ny: int, sx: float, sy: float, theta_rad: float, *,
                        pad: int = 0, need_grad: bool = False) -> tuple[int, int, np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    half = rotated_half(sx, sy)
    if (win := spot_window(xp, yp, half, nx, ny, pad=pad, dtype=float)) is None: return None
    c, r, cols, rows = win
    order = 6 if min(sx, sy) >= _SW_W else 10
    if order not in _GL: x, w = leggauss(order); _GL[order] = (0.5 * x, 0.5 * w)
    gn, gw = _GL[order]; ct, st = math.cos(theta_rad), math.sin(theta_rad)
    g2 = lambda dx, dy: np.exp(-0.5 * (((ct * dx + st * dy) / sx) ** 2 + ((-st * dx + ct * dy) / sy) ** 2)) / (2.0 * math.pi * sx * sy)
    qx, qy = (cols[:, None] + gn[None, :]).ravel() - xp, (rows[:, None] + gn[None, :]).ravel() - yp
    psf = np.einsum("a,iajc,c->ij", gw, g2(qx[None, :], qy[:, None]).reshape(rows.size, order, cols.size, order), gw)
    mask = ((np.abs(cols - c) <= half)[None, :] & (np.abs(rows - r) <= half)[:, None]) if pad else None
    if mask is not None: psf = np.where(mask, psf, 0.0)
    if not need_grad: return int(rows[0]), int(cols[0]), psf, None, None
    xe, ye = np.arange(cols[0], cols[-1] + 2.0) - 0.5 - xp, np.arange(rows[0], rows[-1] + 2.0) - 0.5 - yp
    ex = np.einsum("a,iaj->ij", gw, g2(xe[None, :], qy[:, None]).reshape(rows.size, order, cols.size + 1))
    ey = np.einsum("ija,a->ij", g2(qx[None, :], ye[:, None]).reshape(rows.size + 1, cols.size, order), gw)
    dx_p, dy_p = ex[:, :-1] - ex[:, 1:], ey[:-1, :] - ey[1:, :]
    return int(rows[0]), int(cols[0]), psf, (np.where(mask, dx_p, 0.0) if mask is not None else dx_p), (np.where(mask, dy_p, 0.0) if mask is not None else dy_p)
