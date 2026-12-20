"""General light-sheet depth profile: spec, validation, per-side quadrature, and exposure weight."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any
import numpy as np

SHEET_MODELS = ("sym_gaussian", "split_gaussian", "split_gg", "split_gg_quartic")
SHEET_PARAM_KEYS = ("model", "width_up_mm", "width_down_mm", "beta_up", "beta_down", "cutoff_up", "cutoff_down", "turn_span_scale", "turn_center_shift_sl")
WIDTH_SL_BOUNDS, BETA_BOUNDS, CUTOFF_BOUNDS, TURN_SCALE_BOUNDS = (0.15, 5.0), (0.8, 6.0), (0.0, 0.6), (0.2, 5.0)
SHEET_METHOD_SETTINGS: dict[str, Any] = dict(
    width_sl_bounds=list(WIDTH_SL_BOUNDS), beta_bounds=list(BETA_BOUNDS), cutoff_bounds=list(CUTOFF_BOUNDS), turn_scale_bounds=list(TURN_SCALE_BOUNDS),
    shift_sl_bounds=[-1.0, 1.0], interior_margin=1e-3, min_crossings=200, min_bin_samples=50, min_bins_per_side=3, min_turn_crossings=50, min_turn_bins=3, min_turn_bin_samples=5, turn_rmse_min_drop=0.10)
_N_GRID, _LOG_CUT, _LN2, _GL0, _GL1 = 2000, 25.0, math.log(2.0), 0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)
_num = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v))
def format_spec_help() -> str:
    return (f"Depth sheet model (optics.sheet_params; omit for legacy rendering and depth.py; overrides depth.symmetric_sheet in exposure fit when >= 2 unsaturated spots exist while grouping uses optics.sheet_fwhm_mm; verification covers upward sawtooth scans only; exposure_crlb unchanged):\n"
            f"  Keys (9): {', '.join(SHEET_PARAM_KEYS)}; models={list(SHEET_MODELS)}; width_sl={list(WIDTH_SL_BOUNDS)}, beta={list(BETA_BOUNDS)}, cutoff={list(CUTOFF_BOUNDS)}, turn_scale={list(TURN_SCALE_BOUNDS)}.\n"
            "  Command: just calibrate --depth-model --setup <pre.toml> --manifest <manifest.json> --tracker-from <t.tracker.toml> [--tracker-record <t.json>] --out <out.toml> --record-out <rec.json>.")
def validate_sheet_params(raw_table: Any, forward_slice_count: int | None, slice_spacing_mm: float | None = None) -> dict[str, Any]:
    """Validate optional optics.sheet_params table (9 keys) and return normalized values."""
    if not isinstance(raw_table, dict) or set(raw_table) != set(SHEET_PARAM_KEYS):
        got = set(raw_table) if isinstance(raw_table, dict) else set()
        raise ValueError(f"optics.sheet_params keys mismatch (missing={sorted(set(SHEET_PARAM_KEYS) - got)}, extra={sorted(got - set(SHEET_PARAM_KEYS))})")
    if not isinstance(raw_table["model"], str) or raw_table["model"] not in SHEET_MODELS: raise ValueError(f"optics.sheet_params.model must be one of {SHEET_MODELS}, got {raw_table['model']!r}")
    out: dict[str, Any] = {"model": raw_table["model"]}
    for k in SHEET_PARAM_KEYS[1:]:
        if not _num(raw_table[k]): raise ValueError(f"optics.sheet_params.{k} must be a finite number")
        out[k] = float(raw_table[k])
    for k in ("width_up_mm", "width_down_mm"):
        if out[k] <= 0.0: raise ValueError(f"optics.sheet_params.{k} must be > 0")
        if slice_spacing_mm and slice_spacing_mm > 0.0 and not (WIDTH_SL_BOUNDS[0] <= (h := out[k] / float(slice_spacing_mm)) <= WIDTH_SL_BOUNDS[1]):
            raise ValueError(f"optics.sheet_params.{k} / slice_spacing_mm = {h:.4g} outside {WIDTH_SL_BOUNDS}\nNext: check slice_spacing_mm or use legacy sheet")
    for k, (lo, hi) in (("beta_up", BETA_BOUNDS), ("beta_down", BETA_BOUNDS), ("cutoff_up", CUTOFF_BOUNDS), ("cutoff_down", CUTOFF_BOUNDS), ("turn_span_scale", TURN_SCALE_BOUNDS)):
        if not (lo <= out[k] <= hi): raise ValueError(f"optics.sheet_params.{k}={out[k]} outside {(lo, hi)}")
    if forward_slice_count is not None and abs(out["turn_center_shift_sl"]) > float(forward_slice_count):
        raise ValueError(f"optics.sheet_params.turn_center_shift_sl={out['turn_center_shift_sl']} outside [-{forward_slice_count}, +{forward_slice_count}]")
    return out
def _build_side(h: float, beta: float, cutoff: float) -> tuple[float, float, np.ndarray, float, float]:
    hi = (_LOG_CUT / _LN2) ** (1.0 / beta)
    if cutoff > 0.0:
        lo, hi = 0.0, min(hi, (_LOG_CUT ** 0.25) / cutoff)
        for _ in range(60): mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if (_LN2 * (mid ** beta) + (cutoff * mid) ** 4 < _LOG_CUT) else (lo, mid)
    r_max, du = hi, 1.0 / _N_GRID; x_max, u0 = h * r_max, np.linspace(0.0, 1.0, _N_GRID + 1)[:-1]
    u_q = np.stack((u0 + du * _GL0, u0 + du * _GL1), axis=1); r_q = r_max * (u_q * u_q)
    w_q = (x_max * du) * u_q * np.exp(-_LN2 * (r_q ** beta) - (cutoff * r_q) ** 4)
    cdf = np.empty(_N_GRID + 1, dtype=np.float64); cdf[0] = 0.0; np.cumsum(w_q.sum(axis=1), out=cdf[1:])
    return r_max, x_max, cdf, float(cdf[-1]), float(((x_max * (u_q * u_q)) * w_q).sum())
@dataclass(frozen=True)
class SheetModel:
    model: str; h_up: float; h_down: float; beta_up: float; beta_down: float; cutoff_up: float; cutoff_down: float; turn_scale: float; turn_shift: float
    r_max_up: float; x_max_up: float; cdf_up: np.ndarray; r_max_down: float; x_max_down: float; cdf_down: np.ndarray; area_sl: float; d_cm: float
def build_sheet_model(h_up: float, h_down: float, beta_up: float, beta_down: float, cutoff_up: float = 0.0, cutoff_down: float = 0.0, *, model: str = "split_gg_quartic", turn_scale: float = 1.0, turn_shift: float = 0.0) -> SheetModel:
    ru, xu, cu, au, mu = _build_side(h_up, beta_up, cutoff_up); rd, xd, cd, ad, md = _build_side(h_down, beta_down, cutoff_down)
    return SheetModel(model, h_up, h_down, beta_up, beta_down, cutoff_up, cutoff_down, turn_scale, turn_shift, ru, xu, cu, rd, xd, cd, au + ad, (md - mu) / (au + ad))
def parse_sheet_model(optics: dict[str, Any], slice_spacing_mm: float, forward_slice_count: int | None) -> SheetModel | None:
    """Return compiled SheetModel when optics.sheet_params is populated, else None (legacy)."""
    if (raw := optics.get("sheet_params")) in (None, "", {}): return None
    p = validate_sheet_params(raw, forward_slice_count, slice_spacing_mm); dz = float(slice_spacing_mm)
    return build_sheet_model(p["width_up_mm"] / dz, p["width_down_mm"] / dz, p["beta_up"], p["beta_down"], p["cutoff_up"], p["cutoff_down"], model=p["model"], turn_scale=p["turn_span_scale"], turn_shift=p["turn_center_shift_sl"])
def _side_int(x: np.ndarray, rm: float, xm: float, b: float, q: float, cdf: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64); hi = x >= xm; out[hi] = cdf[-1]; mid = (x > 0.0) & (~hi)
    if np.any(mid):
        u = np.sqrt(x[mid] / xm); idx = np.minimum((u * _N_GRID).astype(np.int64), _N_GRID - 1); u0 = idx * (1.0 / _N_GRID); du = u - u0
        u1, u2 = u0 + du * _GL0, u0 + du * _GL1; r1, r2 = rm * u1 * u1, rm * u2 * u2
        out[mid] = cdf[idx] + xm * du * (u1 * np.exp(-_LN2 * (r1 ** b) - (q * r1) ** 4) + u2 * np.exp(-_LN2 * (r2 ** b) - (q * r2) ** 4))
    return out
def sheet_model_weight_uncentered_array(d0: np.ndarray, d1: np.ndarray, m: SheetModel) -> np.ndarray:
    """Mean uncentered profile S(d) over d in [d0, d1] (slices)."""
    a0, a1 = np.asarray(d0, dtype=np.float64), np.asarray(d1, dtype=np.float64); lo, hi = np.minimum(a0, a1), np.maximum(a0, a1); span = hi - lo; out = np.empty_like(span); tiny = span < 1e-9
    _f = lambda d: np.where(d < 0.0, -_side_int(-d, m.r_max_up, m.x_max_up, m.beta_up, m.cutoff_up, m.cdf_up), _side_int(d, m.r_max_down, m.x_max_down, m.beta_down, m.cutoff_down, m.cdf_down))
    if np.any(~tiny): out[~tiny] = np.clip((_f(hi[~tiny]) - _f(lo[~tiny])) / span[~tiny], 0.0, 1.0)
    if np.any(tiny):
        dm = 0.5 * (a0[tiny] + a1[tiny]); r = np.where(dm < 0.0, -dm / m.h_up, dm / m.h_down)
        out[tiny] = np.exp(-_LN2 * (r ** np.where(dm < 0.0, m.beta_up, m.beta_down)) - (np.where(dm < 0.0, m.cutoff_up, m.cutoff_down) * r) ** 4)
    return out
def sheet_model_weight_uncentered(d0: float, d1: float, m: SheetModel) -> float: return float(sheet_model_weight_uncentered_array(np.array([d0]), np.array([d1]), m)[0])
def sheet_model_weight(z_p0: float, z_p1: float, z_a: float, z_b: float, model: SheetModel) -> float: return sheet_model_weight_uncentered(z_a - z_p0 + model.d_cm, z_b - z_p1 + model.d_cm, model)
