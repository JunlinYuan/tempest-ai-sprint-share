"""Grey-level map estimation from pixel-code histograms."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from tempest_track.ingest import open_stack

__all__ = ["estimate_grey_map", "histogram_from_manifest"]


def histogram_from_manifest(manifest_path: Path) -> tuple[np.ndarray, int]:
    """Stream integer frames via open_stack into one fixed-length int64 histogram."""
    mpath = Path(manifest_path)
    bd = json.loads(mpath.read_text(encoding="utf-8"))["image"]["bit_depth"]
    if isinstance(bd, bool) or not isinstance(bd, int) or bd < 1:
        raise ValueError(f"manifest.image.bit_depth must be integer >= 1, got {bd!r}")
    fs = (1 << bd) - 1
    hist = np.zeros(fs + 1, dtype=np.int64)
    with open_stack(mpath) as stack:
        for _, _, img in stack:
            arr = np.asarray(img)
            if not np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
                raise ValueError(f"REFUSED: unavailable: integer frames required, got dtype={arr.dtype}\n"
                                 "Next: convert or re-ingest integer camera frames (0..2**bit_depth-1).")
            if arr.size and (int(arr.min()) < 0 or int(arr.max()) > fs):
                raise ValueError(f"REFUSED: unavailable: frame pixel values outside 0..{fs}\n"
                                 "Next: verify bit_depth and archive pixel range before estimation.")
            hist += np.bincount(arr.ravel(), minlength=fs + 1)
    return hist, bd


def _no_inverse(arr: np.ndarray, occ: np.ndarray, rule: str, note: str) -> dict[str, Any]:
    codes = occ.tolist()
    return {
        "grey_codes": codes, "grey_code_counts": [int(arr[c]) for c in codes], "grey_linear_levels": [],
        "grey_map_rule": rule, "c_dense": None,
        "sources": {"grey_codes": "measured", "grey_code_counts": "measured",
                    "grey_linear_levels": "estimated", "grey_map_rule": "estimated"},
        "notes": {"grey_codes": f"observed codes ({len(codes)} of {arr.size})",
                  "grey_code_counts": f"direct pixel tally across {int(arr.sum())} pixels",
                  "grey_linear_levels": note, "grey_map_rule": note},
    }


def _first_dense_run(hist: np.ndarray, c_min: int, c_max: int, run_len: int) -> int | None:
    consec = 0
    for c in range(c_min, c_max + 1):
        consec = consec + 1 if hist[c] > 0 else 0
        if consec == run_len:
            return c - run_len + 1
    return None


def _solve_tail(c_d: int, x_d: float, fs: int, s_d: float) -> tuple[float, np.ndarray]:
    def _step0(p: float) -> float:
        r0 = (c_d / fs) ** p
        return (fs - x_d) * (((c_d + 1) / fs) ** p - r0) / (1.0 - r0)
    lo, hi = 1e-4, 50.0
    while _step0(hi) > s_d and hi < 1e4:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _step0(mid) > s_d else (lo, mid)
    p = 0.5 * (lo + hi)
    r0 = (c_d / fs) ** p
    levels = x_d + (fs - x_d) * ((np.arange(c_d, fs + 1, dtype=float) / fs) ** p - r0) / (1.0 - r0)
    levels[0], levels[-1] = x_d, float(fs)
    return p, levels


def estimate_grey_map(hist: np.ndarray, bit_depth: int) -> dict[str, Any]:
    """Estimate a camera grey-level map from a 1D non-negative integer pixel-code histogram."""
    if isinstance(bit_depth, bool) or not isinstance(bit_depth, int) or bit_depth < 1:
        raise ValueError(f"bit_depth must be an integer >= 1, got {bit_depth!r}")
    fs, arr = (1 << bit_depth) - 1, np.asarray(hist)
    if arr.ndim != 1 or arr.shape[0] != fs + 1:
        raise ValueError(f"hist must be 1D of length {fs + 1}, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_ or bool(np.any(arr < 0)):
        raise ValueError("hist must be a non-negative integer array")
    occ = np.flatnonzero(arr > 0)
    if occ.size < 2:
        return _no_inverse(arr, occ, "insufficient_coverage_linear_fallback", f"{occ.size} occupied code(s)")
    c_min, c_max = int(occ[0]), int(occ[-1])
    span = c_max - c_min + 1
    min_span, run_len = max(16, int(round(0.10 * fs))), max(12, int(round(0.06 * fs)))
    c_d = _first_dense_run(arr, c_min, c_max, run_len)
    if span < min_span or c_d is None:
        return _no_inverse(arr, occ, "insufficient_coverage_linear_fallback",
                           f"span {span} (<{min_span}) or no dense run >={run_len}")
    missing = arr[c_min:c_max + 1] == 0
    n_miss = int(missing.sum())
    max_gap = int(np.max(np.diff(np.flatnonzero(np.concatenate(([True], ~missing, [True])))) - 1))
    if n_miss == 0 or (n_miss / span <= 0.05 and max_gap < 2):
        return _no_inverse(arr, occ, "plain_linear", f"occupied {occ.size}/{span} in [{c_min},{c_max}] "
                           f"(missing {n_miss / span:.3%}, max_gap={max_gap}); raw=file depth assumed")
    first_gap = c_min + int(np.flatnonzero(missing)[0])
    dense_occ = float(np.mean(arr[c_d:c_max + 1] > 0))
    if c_d < first_gap or dense_occ < 0.90:
        return _no_inverse(arr, occ, "unmapped_nonlinear_linear_fallback",
                           f"gaps [{c_min},{c_max}] (c_d={c_d}, first_gap={first_gap}, occ={dense_occ:.3f})")
    max_dark_c, mid = max(2, int(round(0.02 * fs))), (c_min + c_d) // 2
    miss_lo = float(np.mean(arr[c_min:mid] == 0)) if mid > c_min else 0.0
    miss_hi = float(np.mean(arr[mid:c_d] == 0)) if c_d > mid else 1.0
    if c_min > max_dark_c or not (miss_lo > miss_hi):
        return _no_inverse(arr, occ, "insufficient_coverage_linear_fallback",
                           f"dark anchor c_min={c_min} (>{max_dark_c}) or non-thinning gaps")
    sparse = occ[occ <= c_d]
    x_d, wmask = float(sparse.size - 1), sparse >= max(c_min, c_d - max(12, int(round(0.08 * c_d))))
    if int(wmask.sum()) < 2:
        return _no_inverse(arr, occ, "insufficient_coverage_linear_fallback", "<2 codes in OLS window")
    s_d = float(np.clip(np.polyfit(sparse[wmask].astype(float),
                                   np.arange(sparse.size, dtype=float)[wmask], 1)[0], 1e-6, 1.0))
    p, tail_levels = _solve_tail(c_d, x_d, fs, s_d)
    codes = sparse[:-1].tolist() + list(range(c_d, fs + 1))
    levels = [float(i) for i in range(sparse.size - 1)] + [float(v) for v in tail_levels]
    n_zero = sum(1 for c in range(c_d, fs + 1) if arr[c] == 0)
    note = (f"c_dense={c_d}, x_d={x_d:.0f}, s_d={s_d:.4f}, p={p:.3f}, top=S={fs}, zero-tail={n_zero}; "
            "tail validated on gamma 2.2 and Rec. 709 (raw levels > file codes not validated)")
    return {
        "grey_codes": codes, "grey_code_counts": [int(arr[c]) for c in codes], "grey_linear_levels": levels,
        "grey_map_rule": f"sparse_rank_smooth_tail(c_dense={c_d},top=S)", "c_dense": c_d,
        "sources": {"grey_codes": "measured", "grey_code_counts": "measured",
                    "grey_linear_levels": "estimated", "grey_map_rule": "estimated"},
        "notes": {"grey_codes": f"observed <{c_d} + complete {c_d}..{fs} ({n_zero} unsampled)",
                  "grey_code_counts": f"direct pixel tally across {int(arr.sum())} pixels",
                  "grey_linear_levels": note, "grey_map_rule": note},
    }
