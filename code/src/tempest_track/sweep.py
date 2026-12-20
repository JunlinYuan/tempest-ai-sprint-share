"""Sweep structure inference, run-sheet clock parity, and frame-set mapping.

Evidence-only record JSON (written only when status == "ok"):
  schema_version ("1.0"), status ("ok"),
  partition_source ("measured_from_frames" | "declared_unverified"),
  setup_sha256 (contracts.setup_digest), manifest_identity (contracts.manifest_identity),
  max_sweeps_requested (int), clock (dict, including unrounded_sweep_rate_hz),
  frames_per_sweep (int), sweep_pattern (str), sweep_direction (str), sign_known (bool),
  phase_offset_frames (int), raw_frame_range ([int, int] 0-based inclusive), n_sweeps (int),
  forward_raw_frames (list[int]), turn_raw_frames (list[int]), lit_slice_indices (list[int]).
"""

from __future__ import annotations

import argparse, decimal, json, re, tomllib
from pathlib import Path
from typing import Any

import numpy as np
import tomlkit

from tempest_track.contracts import (
    RUN_SHEET_REQUIRED, load_setup, manifest_identity, map_raw_frame, setup_digest, validate_format,
)
from tempest_track.ingest import open_stack

SWEEP_REQUIRED = frozenset({
    "sweep.frames_per_sweep", "sweep.sweep_rate_hz", "sweep.sweep_pattern",
    "sweep.sweep_direction", "sweep.phase_offset_frames",
    "sweep.forward_slice_indices", "sweep.turn_slice_indices", "sweep.lit_slice_indices",
})
_SWEEP_KEYS = tuple(k.split(".", 1)[1] for k in sorted(SWEEP_REQUIRED))
_INPUT_REQ = RUN_SHEET_REQUIRED - {"sweep.frames_per_sweep", "sweep.sweep_rate_hz"}
_DECL_SRCS = frozenset({"from the run sheet", "given"})
_VALID_DIRS = {"sawtooth": frozenset({"up", "down", "sweep-relative"}),
               "triangle": frozenset({"up_first", "down_first"})}
_TRI_NOTE = "z-sign sweep-relative; odd-sweep reversal only"


def _rate_prec(setup_path: Path, fallback: float) -> tuple[float, float, int]:
    txt = setup_path.read_text(encoding="utf-8")
    sec = re.search(r"(?ms)^\[sweep\]\s*\n(.*?)(?=^\[|\Z)", txt)
    pat = r"(?m)^sweep_rate_hz\s*=\s*\{[^}\n]*\bvalue\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    m = re.search(pat, sec.group(1)) if sec else None
    if not m:
        sub = re.search(r"(?ms)^\[sweep\.sweep_rate_hz\]\s*\n(.*?)(?=^\[|\Z)", txt)
        vpat = r"(?m)^value\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
        m = re.search(vpat, sub.group(1)) if sub else None
    if not m:
        return float(fallback), 0.5, 0
    dec = decimal.Decimal(m.group(1))
    exp = int(dec.as_tuple().exponent)
    return float(dec), 0.5 * (10.0 ** exp), max(0, -exp)


def verify_run_sheet_clock(manifest_path: Path, setup_path: Path) -> dict[str, Any]:
    """Pure metadata parity between setup.toml timing and manifest.timing.frame_rate_hz."""
    man = validate_format("manifest", manifest_path)
    raw = tomllib.loads(setup_path.read_text(encoding="utf-8"))
    vals, prov = load_setup(setup_path, required=_INPUT_REQ, strict_keys=("simulation" in raw))
    sw, cam_fps = vals["sweep"], float(man["timing"]["frame_rate_hz"])
    f_val = None if sw.get("frames_per_sweep") is None else int(sw["frames_per_sweep"])
    r_val = None if sw.get("sweep_rate_hz") is None else float(sw["sweep_rate_hz"])
    srcs = {k: prov[f"sweep.{k}"] for k in ("frames_per_sweep", "sweep_rate_hz")}
    if f_val is None and r_val is None:
        return {"status": "unavailable", "frames_per_sweep": None, "sweep_rate_hz": None,
                "unrounded_sweep_rate_hz": None, "sources": srcs,
                "detail": "frames_per_sweep and sweep_rate_hz absent"}
    if f_val is None or r_val is None:
        return {"status": "partial", "frames_per_sweep": f_val, "sweep_rate_hz": r_val,
                "unrounded_sweep_rate_hz": (cam_fps / f_val) if f_val else None, "sources": srcs,
                "detail": f"partial: F={f_val}, rate={r_val}, cam_fps={cam_fps:.6f}"}
    sr, ulp, decs = _rate_prec(setup_path, r_val)
    imp = cam_fps / f_val
    det = f"cam_fps/F={imp:.6f} (rounded={round(imp, decs):.{decs}f}) vs setup={sr} +/- {ulp:g} Hz"
    return {"status": "ok" if abs(imp - sr) <= ulp else "mismatch", "frames_per_sweep": f_val,
            "sweep_rate_hz": r_val, "unrounded_sweep_rate_hz": imp, "sources": srcs, "detail": det}


def sweep_frame_sets(
    n_frames: int, sweep: dict[str, Any], *, max_sweeps: int | None = 50,
) -> dict[str, Any]:
    """Single production complete-sweep selector via contracts.map_raw_frame."""
    fps, phase = int(sweep["frames_per_sweep"]), int(sweep["phase_offset_frames"])
    avail = max(0, (int(n_frames) - phase) // fps)
    n_sw = avail if max_sweeps is None else min(avail, int(max_sweeps))
    if n_sw <= 0:
        return {"raw_frame_range": None, "n_sweeps": 0, "forward_raw_frames": [], "turn_raw_frames": []}
    start, end = phase, phase + n_sw * fps - 1
    fwd, turn = [], []
    for idx in range(start, end + 1):
        info = map_raw_frame(idx, end + 1, sweep)
        if info["active"]:
            fwd.append(idx)
        elif info["reason"] == "turn":
            turn.append(idx)
    return {"raw_frame_range": [start, end], "n_sweeps": n_sw,
            "forward_raw_frames": fwd, "turn_raw_frames": turn}


def _frame_excess(frame: np.ndarray) -> tuple[float, int, np.ndarray]:
    arr = frame.astype(np.float64, copy=False)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    bg = arr[arr <= float(np.percentile(arr, 90))]
    step = 1.0 if np.issubdtype(frame.dtype, np.integer) else 0.0
    noise = max(mad, float(np.std(bg)) if bg.size else 0.0, step)
    noise = noise if noise > 0.0 else 1e-6 * max(1.0, float(np.max(arr) - med))
    mask = arr > med + 5.0 * noise
    cnt = int(np.count_nonzero(mask))
    return (float(np.sum(arr[mask] - med)) if cnt else 0.0), cnt, mask


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    da, db = a - a.mean(), b - b.mean()
    den = float(np.linalg.norm(da) * np.linalg.norm(db))
    return float(np.dot(da, db) / den) if den > 1e-12 else 0.0


def _lag_corrs(x: np.ndarray, max_lag: int) -> dict[int, float]:
    n = len(x)
    cs = np.concatenate(([0.0], np.cumsum(x)))
    cs2 = np.concatenate(([0.0], np.cumsum(x * x)))
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(fx * np.conj(fx), n=nfft)
    out: dict[int, float] = {}
    for lag in range(2, max_lag + 1):
        m = n - lag
        sa, sb = cs[m], cs[n] - cs[lag]
        va = max(0.0, cs2[m] - sa * sa / m)
        vb = max(0.0, (cs2[n] - cs2[lag]) - sb * sb / m)
        den = float(np.sqrt(va * vb))
        out[lag] = float((ac[lag] - sa * sb / m) / den) if den > 1e-12 else 0.0
    return out


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    h, w, out = *mask.shape, np.zeros_like(mask)
    for dy in range(-r, r + 1):
        y0, y1 = max(0, dy), h + min(0, dy)
        for dx in range(-r, r + 1):
            x0, x1 = max(0, dx), w + min(0, dx)
            out[y0:y1, x0:x1] |= mask[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    return out


def _arcs(lit: np.ndarray) -> list[list[int]]:
    n = len(lit)
    if not np.any(lit):
        return []
    if np.all(lit):
        return [list(range(n))]
    z, out, cur = next(i for i in range(n) if not lit[i]), [], []
    for off in range(1, n + 1):
        idx = (z + off) % n
        if lit[idx]:
            cur.append(idx)
        elif cur:
            out.append(cur)
            cur = []
    return out + ([cur] if cur else [])


def _tri_axis(prof2: np.ndarray, f_len: int) -> tuple[int, float, float]:
    p_max, best_a, best_c, best_s = float(np.max(prof2)), 0, -1.0, 0.0
    for a in range(f_len):
        if p_max > 0.0 and (prof2[a] >= 0.5 * p_max or prof2[a + f_len] >= 0.5 * p_max):
            continue
        r = np.roll(prof2, -a)
        h0, h1 = r[:f_len], r[f_len:]
        s0, s1 = float(h0.sum()), float(h1.sum())
        if min(s0, s1) > 0.0 and 0.5 <= s0 / s1 <= 2.0 and (c := _corr(h0, h1[::-1])) > best_c:
            best_a, best_c, best_s = a, c, _corr(h0, h1)
    return best_a, best_c, best_s


def _xy_overlap(st: Any, f_len: int, n_avail: int, prim: list[int], sec: list[int]) -> float:
    ovs: list[float] = []
    for sw in range(min(max(1, n_avail // f_len), 8)):
        base = sw * f_len
        if base + f_len > n_avail:
            break
        mp = np.logical_or.reduce([_frame_excess(st[base + k][1])[2] for k in prim])
        ms = np.logical_or.reduce([_frame_excess(st[base + k][1])[2] for k in sec])
        if np.any(mp) and np.any(ms):
            br = max(1.0, float(np.sqrt(np.count_nonzero(mp) / (np.pi * max(1, len(prim))))))
            rd = max(3, min(12, int(round(2.0 * min(br, 6.0)))))
            ovs.append(float(np.count_nonzero(ms & _dilate(mp, rd))) / float(np.count_nonzero(ms)))
    return float(np.median(ovs)) if ovs else 0.0


def recover_from_frames(manifest_path: Path, max_prefix_frames: int = 4000) -> dict[str, Any]:
    """Frame-only sweep recovery taking zero setup inputs."""
    man = validate_format("manifest", manifest_path)
    n_tot, cam_fps = int(man["n_frames"]), float(man["timing"]["frame_rate_hz"])
    n_read = min(n_tot, int(max_prefix_frames))
    if n_read // 2 < 2:
        return {"status": "undetermined", "reason": "Too few frames for period search."}
    with open_stack(manifest_path) as st:
        ex, cnts = np.empty(n_read), np.empty(n_read, dtype=np.int64)
        for i in range(n_read):
            ex[i], cnts[i], _ = _frame_excess(st[i][1])
        if float(np.std(ex)) <= 1e-12 or float(ex.max()) <= 0.0:
            return {"status": "undetermined", "reason": "Constant or empty bright-pixel trace."}
        max_lag = n_read // 2
        rs = _lag_corrs(ex, max_lag)
        r_max = max(rs.values())
        if r_max < 0.50:
            return {"status": "undetermined", "reason": f"No strong repeat period (max r={r_max:.3f})."}
        p_lag = min(lag for lag, v in rs.items() if v >= r_max - 0.05)
        rP = rs[p_lag]
        r_h = rs.get(p_lag // 2, -1.0) if p_lag % 2 == 0 and p_lag // 2 >= 2 else -1.0
        tri = False
        if p_lag % 2 == 0 and p_lag // 2 >= 2 and rP - r_h >= 0.05:
            p2 = ex[: (n_read // p_lag) * p_lag].reshape(-1, p_lag).mean(axis=0)
            _, rev_c, str_c = _tri_axis(p2, p_lag // 2)
            tri = rev_c >= 0.70 and (rev_c - str_c >= 0.05)
        pat, f_val = ("triangle", p_lag // 2) if tri else ("sawtooth", p_lag)
        if n_read < 4 * f_val:
            return {"status": "undetermined",
                    "reason": f"Need >= {4 * f_val} frames for F={f_val} (got {n_read}); "
                              "raise --max-prefix-frames."}
        rF, r2F = (r_h, rP) if tri else (rP, rs.get(2 * f_val) if 2 * f_val <= max_lag else None)
        if pat == "sawtooth":
            n_sw_f = n_read // f_val
            prof = ex[: n_sw_f * f_val].reshape(n_sw_f, f_val).mean(axis=0)
            med_c = np.median(cnts[: n_sw_f * f_val].reshape(n_sw_f, f_val), axis=0)
            lit_raw = (med_c >= 1) & (prof > 0.0)
            if not np.any(lit_raw):
                return {"status": "undetermined", "reason": "No lit slices above noise floor."}
            arc_m = ((med_c >= 3) & (prof >= 0.02 * float(prof.max()))
                     if float(med_c.max()) >= 3 else lit_raw)
            arc_list, fb = _arcs(arc_m), None
            if len(arc_list) >= 2:
                sc = [float(prof[a].sum()) for a in arc_list]
                ord_i = sorted(range(len(arc_list)), key=lambda i: (sc[i], len(arc_list[i])), reverse=True)
                prim, fb_cands = arc_list[ord_i[0]], []
                for idx in ord_i[1:]:
                    ov = _xy_overlap(st, f_val, n_read, prim, arc_list[idx])
                    if ov < 0.50:
                        return {"status": "undetermined",
                                "reason": f"Low spatial overlap ({ov:.2f}) on {arc_list[idx]}."}
                    fb_cands.append(arc_list[idx])
                if len(fb_cands) != 1 or (
                    abs(sc[ord_i[0]] - sc[ord_i[1]]) / max(sc[ord_i[0]], 1e-12) < 0.05
                    and len(prim) == len(fb_cands[0])
                ):
                    return {"status": "undetermined", "reason": "Ambiguous flyback arcs."}
                fb = fb_cands[0]
            sym_ambig = False
            if fb is None and len(arc_list) == 1:
                sym = max(_corr(prof, np.roll(prof[::-1], sh)) for sh in range(f_val))
                sym_ambig = bool(sym >= 0.90 and (r2F is None or abs(r2F - rF) < 0.05))
            return {"status": "ok", "n_frames": n_tot, "frame_rate_hz": cam_fps, "F": f_val,
                    "pattern": "sawtooth", "flyback_slices": fb,
                    "phase": (int(fb[0]) if fb is not None else None),
                    "all_lit": bool(np.all(lit_raw)), "symmetric_ambiguous": sym_ambig,
                    "excess_trace": ex, "bright_pixel_counts": cnts}
        np2 = n_read // (2 * f_val)
        prof2 = ex[: np2 * 2 * f_val].reshape(np2, 2 * f_val).mean(axis=0)
        med2 = np.median(cnts[: np2 * 2 * f_val].reshape(np2, 2 * f_val), axis=0)
        best_a, _, _ = _tri_axis(prof2, f_val)
        phase = int(best_a % f_val)
        lit2 = (med2 >= 1) & (prof2 > 0.0)
        lit_u = [k for k in range(f_val) if lit2[(phase + k) % (2 * f_val)]
                 or lit2[(phase + f_val + k) % (2 * f_val)]]
        if not lit_u:
            return {"status": "undetermined", "reason": "No lit slices in triangle sweep."}
        return {"status": "ok", "n_frames": n_tot, "frame_rate_hz": cam_fps, "F": f_val,
                "pattern": "triangle", "flyback_slices": None, "phase": phase,
                "all_lit": len(lit_u) == f_val, "symmetric_ambiguous": False,
                "excess_trace": ex, "bright_pixel_counts": cnts}


def _window_lit(
    ex: np.ndarray, cnts: np.ndarray, phase: int, f_val: int, pat: str, max_sweeps: int,
) -> list[int]:
    n_read = len(ex)
    if pat == "sawtooth":
        n_sw = min(max_sweeps, (n_read - phase) // f_val)
        if n_sw <= 0:
            return []
        se = ex[phase : phase + n_sw * f_val].reshape(n_sw, f_val).mean(axis=0)
        sc = np.median(cnts[phase : phase + n_sw * f_val].reshape(n_sw, f_val), axis=0)
        return [k for k in range(f_val) if sc[k] >= 1 and se[k] > 0.0]
    n_cyc = min(max(1, max_sweeps // 2), (n_read - phase) // (2 * f_val))
    if n_cyc <= 0:
        return []
    se2 = ex[phase : phase + n_cyc * 2 * f_val].reshape(n_cyc, 2 * f_val).mean(axis=0)
    sc2 = np.median(cnts[phase : phase + n_cyc * 2 * f_val].reshape(n_cyc, 2 * f_val), axis=0)
    lit2 = (sc2 >= 1) & (se2 > 0.0)
    return [k for k in range(f_val) if lit2[k] or lit2[f_val + k]]


def _fail(status: str, reason: str, clock: dict[str, Any]) -> dict[str, Any]:
    return {"status": status, "reason": reason, "partition_source": None, "sweep": {}, "sources": {},
            "notes": {}, "raw_frame_range": None, "n_sweeps": 0, "clock": clock}


def _pack_ok(
    sw: dict[str, Any], prov: dict[str, str], decl_map: dict[str, Any], notes: dict[str, str],
    n_total: int, max_sweeps: int, clock: dict[str, Any], reason: str,
    partition_source: str = "measured_from_frames",
) -> dict[str, Any]:
    srcs = {k: (prov[f"sweep.{k}"] if decl_map.get(k) is not None else "estimated") for k in _SWEEP_KEYS}
    srcs["lit_slice_indices"] = "estimated"
    fs = sweep_frame_sets(n_total, sw, max_sweeps=max_sweeps)
    return {"status": "ok", "reason": reason, "partition_source": partition_source, "sweep": sw,
            "sources": srcs, "notes": notes, "raw_frame_range": fs["raw_frame_range"],
            "n_sweeps": fs["n_sweeps"], "clock": clock}


def _validate_decl_partition(f_val: int, fwd_d: list[int] | None, turn_d: list[int] | None) -> str | None:
    if fwd_d is None and turn_d is None:
        return None
    if fwd_d is None or turn_d is None:
        return "Declare both forward_slice_indices and turn_slice_indices together."
    sf, st = set(int(i) for i in fwd_d), set(int(i) for i in turn_d)
    if sf & st or (sf | st) != set(range(f_val)):
        return f"Declared forward/turn must be a disjoint partition of 0..{f_val - 1}."
    return None


def infer_sweep_geometry(
    manifest_path: Path, setup_path: Path, *, max_sweeps: int = 50, max_prefix_frames: int = 4000,
) -> dict[str, Any]:
    """Run frame-only recovery first, then compare run-sheet/declared values without steering."""
    rec_f = recover_from_frames(manifest_path, max_prefix_frames)
    if rec_f["status"] != "ok":
        return _fail("undetermined", rec_f["reason"], {"status": "unavailable"})
    clock = verify_run_sheet_clock(manifest_path, setup_path)
    if clock["status"] == "mismatch":
        return _fail("contradicted", f"Run-sheet clock mismatch: {clock['detail']}", clock)
    raw = tomllib.loads(setup_path.read_text(encoding="utf-8"))
    vals, prov = load_setup(setup_path, required=_INPUT_REQ, strict_keys=("simulation" in raw))
    sw0 = vals["sweep"]
    n_tot, cam_fps = int(rec_f["n_frames"]), float(rec_f["frame_rate_hz"])
    f_val, pat = int(rec_f["F"]), str(rec_f["pattern"])
    ex, cnts = rec_f["excess_trace"], rec_f["bright_pixel_counts"]
    dm = {k: (sw0.get(k) if prov.get(f"sweep.{k}") in _DECL_SRCS else None) for k in _SWEEP_KEYS}
    if dm["forward_slice_indices"] == []:
        dm["forward_slice_indices"] = None
    f_d, r_d, pat_d, dir_d, ph_d = (dm["frames_per_sweep"], dm["sweep_rate_hz"], dm["sweep_pattern"],
                                    dm["sweep_direction"], dm["phase_offset_frames"])
    fwd_d, turn_d = dm["forward_slice_indices"], dm["turn_slice_indices"]
    if f_d is not None and int(f_d) != f_val:
        return _fail("contradicted", f"Measured period {f_val} contradicts frames_per_sweep={f_d}.", clock)
    if r_d is not None:
        sr, ulp, _ = _rate_prec(setup_path, float(r_d))
        if abs(cam_fps / f_val - sr) > ulp:
            return _fail("contradicted", f"Recovered F={f_val} rate != {sr} Hz.", clock)
        r_val = float(r_d)
    else:
        r_val = cam_fps / f_val
    clock = {**clock, "unrounded_sweep_rate_hz": cam_fps / f_val}
    if pat_d is not None and pat_d != pat:
        if not (rec_f["symmetric_ambiguous"] and pat_d in ("sawtooth", "triangle")
                and fwd_d is not None and turn_d is not None):
            return _fail("contradicted", f"Measured {pat} contradicts declared {pat_d}.", clock)
        pat = str(pat_d)
    if dir_d is not None and str(dir_d) not in _VALID_DIRS[pat]:
        return _fail("contradicted", f"Declared direction {dir_d!r} incompatible with {pat}.", clock)
    if ph_d is not None and not (0 <= int(ph_d) < f_val):
        return _fail("contradicted", f"Declared phase {ph_d} outside 0..{f_val - 1}.", clock)
    if (part_err := _validate_decl_partition(f_val, fwd_d, turn_d)) is not None:
        return _fail("contradicted", part_err, clock)
    notes: dict[str, str] = {}
    if pat == "sawtooth":
        direc = str(dir_d or "sweep-relative")
        fb = rec_f["flyback_slices"]
        if fb is not None:
            meas_ph = int(rec_f["phase"])
            if ph_d is not None and int(ph_d) != meas_ph:
                return _fail("contradicted", f"Declared phase {ph_d} contradicts flyback {meas_ph}.", clock)
            phase = meas_ph
            fb_rel = sorted((k - phase) % f_val for k in fb)
            if fwd_d is not None and turn_d is not None and sorted(int(i) for i in turn_d) != fb_rel:
                return _fail("contradicted", f"Declared turn {turn_d} contradicts flyback {fb_rel}.", clock)
            turn_i = fb_rel
            fwd_i = [k for k in range(f_val) if k not in turn_i]
            part_src = "measured_from_frames"
            lit_i = _window_lit(ex, cnts, phase, f_val, pat, max_sweeps)
        else:
            if fwd_d is None or turn_d is None:
                msg = ("Symmetric single arc without declared partition."
                       if rec_f["symmetric_ambiguous"]
                       else "No visible flyback and no declared turn partition.")
                return _fail("undetermined", msg, clock)
            phase = int(ph_d) if ph_d is not None else 0
            lit_i = _window_lit(ex, cnts, phase, f_val, pat, max_sweeps)
            if set(int(i) for i in turn_d) & set(lit_i):
                return _fail("contradicted",
                             f"Declared turn {turn_d} overlaps lit slices {lit_i} without flyback.", clock)
            fwd_i, turn_i, part_src = [int(i) for i in fwd_d], [int(i) for i in turn_d], "declared_unverified"
    else:
        direc = str(dir_d or "up_first")
        if dir_d is None:
            notes["sweep_direction"] = _TRI_NOTE
        meas_ph = int(rec_f["phase"]) if rec_f["phase"] is not None else None
        if meas_ph is not None and ph_d is not None and int(ph_d) != meas_ph:
            return _fail("contradicted", f"Declared phase {ph_d} contradicts triangle {meas_ph}.", clock)
        phase = meas_ph if meas_ph is not None else (int(ph_d) if ph_d is not None else 0)
        lit_i = _window_lit(ex, cnts, phase, f_val, pat, max_sweeps)
        if not lit_i:
            return _fail("undetermined", "No lit slices in triangle sweep.", clock)
        if rec_f["all_lit"] and not rec_f["symmetric_ambiguous"]:
            if turn_d is not None and len(turn_d) > 0:
                return _fail("contradicted", f"Declared triangle turn {turn_d} overlaps lit slices.", clock)
            fwd_i, turn_i, part_src = list(range(f_val)), [], "measured_from_frames"
        else:
            if fwd_d is None or turn_d is None:
                dark = sorted(set(range(f_val)) - set(lit_i))
                return _fail("undetermined", f"Triangle dark slices {dark} need a declared partition.", clock)
            if set(int(i) for i in turn_d) & set(lit_i):
                return _fail("contradicted",
                             f"Declared triangle turn {turn_d} overlaps lit slices {lit_i}.", clock)
            fwd_i, turn_i, part_src = [int(i) for i in fwd_d], [int(i) for i in turn_d], "declared_unverified"
    sw = {"frames_per_sweep": f_val, "sweep_rate_hz": r_val, "sweep_pattern": pat, "sweep_direction": direc,
          "phase_offset_frames": phase, "forward_slice_indices": fwd_i, "turn_slice_indices": turn_i,
          "lit_slice_indices": lit_i, "slice_spacing_mm": sw0.get("slice_spacing_mm")}
    return _pack_ok(sw, prov, dm, notes, n_tot, max_sweeps, clock,
                    f"inferred {pat} F={f_val} phase={phase}", partition_source=part_src)


def _write_setup(setup_path: Path, out_path: Path, res: dict[str, Any]) -> None:
    doc = tomlkit.parse(setup_path.read_text(encoding="utf-8"))
    for k in _SWEEP_KEYS:
        doc["sweep"][k]["value"], doc["sweep"][k]["source"] = res["sweep"][k], res["sources"][k]
        if k in res["notes"]:
            doc["sweep"][k]["note"] = res["notes"][k]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
    raw = tomllib.loads(out_path.read_text(encoding="utf-8"))
    validate_format("setup", out_path, required=RUN_SHEET_REQUIRED | SWEEP_REQUIRED,
                    strict_keys=("simulation" in raw))
    if not raw["sweep"]["forward_slice_indices"]["value"] or not raw["sweep"]["lit_slice_indices"]["value"]:
        raise ValueError("forward_slice_indices and lit_slice_indices must be non-empty.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tempest_track.sweep", description="Infer [sweep] (2a).")
    ap.add_argument("--setup", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--record-out", required=True, type=Path)
    ap.add_argument("--max-sweeps", type=int, default=50)
    ap.add_argument("--max-prefix-frames", type=int, default=4000)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args(argv)
    if a.preview:
        print(f"PREVIEW [sweep] setup={a.setup} manifest={a.manifest} out={a.out} record={a.record_out}")
        return 0
    res = infer_sweep_geometry(
        a.manifest, a.setup, max_sweeps=a.max_sweeps, max_prefix_frames=a.max_prefix_frames,
    )
    if res["status"] != "ok":
        print(f"REFUSED [sweep]: {res['status']}: {res['reason']}\n"
              f"Next: check trace or declare [sweep] in {a.setup}")
        return 2
    _write_setup(a.setup, a.out, res)
    man = validate_format("manifest", a.manifest)
    sw, fs = res["sweep"], sweep_frame_sets(int(man["n_frames"]), res["sweep"], max_sweeps=a.max_sweeps)
    sign_known = (res["sources"]["sweep_direction"] in _DECL_SRCS) and (
        sw["sweep_direction"] != "sweep-relative"
    )
    rec = {
        "schema_version": "1.0", "status": "ok", "partition_source": res["partition_source"],
        "setup_sha256": setup_digest(a.out), "manifest_identity": manifest_identity(man, a.manifest),
        "max_sweeps_requested": int(a.max_sweeps), "clock": res["clock"],
        "frames_per_sweep": sw["frames_per_sweep"], "sweep_pattern": sw["sweep_pattern"],
        "sweep_direction": sw["sweep_direction"], "sign_known": sign_known,
        "phase_offset_frames": sw["phase_offset_frames"], "raw_frame_range": fs["raw_frame_range"],
        "n_sweeps": fs["n_sweeps"], "forward_raw_frames": fs["forward_raw_frames"],
        "turn_raw_frames": fs["turn_raw_frames"], "lit_slice_indices": sw["lit_slice_indices"],
    }
    a.record_out.parent.mkdir(parents=True, exist_ok=True)
    a.record_out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"SWEEP ok setup={a.out} partition={res['partition_source']} F={sw['frames_per_sweep']} "
          f"pattern={sw['sweep_pattern']} dir={sw['sweep_direction']} phase={sw['phase_offset_frames']} "
          f"turn={sw['turn_slice_indices']} lit={sw['lit_slice_indices']} range={fs['raw_frame_range']} "
          f"n_sweeps={fs['n_sweeps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
