"""Size-class assignment and class_assignment.json validation."""
from __future__ import annotations
import math, re
from typing import Any
import numpy as np
from tempest_track._forces_basis import boundary_stats_1d as _bstats, opt_split_1d as _opt_split
from tempest_track.contracts import pixels_to_meters, resolve_size_classes
ASSIGN_SCHEMA_VERSION, _SHA64 = "1.0", re.compile(r"^[0-9a-f]{64}$")
ASSIGN_TOP_KEYS = (
    "schema_version", "manifest_sha256", "setup_sha256", "tracks_sha256", "observable",
    "method", "class_count", "status", "reason", "separability", "tracks")
ASSIGN_ROW_KEYS = ("track_id", "size_class", "mass_kg", "margin", "n_sweeps", "status", "reason")
NULL_SEED, NULL_DRAWS, NULL_QUANTILE, MIN_MARGIN_SD, BRIGHT_MIN_T = 20261206, 250, 0.99, 1.0, 2.0
def _chk(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def validate_assignment(
    obj: Any, *, manifest_sha256: str, setup_sha256: str, class_masses: np.ndarray,
    kin_ids: np.ndarray, tracks_ids: np.ndarray | None = None, tracks_sha256: str | None = None,
) -> dict[int, tuple[int, float]]:
    """Validate class_assignment.json and return {track_id: (size_class, mass_kg_or_nan)}."""
    is_i = lambda x: isinstance(x, int) and not isinstance(x, bool)
    _chk(isinstance(obj, dict) and set(ASSIGN_TOP_KEYS).issubset(obj)
         and obj["schema_version"] == ASSIGN_SCHEMA_VERSION and obj["manifest_sha256"] == manifest_sha256
         and obj["setup_sha256"] == setup_sha256 and int(obj["class_count"]) == int(class_masses.size)
         and obj["status"] in ("ok", "all_unassigned") and isinstance(obj["tracks"], list), "bad assign hdr")
    ts, mh = obj["tracks_sha256"], str(obj["method"])
    _chk((mh == "supplied_truth" and ts is None)
         or (isinstance(ts, str) and bool(_SHA64.fullmatch(ts)) and tracks_sha256 == ts), "tracks_sha256")
    out: dict[int, tuple[int, float]] = {}
    for r in obj["tracks"]:
        _chk(isinstance(r, dict) and set(ASSIGN_ROW_KEYS).issubset(r), "bad assign row")
        tid, sc, mk, st = r["track_id"], r["size_class"], r["mass_kg"], r["status"]
        _chk(is_i(tid) and tid >= 0 and tid not in out and is_i(sc) and st in ("assigned", "unassigned"), "r")
        if st == "assigned":
            _chk(0 <= sc < class_masses.size and isinstance(mk, (int, float)) and not isinstance(mk, bool)
                 and math.isclose(float(mk), float(class_masses[sc]), rel_tol=1e-6, abs_tol=1e-30), "mass")
            out[tid] = (sc, float(mk))
        else: _chk(sc == -1 and mk is None, "bad unassigned"); out[tid] = (-1, math.nan)
    has_asg, has_un = any(c >= 0 for c, _ in out.values()), any(c < 0 for c, _ in out.values())
    kset = {int(i) for i in kin_ids}
    tset = {int(i) for i in tracks_ids if int(i) >= 0} if tracks_ids is not None else set()
    _chk((obj["status"] == "ok") == has_asg, "assignment status/rows mismatch")
    _chk(not (mh == "supplied_truth" and ts is None and (has_un or set(out) != kset)), "bad supplied_truth")
    _chk(kset <= set(out) and tset <= set(out), "missing ids")
    return out
def _orient(c_br: list[np.ndarray], rel_b: np.ndarray, sw_dir: str) -> tuple[bool | None, str, dict]:
    differs = not bool(np.allclose(rel_b, rel_b[0], rtol=1e-6, atol=1e-9))
    meds, tv = [float(np.median(b)) for b in c_br], []
    for a, b in zip(c_br[:-1], c_br[1:]):
        va, vb = (float(np.var(x, ddof=1)) / x.size if x.size > 1 else None for x in (a, b))
        se = None if (va is None and vb is None) else math.sqrt(
            (va if va is not None else vb) + (vb if vb is not None else va))  # type: ignore[operator]
        d = abs(float(b.mean() - a.mean()))
        tv.append(0.0 if (se is None or d == 0) else (d / se if se > 0 else math.inf))
    tm, rat = (min(tv) if tv else 0.0), (meds[-1] / meds[0] if meds[0] > 0 else math.nan)
    info = {"cluster_median_brightness": meds, "brightness_ratio_hi_lo": rat if math.isfinite(rat) else None,
            "brightness_min_t": tm if math.isfinite(tm) else None, "brightness_min_t_threshold": BRIGHT_MIN_T}
    if differs and tm >= BRIGHT_MIN_T:
        ei, ed = bool(np.all(np.diff(rel_b) > 0)), bool(np.all(np.diff(rel_b) < 0))
        oi, od = bool(np.all(np.diff(meds) > 0)), bool(np.all(np.diff(meds) < 0))
        if (ei and oi) or (ed and od): return True, "brightness_vs_relative_brightness", info
        if (ei and od) or (ed and oi): return False, "brightness_vs_relative_brightness", info
    if sw_dir != "sweep-relative" and (not differs or tm < BRIGHT_MIN_T): return True, "physical_z_up", info
    return None, "orientation_unavailable", info
def assign_size_classes(
    tracks: dict[str, np.ndarray], tracks_meta: dict[str, Any], setup_vals: dict[str, dict[str, Any]],
    kin_cfg: dict[str, Any], *, setup_sha256: str, tracks_sha256: str,
) -> dict[str, Any]:
    """Assign non-spurious tracks to setup size classes using track-averaged physical height z_m."""
    _chk(all(isinstance(s, str) and bool(_SHA64.fullmatch(s)) for s in (tracks_sha256, setup_sha256))
         and not bool(setup_vals["benchmark"]["planar_only"]) and not bool(tracks_meta["planar_only"]), "bad")
    sc = resolve_size_classes(setup_vals, require_drag=False)
    cm, cq, cb = sc["class_mass_kg"], sc["class_charge_factor"], sc["class_relative_brightness"]
    nc, mq = int(cm.size), cm / cq; ocls = np.argsort(-mq)
    _chk(nc >= 2 and bool(np.all(np.diff(mq[ocls]) < -1e-12 * np.maximum(np.abs(mq[ocls[:-1]]), 1e-30))),
         "require >= 2 classes with distinct mass/charge_factor ratios")
    aw, sw = kin_cfg.get("averaging_window_s"), setup_vals["sweep"]
    dz_mm, t_dz = sw.get("slice_spacing_mm"), tracks_meta.get("slice_spacing_m")
    _chk(aw is not None and not isinstance(aw, bool) and math.isfinite(float(aw)) and float(aw) > 0
         and dz_mm is not None and t_dz is not None and float(dz_mm) > 0
         and math.isclose(float(t_dz), 1e-3 * float(dz_mm), rel_tol=1e-6, abs_tol=1e-12), "win/dz invalid")
    dz_m, min_sw = 1e-3 * float(dz_mm), max(2, int(math.ceil(float(aw) * float(sw["sweep_rate_hz"]))))
    fr, tid = np.asarray(tracks["frame"]), np.asarray(tracks["track_id"])
    xp, yp, zsl, br = (np.asarray(tracks[k], float) for k in ("x_px", "y_px", "z_sl", "brightness"))
    _chk(len({fr.size, tid.size, xp.size, yp.size, zsl.size, br.size}) == 1, "unequal tracks lengths")
    kp = tid >= 0; fr, tid, xp, yp, zsl, br = (a[kp] for a in (fr, tid, xp, yp, zsl, br))
    _chk(bool(np.all(np.isfinite(np.column_stack((xp, yp, zsl, br))))), "non-finite tracks values")
    _, _, zm = pixels_to_meters(xp, yp, zsl, tracks_meta)
    row = lambda t, ns, c=-1, mk=None, mg=None, w="": {"track_id": t, "size_class": c, "mass_kg": mk,
        "margin": mg, "n_sweeps": ns, "status": "assigned" if c >= 0 else "unassigned", "reason": w}
    uniq, elig, rmap = np.unique(tid).astype(np.int64), [], {}
    for t in uniq:
        m = tid == t; ns = int(m.sum()); of = np.argsort(fr[m]); zt, bt = zm[m][of], br[m][of]
        if ns < min_sw: rmap[int(t)] = row(int(t), ns, w="track shorter than averaging window"); continue
        zc = zt - float(zt.mean()); den = float(np.dot(zc, zc))
        r1 = min(0.95, max(0.0, float(np.dot(zc[1:], zc[:-1]) / den))) if den > 0 else 0.0
        ne = max(1.0, ns * (1.0 - r1) / (1.0 + r1))
        elig.append((int(t), ns, float(zt.mean()),
                     math.sqrt(max((den / (ns - 1)) / ne, dz_m * dz_m / (12.0 * ne))), float(np.median(bt))))
    sep: dict[str, Any] = {"min_sweeps": min_sw, "n_eligible": len(elig), "null_quantile": NULL_QUANTILE,
                           "null_draws": NULL_DRAWS, "min_margin_sd": MIN_MARGIN_SD}
    done = lambda st, w: {"schema_version": ASSIGN_SCHEMA_VERSION, "manifest_sha256": str(
        tracks_meta["manifest_sha256"]), "setup_sha256": setup_sha256, "tracks_sha256": tracks_sha256,
        "observable": "track_mean_z_m", "method": "1d_ordered_partition_height", "class_count": nc,
        "status": st, "reason": w, "separability": sep, "tracks": [rmap[int(t)] for t in uniq]}
    fail = lambda w: (rmap.update({e[0]: row(e[0], e[1], w=w) for e in elig}), done("all_unassigned", w))[1]
    if len(elig) < nc: return fail(f"fewer eligible tracks ({len(elig)}) than classes ({nc})")
    ez, ese, ebr = (np.array([e[k] for e in elig]) for k in (2, 3, 4)); oz = np.argsort(ez)
    zs, fl = ez[oz], math.sqrt(float(np.mean(ese * ese))); cuts = _opt_split(zs, nc)
    ratios, mids, sds = _bstats(zs, cuts, fl); rng = np.random.default_rng(NULL_SEED)
    sd_t = max(float(np.std(zs, ddof=1)), fl)
    nq = float(np.quantile([min(_bstats(s := np.sort(rng.normal(0.0, sd_t, zs.size)),
               _opt_split(s, nc), fl)[0]) for _ in range(NULL_DRAWS)], NULL_QUANTILE))
    sep.update({"min_gap_ratio": float(min(ratios)), "null_threshold": nq, "se_floor_m": fl})
    if min(ratios) <= nq: return fail(f"height clusters not separable ({min(ratios):.2f} <= {nq:.2f})")
    bnds = [0, *cuts, zs.size]
    up, orule, oinfo = _orient([ebr[oz[bnds[i] : bnds[i + 1]]] for i in range(nc)], cb[ocls],
                               str(sw["sweep_direction"]))
    sep.update({"orientation_rule": orule, **oinfo})
    if up is None: return fail("orientation unavailable: brightness unresolved on sweep-relative setup")
    for ci, cid in enumerate((ocls if up else ocls[::-1]).tolist()):
        for p in range(bnds[ci], bnds[ci + 1]):
            t, ns, zv = elig[int(oz[p])][0], elig[int(oz[p])][1], float(zs[p])
            mg = float(min(([((zv - mids[ci - 1]) / sds[ci - 1])] if ci > 0 else [])
                           + ([((mids[ci] - zv) / sds[ci])] if ci < nc - 1 else [])))
            ok = mg >= MIN_MARGIN_SD
            rmap[t] = row(t, ns, cid if ok else -1, float(cm[cid]) if ok else None, mg,
                          "" if ok else f"low margin ({mg:.2f} < {MIN_MARGIN_SD:.2f} SD)")
    ok_any = any(r["status"] == "assigned" for r in rmap.values())
    return done("ok" if ok_any else "all_unassigned", "" if ok_any else "all tracks failed margin threshold")
