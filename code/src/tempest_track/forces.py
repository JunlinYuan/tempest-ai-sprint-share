"""Interval-averaged least-squares force fitting and CLI."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from typing import Any
import numpy as np
from tempest_track._forces_assign import (
    ASSIGN_ROW_KEYS, ASSIGN_TOP_KEYS, assign_size_classes, validate_assignment)
from tempest_track._forces_basis import (
    binned_rem, block_cov, build_assumptions, endpoint_va, eval_pair_grid, eval_tail_check,
    has_unassigned_near, make_knots, pair_block, quad_positions, scan_separations, track_lifetimes,
    trap_block, trap_se_by_class, unassigned_segments, unavail_result)
from tempest_track.contracts import (
    file_sha256, load_setup, load_tracker_settings, resolve_size_classes, setup_digest,
    tracker_settings_path, validate_format)

__all__ = ["FORCE_TERMS", "add_arguments", "assign_size_classes", "fit_forces", "preview_outputs", "run"]
FORCES_SETUP_REQUIRED = (
    "camera.pixel_scale_mm", "camera.origin_m", "camera.axis_signs", "sweep.sweep_rate_hz",
    "sweep.sweep_direction", "particles.count", "particles.density_kg_m3", "particles.size_classes",
    "forces.terms", "benchmark.planar_only")
R_CUT_SPACINGS, PAIR_GRID_N, REM_BINS = 4.0, 256, 8
FORCE_TERMS: dict[str, Any] = {"pair": pair_block, "trap": trap_block}

def _chk(cond: bool, msg: str) -> None:
    if not cond: raise ValueError(msg)
def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: np.array(d[k]) for k in d.files if k not in ("meta_json", "fit_json")}

def fit_forces(
    kinematics: dict[str, np.ndarray], kin_meta: dict[str, Any], setup_vals: dict[str, dict[str, Any]],
    kin_cfg: dict[str, Any], *, setup_path: str | Path = "", setup_sha256: str,
    assignment: dict[str, Any] | None = None, tracks: dict[str, np.ndarray] | None = None,
    tracks_meta: dict[str, Any] | None = None, tracks_sha256: str | None = None,
    drag_override: np.ndarray | None = None, setup_prov: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit configured conservative force terms on centered interval-mean windows from unsmoothed x."""
    terms = list(setup_vals["forces"]["terms"])
    _chk(bool(terms) and "drag" not in terms and len(set(terms)) == len(terms)
         and set(terms).issubset(FORCE_TERMS), f"unsupported forces.terms {terms!r}")
    sc = resolve_size_classes(setup_vals, require_drag=True)
    cm, cg, cq = sc["class_mass_kg"], sc["class_drag_coeff_s_inv"], sc["class_charge_factor"]
    nc, aw, dt = int(cm.size), kin_cfg.get("averaging_window_s"), float(kin_meta["dt_s"])
    _chk(aw is not None and not isinstance(aw, bool) and math.isfinite(float(aw)) and float(aw) > 0, "win")
    hm = max(1, int(round(float(aw) / (2.0 * dt)))); m_sw, win_s = 2 * hm, 2 * hm * dt
    t_s, tids = np.asarray(kinematics["t_s"], float), np.asarray(kinematics["track_ids"], np.int64)
    vld, x = np.asarray(kinematics["valid"], bool), np.asarray(kinematics["x"], float)
    k_len, n_p, planar = t_s.size, tids.size, bool(setup_vals["benchmark"]["planar_only"])
    _chk(planar == bool(kin_meta["planar_only"]) and dt > 0 and math.isfinite(dt)
         and (k_len < 2 or bool(np.allclose(np.diff(t_s), dt, rtol=1e-3, atol=1e-9))),
         "planar mismatch or non-uniform t_s clock")
    avg_m = {"method": "interval_mean", "window_s": win_s, "alignment": "centered"}
    msha, sp_s = str(kin_meta["manifest_sha256"]), str(setup_path) or str(kin_meta["setup_path"])
    if planar:
        return unavail_result(t_s, tids, np.zeros(n_p, np.int64) if nc == 1 else np.full(n_p, -1, np.int64),
                              np.full(n_p, cm[0]) if nc == 1 else np.full(n_p, np.nan),
                              kin_meta, sp_s, avg_m, planar, "planar_only run")
    t_ids = None
    if tracks is not None:
        _chk(tracks_meta is not None and tracks_meta["manifest_sha256"] == msha
             and tracks_meta["method"] == kin_meta["method"] and not tracks_meta["planar_only"], "tracks")
        t_ids = np.asarray(tracks["track_id"], np.int64)
        _chk({int(i) for i in tids}.issubset({int(i) for i in t_ids if int(i) >= 0}), "kin IDs not in tracks")
    un_trks: list[tuple[np.ndarray, np.ndarray]] = []
    if nc == 1: sc_col, mk_col, a_obj = np.zeros(n_p, np.int64), np.full(n_p, cm[0]), None
    else:
        if assignment is None:
            _chk(tracks is not None and tracks_meta is not None and tracks_sha256 is not None, "need tracks")
            a_obj = assign_size_classes(tracks, tracks_meta, setup_vals, kin_cfg,
                                        setup_sha256=setup_sha256, tracks_sha256=tracks_sha256)
        else: a_obj = assignment
        amap = validate_assignment(a_obj, manifest_sha256=msha, setup_sha256=setup_sha256, class_masses=cm,
                                   kin_ids=tids, tracks_ids=t_ids, tracks_sha256=tracks_sha256)
        sc_col = np.array([amap[int(i)][0] for i in tids], np.int64)
        mk_col = np.array([amap[int(i)][1] for i in tids], float)
        if a_obj["status"] == "all_unassigned" or not np.any(sc_col >= 0):
            return unavail_result(t_s, tids, sc_col, mk_col, kin_meta, sp_s, avg_m, planar,
                                  str(a_obj.get("reason") or "all tracks unassigned"),
                                  {"assumptions": {"assignment": a_obj.get("separability", {})}})
        if (un_t := {t for t, (c, _) in amap.items() if c < 0}):
            _chk(tracks is not None and tracks_meta is not None, "unassigned tracks require tracks.npz")
            un_trks = unassigned_segments(tracks, tracks_meta, un_t, t_s)
    if drag_override is not None: _chk(drag_override.shape == (k_len, n_p, 3), "drag_override shape")
    v_end, v_ok, a_end, a_ok = endpoint_va(x, vld, dt)
    xq = quad_positions(x, vld, v_end, v_ok, dt, a_end, a_ok)
    all_r, nn_all, r_min = scan_separations(x, vld, xq); first_k, last_k = track_lifetimes(vld, tids, tracks)
    r_max, r_ref = float(all_r.max()), float(np.nanmedian(nn_all))
    typ = setup_vals["particles"].get("typical_spacing_mm")
    a0 = float(typ) * 1e-3 if (typ not in ("", None) and float(typ) > 0) else r_ref
    r_supp = R_CUT_SPACINGS * a0; r_cut = min(r_max, r_supp)
    q_col = np.where(sc_col >= 0, cq[np.maximum(sc_col, 0)], 0.0)
    g_col = np.where(sc_col >= 0, cg[np.maximum(sc_col, 0)], 0.0)
    ctx: dict[str, Any] = {"xq": xq, "q_col": q_col, "sc_col": sc_col, "hm": hm, "nc": nc,
                           "r_ref": r_ref, "knots": {(r_supp, 2): make_knots(all_r, r_min, r_supp)}}
    def _solve(rx: float, rs: float, de: int) -> tuple[dict[str, Any] | None, dict[str, int]]:
        eq_l, y_l, dr_l = [], [], []
        cnt = dict.fromkeys(("total", "kept", "dropped_unassigned_self", "dropped_unassigned_neighbor",
                             "dropped_invalid_neighbor"), 0)
        for k in range(hm, k_len - hm):
            wsl = slice(k - hm, k + hm + 1); av = np.all(vld[wsl], axis=0)
            bad_nb = bool(np.any((sc_col >= 0) & (first_k <= k + hm) & (last_k >= k - hm) & (~av)))
            for ci in np.flatnonzero(v_ok[k - hm] & v_ok[k + hm] & av):
                cnt["total"] += 1
                if sc_col[ci] < 0: cnt["dropped_unassigned_self"] += 1; continue
                if bad_nb: cnt["dropped_invalid_neighbor"] += 1; continue
                if un_trks and has_unassigned_near(un_trks, t_s, x, k, hm, int(ci), rx):
                    cnt["dropped_unassigned_neighbor"] += 1; continue
                f_dr = (-mk_col[ci] * g_col[ci] * (x[k + hm, ci] - x[k - hm, ci]) / win_s
                        if drag_override is None else drag_override[k, ci])
                if not bool(np.all(np.isfinite(f_dr))): cnt["dropped_invalid_neighbor"] += 1; continue
                eq_l.append((k, int(ci))); dr_l.append(f_dr)
                y_l.append(mk_col[ci] * (v_end[k + hm, ci] - v_end[k - hm, ci]) / win_s - f_dr)
        cnt["kept"] = len(eq_l)
        if not eq_l: return None, cnt
        eqs = np.asarray(eq_l, np.int64)
        if "trap" in terms and any(not np.any(sc_col[eqs[:, 1]] == c) for c in range(nc)): return None, cnt
        ctx["knots"].setdefault((rs, de), make_knots(all_r, r_min, rs))
        blks, offs, tmeta, cur = [], {}, {}, 0
        for t in terms:
            bt, tm = FORCE_TERMS[t](ctx, eqs, rs, de)
            blks.append(bt); offs[t] = (cur, cur + bt.shape[1]); cur += bt.shape[1]; tmeta[t] = tm
        A, y = np.hstack(blks), np.concatenate(y_l)
        if A.shape[0] < A.shape[1] or (sv := np.linalg.svd(A, compute_uv=False))[-1] <= 1e-10 * sv[0]:
            return None, cnt
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        return {"eqs": eqs, "A": A, "y": y, "dr": np.asarray(dr_l), "beta": beta, "offs": offs,
                "tmeta": tmeta, "res": y - A @ beta}, cnt
    sol, eq_cnt = _solve(r_cut, r_supp, 2)
    if sol is None:
        return unavail_result(t_s, tids, sc_col, mk_col, kin_meta, sp_s, avg_m, planar,
                              "rank-deficient or underdetermined fit", {"equations": eq_cnt})
    eqs, A, y, beta, offs, res = sol["eqs"], sol["A"], sol["y"], sol["beta"], sol["offs"], sol["res"]
    ks_eq, cis_eq, res3 = eqs[:, 0], eqs[:, 1], res.reshape(-1, 3)
    cov, bids, n_blk, blk_sw, tau_sw = block_cov(A, res, ks_eq, cis_eq, m_sw)
    eq_cnt.update({"n_blocks": n_blk, "block_sweeps": blk_sw, "tau_corr_sweeps": tau_sw, "r_cut_m": r_cut})
    out_v = np.zeros((k_len, n_p), bool); out_v[ks_eq, cis_eq] = True
    arrs: dict[str, np.ndarray] = {"t_s": t_s, "track_ids": tids, "size_class": sc_col, "mass_kg": mk_col,
        "valid": out_v, **{k: np.full((k_len, n_p, 3), np.nan)
                           for k in ("f_drag", "f_total", "f_residual", *(f"f_{t}" for t in terms))}}
    arrs["f_drag"][ks_eq, cis_eq], arrs["f_residual"][ks_eq, cis_eq] = sol["dr"], res3
    ftot = sol["dr"].copy()
    for t in terms:
        c0, c1 = offs[t]; fv = (A[:, c0:c1] @ beta[c0:c1]).reshape(-1, 3)
        arrs[f"f_{t}"][ks_eq, cis_eq] = fv; ftot += fv
    arrs["f_total"][ks_eq, cis_eq] = ftot
    coeffs: dict[str, Any] = {"equations": eq_cnt}; term_se: dict[str, Any] = {}
    unres: dict[str, str] = {t: "<2 independent blocks" for t in terms} if cov is None else {}
    rms_res, y_rms = float(np.sqrt(np.mean(res ** 2))), float(np.sqrt(np.mean(y ** 2)))
    if "pair" in terms:
        c0, c1 = offs["pair"]; dz_mm = setup_vals["sweep"].get("slice_spacing_mm")
        pr, pf, pse, ext, p_rms, p_rat = eval_pair_grid(
            ctx["knots"][(r_supp, 2)], all_r, r_min, r_max, r_cut, r_supp, r_ref,
            float(dz_mm) * 1e-3 if dz_mm not in ("", None) else 0.0, beta[c0:c1],
            None if cov is None else cov[c0:c1, c0:c1], PAIR_GRID_N)
        arrs["pair_r_m"], arrs["pair_f_n"], arrs["pair_se_n"] = pr, pf, pse
        if cov is not None: term_se["pair"], term_se["pair_se_over_spread"] = p_rms, p_rat
        coeffs["pair"] = {**sol["tmeta"]["pair"], "r_cut_spacings": R_CUT_SPACINGS, "r_min_m": r_min,
                          "r_max_m": r_max, "r_cut_m": r_cut, "extrapolation": ext,
                          "basis_coeffs": beta[c0:c1].tolist(), "charge_factors": cq.tolist()}
        tinfo, trea = eval_tail_check(_solve, ctx, np.quantile(all_r, np.linspace(0, 1, PAIR_GRID_N)), r_cut,
                                      r_supp, r_max, r_ref, terms, blk_sw, y_rms, float(p_rms or 0.0))
        if tinfo is not None: coeffs["pair"]["tail_check"] = tinfo
        for t in (terms if trea is not None else ()): unres.setdefault(t, trea)
    if "trap" in terms:
        c0, c1 = offs["trap"]; tb = beta[c0:c1].reshape(nc, 6)
        coeffs["trap"] = [{"class_id": c, "diameter_um": float(sc["class_diameter_um"][c]),
            "mass_kg": float(cm[c]), "drag_coeff_s_inv": float(cg[c]), "charge_factor": float(cq[c]),
            "b_n": tb[c, 0::2].tolist(), "k_n_m": tb[c, 1::2].tolist()} for c in range(nc)]
        if cov is not None:
            term_se["trap"], term_se["trap_by_class"] = trap_se_by_class(A, cov, tb, sc_col, cis_eq, c0, nc)
    arrs["rem_r_m"], arrs["rem_f_n"], arrs["rem_se_n"] = binned_rem(nn_all[ks_eq, cis_eq], res3, bids, n_blk)
    coeffs["assumptions"] = build_assumptions(setup_vals, setup_prov, setup_sha256, a_obj, r_supp, 4.0)
    return arrs, {"manifest_path": str(kin_meta["manifest_path"]), "manifest_sha256": msha,
        "method": str(kin_meta["method"]), "setup_path": sp_s,
        "units": {"t_s": "s", "mass_kg": "kg", "f": "N", "r": "m"}, "status": "ok", "unavailable_reason": "",
        "terms": terms, "coefficients": coeffs, "term_se": term_se, "unresolved_terms": unres,
        "rms_residual_n": rms_res, "unexplained_fraction": rms_res / y_rms if y_rms > 0 else 0.0,
        "averaging": avg_m, "planar_only": False}

def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.description = (
        "C>=2 requires --forces-tracks (defaults to sibling tracks.npz) unless --forces-assignment has "
        "method='supplied_truth', tracks_sha256=null, and zero unassigned tracks; kinematics track_ids must "
        "be a subset of non-spurious tracks track_ids. class_assignment.json top keys: "
        f"{', '.join(ASSIGN_TOP_KEYS)}; row keys: {', '.join(ASSIGN_ROW_KEYS)}.")
    parser.add_argument("--forces-assign-only", action="store_true", help="Write class_assignment.json only.")
    parser.add_argument("--forces-tracks", help="Tracks NPZ for C>=2 assignment & neighbor exclusion.")
    parser.add_argument("--forces-assignment", help="Existing class_assignment.json to load.")

def preview_outputs(args: argparse.Namespace) -> str:
    if getattr(args, "forces_assign_only", False): return "class_assignment.json"
    try:
        sv = load_setup(Path(args.setup), required=())[0]
        nc, pl = len(sv.get("particles", {}).get("size_classes") or []), bool(sv["benchmark"]["planar_only"])
    except Exception: nc, pl = 1, False
    return ("class_assignment.json, forces.npz"
            if (nc >= 2 and not pl and not getattr(args, "forces_assignment", None)) else "forces.npz")

def run(args: argparse.Namespace) -> int:
    nxt = f"just track --only forces --setup {args.setup} --preview"
    try:
        _chk(bool(args.input), "--input is required for forces")
        spath, out_dir = Path(args.setup), Path(args.out); s_sha = setup_digest(spath)
        setup_vals, setup_prov = load_setup(spath, required=FORCES_SETUP_REQUIRED)
        tp = tracker_settings_path(spath); _chk(tp.is_file(), f"Missing tracker settings: {tp}")
        kin_cfg = load_tracker_settings(tp, allow_empty=True)["kinematics"]
        if args.forces_assign_only:
            tr_p = Path(args.input) / "tracks.npz" if Path(args.input).is_dir() else Path(args.input)
            _chk(tr_p.is_file(), f"Tracks file not found: {tr_p}")
            a_obj = assign_size_classes(_load_npz(tr_p), validate_format("tracks", tr_p), setup_vals,
                                        kin_cfg, setup_sha256=s_sha, tracks_sha256=file_sha256(tr_p))
            out_dir.mkdir(parents=True, exist_ok=True); ap = out_dir / "class_assignment.json"
            ap.write_text(json.dumps(a_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"FORCES_ASSIGN status={a_obj['status']} tracks={len(a_obj['tracks'])} out={ap}"); return 0
        kp = Path(args.input) / "kinematics.npz" if Path(args.input).is_dir() else Path(args.input)
        _chk(kp.is_file(), f"Kinematics file not found: {kp}")
        kmeta, kin = validate_format("kinematics", kp), _load_npz(kp)
        if not Path(kmeta["manifest_path"]).is_absolute():
            kmeta["manifest_path"] = str((kp.parent / kmeta["manifest_path"]).absolute())
        nc = len(setup_vals["particles"]["size_classes"])
        planar = bool(setup_vals["benchmark"]["planar_only"])
        tr_p = (Path(args.forces_tracks) if args.forces_tracks
                else (kp.parent / "tracks.npz" if (nc > 1 and not planar) else None))
        tracks = tmeta = t_sha = None
        if tr_p is not None and tr_p.is_file():
            tmeta, t_sha, tracks = validate_format("tracks", tr_p), file_sha256(tr_p), _load_npz(tr_p)
        elif args.forces_tracks: _chk(False, f"Tracks file not found: {tr_p}")
        a_in = (json.loads(Path(args.forces_assignment).read_text(encoding="utf-8"))
                if args.forces_assignment else None)
        if nc >= 2 and a_in is None and not planar:
            _chk(tracks is not None and tmeta is not None and t_sha is not None, "C>=2 needs --forces-tracks")
            a_in = assign_size_classes(tracks, tmeta, setup_vals, kin_cfg,
                                       setup_sha256=s_sha, tracks_sha256=t_sha)
        arrs, meta = fit_forces(kin, kmeta, setup_vals, kin_cfg, setup_path=spath.absolute(),
                                setup_sha256=s_sha, assignment=a_in, tracks=tracks, tracks_meta=tmeta,
                                tracks_sha256=t_sha, setup_prov=setup_prov)
        out_dir.mkdir(parents=True, exist_ok=True)
        if nc >= 2 and not args.forces_assignment and a_in is not None:
            (out_dir / "class_assignment.json").write_text(json.dumps(a_in, indent=2, allow_nan=False) + "\n")
        fp, tmp = out_dir / "forces.npz", out_dir / ".forces.tmp.npz"
        try:
            np.savez(tmp, **arrs, fit_json=np.array(json.dumps(meta, allow_nan=False)))
            validate_format("forces", tmp); tmp.replace(fp)
        except Exception: tmp.unlink(missing_ok=True); raise
        print(f"FORCES status={meta['status']} terms={meta['terms']} out={fp}"); return 0
    except Exception as exc:
        print(f"REFUSED [forces]: {exc}\nNext: {nxt}"); return 2
