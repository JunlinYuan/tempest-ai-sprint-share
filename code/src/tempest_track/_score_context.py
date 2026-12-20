"""Read-only set contexts with their required comparisons, and the one verdict rule."""

from __future__ import annotations

import math
from collections import namedtuple
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from tempest_track._score_stats import smooth_truth_ref, sweep_close_pass_mask
from tempest_track.contracts import map_raw_frame, resolve_size_classes
from tempest_track.simulate import (_class_pair_laws, _k_xy_factor, _pair_forces_multi, _parse_force_params, _trap_center,
                                    pair_forces_wake, scalar_pair_force, wake_height_params)

TRUE_LINK_MAX_GAP, MATCH_SIGMA_MULT, MATCH_CP_FRAC, MATCH_FWHM_MULT = 3, 5.0, 0.45, 2.0
TARGET_POS_RMS_MAX_PX, TARGET_Z_RMS_MAX_SL, TARGET_REAL_SPOTS_TOL = 0.10, 0.20, 0.10
_BRACKETS = {"small": {"det": 0.99, "f1": 0.995, "swaps": 0.5}, "large": {"det": 0.97, "f1": 0.98, "swaps": 2.0}}
Comparison = namedtuple("Comparison", "name population n limit sense")  # sense: max | min | made | None (no limit for this method)
_REQ_TRUTH_KEYS = (
    "t", "ids", "xyz", "in_view", "v", "a", "exp_raw_frame", "exp_truth_id",
    "exp_x_px", "exp_y_px", "exp_scored", "exp_peak", "exp_crlb_x_px", "exp_crlb_y_px",
)


@dataclass
class StageResult:
    stage: str
    passed: bool
    report_only: bool
    climb_label: str
    climb_value: float | None
    climb_unit: str
    metrics: dict[str, Any] = field(default_factory=dict)
    track_stats: dict[str, Any] = field(default_factory=dict)
    unavailable_metrics: dict[str, str] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def stage_verdict(required: tuple[Comparison, ...], measured: dict[str, Any], why: dict[str, str] | None = None) -> tuple[bool, dict[str, Any]]:
    """The only place a pass is decided: each required comparison ends not applicable, missing, passed or failed."""
    table: dict[str, Any] = {}
    for c in required:
        v = measured.get(c.name)
        v = None if (isinstance(v, float) and not math.isfinite(v)) else v
        if c.n == 0 or c.sense is None:
            state, reason = "not applicable", (f"no {c.population} in the set" if c.n == 0 else "no limit for this method")
        elif v is None or (c.limit is None and c.sense != "made"):
            state, reason = "missing", (why or {}).get(c.name) or f"nothing to compare on {c.population}"
        else:
            ok = c.sense == "made" or (v <= c.limit if c.sense == "max" else v >= c.limit)
            state, reason = ("passed" if ok else "failed"), ""
        table[c.name] = {"state": state, "value": v, "limit": c.limit, "sense": c.sense, "population": c.population, "n": c.n, "reason": reason}
    states = {row["state"] for row in table.values()}
    return ("passed" in states and not states & {"failed", "missing"}), table


def stage_result(
    stage: str, required: tuple[Comparison, ...], measured: dict[str, Any], climb: tuple[str, float | None, str], metrics: dict[str, Any], *,
    why: dict[str, str] | None = None, track_stats: dict[str, Any] | None = None, diagnostics: dict[str, Any] | None = None, notes: Any = (),
) -> StageResult:
    """Build every StageResult through stage_verdict; an empty list is report-only; reasons come from `why`, else the verdict."""
    passed, table = stage_verdict(required, measured, why)
    why, stats = why or {}, track_stats or {}
    unavail = {k: why.get(k) or table.get(k, {}).get("reason") or "no value measured" for k, v in {**metrics, **stats}.items() if v is None}
    return StageResult(stage, passed, not required, *climb, metrics=metrics, track_stats=stats, unavailable_metrics=unavail,
                       diagnostics={**(diagnostics or {}), "comparisons": table}, notes=list(notes))


def spread_limit(rel: float, spread: float, q_scale: float) -> float:
    """Absolute limit: a share of the truth's spread, or the floor when the truth does not vary."""
    return rel * spread if spread > 1e-12 * q_scale else 1e-9 * q_scale


def spread_ratio(rms: float, spread: float, q_scale: float) -> float | None:
    if spread > 1e-12 * q_scale:
        return rms / spread
    return 0.0 if rms <= 1e-9 * q_scale else (rms / q_scale if q_scale > 0 else None)


def whole_chain_required(contexts: list[Any]) -> tuple[Comparison, ...]:
    """Required comparisons of the whole-chain row; a replay seed makes the row report-only."""
    if any(c.source_kind == "replay" for c in contexts):
        return ()
    pop = "eligible particle-times of at least two simulation seeds"
    n = sum(c.total_kin_eligible for c in contexts) if (len(contexts) >= 2 and all(c.total_kin_eligible > 0 for c in contexts)) else 0
    return (Comparison("accel_reduction_mean_minus_sd", pop, n, 0.30, "min"), Comparison("baseline_covered_seeds", pop, n, 1.0, "min"))


ClipGeometry = namedtuple("ClipGeometry", "manifest setup manifest_sha256 setup_sha256 sweep_cfg frame_map active_sweeps lit_frames "
                          "planar px_x_m px_y_m dz_m origin_m axis_signs notes required")
AgreementContext = namedtuple("AgreementContext", "clip ref_sweep_offset ref_sw ref_id ref_xyz ref_xpx ref_ypx ref_zsl ref_counts ref_links "
                              "n_ref_positions ref_pair_r_m separation_metric baseline_score published_curve use_z required")
BenchmarkContext = namedtuple(
    "BenchmarkContext",
    "clip truth truth_meta render_meta source_kind radii dt_tr id_to_col exp_is_fwd exp_is_turn "
    "exp_scored_fwd exp_scored_turn detect_subsets detect_ref_x_px detect_ref_y_px detect_ref_sweeps "
    "drawn_sweeps scored_sweeps depth_moving_mask depth_ref_z_sl depth_ref_sweeps n_close_passes "
    "true_links n_in_view v_ref a_ref kin_eligible in_view_runs kin_runs total_kin_eligible "
    "kin_v_spread kin_v_q_scale kin_a_spread kin_a_q_scale force_required_terms force_pair_r_m force_pair_f_n force_term_spreads "
    "force_subs close_pass_mask notes required",
)


def _freeze(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True); out.setflags(write=False)
    return out


def is_planar(setup: dict[str, Any]) -> bool:
    return bool(setup["benchmark"].get("planar_only")) or setup["sweep"].get("slice_spacing_mm") in (None, "")


def true_runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate(([False], mask_1d.astype(bool), [False])).astype(int))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def _vec_spread_and_q(arr: np.ndarray) -> tuple[float, float]:
    """Return (spread, vector-norm RMS magnitude) over rows of arr (N, D)."""
    if arr.shape[0] == 0:
        return 0.0, 0.0
    cent = arr - np.mean(arr, axis=0, keepdims=True)
    return (float(np.sqrt(np.mean(np.sum(cent * cent, axis=1)))),
            float(np.sqrt(np.mean(np.sum(arr * arr, axis=1)))))


def _eval_bound_pair_law(
    src_vals: dict[str, Any], pub_vals: dict[str, Any], truth: dict[str, np.ndarray], rp: np.ndarray,
    pair_cols: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Verify hidden simulation.force_params against truth via Newton's law per particle (its class's mass, drag and charge factor) and evaluate the pair law before the charge factors on rp.
    With per-class screening lengths (force_params.lambda_d_class_m) each separation rp[k] is evaluated with the law of
    its own two particles' classes (truth columns pair_cols[0][k] and pair_cols[1][k])."""
    for sec in pub_vals:
        if sec not in ("data", "simulation") and src_vals.get(sec) != pub_vals.get(sec):
            raise ValueError(f"Source setup section [{sec}] does not match bundle setup")
    fp = src_vals.get("simulation", {}).get("force_params") or {}
    sc = resolve_size_classes(src_vals, require_drag=True)
    m0 = float(sc["class_mass_kg"][0])
    sc_idx = np.asarray(truth["size_class"], dtype=np.int64) if "size_class" in truth else sc["size_class"]
    m_vec = np.asarray(truth["mass_kg"], dtype=float) if "mass_kg" in truth else sc["mass_kg"]
    g_vec, q_vec = sc["class_drag_coeff_s_inv"][sc_idx], sc["class_charge_factor"][sc_idx]
    pair_fn, rc = _parse_force_params(fp, m0, require_trap="trap" in (src_vals["forces"].get("terms") or []))
    laws = _class_pair_laws(fp, m0, len(sc["class_count"]))   # per-class screening lengths (None: one law)
    if laws is not None and (pair_cols is None or len(pair_cols[0]) != rp.size or len(pair_cols[1]) != rp.size):
        raise ValueError("per-class screening lengths need the two truth columns of every pair separation")
    center = _trap_center(src_vals, fp)  # the simulation applies the trap its parameters hold, whichever terms the setup asks the fit for
    k_vec = q_vec[:, None] * np.array([float(fp.get("k_xy_n_m", 0.0)), float(fp.get("k_xy_n_m", 0.0)), float(fp.get("k_z_n_m", 0.0))])
    if (f_xy := _k_xy_factor(fp, len(sc["class_count"]))) is not None:   # per-class horizontal trap factor, as simulated
        k_vec = k_vec * np.column_stack([f_xy[sc_idx], f_xy[sc_idx], np.ones(sc_idx.size)])
    lift = np.outer((q_vec * m0 - m_vec) * float(fp.get("gravity_m_s2", 9.80665)) * (k_vec[:, 2] > 0.0), [0.0, 0.0, 1.0])  # class 0 at the trap's centre
    omega_z = float(fp.get("omega_z_rad_s", 0.0) or 0.0)
    if not math.isfinite(omega_z):
        raise ValueError(f"omega_z_rad_s must be finite (got {omega_z!r})")
    wh = wake_height_params(fp, sc["class_charge_factor"])   # ion wake and charge against height, as simulated
    res, refs = [], []
    for s in range(truth["xyz"].shape[0]):
        pos_s = truth["xyz"][s]
        fp_s = (_pair_forces_multi(pos_s, pair_fn, rc * rc, q_vec, laws, sc_idx) if wh is None
                else pair_forces_wake(pos_s, pair_fn, rc * rc, q_vec, sc_idx, wh, laws))
        rhs = fp_s + lift - (pos_s - center) * k_vec
        v_dr = truth["v"][s] if omega_z == 0.0 else truth["v"][s] - np.column_stack(
            [-omega_z * (pos_s[:, 1] - center[1]), omega_z * (pos_s[:, 0] - center[0]), np.zeros(pos_s.shape[0])]
        )
        res.append(m_vec[:, None] * truth["a"][s] + (m_vec * g_vec)[:, None] * v_dr - rhs)
        refs.append(float(np.sqrt(np.mean(rhs * rhs))))
    if res and any(float(h) > 0.0 for h in (fp.get("height_sd_m") or [])):
        # each particle's own trap height (simulate._own_heights): a z force constant in time, centred in its class
        res_a = np.stack(res)
        off = res_a[:, :, 2].mean(axis=0)
        for c in np.unique(sc_idx):
            off[sc_idx == c] -= off[sc_idx == c].mean()
        res_a[:, :, 2] -= off
        res = list(res_a)
    errs = [float(np.max(np.abs(r))) for r in res]
    if errs and max(errs) > 1e-9 * max(float(np.mean(refs)), 1e-30):
        raise ValueError(f"Hidden force_params failed Newton binding check ({max(errs):.3e})")
    if laws is None:
        return _freeze(np.array([scalar_pair_force(pair_fn, float(r)) if r < rc else 0.0 for r in rp], dtype=float))
    ca, cb = sc_idx[pair_cols[0]], sc_idx[pair_cols[1]]   # type: ignore[index]
    return _freeze(np.array([scalar_pair_force(laws[int(a)][int(b)], float(r)) if r < rc else 0.0
                             for r, a, b in zip(rp, ca, cb)], dtype=float))


def build_clip_geometry(
    manifest: dict[str, Any], setup: dict[str, Any], *, manifest_sha256: str = "", setup_sha256: str = ""
) -> ClipGeometry:
    """Single owner of frame-selection fallbacks and set camera frame for all scoring modes."""
    nf, sw, notes = int(manifest["n_frames"]), dict(setup["sweep"]), []
    for k, dft in (("phase_offset_frames", 0), ("sweep_pattern", "sawtooth"), ("sweep_direction", "sweep-relative")):
        if sw.get(k) in (None, ""):
            sw[k] = dft
            notes.append(f"uncalibrated {k} fallback={dft}")
    fmap = {f: map_raw_frame(f, nf, sw) for f in range(nf)}
    active_sws = tuple(sorted({int(info["sweep"]) for info in fmap.values() if info["active"]}))
    lit_idx = {int(i) for i in (sw.get("lit_slice_indices") or ())}
    if not lit_idx and active_sws:
        notes.append("uncalibrated lit_slice_indices fallback=active_frames")
    lit_fs = tuple(f for f, info in fmap.items() if info["active"] and (not lit_idx or int(info["slice_idx"]) in lit_idx))
    cam, planar = setup["camera"], is_planar(setup)
    px = cam["pixel_scale_mm"]
    px_x, px_y = (float(px[0]) * 1e-3, float(px[1]) * 1e-3) if isinstance(px, (list, tuple)) else (float(px) * 1e-3,) * 2
    dz_m = None if planar else float(setup["sweep"]["slice_spacing_mm"]) * 1e-3
    orig = tuple(float(v) for v in (cam.get("origin_m") or (0.0, 0.0, 0.0)))
    signs = tuple(int(v) for v in (cam.get("axis_signs") or (1, 1, 1)))
    cal = setup["optics"].get("spots_per_lit_frame")
    spots = Comparison("spots_per_lit_frame", "lit frames of a clip with a calibrated spot count",
                       len(lit_fs) if (cal not in (None, "") and float(cal) > 0) else 0, TARGET_REAL_SPOTS_TOL, "max")
    return ClipGeometry(manifest, setup, manifest_sha256, setup_sha256, sw, fmap, active_sws, lit_fs,
                        planar, px_x, px_y, dz_m, orig, signs, tuple(notes), {"detect": (spots,)})


def build_agreement_context(
    clip: ClipGeometry, ref_rows: list[dict[str, Any]], *, ref_sweep_offset: int | None = None,
    baseline_score: dict[str, Any] | None = None, published_curve: dict[str, Any] | None = None,
) -> AgreementContext:
    """Build clip-restricted lab reference arrays in the set frame plus lab pair separations."""
    unit = str(clip.setup.get("data", {}).get("reference_tracks_units") or "mm").strip().lower()
    if unit not in ("mm", "m"):
        raise ValueError(f"Unsupported setup.data.reference_tracks_units: {unit!r}")
    xk, yk, zk, mul = ("x_m", "y_m", "z_m", 1.0) if (ref_rows and "x_m" in ref_rows[0]) else ("x", "y", "z", 1.0 if unit == "m" else 1e-3)
    r_sw = np.array([int(r["frame"]) for r in ref_rows], np.int64)
    r_id = np.array([int(r["particle"]) for r in ref_rows], np.int64)
    r_xyz = np.array([[float(r[xk]) * mul, float(r[yk]) * mul, float("nan") if r.get(zk) in ("", None) else float(r[zk]) * mul]
                      for r in ref_rows], float) if ref_rows else np.empty((0, 3), float)
    if ref_sweep_offset is not None:
        sw_set = set(clip.active_sweeps)
        in_win = np.array([(int(s) - ref_sweep_offset) in sw_set for s in r_sw], bool)
        r_sw, r_id, r_xyz = r_sw[in_win], r_id[in_win], r_xyz[in_win]
    ox, oy, oz = clip.origin_m
    sx, sy, sz = clip.axis_signs
    r_xpx = (r_xyz[:, 0] - ox) / (sx * clip.px_x_m) - 0.5
    r_ypx = (r_xyz[:, 1] - oy) / (sy * clip.px_y_m) - 0.5
    r_zsl = np.full(r_sw.size, np.nan) if clip.planar else (r_xyz[:, 2] - oz) / (sz * float(clip.dz_m)) - 0.5
    counts = {int(s): int(np.sum(r_sw == s)) for s in np.unique(r_sw)}
    links = tuple((int(s0), int(s1), int(pid)) for pid in np.unique(r_id)
                  for sws_p in (np.sort(r_sw[r_id == pid] - ref_sweep_offset),)
                  for s0, s1 in zip(sws_p[:-1], sws_p[1:]) if 0 < int(s1 - s0) <= TRUE_LINK_MAX_GAP) if ref_sweep_offset is not None else ()
    curve_metric = str((published_curve or {}).get("separation_metric") or "").strip().lower()
    sep_metric = curve_metric if curve_metric in ("xy", "xyz") else ("xy" if clip.planar else "xyz")
    pdims = 2 if sep_metric == "xy" else 3
    pair_r = np.asarray([float(np.linalg.norm(pts[a] - pts[b])) for s in np.unique(r_sw)
                         for pts in (r_xyz[r_sw == s, :pdims],) for a in range(len(pts)) for b in range(a + 1, len(pts))
                         if np.all(np.isfinite(pts[a])) and np.all(np.isfinite(pts[b]))], float)
    use_z = (not clip.planar) and str(clip.sweep_cfg.get("sweep_direction", "")) != "sweep-relative"
    required: dict[str, dict[str, tuple[Comparison, ...]]] = {"agreement": {"tool": (), "baseline": ()}, "forces": {"tool": (), "baseline": ()}}
    if ref_sweep_offset is not None:  # rows: name, population, n, (tool limit, sense), (baseline limit, sense)
        bm = baseline_score["metrics"] if baseline_score is not None else {"pos_rms_x_px": 0.0, "pos_rms_y_px": 0.0}
        tol = {"x": (float(bm["pos_rms_x_px"]) + TARGET_POS_RMS_MAX_PX) * clip.px_x_m, "y": (float(bm["pos_rms_y_px"]) + TARGET_POS_RMS_MAX_PX) * clip.px_y_m,
               "z": (float(bm.get("pos_rms_z_sl") or 0.0) + TARGET_Z_RMS_MAX_SL) * float(clip.dz_m or 0.0)}
        axes, pos, none = ("xyz" if use_z else "xy"), "lab positions in the clip", (None, None)
        rows = [("count_match_fraction", "active sweeps of the clip", len(clip.active_sweeps), none, (0.99, "min")),
                ("identical_link_fraction", "lab links in the clip", len(links), (0.995, "min"), (0.99, "min")),
                *((f"agree_pos_rms_{ax}_m", pos, int(r_sw.size), (tol[ax], "max"), none) for ax in axes),
                *((f"subpixel_hist_{ax}", pos, int(r_sw.size), none, (0.0, "max")) for ax in axes)]
        cr = np.asarray(published_curve["curve"]["r_m"], float) if published_curve is not None else np.empty(0)
        n_pair = int(np.sum((pair_r >= cr.min()) & (pair_r <= cr.max()))) if cr.size else 0
        pair = [("agree_pair_force_rms_n", "lab pair separations inside a published curve that matches the run", n_pair, (None, "made"), (None, "made"))]
        pair = pair if (not clip.planar and "pair" in (clip.setup.get("forces", {}).get("terms") or ())) else []
        for part, part_rows in (("agreement", rows), ("forces", pair)):
            for i, method in enumerate(("tool", "baseline")):
                required[part][method] = tuple(Comparison(nm, pp, n, *lims[i]) for nm, pp, n, *lims in part_rows)
    return AgreementContext(clip, ref_sweep_offset, _freeze(r_sw), _freeze(r_id), _freeze(r_xyz),
                            _freeze(r_xpx), _freeze(r_ypx), _freeze(r_zsl), counts, links, int(r_sw.size),
                            _freeze(pair_r), sep_metric, baseline_score, published_curve, use_z, required)


def build_benchmark_context(
    clip: ClipGeometry, truth: dict[str, np.ndarray], truth_meta: dict[str, Any], *,
    render_meta: dict[str, Any] | None = None, source_setup: dict[str, Any] | None = None,
) -> BenchmarkContext:
    """Build all known-answer populations, set-wide spreads, and bound references BEFORE prediction I/O."""
    if missing := [k for k in _REQ_TRUTH_KEYS if k not in truth]:
        raise ValueError(f"Truth missing required fields: {missing}")
    if (src_kind := truth_meta.get("source")) not in ("simulation", "replay"):
        raise ValueError(f"Truth meta source must be 'simulation' or 'replay', got {src_kind!r}")
    truth_ro = {k: _freeze(v) for k, v in truth.items()}
    setup, in_view, t_tr = clip.setup, truth_ro["in_view"].astype(bool), truth_ro["t"].astype(float)
    k_len, n_p = in_view.shape
    dt_tr = float(np.median(np.diff(t_tr))) if t_tr.size >= 2 else 1.0 / float(setup["sweep"]["sweep_rate_hz"])
    d_cp_m = float(setup["benchmark"]["close_pass_distance_mm"]) * 1e-3
    r_phys = min(MATCH_SIGMA_MULT * float(setup["optics"]["spot_sigma_px"]) * min(clip.px_x_m, clip.px_y_m), MATCH_CP_FRAC * d_cp_m)
    rz = float("nan") if clip.planar else min(MATCH_FWHM_MULT * float(setup["optics"]["sheet_fwhm_mm"]) / float(setup["sweep"]["slice_spacing_mm"]),
                                              max(1.0, MATCH_CP_FRAC * d_cp_m * 1e3 / float(setup["sweep"]["slice_spacing_mm"])))
    ids, id_to_col = truth_ro["ids"].astype(np.int64), {int(tid): i for i, tid in enumerate(truth_ro["ids"])}
    cp_mask, n_cp = sweep_close_pass_mask(truth_ro["xyz"], in_view, d_cp_m)
    ef, etid, escor = truth_ro["exp_raw_frame"].astype(np.int64), truth_ro["exp_truth_id"].astype(np.int64), truth_ro["exp_scored"].astype(bool)
    is_fwd, is_turn, e_sw, e_sl = np.zeros(ef.size, bool), np.zeros(ef.size, bool), np.full(ef.size, -1, np.int64), np.full(ef.size, -1, np.int64)
    drawn_sw, scored_sw = np.zeros_like(in_view, bool), np.zeros_like(in_view, bool)
    for idx, f in enumerate(ef.tolist()):
        info = clip.frame_map.get(f) or map_raw_frame(f, int(clip.manifest["n_frames"]), clip.sweep_cfg)
        if info["active"] or info["reason"] == "turn":
            sw, sl = int(info["sweep"]), int(info["slice_idx"])
            (is_fwd if info["active"] else is_turn)[idx], e_sw[idx], e_sl[idx] = True, sw, sl
            if info["active"] and 0 <= sw < k_len and (col := id_to_col.get(int(etid[idx]))) is not None:
                drawn_sw[sw, col], scored_sw[sw, col] = True, scored_sw[sw, col] | bool(escor[idx])
    fwd_sc, bgs, crlb_max = is_fwd & escor, setup["optics"]["background_by_slice_counts"], float(setup["benchmark"]["scored_crlb_max_px"])
    ecrlb = np.maximum(truth_ro["exp_crlb_x_px"].astype(float), truth_ro["exp_crlb_y_px"].astype(float))
    subsets = {
        "near_threshold": _freeze(fwd_sc & (ecrlb >= 0.75 * crlb_max) & (ecrlb <= crlb_max)),
        "saturated": _freeze(fwd_sc & ((truth_ro["exp_peak"].astype(float) + np.array([float(bgs[sl]) if (0 <= sl < len(bgs)) else 0.0 for sl in e_sl])) >= float(setup["optics"]["saturation_level"]))),
        "close_pass": _freeze(fwd_sc & np.array([bool(cp_mask[sw, id_to_col[tid]]) if (0 <= sw < k_len and tid in id_to_col) else False for sw, tid in zip(e_sw, etid)], bool)),
    }
    ref_pix = truth_ro["pix_at_lit"] if "pix_at_lit" in truth_ro else truth_ro["pix"]
    disp = np.linalg.norm(truth_ro["pix_at_lit"][:, :, :2] - truth_ro["pix"][:, :, :2], axis=2) if "pix_at_lit" in truth_ro else np.linalg.norm(truth_ro["v"][:, :, :2], axis=2)
    moving = np.zeros_like(in_view, bool)
    for s in range(k_len):
        if (sc_cols := np.flatnonzero(scored_sw[s])).size >= 2:
            moving[s, sc_cols] = disp[s, sc_cols] > float(np.median(disp[s, sc_cols]))
    sc_sw_i, sc_col_i = np.nonzero(scored_sw)
    dep_ref_z = np.empty(0, float) if clip.planar else ref_pix[sc_sw_i, sc_col_i, 2].astype(float)
    t_links = frozenset((int(a), int(b), int(ids[c])) for c in range(n_p) for sws in (np.flatnonzero(in_view[:, c]),)
                        for a, b in zip(sws[:-1], sws[1:]) if int(b - a) <= TRUE_LINK_MAX_GAP)
    win_s = float(setup["benchmark"]["reference_window_s"])
    v_ref, a_ref, kin_elig = ((truth_ro["v"].astype(float), truth_ro["a"].astype(float), in_view.copy()) if src_kind == "replay"
                              else smooth_truth_ref(truth_ro, dt_tr, str(setup["benchmark"]["reference_window_kernel"]), win_s))
    dims, res_xy = (2 if clip.planar else 3), max(clip.px_x_m, clip.px_y_m)
    res_z = res_xy if clip.dz_m is None else float(clip.dz_m)
    res_kin = res_xy if clip.planar else max(res_xy, res_z)
    kv_sp, kv_q = _vec_spread_and_q(v_ref[kin_elig][:, :dims])
    ka_sp, ka_q = _vec_spread_and_q(a_ref[kin_elig][:, :dims])
    kv_q, ka_q = max(kv_q, res_kin / win_s), max(ka_q, res_kin / (win_s * win_s))
    av = truth_ro["avg_valid"].astype(bool) if "avg_valid" in truth_ro else np.zeros(k_len, bool)
    av_sw = av.any(axis=1) if av.ndim == 2 else av
    av_mask = (av & in_view) if av.ndim == 2 else (av[:, None] & in_view)
    pairs = [(s, int(vis[a]), int(vis[b])) for s in np.flatnonzero(av_sw) for vis in (np.flatnonzero(in_view[s]),)
             for a in range(len(vis)) for b in range(a + 1, len(vis))]
    rp = _freeze(np.asarray([float(np.linalg.norm(truth_ro["xyz"][s, i] - truth_ro["xyz"][s, j])) for s, i, j in pairs],
                            float))
    pair_cols = (np.asarray([i for _, i, _ in pairs], np.int64), np.asarray([j for _, _, j in pairs], np.int64))
    f_pair_fn = (_eval_bound_pair_law(source_setup, setup, truth_ro, rp, pair_cols)
                 if (source_setup is not None and src_kind == "simulation" and not clip.planar) else None)
    cls = truth_ro["size_class"].astype(np.int64) if "size_class" in truth_ro else np.zeros(n_p, np.int64)
    mass = (truth_ro["mass_kg"].astype(float) if "mass_kg" in truth_ro
            else np.full(n_p, float(resolve_size_classes(setup, require_drag=False)["class_mass_kg"][0])))
    res_3d, w2, several = max(res_xy, res_z), win_s * win_s, bool(np.any(cls != cls[:1]))
    f_spreads: dict[str, tuple[float, float]] = {}
    f_subs: dict[str, tuple[str, slice, Any]] = {}  # row name -> (setup term, force axes, the truth particles of its size class)
    f_rows: list[tuple[str, str, int]] = []  # (row name, population, its size), in the setup's order: one pair row, the other terms once per class
    req_terms = tuple(str(t) for t in (setup.get("forces", {}).get("terms") or ()))
    for term in req_terms:
        if term == "pair":
            f_subs["pair"] = ("pair", slice(None), None)
            f_rows.append(("pair", "truth pair separations of the force-eligible sweeps", int(rp.size)))
            if f_pair_fn is not None:
                ps, pq = _vec_spread_and_q(f_pair_fn[:, None])
                f_spreads["pair"] = (ps, max(pq, float(np.mean(mass)) * res_3d / w2))
        for c in (() if term == "pair" else np.unique(cls).tolist()):
            of_c, cell = (cls == c), av_mask & (cls == c)
            for sub, cols, ax_r in (("trap_xy", slice(0, 2), res_xy), ("trap_z", slice(2, 3), res_z)) if term == "trap" else ((term, slice(None), res_3d),):
                sub = f"{sub}_class{c}" if several else sub
                f_subs[sub] = (term, cols, _freeze(of_c))
                f_rows.append((sub, "force-eligible particle-times" + (f" of size class {c}" if several else ""), int(np.sum(cell))))
                if (fk := f"f_{term}") in truth_ro and truth_ro[fk].shape[:2] == av_mask.shape and np.any(cell):
                    ts, tq = _vec_spread_and_q(truth_ro[fk][cell][:, cols])
                    f_spreads[sub] = (ts, max(tq, float(np.mean(mass[of_c])) * ax_r / w2))
    n_part = int(setup["particles"]["count"])
    bracket = "small" if 9 <= n_part <= 15 else ("large" if 80 <= n_part <= 120 else None)
    notes = clip.notes if bracket else (*clip.notes, f"unbracketed particle count N={n_part} (no target bracket defined)")
    required: dict[str, tuple[Comparison, ...]] = dict.fromkeys(("detect", "depth", "link", "kinematics", "forces"), ())
    if bracket:
        b, C, sim, P = _BRACKETS[bracket], Comparison, src_kind == "simulation", TARGET_POS_RMS_MAX_PX
        pe, ps, pk = "scored forward exposures", "scored particle-sweeps", "eligible particle-times"
        n_e, n_s, n_k = int(np.sum(fwd_sc)), int(np.sum(scored_sw)), int(np.sum(kin_elig))
        required["detect"] = (C("detect_recall", pe, n_e, b["det"], "min"), C("detect_precision", pe, n_e, b["det"], "min"),
                              *(C(f"pos_rms_{ax}_px", pe, n_e, P, "max") for ax in "xy"),
                              *(C(f"subpixel_hist_{ax}", pe, n_e, 0.0, "max") for ax in ("xy" if sim else "")))
        required["depth"] = (C("detect_recall", ps, n_s, b["det"], "min"), C("detect_precision", ps, n_s, b["det"], "min"), C("duplicates", ps, n_s, 0, "max"),
                             *(C(f"pos_rms_{ax}_px", ps, n_s, P, "max") for ax in "xy"),
                             *(C(f"moving_pos_rms_{ax}_px", f"{ps} that move during the sweep", int(np.sum(moving)), P, "max") for ax in "xy"),
                             *(() if clip.planar else (C("pos_rms_z_sl", ps, n_s, TARGET_Z_RMS_MAX_SL, "max"), *((C("subpixel_hist_z", ps, n_s, 0.0, "max"),) if sim else ()))))
        required["link"] = (C("link_f1", "true links", len(t_links), b["f1"], "min"),
                            C("swaps_per_100_close_passes", "close passes of a truth that has links", n_cp if t_links else 0, b["swaps"], "max"))
        if sim:
            required["kinematics"] = (C("vel_rms_ref_window_m_s", pk, n_k, spread_limit(0.05, kv_sp, kv_q), "max"),
                                      C("accel_rms_ref_window_m_s2", pk, n_k, spread_limit(0.15, ka_sp, ka_q), "max"))
    if src_kind == "simulation" and not clip.planar:  # the forces row has no bracket in listed at any particle count
        required["forces"] = tuple(Comparison(sub, pop, n, spread_limit(0.10, *f_spreads[sub]) if sub in f_spreads else None, "max") for sub, pop, n in f_rows)
    return BenchmarkContext(
        clip, truth_ro, truth_meta, render_meta, src_kind, (r_phys, r_phys / clip.px_x_m, r_phys / clip.px_y_m, rz), dt_tr,
        id_to_col, _freeze(is_fwd), _freeze(is_turn), _freeze(fwd_sc), _freeze(is_turn & escor), subsets,
        _freeze(truth_ro["exp_x_px"][fwd_sc].astype(float)), _freeze(truth_ro["exp_y_px"][fwd_sc].astype(float)), _freeze(e_sw[fwd_sc]),
        _freeze(drawn_sw), _freeze(scored_sw), _freeze(moving), _freeze(dep_ref_z), _freeze(sc_sw_i.astype(np.int64)),
        n_cp, t_links, int(np.sum(in_view)), _freeze(v_ref), _freeze(a_ref), _freeze(kin_elig),
        tuple(true_runs(in_view[:, p]) for p in range(n_p)), tuple(true_runs(kin_elig[:, p]) for p in range(n_p)),
        int(np.sum(kin_elig)), kv_sp, kv_q, ka_sp, ka_q,
        req_terms, rp, f_pair_fn, f_spreads, f_subs, _freeze(cp_mask), notes, required,
    )
