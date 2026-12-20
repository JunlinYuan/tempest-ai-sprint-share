"""Single source of truth for all frozen file formats and templates (Draft 2020-12 JSON Schema)."""

from __future__ import annotations

import math, re
from typing import Any, Iterable

PROVENANCE_LABELS = (
    "from the run sheet", "measured", "estimated", "assumed",
    "computed", "given", "published, unconfirmed", "published, ambiguous", "fitted",
)
VALID_SWEEP_DIRECTIONS = {
    "sawtooth": ("up", "down", "sweep-relative"),
    "triangle": ("up_first", "down_first", "sweep-relative"),
}
EPSTEIN_KEYS = (
    "experiment.gas", "experiment.pressure_pa", "experiment.gas_temperature_k",
    "experiment.epstein_accommodation", "particles.density_kg_m3",
)
PLANAR_OPTIONAL = frozenset({"particles.depth_spread_mm", "optics.sheet_fwhm_mm"})
GREY_MAP_KEYS = ("grey_codes", "grey_code_counts", "grey_linear_levels", "grey_map_rule")
# Optional optics fields: a setup may omit them (or leave them empty); absent, the renderer draws today's frames.
DEFOCUS_KEYS = ("spot_sigma_focus_px", "spot_defocus_px_per_sl", "spot_focus_sl")
SHEET_HALF_KEYS = ("sheet_fwhm_up_mm", "sheet_fwhm_down_mm")
CLASS_LAYER_KEYS = ("class_depth_sd_mm", "class_height_sd_mm", "class_rms_radius_mm")
OPTIONAL_SETUP_KEYS = frozenset([*(f"optics.{k}" for k in (*DEFOCUS_KEYS, "spot_sigma_sweep_sd_px", *SHEET_HALF_KEYS,
                                                            "brightness_crossing_sd", "brightness_sweep_sd", "pixel_crosstalk",
                                                            "spot_skew_px", "spot_skew_above_focus", "spot_sigma_focus_y_px",
                                                            "sheet_exponents", "spot_x_exponent", "sheet_params")),
                                 *(f"particles.{k}" for k in CLASS_LAYER_KEYS), "data.source_archive_sha256",
                                 "camera.response_params"])
GREY_MAP_EMPTY_RULES = frozenset({"plain_linear", "insufficient_coverage_linear_fallback",
                                  "unmapped_nonlinear_linear_fallback"})
_SPARSE_TAIL_RE = re.compile(r"^sparse_rank_smooth_tail\(c_dense=(\d+),top=S\)$")
REALISM_CATEGORIES = ("motion", "images", "subpixel_hist")
ACCURACY_METRICS = frozenset({
    "detect_recall", "detect_precision", "pos_rms_x_px", "pos_rms_y_px", "pos_rms_z_sl",
    "subpixel_hist_x", "subpixel_hist_y", "subpixel_hist_z", "link_f1", "swaps_per_100_close_passes",
    "vel_rms_ref_window_m_s", "vel_rms_unsmoothed_m_s", "accel_rms_ref_window_m_s2",
    "accel_spread_ref_window_m_s2", "accel_rms_unsmoothed_m_s2",
    "force_term_rmse_n", "force_term_spread_n",
})
AGREEMENT_METRICS = frozenset({
    "agree_pos_rms_x_m", "agree_pos_rms_y_m", "agree_pos_rms_z_m",
    "identical_link_fraction", "agree_pair_force_rms_n", "differences_path",
})
TRACK_STATS_KEYS = ("n_tracks", "n_detections", "mean_track_length_sweeps", "coverage", "breaks", "swaps")
DIFF_HEADER = [
    "sweep", "dest_sweep", "t_s", "tool_track_id", "ref_track_id",
    "next_tool_track_id", "next_ref_track_id", "dx_m", "dy_m", "dz_m", "kind",
]
DIFF_KINDS = ("position", "missing_ref", "extra_tool", "link_mismatch", "swap")
SUPPORTED_JSON_SCHEMA_KEYS = frozenset({
    "type", "properties", "required", "additionalProperties", "minProperties",
    "items", "minItems", "maxItems", "contains", "enum", "const", "pattern", "minLength",
    "minimum", "exclusiveMinimum", "maximum", "not", "allOf", "anyOf", "if", "then",
    "description", "x-unit",
})
SUPPORTED_ARRAY_KEYS = frozenset({
    "shape", "dtype", "unit", "unit_key", "unit_implicit", "when", "pattern", "description",
})
SUPPORTED_COLUMN_KEYS = frozenset({"name", "type", "optional", "unit", "description"})
CONTRACTS = (
    ("setup", "tracking", "frames + run sheet", "<name>.toml", "setups/template.toml"),
    ("tracker", "tracking", "setup", "<name>.tracker.toml", "setups/template.tracker.toml"),
    ("manifest", "tracking", "archive", "manifest.json", "examples/shared_sim_15p/manifest.json"),
    ("truth_traj", "tracking", "setup", "truth_traj.npz", "shared example"),
    ("render_output", "tracking", "truth_traj + setup", "<out>/ + <out>_truth.npz", "shared example"),
    ("spots", "tracking", "manifest + setup + tracker", "spots.npz", "module output"),
    ("positions", "tracking", "spots + setup", "positions.npz", "module output"),
    ("tracks", "tracking", "positions + setup + tracker", "tracks.npz", "module output"),
    ("kinematics", "tracking", "tracks + setup + tracker", "kinematics.npz", "module output"),
    ("forces", "tracking", "kinematics + setup", "forces.npz", "module output"),
    ("realism", "tracking", "dataset + setup + truth", "realism.json", "scorer output"),
    ("score", "tracking", "stage output + truth/ref", "score.json", "scorer output"),
    ("reference_tracks", "tracking", "lab CSV", "reference_tracks.csv", "lab tracks"),
    ("differences", "tracking", "tracks + reference", "differences.csv", "scorer output"),
)
_SWEEP_DIRS = "up,down,up_first,down_first,sweep-relative"
_STRP = {"type": "string", "minLength": 1, "pattern": r"\S"}
_NUMP = {"type": "number", "exclusiveMinimum": 0}
_TAGS: dict[str, dict[str, Any]] = {
    "str": {"type": "string"}, "str+": _STRP, "sha64": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
    "bool": {"type": "boolean"}, "int": {"type": "integer"}, "int0": {"type": "integer", "minimum": 0},
    "int+": {"type": "integer", "exclusiveMinimum": 0}, "num": {"type": "number"},
    "num0": {"type": "number", "minimum": 0}, "num+": _NUMP,
    "npair": {"anyOf": [_NUMP, {"type": "array", "items": _NUMP, "minItems": 2, "maxItems": 2}]},
    "vec3": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
    "signs": {"type": "array", "items": {"type": "integer", "enum": [-1, 1]}, "minItems": 3, "maxItems": 3},
    "pair0": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2},
    "dict": {"type": "object", "additionalProperties": True},
    "dict+": {"type": "object", "minProperties": 1, "additionalProperties": True},
    "units": {"type": "object", "minProperties": 1, "additionalProperties": _STRP},
    "dict_str+": {"type": "object", "additionalProperties": _STRP},
    "list[str]": {"type": "array", "items": {"type": "string"}},
    "list[str+]": {"type": "array", "items": _STRP},
    "list[nodrag]": {"type": "array", "items": {**_STRP, "not": {"const": "drag"}}},
    "list[int0]": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 0},
    "list[num0]": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 0},
    "vec23+": {"type": "array", "items": _NUMP, "minItems": 2, "maxItems": 3},
    "list[num]": {"type": "array", "items": {"type": "number"}},
    "hist": {"anyOf": [{"type": "null"}, {"type": "number"},
                       {"type": "array", "items": {"type": "number"}, "minItems": 1}]},
}


def _js(spec: Any, desc: str = "", unit: str = "") -> dict[str, Any]:
    if isinstance(spec, dict):
        d = dict(spec)
    elif spec == "avg":
        d = _obj({"method": ("str+", "Averaging method"), "window_s": ("num+", "Window", "s"),
                  "alignment": ("enum:centered,backward,forward", "Alignment")})
    elif spec.startswith("null:"):
        sub = _js(spec[5:])
        t = sub["type"]
        d = {**sub, "type": [t, "null"] if isinstance(t, str) else [*t, "null"]}
    elif spec.startswith("enum:"):
        d = {"type": "string", "enum": spec[5:].split(",")}
    elif spec.startswith("const:"):
        d = {"const": spec[6:]}
    else:
        d = dict(_TAGS[spec])
    if desc:
        d["description"] = desc
    if unit and unit != "—":
        d["x-unit"] = unit
    return d


def _obj(specs: dict[str, Any], req: Iterable[str] | None = None, extra: Any = False,
         all_of: list[dict[str, Any]] | None = None, desc: str = "") -> dict[str, Any]:
    props = {k: (_js(*v) if isinstance(v, tuple) else _js(v)) for k, v in specs.items()}
    d: dict[str, Any] = {"type": "object", "properties": props,
                         "required": list(props) if req is None else list(req), "additionalProperties": extra}
    if all_of:
        d["allOf"] = all_of
    return {**d, "description": desc} if desc else d


def _if(c: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    return {"if": c, "then": t}


def _if_val(key: str, val: Any, then: dict[str, Any]) -> dict[str, Any]:
    pred = {"enum": list(val)} if isinstance(val, tuple) else {"const": val}
    return _if({"required": [key], "properties": {key: pred}}, then)


def _eor(sub: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [{"const": ""}, sub]}


def _as(sh: tuple[Any, ...], dt: str, u: str = "", d: str = "", **kw: Any) -> dict[str, Any]:
    return {"shape": sh, "dtype": dt, **({"unit": u} if u else {}), **({"description": d} if d else {}), **kw}


def _col(nm: str, typ: str, opt: bool = False, u: str = "—", d: str = "") -> dict[str, Any]:
    return {"name": nm, "type": typ, "optional": opt, "unit": u, "description": d}


def _sf(tag: str, cal: bool, rs: bool, unit: str = "—", hi: float | None = None) -> dict[str, Any]:
    sc = _js(tag, "", unit)
    schema = {**sc, "maximum": hi} if hi is not None else sc
    return {"schema": schema, "req_cal": cal, "req_rs": rs, "unit": unit}


_SRC_SC = {"type": "string", "enum": list(PROVENANCE_LABELS)}
def _size_classes_sc(req: bool) -> dict[str, Any]:
    d = _js("num0" if req else _eor(_js("num0")), "Gas drag rate", "s^-1")
    return {"type": "array", "minItems": 1 if req else 0, "items": _obj({
        "diameter_um": ("num+", "Particle diameter", "um"), "count": ("int+", "Particles in class"),
        "drag_coeff_s_inv": d, "drag_source": (_SRC_SC, "Drag provenance"),
        "charge_factor": ("num+", "Charge ratio q_c/q_0"), "charge_factor_source": (_SRC_SC, "Charge src"),
        "relative_brightness": ("num+", "Brightness ratio b_c/b_0"),
        "relative_brightness_source": (_SRC_SC, "Brightness src"),
        "source": (_SRC_SC, "Class provenance"), "note": ("str", "Class note"),
    })}


SETUP_FIELDS: dict[str, dict[str, dict[str, Any]]] = {
    "data": {
        "archive_path": _sf("str+", True, True), "run_sheet_path": _sf("str+", False, False),
        "camera_file_format": _sf("enum:zip_tiff,zip_sweep_npz", True, True),
        "reference_tracks_path": _sf("str+", False, False),
        "reference_tracks_units": _sf("enum:mm,m", True, False),
        "reference_tracks_frame": _sf("enum:sweep,frame", True, False),
        "source_manifest_sha256": _sf("sha64", True, False), "source_archive_sha256": _sf("sha64", False, False),
    },
    "experiment": {
        "name": _sf("str+", True, True), "gas": _sf("str+", False, False),
        "pressure_pa": _sf("num+", True, True, "Pa"), "gas_temperature_k": _sf("num+", False, False, "K"),
        "voltage_v": _sf("num", False, False, "V"), "epstein_accommodation": _sf("num+", False, False),
    },
    "camera": {
        "width_px": _sf("int+", True, True, "px"), "height_px": _sf("int+", True, True, "px"),
        "bit_depth": _sf("int+", True, True, "bits"), "pixel_scale_mm": _sf("npair", True, True, "mm/px"),
        "frame_rate_hz": _sf("num+", True, True, "Hz"), "exposure_us": _sf("num+", True, True, "us"),
        "raw_timestamp_meaning": _sf(
            "enum:exposure_start,exposure_midpoint,exposure_end,unconfirmed", True, True
        ),
        "midpoint_offset_s": _sf("num", True, True, "s"),
        "origin_m": _sf("vec3", True, False, "m"), "axis_signs": _sf("signs", True, False),
        "grey_codes": _sf("list[int0]", True, False, "counts"), "grey_map_rule": _sf("str+", True, False),
        "grey_code_counts": _sf("list[int0]", True, False, "pixels"),
        "grey_linear_levels": _sf("list[num0]", True, False, "counts"),
        "response_params": _sf("dict", False, False),
    },
    "sweep": {
        "frames_per_sweep": _sf("int+", True, True, "frames"), "sweep_rate_hz": _sf("num+", True, True, "Hz"),
        "sweep_pattern": _sf("enum:sawtooth,triangle", True, False),
        "sweep_direction": _sf(f"enum:{_SWEEP_DIRS}", True, False),
        "phase_offset_frames": _sf("int0", True, False, "frames"),
        "forward_slice_indices": _sf("list[int0]", True, False),
        "turn_slice_indices": _sf("list[int0]", True, False),
        "lit_slice_indices": _sf("list[int0]", True, False),
        "slice_spacing_mm": _sf("num+", False, False, "mm/sl"),
    },
    "optics": {
        "sheet_fwhm_mm": _sf("num+", True, False, "mm"),
        "sheet_profile": _sf("enum:gaussian,tophat", True, False),
        "spot_sigma_px": _sf("num+", True, False, "px"),
        "spot_shape": _sf("enum:gaussian,airy,elliptical", True, False),
        "spot_shape_params": _sf("dict", True, False),
        "spot_flux_counts": _sf("num+", True, False, "counts"), "brightness_sd": _sf("num0", True, False),
        "saturation_level": _sf("num+", True, False, "counts"),
        "background_by_slice_counts": _sf("list[num]", True, False, "counts"),
        "read_noise_counts": _sf("num0", True, False, "counts"), "shot_noise": _sf("bool", True, False),
        "gain_counts_per_e": _sf("num+", True, False, "counts/e-"),
        "spots_per_lit_frame": _sf("num0", True, False), "saturated_fraction": _sf("num0", True, False),
        "spot_sigma_focus_px": _sf("num+", False, False, "px"),
        "spot_defocus_px_per_sl": _sf("num0", False, False, "px/sl"),
        "spot_focus_sl": _sf("num", False, False, "sl"),
        "spot_sigma_sweep_sd_px": _sf("num0", False, False, "px"),
        "sheet_fwhm_up_mm": _sf("num+", False, False, "mm"),
        "sheet_fwhm_down_mm": _sf("num+", False, False, "mm"),
        "sheet_exponents": _sf("list[num0]", False, False),
        "spot_x_exponent": _sf("list[num]", False, False),
        "brightness_crossing_sd": _sf("list[num0]", False, False),
        "brightness_sweep_sd": _sf("num0", False, False),
        "pixel_crosstalk": _sf("list[num0]", False, False),
        "spot_skew_px": _sf("list[num]", False, False, "px"),
        "spot_skew_above_focus": _sf("num0", False, False),
        "spot_sigma_focus_y_px": _sf("num+", False, False, "px"),
        "sheet_params": _sf("dict", False, False),
    },
    "particles": {
        "count": _sf("int+", True, True), "density_kg_m3": _sf("num+", True, False, "kg/m^3"),
        "size_classes": {"schema": _size_classes_sc(True), "req_cal": True, "req_rs": False, "unit": "—"},
        "typical_speed_m_s": _sf("num0", True, False, "m/s"),
        "typical_spacing_mm": _sf("num+", True, False, "mm"),
        "depth_spread_mm": _sf("num0", True, False, "mm"),
        "close_pass_rate_hz": _sf("num0", True, False, "Hz"),
        "class_depth_sd_mm": _sf("list[num0]", False, False, "mm"),
        "class_height_sd_mm": _sf("list[num0]", False, False, "mm"),
        "class_rms_radius_mm": _sf("list[num0]", False, False, "mm"),
    },
    "forces": {"terms": _sf("list[nodrag]", True, False)},
    "benchmark": {
        "planar_only": _sf("bool", True, False), "close_pass_distance_mm": _sf("num+", True, False, "mm"),
        "reference_window_s": _sf("num+", True, False, "s"),
        "reference_window_kernel": _sf("str+", True, False),
        "scaling_rule": _sf("str+", False, False), "tol_spacing": _sf("num0", True, False, hi=0.10),
        "tol_speed": _sf("num0", True, False, hi=0.15), "tol_accel": _sf("num0", True, False, hi=0.15),
        "tol_depth_close_pass": _sf("num0", True, False, hi=0.20),
        "tol_image": _sf("num0", True, False, hi=0.10),
        "tol_saturated_near_zero": _sf("num0", True, False, hi=0.02),
        "tol_background_near_zero": _sf("num0", True, False, "counts"),
        "tol_moving_px": _sf("num0", True, False, "px", hi=0.05),
        "tol_subpixel_bin": _sf("num0", True, False, hi=0.10),
        "scored_crlb_max_px": _sf("num+", True, False, "px"),
    },
    "simulation": {
        "force_params": _sf("dict", False, False), "dust_temperature_k": _sf("num+", False, False, "K"),
    },
}

TRACKER_FIELDS: dict[str, dict[str, dict[str, Any]]] = {
    "chain": {"default_method": _sf("enum:tool,baseline", True, False),
              "source_manifest_sha256": _sf("sha64", True, False)},
    "detect": {"threshold_counts": _sf("num", True, False, "counts"),
               "diameter_px": _sf("int+", True, False, "px"), "minmass": _sf("num0", True, False, "counts"),
               "split_limit_px": _sf("num+", False, False, "px")},
    "depth": {"join_radius_px": _sf("num+", False, False, "px"),
              "join_max_spots": _sf("int+", False, False, "spots"),
              "symmetric_sheet": _sf("bool", False, False),
              "chain_cleanup": _sf("bool", False, False)},
    "link": {"search_radius_mm": _sf("num+", True, False, "mm"),
             "memory_sweeps": _sf("int0", True, False, "sweeps"),
             "final_trim_px": _sf("num+", False, False, "px"), "final_min_sweeps": _sf("int+", False, False, "sweeps"),
             "final_exchange_sweeps": _sf("int+", False, False, "sweeps"), "final_exchange_sd": _sf("num+", False, False),
             "final_exchange_min_signals": _sf("int+", False, False),
             "brightness_weight": _sf("num0", False, False),
             "young_brightness": _sf("bool", False, False), "edge_trim": _sf("bool", False, False),
             "identity_odds": _sf("num+", False, False), "second_search_odds": _sf("num+", False, False),
             "axis_scales_m": _sf("vec23+", False, False, "m"),
             "stitch_max_gap_sweeps": _sf("int0", False, False, "sweeps"),
             "join_cut_tracks": _sf("bool", False, False), "refit_odds": _sf("num+", False, False),
             "motion_exchange_odds": _sf("num+", False, False), "edge_drop_probability": _sf("num+", False, False, hi=1),
             "correction_scales": _sf("dict", False, False)},
    "kinematics": {"smoothing_window_s": _sf("num+", True, False, "s"),
                   "averaging_window_s": _sf("num+", True, False, "s")},
    "baseline": {"settings_source": _sf("enum:provided,fitted,estimated", True, False),
                 "trackpy_params": _sf("dict", True, False), "spiff_params": _sf("dict", True, False)},
}
# Optional tracker keys: absent or empty, the stage uses the same formula calibrate writes.
TRACKER_OPTIONAL = frozenset({"detect.split_limit_px", "depth.join_radius_px", "depth.join_max_spots",
                              "depth.symmetric_sheet", "depth.chain_cleanup",
                              "link.final_trim_px", "link.final_min_sweeps", "link.final_exchange_sweeps",
                              "link.final_exchange_sd", "link.final_exchange_min_signals", "link.brightness_weight",
                              "link.young_brightness", "link.edge_trim", "link.identity_odds", "link.second_search_odds", "link.axis_scales_m", "link.stitch_max_gap_sweeps",
                              "link.join_cut_tracks", "link.refit_odds", "link.motion_exchange_odds", "link.edge_drop_probability",
                              "link.correction_scales"})

RUN_SHEET_REQUIRED = frozenset(
    f"{s}.{k}" for s, ks in SETUP_FIELDS.items() for k, sp in ks.items() if sp["req_rs"]
)
CALIBRATED_REQUIRED = frozenset(
    f"{s}.{k}" for s, ks in SETUP_FIELDS.items() for k, sp in ks.items() if sp["req_cal"]
)
SIMULATE_REQUIRED = CALIBRATED_REQUIRED - {"data.archive_path", "data.source_manifest_sha256"}


def _nreq(fqs: Iterable[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fq in fqs:
        s, k = fq.split(".", 1)
        val_sc = {"properties": {"value": SETUP_FIELDS[s][k]["schema"]}}
        out.setdefault(s, {"properties": {}})["properties"][k] = val_sc
    return {"properties": out}


def build_setup_schema(
    *, required: Iterable[str] | None = None, allow_empty: bool = False, strict_keys: bool = False,
) -> dict[str, Any]:
    req_set = set() if allow_empty else set(CALIBRATED_REQUIRED if required is None else required)
    props = {
        s: _obj({
            k: _obj({"value": sp["schema"] if (f"{s}.{k}" in req_set and f"{s}.{k}" not in PLANAR_OPTIONAL)
                     else _eor(_size_classes_sc(False) if (s, k) == ("particles", "size_classes")
                               else sp["schema"]), "source": _SRC_SC, "note": "str"})
            for k, sp in ks.items()
        }, req=[k for k in ks if f"{s}.{k}" not in OPTIONAL_SETUP_KEYS
                and (strict_keys or s != "camera" or k not in GREY_MAP_KEYS)],
           extra=not strict_keys) for s, ks in SETUP_FIELDS.items()
    }
    req_s = list(SETUP_FIELDS) if strict_keys else [s for s in SETUP_FIELDS if s != "simulation"]
    all_of = []
    for p, ds in VALID_SWEEP_DIRECTIONS.items():
        d_sc = {"type": "string", "enum": list(ds)}
        p_sc = {"properties": {"sweep_pattern": {"properties": {"value": {"const": p}}}}}
        d_val = _eor(d_sc) if allow_empty else d_sc
        all_of.append(_if(
            {"properties": {"sweep": p_sc}},
            {"properties": {"sweep": {"properties": {"sweep_direction": {"properties": {"value": d_val}}}}}},
        ))
    m_zero = _eor({"const": 0}) if allow_empty else {"const": 0}
    cam_m = lambda v: {"properties": {"camera": {"properties": {"raw_timestamp_meaning": {
        "properties": {"value": {"const": v}}}}}}}
    all_of.append(_if(cam_m("exposure_midpoint"), {"properties": {"camera": {"properties": {
        "midpoint_offset_s": {"properties": {"value": m_zero}}}}}}))
    all_of.append(_if(cam_m("unconfirmed"), {"properties": {"camera": {"properties": {
        "midpoint_offset_s": {"properties": {"source": {"const": "estimated"}}}}}}}))
    if not allow_empty:
        p_req = [fq for fq in sorted(PLANAR_OPTIONAL) if fq in req_set]
        if p_req:
            ne = {"not": {"const": ""}}
            all_of.append(_if({"properties": {
                "sweep": {"properties": {"slice_spacing_mm": {"properties": {"value": ne}}}},
                "benchmark": {"properties": {"planar_only": {"properties": {"value": {"const": False}}}}},
            }}, _nreq(p_req)))
    return _obj(props, req=req_s, extra=not strict_keys, all_of=all_of)


def build_tracker_schema(
    *, allow_empty: bool = False, strict_keys: bool = False, require_source_manifest: bool = True,
) -> dict[str, Any]:
    props = {
        s: _obj({
            k: _obj({
                "value": _eor(sp["schema"]) if (
                    allow_empty or f"{s}.{k}" in TRACKER_OPTIONAL
                    or (not require_source_manifest and (s, k) == ("chain", "source_manifest_sha256"))
                ) else sp["schema"],
                **({"note": "str"} if s == "baseline"
                   else {"formula": "str", "tuned": "bool", "note": "str"}),
            }) for k, sp in ks.items()
        }, req=[k for k in ks if strict_keys or f"{s}.{k}" not in TRACKER_OPTIONAL], extra=not strict_keys)
        for s, ks in TRACKER_FIELDS.items()
    }
    need = [s for s, ks in TRACKER_FIELDS.items() if strict_keys or any(f"{s}.{k}" not in TRACKER_OPTIONAL for k in ks)]
    return _obj(props, req=need, extra=not strict_keys)


def _inv_setup_slices(raw: dict[str, Any]) -> str | None:
    fps = raw["sweep"]["frames_per_sweep"]["value"]
    if fps in ("", None):
        return None
    bg = raw["optics"]["background_by_slice_counts"]["value"]
    if bg not in ("", None) and bg and len(bg) != fps:
        return f"optics.background_by_slice_counts length {len(bg)} != frames_per_sweep ({fps})"
    for k in ("forward_slice_indices", "turn_slice_indices", "lit_slice_indices"):
        vals = raw["sweep"][k]["value"]
        if vals not in ("", None) and any(not (0 <= i < fps) for i in vals):
            return f"sweep.{k} index out of range 0..{fps - 1}"
    fwd, trn = raw["sweep"]["forward_slice_indices"]["value"], raw["sweep"]["turn_slice_indices"]["value"]
    if fwd not in ("", None) and trn not in ("", None) and (set(fwd) & set(trn)):
        return "sweep.forward_slice_indices and sweep.turn_slice_indices must be disjoint"
    return None


def _inv_setup_optional_fields(raw: dict[str, Any]) -> str | None:
    opt = raw.get("optics", {})
    for grp in (DEFOCUS_KEYS, SHEET_HALF_KEYS):
        set_ = [k for k in grp if opt.get(k, {}).get("value", "") not in ("", None)]
        if set_ and len(set_) != len(grp):
            return f"optics.{', '.join(grp)} must all be set or all absent or empty (set: {', '.join(set_)})"
    sd = opt.get("spot_sigma_sweep_sd_px", {}).get("value", "")
    if sd not in ("", None) and opt.get(DEFOCUS_KEYS[0], {}).get("value", "") in ("", None):
        return "optics.spot_sigma_sweep_sd_px needs the spot width law (optics.spot_sigma_focus_px and its pair)"
    fy = opt.get("spot_sigma_focus_y_px", {}).get("value", "")
    if fy not in ("", None) and opt.get(DEFOCUS_KEYS[0], {}).get("value", "") in ("", None):
        return "optics.spot_sigma_focus_y_px needs the spot width law (optics.spot_sigma_focus_px and its fields)"
    pt = raw.get("particles", {}); n_cls = len(pt.get("size_classes", {}).get("value") or [])
    xs = opt.get("brightness_crossing_sd", {}).get("value", "")
    if xs not in ("", None, []) and len(xs) != n_cls:
        return f"optics.brightness_crossing_sd needs one value per size class ({n_cls}), got {len(xs)}"
    ct = opt.get("pixel_crosstalk", {}).get("value", "")
    if ct not in ("", None, []) and (not isinstance(ct, list) or len(ct) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ct)
                                     or sum(float(v) for v in ct) >= 1.0):
        return "optics.pixel_crosstalk needs four shares (to +x, -x, +y, -y) summing below 1"
    sk = opt.get("spot_skew_px", {}).get("value", "")
    if sk not in ("", None, []):
        if not isinstance(sk, list) or len(sk) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sk):
            return "optics.spot_skew_px needs four numbers (b_x, c_x, b_y, c_y)"
        if any(float(v) != 0.0 for v in sk) and opt.get("spot_sigma_focus_px", {}).get("value", "") in ("", None):
            return "optics.spot_skew_px needs the spot width law (optics.spot_sigma_focus_px and its fields)"
    xe = opt.get("spot_x_exponent", {}).get("value", "")
    if xe not in ("", None, []):
        if not isinstance(xe, list) or len(xe) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in xe) \
                or not (2.0 <= float(xe[0]) <= 10.0 and 2.0 <= float(xe[2]) <= 10.0 and float(xe[1]) > float(xe[3])):
            return "optics.spot_x_exponent needs [beta_far, d_far, beta_near, d_near]: exponents in [2, 10], d_far > d_near"
        if not (float(xe[0]) == 2.0 and float(xe[2]) == 2.0):   # both 2: Gaussian, the field is inactive
            if opt.get(DEFOCUS_KEYS[0], {}).get("value", "") in ("", None):
                return "optics.spot_x_exponent needs the spot width law (optics.spot_sigma_focus_px and its fields)"
            if isinstance(sk, list) and len(sk) == 4 and (float(sk[0]) != 0.0 or float(sk[1]) != 0.0):
                return "optics.spot_x_exponent draws a symmetric x profile: clear the x terms of optics.spot_skew_px"
    se = opt.get("sheet_exponents", {}).get("value", "")
    if se not in ("", None, []):
        if not isinstance(se, list) or len(se) != 2 or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and 0.5 <= float(v) <= 8.0 for v in se):
            return "optics.sheet_exponents needs two exponents in [0.5, 8] (upper half, lower half)"
        if any(opt.get(k, {}).get("value", "") in ("", None) for k in SHEET_HALF_KEYS):
            return "optics.sheet_exponents needs the split sheet (optics.sheet_fwhm_up_mm and sheet_fwhm_down_mm)"
    for k in CLASS_LAYER_KEYS:
        v = pt.get(k, {}).get("value", "")
        if v not in ("", None, []) and len(v) != n_cls:
            return f"particles.{k} needs one value per size class ({n_cls}), got {len(v)}"
    rp = raw.get("camera", {}).get("response_params", {}).get("value", "")
    if rp not in ("", None, {}):
        from tempest_track._camera_response import validate_response_params
        fps_v = raw.get("sweep", {}).get("frames_per_sweep", {}).get("value", "")
        fps_i = int(fps_v) if isinstance(fps_v, int) and not isinstance(fps_v, bool) and fps_v > 0 else None
        if err := validate_response_params(rp, fps=fps_i):
            return err
    sp = opt.get("sheet_params", {}).get("value", "")
    if sp not in ("", None, {}):
        from tempest_track._sheet_model import validate_sheet_params
        fwd_v = raw.get("sweep", {}).get("forward_slice_indices", {}).get("value", "")
        n_fwd = len(fwd_v) if isinstance(fwd_v, list) and len(fwd_v) > 0 else None
        dz_v = raw.get("sweep", {}).get("slice_spacing_mm", {}).get("value", "")
        dz_f = float(dz_v) if isinstance(dz_v, (int, float)) and not isinstance(dz_v, bool) and float(dz_v) > 0 else None
        try:
            validate_sheet_params(sp, n_fwd, dz_f)
        except ValueError as exc:
            return str(exc)
    return None


def _inv_setup_grey_map(raw: dict[str, Any]) -> str | None:
    cam = raw["camera"]
    present = sum(k in cam for k in GREY_MAP_KEYS)
    if present != 4:
        return None if present == 0 else "camera.grey_* fields must all be present or all absent"
    codes, counts, levels, rule = (cam[k]["value"] for k in GREY_MAP_KEYS)
    if codes == counts == levels == rule == "":
        return None
    if "" in (codes, counts, levels, rule) or len(codes) != len(counts) or len(levels) not in (0, len(codes)):
        return "camera.grey_* must be all empty or have equal codes/counts and empty or equal levels"
    bd = cam["bit_depth"]["value"]
    fs = (1 << bd) - 1 if (isinstance(bd, int) and not isinstance(bd, bool) and bd >= 1) else -1
    if codes and (fs < 1 or any(not isinstance(x, int) or isinstance(x, bool) for x in (*codes, *counts))
                  or codes[-1] > fs or any(b <= a for a, b in zip(codes, codes[1:]))
                  or (cam["grey_code_counts"]["source"] != "given" and sum(counts) <= 0)):
        return f"camera.grey_codes/counts invalid ints for 0..{fs} (sum>0 unless count source=='given')"
    if not levels:
        return None if rule in GREY_MAP_EMPTY_RULES else f"camera.grey_map_rule={rule!r} needs levels"
    if (len(levels) < 2 or rule in GREY_MAP_EMPTY_RULES or float(levels[-1]) > fs
            or any(float(b) <= float(a) for a, b in zip(levels, levels[1:]))):
        return f"populated camera.grey_linear_levels must have len>=2, increase in [0, {fs}], non-fallback"
    if rule.startswith("sparse_rank_smooth_tail"):
        m = _SPARSE_TAIL_RE.fullmatch(rule)
        c_d = int(m.group(1)) if m else -1
        idx = codes.index(c_d) if (m and 0 < c_d < fs and c_d in codes) else -1
        if (idx < 0 or codes[idx:] != list(range(c_d, fs + 1)) or any(c <= 0 for c in counts[:idx])
                or not math.isclose(float(levels[-1]), float(fs), rel_tol=0.0, abs_tol=1e-9)):
            return f"camera.grey_* tail inconsistent with {rule!r}"
    return None


def _inv_setup_size_classes(raw: dict[str, Any]) -> str | None:
    cls = raw["particles"]["size_classes"]["value"]
    if not isinstance(cls, list) or not cls:
        return None
    n, tot = raw["particles"]["count"]["value"], sum(c["count"] for c in cls)
    if isinstance(n, int) and not isinstance(n, bool) and tot != n:
        return f"particles.size_classes count sum ({tot}) != particles.count ({n})"
    if float(cls[0]["charge_factor"]) != 1.0 or float(cls[0]["relative_brightness"]) != 1.0:
        return "particles.size_classes[0] must be reference class (charge=1.0, brightness=1.0; list first)"
    if any(c["drag_source"] == "computed" and c["drag_coeff_s_inv"] != "" for c in cls):
        miss = [fq for fq in EPSTEIN_KEYS if raw[fq.split(".")[0]][fq.split(".")[1]]["value"] in ("", None)]
        return f"computed drag_coeff_s_inv requires {', '.join(miss)}" if miss else None
    return None

def _inv_class_mass(d: Any, _meta: dict[str, Any], allow_unassigned: bool = False) -> str | None:
    import numpy as np
    sc, mk, lo = d["size_class"], d["mass_kg"], (-1 if allow_unassigned else 0)
    if bool(np.any(sc < lo)):
        return f"size_class must be >= {lo}"
    pos = sc >= 0
    if bool(np.any(~np.isfinite(mk[pos]) | (mk[pos] <= 0.0))):
        return "mass_kg must be finite > 0 where size_class >= 0"
    return "mass_kg must be NaN where size_class == -1" if (
        allow_unassigned and bool(np.any(~np.isnan(mk[~pos])))) else None


def _inv_score_unavail(d: dict[str, Any]) -> str | None:
    if d.get("status") == "refused":
        return None
    nulls = {k for k, v in {**d["metrics"], **d["track_stats"]}.items() if v is None}
    if nulls != set(d["unavailable_metrics"]):
        return "unavailable_metrics keys != null metrics/stats"
    return None


def _inv_planar_z(d: Any, meta: dict[str, Any]) -> str | None:
    import numpy as np
    if meta.get("planar_only") and not bool(np.all(np.isnan(d["z_sl"]))):
        return "planar z_sl != NaN"
    return None


def _inv_planar_kin(d: Any, meta: dict[str, Any]) -> str | None:
    import numpy as np
    if meta.get("planar_only") and bool(np.any(d["valid"])):
        v = d["valid"]
        for a in ("x", "v", "a"):
            if not (bool(np.all(np.isfinite(d[a][v, :2]))) and bool(np.all(np.isnan(d[a][v, 2])))):
                return f"planar kinematics {a} valid entries need finite XY and NaN Z"
    return None


def _inv_forces_se(_d: Any, meta: dict[str, Any]) -> str | None:
    if meta.get("status") != "ok":
        return None
    for t in meta["terms"]:
        se, un = meta["term_se"].get(t), meta["unresolved_terms"].get(t)
        ok_se = isinstance(se, (int, float)) and not isinstance(se, bool) and math.isfinite(float(se))
        if not (ok_se or (isinstance(un, str) and bool(un.strip()))):
            return f"term_se/unresolved_terms missing entry for fitted term {t!r}"
    return None


def _inv_diff_ids(rows: list[list[str]]) -> str | None:
    for r in rows:
        _, dest, _, tid, rid, ntid, nrid, _, _, _, rkind = r
        if rkind == "position" and not (tid and rid):
            return "tool_track_id/ref_track_id required for kind='position'"
        if rkind == "missing_ref" and not rid:
            return "ref_track_id required for kind='missing_ref'"
        if rkind == "extra_tool" and not tid:
            return "tool_track_id required for kind='extra_tool'"
        if rkind in ("link_mismatch", "swap") and not (dest and (tid or ntid) and (rid or nrid)):
            return f"dest_sweep and tool/ref IDs required for kind={rkind!r}"
    return None


def _inv_realism_visual_review(d: dict[str, Any]) -> str | None:
    if d.get("reference_kind") != "lab_run" or not d.get("passed"):
        return None
    vr = d.get("visual_review")
    if not isinstance(vr, dict) or vr.get("passed") is not True or vr.get("open_differences") != []:
        return "lab_run with passed=true requires visual_review with passed=true and open_differences=[]"
    return None


_VIS_REV = _obj({
    "review_file": "str+", "review_sha256": "sha64", "reviewer": "str+",
    "real_manifest_sha256": "sha64", "real_archive_sha256": "sha64",
    "reviewed_frame_sha256s": {"type": "array", "items": _js("sha64"), "minItems": 2},
    "open_differences": "list[str+]", "passed": "bool",
}, desc="Blinded visual review record for lab_run realism")
_CMN = {"manifest_path": ("str+", "Input manifest (relative: to this file)"),
        "manifest_sha256": ("sha64", "Manifest identity"), "method": ("str+", "Producing method"),
        "setup_path": ("str+", "Setup path"), "units": ("units", "Unit per dimensional array")}
_SPT = {**_CMN, "planar_only": ("bool", "Planar flag"), "pixel_scale_m": ("npair", "Pixel scale", "m/px"),
        "slice_spacing_m": ("null:num+", "Slice spacing", "m/sl"), "origin_m": ("vec3", "Origin", "m"),
        "axis_signs": ("signs", "Image-to-lab signs")}
_FILE_ENT = _obj({"path": ("str+", "Archive path"), "sha256": ("sha64", "SHA-256"),
                  "bytes": ("int+", "Size", "B")})
_CLIP_OF = _obj({"archive_name": "str+", "archive_sha256": "sha64", "run_sheet_name": "str+",
                 "run_sheet_sha256": "sha64", "frame_range": "pair0", "full_archive_image_count": "int+"})
_MEAS = _obj({
    "name": "str+", "reference": "str+", "value": "null:num", "target": "null:num", "tolerance": "null:num0",
    "unit": "str", "comparison": "str+", "result": "enum:pass,fail,unavailable", "reason": "str",
    "n_samples": ("int0", "Optional sample count"), "note": ("str", "Optional note"),
}, req=["name", "reference", "value", "target", "tolerance", "unit", "comparison", "result", "reason"],
    all_of=[_if_val("result", ("pass", "fail"),
                    {"properties": {"value": _js("num"), "target": _js("num"),
                                    "tolerance": _js("num0"), "unit": _js("str+")}})])
_STATS = _obj({"n_tracks": "null:int0", "n_detections": "null:int0",
               "mean_track_length_sweeps": ("null:num0", "Mean length", "sweeps"),
               "coverage": "null:num0", "breaks": "null:int0", "swaps": "null:int0"})
_ACC_M = _obj({k: ("hist" if k.startswith("subpixel_hist_") else "null:num")
               for k in sorted(ACCURACY_METRICS)})
_AGR_M = _obj({k: ("null:str+" if k == "differences_path" else "null:num")
               for k in sorted(AGREEMENT_METRICS)})
_SCORE_REF = _obj({"schema_version": "str+", "status": "const:refused", "command": "str+",
                   "owner_thread": "str+", "reason": "str+", "next_command": "str+"})
_SCORE_OK = _obj({
    "schema_version": "str+", "report_kind": "enum:accuracy,tuning,test,agreement", "dataset_id": "str+",
    "input_path": "str+", "input_manifest_sha256": "sha64", "manifest_path": "str+",
    "manifest_sha256": "sha64", "setup_path": "str+", "setup_sha256": "sha64", "dataset_sha256": "sha64",
    "source_kind": "enum:replay,simulation,real", "truth_path": "str+", "truth_sha256": "null:sha64",
    "realism_record_path": "null:str+", "realism_sha256": "null:sha64", "comparison_basis": "enum:sweep,time",
    "method": "str+", "label": "str", "passed": "bool", "metrics": "dict+", "track_stats": _STATS,
    "unavailable_metrics": "dict_str+", "tracker_settings_path": "str+", "code_revision": "str+",
    "created_utc": "str+",
}, all_of=[
    _if_val("report_kind", ("accuracy", "tuning"), {"properties": {
        "source_kind": _js("enum:replay,simulation"), "truth_sha256": _js("sha64"),
        "realism_record_path": _js("str+"), "realism_sha256": _js("sha64"), "metrics": _ACC_M}}),
    _if_val("report_kind", "test", {"properties": {
        "source_kind": _js("enum:replay,simulation"), "realism_record_path": {"type": "null"},
        "realism_sha256": {"type": "null"}, "metrics": _ACC_M}}),
    _if_val("report_kind", "agreement", {"properties": {
        "source_kind": {"const": "real"}, "realism_record_path": {"type": "null"},
        "realism_sha256": {"type": "null"}, "metrics": _AGR_M}}),
])
_SIM_REQ = _if(
    {"required": ["source"], "properties": {"source": {"const": "simulation"}}},
    {"required": ["averaging", "terms"], "properties": {
        "averaging": _js("avg"), "terms": {**_js("list[str+]"), "minItems": 2,
                                           "allOf": [{"contains": {"const": "drag"}},
                                                     {"contains": {"const": "thermal"}}]},
    }},
)
_CLS_ARR = lambda d="": {"size_class": _as(("N",), "int", "", f"Size-class idx{d}"),
                         "mass_kg": _as(("N",), "float", "kg", f"Particle mass{d}")}
_CLS_INV = lambda n, u=False: [{"name": f"{n}_size_class_mass", "fields": ["size_class", "mass_kg"],
    "rule": ("size_class >= 0 iff finite mass_kg > 0; size_class == -1 iff NaN mass_kg; < -1 refused." if u
             else "All size_class >= 0 and all mass_kg finite > 0."),
    "check": (lambda d, m: _inv_class_mass(d, m, True)) if u else _inv_class_mass}]
_SIM_ARR = {
    "avg_valid": _as(("K", "N"), "bool", "", "Averaging mask", when={"source": "simulation"}),
    "a_avg": _as(("K", "N", 3), "float", "m/s^2", "Interval-avg accel", when={"source": "simulation"}),
    "f_total": _as(("K", "N", 3), "float", "N", "Total interval force", when={"source": "simulation"}),
    "f_{term}": _as(("K", "N", 3), "float", "N", "Per-term force", pattern="f_{term}",
                    when={"source": "simulation"}),
}

FORMATS: dict[str, dict[str, Any]] = {
    "setup": {
        "kind": "toml", "title": "`setup.toml` (`setups/template.toml`)", "fields": SETUP_FIELDS,
        "schema_builder": build_setup_schema,
        "invariants": [{
            "name": "setup_background_and_slice_bounds",
            "fields": ["optics.background_by_slice_counts", "sweep.forward_slice_indices",
                       "sweep.turn_slice_indices", "sweep.lit_slice_indices"],
            "rule": "When frames_per_sweep is set: populated background_by_slice_counts length equals "
                    "frames_per_sweep; slice indices in 0..frames_per_sweep-1; forward/turn disjoint "
                    "(empty turn_slice_indices permitted).",
            "check": _inv_setup_slices,
        }, {
            "name": "setup_grey_level_map", "fields": [f"camera.{k}" for k in GREY_MAP_KEYS],
            "rule": "Grey-map fields all absent (legacy), all empty, or valid equal codes/counts (in 0..S, "
                    "sum>0 unless count source='given') with empty (linear/fallback) or equal len>=2 levels.",
            "check": _inv_setup_grey_map,
        }, {"name": "setup_size_classes",
            "fields": ["particles.size_classes", "particles.count", *EPSTEIN_KEYS],
            "rule": "Non-empty size_classes sum to particles.count; class 0 has charge_factor=1.0 and "
                    "relative_brightness=1.0; computed numeric drag requires all EPSTEIN_KEYS.",
            "check": _inv_setup_size_classes}, {
            "name": "setup_optional_fields", "fields": sorted(OPTIONAL_SETUP_KEYS),
            "rule": "Spot width law (spot_sigma_focus_px, spot_defocus_px_per_sl, spot_focus_sl) all set or all "
                    "absent/empty; spot_sigma_sweep_sd_px and spot_sigma_focus_y_px only with the law; sheet_fwhm_up_mm and "
                    "sheet_fwhm_down_mm both set or both absent/empty; particles.class_depth_sd_mm, "
                    "class_height_sd_mm and class_rms_radius_mm, and optics.brightness_crossing_sd, when set, hold one "
                    "value per size class; optics.pixel_crosstalk, when set, holds four shares (+x, -x, +y, -y) summing below 1; "
                    "optics.spot_skew_px, when set and not all zero, holds four numbers and needs the spot width law; "
                    "optics.spot_skew_above_focus, when set, is a number >= 0; "
                    "optics.sheet_exponents, when set, holds two exponents in [0.5, 8] and needs the split sheet; "
                    "optics.spot_x_exponent, when set, holds [beta_far, d_far, beta_near, d_near] with exponents in [2, 10] and "
                    "d_far > d_near; unless both exponents are 2 it needs the spot width law and no x skew; "
                    "data.source_archive_sha256 absent or empty means a setup pinned without its "
                    "archive; camera.response_params absent or empty keeps legacy rendering and exposure_crlb; "
                    "optics.sheet_params absent keeps legacy rendering, depth.py, and setup_digest; empty keeps legacy rendering and depth.py; populated overrides "
                    "renderer and depth.py exposure-fit light-sheet keys (taking precedence over depth.symmetric_sheet; requires >= 2 unsaturated observations; spot grouping still uses optics.sheet_fwhm_mm; verification covers upward sawtooth scans only) while leaving exposure_crlb unchanged.",
            "check": _inv_setup_optional_fields}],
    },
    "tracker": {
        "kind": "toml", "title": "`<name>.tracker.toml` (`setups/template.tracker.toml`)",
        "fields": TRACKER_FIELDS, "schema_builder": build_tracker_schema, "invariants": [],
    },
    "manifest": {
        "kind": "json", "title": "`manifest.json`",
        "note": "Adding a third container format requires adding one `source.kind` branch in `FORMATS`.",
        "json_schema": _obj({
            "schema_version": "str+", "dataset_id": "str+", "n_frames": "int+", "warnings": "list[str]",
            "source": _obj({
                "path": "str+", "kind": "enum:zip_tiff,zip_sweep_npz",
                "files": {"type": "array", "items": _FILE_ENT, "minItems": 1},
                "member_pattern": "str+", "member_start_index": "int0",
                "sweep_pattern": "str+", "slices_per_file": "int+", "clip_of": _CLIP_OF,
            }, req=["path", "kind", "files"], all_of=[
                _if_val("kind", "zip_tiff", {"required": ["member_pattern", "member_start_index"]}),
                _if_val("kind", "zip_sweep_npz", {"required": ["sweep_pattern", "slices_per_file"]}),
            ]),
            "image": _obj({"width_px": ("int+", "", "px"), "height_px": ("int+", "", "px"),
                           "bit_depth": ("int+", "", "bits"), "dtype": "str+"}),
            "timing": _obj({
                "time_unit": "enum:s", "epoch": "enum:exposure_midpoint",
                "raw_timestamp_meaning": "enum:exposure_start,exposure_midpoint,exposure_end,unconfirmed",
                "midpoint_offset_s": ("num", "", "s"), "midpoint_offset_source": "enum:known,estimated",
                "time_origin_utc": "str+", "t0_s": ("num", "", "s"), "dt_s": ("num+", "", "s"),
                "frame_rate_hz": ("num+", "Unrounded rate", "Hz"), "exposure_s": ("num+", "", "s"),
                "time_source": "enum:camera_metadata,run_sheet,nominal_header,synthetic",
                "frame_times_npy": ("null:str+", "Optional 1D float64 sidecar"),
            }, req=["time_unit", "epoch", "raw_timestamp_meaning", "midpoint_offset_s",
                    "midpoint_offset_source", "time_origin_utc", "t0_s", "dt_s",
                    "frame_rate_hz", "exposure_s", "time_source"], all_of=[
                _if_val("raw_timestamp_meaning", "exposure_midpoint",
                        {"properties": {"midpoint_offset_s": {"const": 0}}}),
                _if_val("raw_timestamp_meaning", "unconfirmed",
                        {"properties": {"midpoint_offset_source": {"const": "estimated"}}}),
            ]),
        }),
        "invariants": [],
    },
    "source_facts": {
        "kind": "json", "title": "`source_facts.json`",
        "json_schema": _obj({
            "source_archive": "str+", "source_archive_sha256": "sha64", "source_run_sheet": "str+",
            "source_run_sheet_sha256": "sha64", "clip_zip_name": "str+",
            "clip_zip_bytes": ("int+", "", "B"), "clip_zip_sha256": "sha64", "frame_range": "pair0",
            "n_frames": "int+", "image_count": "int+", "width_px": ("int+", "", "px"),
            "height_px": ("int+", "", "px"), "bit_depth": ("int+", "", "bits"), "time_origin_utc": "str+",
            "exposure_us": ("num+", "", "us"), "dt_min_us": ("num+", "", "us"),
            "dt_median_us": ("num+", "", "us"), "dt_max_us": ("num+", "", "us"),
            "dt_mean_us": ("num+", "", "us"), "frame_rate_hz_unrounded": ("num+", "", "Hz"),
            "dt_s_mean": ("num+", "", "s"), "frame_times_sha256": "sha64", "run_sheet_values": "dict+",
        }),
        "invariants": [],
    },
    "render_meta": {
        "kind": "json", "title": "`meta.json` (rendered bundle metadata)",
        "json_schema": _obj({
            "camera": "dict", "origin": ("vec3", "", "m"), "n_frames": "int+",
            "dt_frame": ("num+", "", "s"), "render_seed": ("null:int", "null if frozen"),
            "seed_sha256": "sha64", "release_tier": "enum:dev,frozen", "units": "units",
            "slice_dt_s": ("num0", "", "s"), "sweep_pattern": "enum:sawtooth,triangle",
            "sweep_direction": f"enum:{_SWEEP_DIRS}", "turn_slice_indices": "list[int0]",
            "expected_reference_kind": (
                "enum:lab_run,declared_setup,declared_setup_with_spot_ref",
                "Optional pinned realism reference kind (required by score --realism)",
            ),
            "expected_real_archive_sha256": (
                "null:sha64",
                "Expected real archive sha256 (lab_run/spot_ref) or null (declared_setup)",
            ),
        }, req=[
            "camera", "origin", "n_frames", "dt_frame", "render_seed", "seed_sha256",
            "release_tier", "units", "slice_dt_s", "sweep_pattern", "sweep_direction",
            "turn_slice_indices",
        ], all_of=[
            _if_val("release_tier", "frozen", {"properties": {"render_seed": {"type": "null"}}}),
            _if({"required": ["expected_reference_kind"]},
                {"required": ["expected_real_archive_sha256"]}),
            _if({"required": ["expected_real_archive_sha256"]},
                {"required": ["expected_reference_kind"]}),
            _if_val("expected_reference_kind", ("lab_run", "declared_setup_with_spot_ref"),
                    {"properties": {"expected_real_archive_sha256": _js("sha64")}}),
            _if_val("expected_reference_kind", "declared_setup",
                    {"properties": {"expected_real_archive_sha256": {"type": "null"}}}),
        ]),
        "invariants": [],
    },
    "realism": {
        "kind": "json", "title": "`realism.json`",
        "json_schema": _obj({
            "schema_version": "str+", "dataset_id": "str+", "manifest_sha256": "sha64",
            "setup_sha256": "sha64", "dataset_sha256": "sha64", "truth_sha256": "sha64",
            "source_kind": "enum:replay,simulation",
            "reference_kind": "enum:lab_run,declared_setup,declared_setup_with_spot_ref",
            "setup_path": "str+", "reference_description": "str+", "label": "str", "passed": "bool",
            "checks": _obj({c: {"type": "array", "items": _MEAS} for c in REALISM_CATEGORIES}),
            "created_utc": "str+", "code_revision": "str+",
            "truth_path": ("str+", "Optional local truth path"),
            "visual_review": _VIS_REV,
        }, req=["schema_version", "dataset_id", "manifest_sha256", "setup_sha256", "dataset_sha256",
                "truth_sha256", "source_kind", "reference_kind", "setup_path", "reference_description",
                "label", "passed", "checks", "created_utc", "code_revision"]),
        "invariants": [{
            "name": "realism_visual_review_gate",
            "fields": ["reference_kind", "passed", "visual_review"],
            "rule": "lab_run with passed=true requires visual_review passed=true and open_differences=[].",
            "check": _inv_realism_visual_review,
        }],
    },
    "score": {
        "kind": "json", "title": "`score.json`",
        "json_schema": {"type": "object", "allOf": [
            _if({"required": ["status"]}, _SCORE_REF),
            _if({"not": {"required": ["status"]}}, _SCORE_OK),
        ]},
        "invariants": [{
            "name": "score_unavailable_metrics_match_nulls",
            "fields": ["unavailable_metrics", "metrics", "track_stats"],
            "rule": "Non-refused unavailable_metrics keys equal null keys in metrics/track_stats.",
            "check": _inv_score_unavail,
        }],
    },
    "spots": {
        "kind": "npz", "title": "`spots.npz`", "meta_key": "meta_json",
        "meta_schema": _obj({**_CMN, "n_frames": "int+"}),
        "arrays": {
            "frame": _as(("M",), "int", "", "Raw frame idx"),
            "t_s": _as(("M",), "float", "s", "Midpoint time"),
            "x_px": _as(("M",), "float", "px", "x centroid"),
            "y_px": _as(("M",), "float", "px", "y centroid"),
            "brightness": _as(("M",), "real", "counts", "Spot mass"),
            "peak": _as(("M",), "real", "counts", "Peak count (int or float)"),
            "size_px": _as(("M",), "float", "px", "Spot radius, finite >= 0; NaN = width not measured "
                           "(saturated, split from a close pair, or fit fallback): use optics.spot_sigma_px"),
            "saturated": _as(("M",), "bool", "", "Clipped"),
        },
        "invariants": [],
    },
    "positions": {
        "kind": "npz", "title": "`positions.npz`", "meta_key": "meta_json", "meta_schema": _obj(_SPT),
        "arrays": {
            "sweep": _as(("M",), "int", "", "Sweep idx"), "t_s": _as(("M",), "float", "s", "Time"),
            "x_px": _as(("M",), "float", "px", "x centroid"),
            "y_px": _as(("M",), "float", "px", "y centroid"),
            "z_sl": _as(("M",), "float", "sl", "Depth slice (NaN planar)"),
            "brightness": _as(("M",), "real", "counts", "Brightness"),
            "n_slices": _as(("M",), "int", "", "Lit slices"),
        },
        "invariants": [{"name": "positions_planar_z_nan", "fields": ["z_sl", "planar_only"],
                        "rule": "When planar_only is true, all z_sl are NaN.", "check": _inv_planar_z}],
    },
    "tracks": {
        "kind": "npz", "title": "`tracks.npz`", "meta_key": "meta_json", "meta_schema": _obj(
            {**_SPT, "brightness_weight": ("num+", "link.brightness_weight, present only when the term was on"),
             "axis_scales_m": ("vec23+", "link.axis_scales_m, present only when per-axis scaling was on", "m"),
             "stitch_max_gap_sweeps": ("int0", "link.stitch_max_gap_sweeps, present only when short-gap stitching was on", "sweeps"),
             "second_search_filled": ("int0", "Missed sweeps that link.second_search_odds filled, present only when it was on", "sweeps"),
             "setup_sha256": ("sha64", "SHA-256 of the setup file at link time (written by link)")},
            req=list(_SPT)),
        "arrays": {
            "frame": _as(("M",), "int", "", "Sweep idx"), "t_s": _as(("M",), "float", "s", "Time"),
            "x_px": _as(("M",), "float", "px", "x centroid"),
            "y_px": _as(("M",), "float", "px", "y centroid"),
            "z_sl": _as(("M",), "float", "sl", "Depth slice (NaN planar)"),
            "track_id": _as(("M",), "int", "", "Track ID (-1 spurious)"),
            "brightness": _as(("M",), "real", "counts", "Brightness"),
        },
        "invariants": [{"name": "tracks_planar_z_nan", "fields": ["z_sl", "planar_only"],
                        "rule": "When planar_only is true, all z_sl are NaN.", "check": _inv_planar_z}],
    },
    "kinematics": {
        "kind": "npz", "title": "`kinematics.npz`", "meta_key": "meta_json",
        "meta_schema": _obj({**_CMN, "averaging": "avg", "dt_s": ("num+", "", "s"), "planar_only": "bool"}),
        "arrays": {
            "t_s": _as(("K",), "float", "s", "Time grid"), "track_ids": _as(("N",), "int", "", "Track IDs"),
            "valid": _as(("K", "N"), "bool", "", "Valid mask"),
            "x": _as(("K", "N", 3), "float", "m", "Position"),
            "v": _as(("K", "N", 3), "float", "m/s", "Velocity"),
            "a": _as(("K", "N", 3), "float", "m/s^2", "Acceleration"),
        },
        "invariants": [{"name": "kinematics_planar_valid_xy_z_nan",
                        "fields": ["x", "v", "a", "valid", "planar_only"],
                        "rule": "When planar_only is true, valid x/v/a entries have finite XY and NaN Z.",
                        "check": _inv_planar_kin}],
    },
    "forces": {
        "kind": "npz", "title": "`forces.npz`", "meta_key": "fit_json",
        "meta_schema": _obj({
            **_CMN, "status": "enum:ok,unavailable", "unavailable_reason": "str",
            "terms": "list[nodrag]", "coefficients": "dict", "term_se": "dict", "unresolved_terms": "dict",
            "rms_residual_n": ("null:num0", "", "N"), "unexplained_fraction": "null:num0",
            "averaging": "avg", "planar_only": "bool",
        }, all_of=[_if_val("status", "unavailable", {"properties": {
            "unavailable_reason": _js("str+"), "terms": {"type": "array", "maxItems": 0}}})]),
        "arrays": {
            "t_s": _as(("K",), "float", "s", "Time grid"), "track_ids": _as(("N",), "int", "", "Track IDs"),
            **_CLS_ARR(" (-1/NaN unassigned)"), "valid": _as(("K", "N"), "bool", "", "Valid mask"),
            "f_drag": _as(("K", "N", 3), "float", "N", "Gas drag", unit_key="f", when={"status": "ok"}),
            "f_total": _as(("K", "N", 3), "float", "N", "Total force", unit_key="f", when={"status": "ok"}),
            "f_residual": _as(("K", "N", 3), "float", "N", "Residual", unit_key="f", when={"status": "ok"}),
            "f_{term}": _as(("K", "N", 3), "float", "N", "Per-term force", unit_key="f",
                            pattern="f_{term}", when={"status": "ok"}),
            "rem_r_m": _as(("R",), "float", "m", "Remainder r", unit_key="r", when={"status": "ok"}),
            "rem_f_n": _as(("R",), "float", "N", "Remainder f", unit_key="f", when={"status": "ok"}),
            "rem_se_n": _as(("R",), "float", "N", "Remainder SE", unit_key="f", when={"status": "ok"}),
            "pair_r_m": _as(("P",), "float", "m", "Pair r", unit_key="r",
                            when={"status": "ok", "term": "pair"}),
            "pair_f_n": _as(("P",), "float", "N", "Pair f", unit_key="f",
                            when={"status": "ok", "term": "pair"}),
            "pair_se_n": _as(("P",), "float", "N", "Pair SE", unit_key="f",
                             when={"status": "ok", "term": "pair"}),
        },
        "invariants": [{
            "name": "forces_term_se_or_unresolved", "fields": ["terms", "term_se", "unresolved_terms"],
            "rule": "When status=='ok', each fitted term has numeric term_se or non-empty unresolved_terms.",
            "check": _inv_forces_se,
        }, *_CLS_INV("forces", True)],
    },
    "truth_traj": {
        "kind": "npz", "title": "`truth_traj.npz`", "meta_key": "meta_json",
        "meta_schema": _obj({"source": "enum:simulation,replay", "seed": "null:int",
                             "dt_s": ("num+", "", "s"), "averaging": "avg",
                             "terms": "list[str+]", "units": "units"}, all_of=[_SIM_REQ]),
        "arrays": {
            "t": _as(("K",), "float", "s", "Times"), "ids": _as(("N",), "int", "", "IDs"), **_CLS_ARR(),
            "x": _as(("K", "N", 3), "float", "m", "Position"), "v": _as(("K", "N", 3), "float", "m/s", "Vel"),
            "a": _as(("K", "N", 3), "float", "m/s^2", "Accel"), **_SIM_ARR,
        },
        "invariants": _CLS_INV("truth_traj"),
    },
    "render_output": {
        "kind": "render_output", "title": "`render_output` (`<bundle>/` + `<bundle>_truth.npz`)",
        "meta_key": "meta_json",
        "meta_schema": _obj({"manifest_sha256": "sha64", "visibility_rule": "str+", "units": "units",
                             "source": "enum:simulation,replay", "averaging": "avg", "terms": "list[str+]"},
                            req=["manifest_sha256", "visibility_rule", "units"], all_of=[_SIM_REQ]),
        "archive_arrays": {
            "img": _as(("slices_per_file", "height_px", "width_px"), "manifest_dtype", "counts",
                       "Every frames.zip sweep NPZ img matching manifest shape and dtype",
                       unit_implicit=True),
        },
        "arrays": {
            "t": _as(("K",), "float", "s", "Sweep times"), "ids": _as(("N",), "int", "", "Particle IDs"),
            **_CLS_ARR(), "xyz": _as(("K", "N", 3), "float", "m", "Lab positions"),
            "pix": _as(("K", "N", 3), "float", "px", "Image coords (x, y in px; z in sl)"),
            "in_view": _as(("K", "N"), "bool", "", "In-view mask"),
            "brightness": _as(("N",), "real", "counts", "Nominal brightness"),
            "v": _as(("K", "N", 3), "float", "m/s", "Velocity"),
            "a": _as(("K", "N", 3), "float", "m/s^2", "Accel"),
            "exp_raw_frame": _as(("M_exp",), "int", "", "Exposure frame idx"),
            "exp_truth_id": _as(("M_exp",), "int", "", "Exposure particle ID"),
            "exp_x_px": _as(("M_exp",), "float", "px", "Exposure x"),
            "exp_y_px": _as(("M_exp",), "float", "px", "Exposure y"),
            "exp_intensity": _as(("M_exp",), "real", "counts", "Exposure intensity"),
            "exp_peak": _as(("M_exp",), "float", "counts",
                            "Expected noiseless on-sensor pixel peak above bg (>= 1)"),
            "exp_crlb_x_px": _as(("M_exp",), "float", "px", "Cramer-Rao bound on x centre (3x3 Fisher)"),
            "exp_crlb_y_px": _as(("M_exp",), "float", "px", "Cramer-Rao bound on y centre (3x3 Fisher)"),
            "exp_scored": _as(("M_exp",), "bool", "",
                              "Scored flag: max(crlb_x, crlb_y) <= scored_crlb_max_px"),
            "t_lit": _as(("K", "N"), "float", "s", "Lit time", when={"slice_dt_s_gt": 0}),
            "pix_at_lit": _as(("K", "N", 3), "float", "px", "Coords at t_lit (x, y in px; z in sl)",
                              when={"slice_dt_s_gt": 0}),
            **_SIM_ARR,
        },
        "invariants": _CLS_INV("render_output"),
    },
    "reference_tracks": {
        "kind": "csv", "title": "`reference_tracks.csv`", "min_rows": 1,
        "columns": [
            _col("frame", "int0", False, "—", "Sweep/frame idx"),
            _col("particle", "int0", False, "—", "Track ID"),
            _col("x", "num", False, "setup", "x coord"), _col("y", "num", False, "setup", "y coord"),
            _col("z", "num_or_nan", False, "setup", "z coord (nan ok planar)"),
            _col("brightness", "num", False, "counts", "Spot brightness"),
        ],
        "invariants": [],
    },
    "differences": {
        "kind": "csv", "title": "`differences.csv`", "min_rows": 0,
        "header_comment_pattern": r"^# manifest_sha256=[0-9a-f]{64}$",
        "columns": [
            _col("sweep", "int0", False, "—", "Source sweep"),
            _col("dest_sweep", "int0", True, "—", "Dest sweep"),
            _col("t_s", "num", False, "s", "Sweep time"), _col("tool_track_id", "str+", True, "—", "Tool ID"),
            _col("ref_track_id", "str+", True, "—", "Ref ID"),
            _col("next_tool_track_id", "str+", True, "—", "Dest tool ID"),
            _col("next_ref_track_id", "str+", True, "—", "Dest ref ID"),
            _col("dx_m", "num", True, "m", "x residual"), _col("dy_m", "num", True, "m", "y residual"),
            _col("dz_m", "num_or_nan", True, "m", "z residual ('' or nan planar)"),
            _col("kind", "enum:" + ",".join(DIFF_KINDS), False, "—", "Disagreement kind"),
        ],
        "invariants": [{
            "name": "differences_row_kind_ids",
            "fields": ["dest_sweep", "tool_track_id", "ref_track_id",
                       "next_tool_track_id", "next_ref_track_id", "kind"],
            "rule": "position needs tool & ref ID; missing_ref needs ref ID; extra_tool needs tool ID; "
                    "link_mismatch/swap need dest_sweep + tool & ref IDs.",
            "check": _inv_diff_ids,
        }],
    },
}


def assert_supported_schema(schema: dict[str, Any], where: str = "") -> None:
    """Fail fast if a schema node uses a JSON Schema keyword outside SUPPORTED_JSON_SCHEMA_KEYS."""
    unknown = set(schema) - SUPPORTED_JSON_SCHEMA_KEYS
    if unknown:
        raise ValueError(f"{where or 'schema'} uses unsupported JSON Schema keys: {sorted(unknown)}")
    for pk, sub in schema.get("properties", {}).items():
        assert_supported_schema(sub, f"{where}.{pk}" if where else pk)
    for k in ("items", "contains", "if", "then", "not"):
        if isinstance(schema.get(k), dict):
            assert_supported_schema(schema[k], f"{where}.{k}")
    if isinstance(schema.get("additionalProperties"), dict):
        assert_supported_schema(schema["additionalProperties"], f"{where}.additionalProperties")
    for k in ("allOf", "anyOf"):
        for idx, sub in enumerate(schema.get(k, ())):
            assert_supported_schema(sub, f"{where}.{k}[{idx}]")
