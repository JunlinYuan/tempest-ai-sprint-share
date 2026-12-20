"""Frozen inter-module shape validator, setup loaders, and shared pure helpers."""

from __future__ import annotations

import csv, functools, hashlib, json, math, os, re, tomllib, zipfile
from pathlib import Path
from typing import Any, Iterable, Sequence
import numpy as np
from jsonschema import Draft202012Validator, ValidationError, validators
from jsonschema.exceptions import best_match

from tempest_track.schemas import (
    ACCURACY_METRICS, AGREEMENT_METRICS, CALIBRATED_REQUIRED, CONTRACTS, DIFF_HEADER,
    DIFF_KINDS, EPSTEIN_KEYS, FORMATS, OPTIONAL_SETUP_KEYS, PLANAR_OPTIONAL, PROVENANCE_LABELS, REALISM_CATEGORIES,
    RUN_SHEET_REQUIRED, SETUP_FIELDS, SIMULATE_REQUIRED, SUPPORTED_ARRAY_KEYS,
    SUPPORTED_COLUMN_KEYS, TRACK_STATS_KEYS, TRACKER_FIELDS, VALID_SWEEP_DIRECTIONS,
    build_setup_schema, build_tracker_schema,
)

SCHEMAS = FORMATS

__all__ = [
    "ACCURACY_METRICS", "AGREEMENT_METRICS", "CALIBRATED_REQUIRED", "CONTRACTS", "DIFF_HEADER",
    "DIFF_KINDS", "EPSTEIN_KEYS", "FORMATS", "OPTIONAL_SETUP_KEYS", "PLANAR_OPTIONAL", "PROVENANCE_LABELS",
    "REALISM_CATEGORIES", "RUN_SHEET_REQUIRED", "SCHEMAS", "SETUP_FIELDS", "SIMULATE_REQUIRED",
    "TRACK_STATS_KEYS", "TRACKER_FIELDS", "VALID_SWEEP_DIRECTIONS", "apply_grey_map", "dataset_digest",
    "file_sha256", "grey_map_local_step", "invert_grey_map", "load_setup", "load_tracker_settings",
    "manifest_identity", "map_raw_frame", "pixels_to_meters", "rebase_manifest_path", "resolve_data_path",
    "resolve_local_path", "resolve_size_classes", "setup_digest", "tracker_settings_path", "validate_format",
]


def _is_finite_number(_checker: Any, instance: Any) -> bool:
    return Draft202012Validator.TYPE_CHECKER.is_type(instance, "number") and math.isfinite(instance)


_VALIDATOR_CLS = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("number", _is_finite_number),
)


def _chk(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _load_json(path: Path) -> Any:
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"{path.name}: non-finite JSON constant {tok!r}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_const)


def _path_str(parts: Iterable[Any]) -> str:
    out = ""
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out


def _pick_error(err: ValidationError) -> ValidationError:
    while err.validator == "anyOf" and err.context:
        inst = err.instance
        if isinstance(inst, list):
            deeper = [e for e in err.context if list(e.path)]
            if deeper:
                err = deeper[0]
                continue
        if isinstance(inst, dict):
            deeper = [e for e in err.context if list(e.path) or e.validator != "type"]
            if deeper:
                err = deeper[0]
                continue
        if isinstance(inst, (int, float)) and not isinstance(inst, bool):
            non_type = [e for e in err.context if e.validator != "type"]
            if non_type:
                err = non_type[0]
                continue
        err = best_match(err.context) or err.context[0]
    return err


def _format_error(err: ValidationError, label: str) -> str:
    e = _pick_error(err)
    path = _path_str(e.absolute_path)
    if e.validator == "required":
        m = re.search(r"'([^']+)' is a required property", e.message)
        if m:
            path = f"{path}.{m.group(1)}" if path else m.group(1)
    elif e.validator == "additionalProperties":
        extras = re.findall(r"'([^']+)'", e.message)
        if extras:
            path = f"{path}.{extras[0]}" if path else extras[0]
    full = f"{label}.{path}" if path else label
    return f"{full}: {e.message}"


@functools.lru_cache(maxsize=64)
def _cached_validator(schema_json: str) -> Any:
    return _VALIDATOR_CLS(json.loads(schema_json))


def _validate_schema(obj: Any, schema: dict[str, Any], label: str) -> None:
    validator = _cached_validator(json.dumps(schema, sort_keys=True))
    errs = list(validator.iter_errors(obj))
    if errs:
        raise ValueError(_format_error(best_match(errs) or errs[0], label))


def _when_active(when: dict[str, Any] | None, meta: dict[str, Any], rmeta: dict[str, Any] | None) -> bool:
    if not when:
        return True
    for k, v in when.items():
        if k == "term":
            if v not in meta.get("terms", ()):
                return False
        elif k == "slice_dt_s_gt":
            if rmeta is None or not (float(rmeta.get("slice_dt_s", 0.0)) > float(v)):
                return False
        elif meta.get(k) != v:
            return False
    return True


def _validate_arrays(
    d: Any, arrays: dict[str, dict[str, Any]], meta: dict[str, Any], label: str, *,
    rmeta: dict[str, Any] | None = None, init_dims: dict[str, int] | None = None,
    manifest_dtype: np.dtype[Any] | None = None,
) -> dict[str, int]:
    dims = dict(init_dims or {})
    dim_src = {k: "manifest" for k in dims}
    units = meta.get("units", {})
    for key, aspec in arrays.items():
        unknown = set(aspec) - SUPPORTED_ARRAY_KEYS
        _chk(not unknown, f"{label} array {key!r} unsupported spec keys {sorted(unknown)}")
        if not _when_active(aspec.get("when"), meta, rmeta):
            continue
        pat = aspec.get("pattern")
        names = [pat.format(term=t) for t in meta.get("terms", ())] if pat else [key]
        for nm in names:
            _chk(nm in d, f"{label} missing array {nm!r}")
            arr = d[nm]
            _chk(isinstance(arr, np.ndarray), f"{label} {nm!r} must be an ndarray, got {type(arr).__name__}")
            shape_spec = aspec["shape"]
            _chk(arr.ndim == len(shape_spec), f"{label} {nm!r} rank {arr.ndim} != {len(shape_spec)}")
            for ax, sym in enumerate(shape_spec):
                if isinstance(sym, int):
                    _chk(int(arr.shape[ax]) == sym, f"{label} {nm!r} axis {ax} != {sym}")
                elif sym in dims:
                    _chk(int(arr.shape[ax]) == dims[sym],
                         f"{label} {nm!r} dim {sym} ({arr.shape[ax]}) != {dim_src[sym]!r} ({dims[sym]})")
                else:
                    dims[sym], dim_src[sym] = int(arr.shape[ax]), nm
            dt = aspec["dtype"]
            if dt == "float":
                _chk(np.issubdtype(arr.dtype, np.floating), f"{label} {nm!r} must be floating")
            elif dt == "real":
                ok = np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
                _chk(ok, f"{label} {nm!r} must be numeric")
            elif dt == "int":
                _chk(np.issubdtype(arr.dtype, np.integer), f"{label} {nm!r} must be int")
            elif dt == "bool":
                _chk(arr.dtype == np.bool_, f"{label} {nm!r} must be bool")
            elif dt == "manifest_dtype":
                _chk(manifest_dtype is not None, f"{label} {nm!r} missing manifest_dtype")
                is_num = np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
                _chk(is_num and arr.dtype == manifest_dtype,
                     f"{label} {nm!r} dtype {arr.dtype} != manifest {manifest_dtype}")
            else:
                raise ValueError(f"{label} {nm!r} unknown dtype tag {dt!r}")
            unit = aspec.get("unit")
            if unit is not None and not aspec.get("unit_implicit"):
                ukey = aspec.get("unit_key", nm)
                _chk(units.get(ukey) == unit,
                     f"{label} unit for {ukey!r} must be {unit!r}, got {units.get(ukey)!r}")
    return dims


def tracker_settings_path(setup_path: Path) -> Path:
    return Path(setup_path).with_suffix(".tracker.toml")


def resolve_local_path(rel_path: str | Path, owner_path: Path) -> Path:
    p = Path(rel_path)
    return p if p.is_absolute() else Path(owner_path).parent / p


def rebase_manifest_path(manifest_path: str | Path, base_dir: str | Path, out_file: str | Path) -> str:
    """The manifest_path to store in out_file: a relative path is relative to the file that holds it.
    A relative manifest_path is read against base_dir (the folder of the stage file it came from, or the
    working folder when it was typed); an absolute one is kept. The manifest's own name is kept unresolved."""
    p = Path(manifest_path)
    if p.is_absolute(): return str(manifest_path)
    rel = os.path.relpath((Path(base_dir) / p).parent.resolve(), Path(out_file).parent.resolve())
    return (Path(rel) / p.name).as_posix()


def resolve_data_path(raw_path: str | Path, repo_root: Path | None = None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    env_dir = os.environ.get("TEMPEST_DATA_DIR")
    return Path(env_dir) / p if (env_dir and (Path(env_dir) / p).exists()) else (repo_root or Path.cwd()) / p


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def manifest_identity(manifest: dict[str, Any], manifest_path: Path | None = None) -> str:
    src, tim = manifest["source"], manifest["timing"]
    sidecar, sidecar_sha = tim.get("frame_times_npy"), None
    if sidecar:
        _chk(manifest_path is not None, "manifest_path required when frame_times_npy is set")
        sidecar_sha = file_sha256(resolve_local_path(sidecar, Path(manifest_path)))  # type: ignore[arg-type]
    sel = ({"member_pattern": src["member_pattern"], "member_start_index": src["member_start_index"]}
           if src["kind"] == "zip_tiff"
           else {"sweep_pattern": src["sweep_pattern"], "slices_per_file": src["slices_per_file"]})
    payload = {"kind": src["kind"], "selector": sel, "image": manifest["image"], "timing": tim,
               "files": sorted((f["path"], f["sha256"]) for f in src["files"]),
               "n_frames": manifest["n_frames"], "frame_times_sha256": sidecar_sha}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def setup_digest(setup_path: Path) -> str:
    pub = {k: v for k, v in tomllib.loads(Path(setup_path).read_text(encoding="utf-8")).items()
           if k != "simulation"}
    return hashlib.sha256(json.dumps(pub, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dataset_digest(manifest_sha256: str, setup_sha256: str) -> str:
    return hashlib.sha256(f"{manifest_sha256}:{setup_sha256}".encode()).hexdigest()


def resolve_size_classes(vals: dict[str, Any], *, require_drag: bool = True) -> dict[str, Any]:
    """Expand particles.density_kg_m3 and particles.size_classes to class and particle arrays."""
    p = vals["particles"]
    rho, cls = p.get("density_kg_m3"), p.get("size_classes")
    _chk(rho is not None and not isinstance(rho, bool) and math.isfinite(float(rho)) and float(rho) > 0.0,
         "particles.density_kg_m3 must be finite > 0")
    _chk(isinstance(cls, list) and len(cls) >= 1, "particles.size_classes must be non-empty")
    c_diam = np.array([float(c["diameter_um"]) for c in cls], dtype=np.float64)
    c_cnt = np.array([int(c["count"]) for c in cls], dtype=np.int64)
    c_mass = float(rho) * (math.pi / 6.0) * (c_diam * 1e-6) ** 3
    if require_drag:
        _chk(all(c.get("drag_coeff_s_inv") not in ("", None) for c in cls), "size_classes drag required")
    c_drag = np.array([math.nan if c.get("drag_coeff_s_inv") in ("", None)
                       else float(c["drag_coeff_s_inv"]) for c in cls], dtype=np.float64)
    c_q = np.array([float(c["charge_factor"]) for c in cls], dtype=np.float64)
    c_b = np.array([float(c["relative_brightness"]) for c in cls], dtype=np.float64)
    idx = np.repeat(np.arange(len(cls), dtype=np.int64), c_cnt)
    return {
        "class_diameter_um": c_diam, "class_count": c_cnt, "class_mass_kg": c_mass,
        "class_drag_coeff_s_inv": c_drag, "class_charge_factor": c_q, "class_relative_brightness": c_b,
        "size_class": idx, "mass_kg": c_mass[idx], "drag_coeff_s_inv": c_drag[idx],
        "charge_factor": c_q[idx], "relative_brightness": c_b[idx],
    }


def pixels_to_meters(
    x_px: np.ndarray, y_px: np.ndarray, z_sl: np.ndarray, meta: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ox, oy, oz = meta["origin_m"]
    sx, sy, sz = meta.get("axis_signs", (1, 1, 1))
    px = meta["pixel_scale_m"]
    px_x, px_y = (float(px[0]), float(px[1])) if isinstance(px, (list, tuple)) else (float(px), float(px))
    dz = meta.get("slice_spacing_m")
    xm = ox + sx * (np.asarray(x_px, dtype=float) + 0.5) * px_x
    ym = oy + sy * (np.asarray(y_px, dtype=float) + 0.5) * px_y
    zm = (np.full_like(xm, np.nan) if (meta.get("planar_only") or dz is None)
          else oz + sz * (np.asarray(z_sl, dtype=float) + 0.5) * float(dz))
    return xm, ym, zm


def map_raw_frame(frame_idx: int, n_frames: int, sweep: dict[str, Any]) -> dict[str, Any]:
    fps, phase = int(sweep["frames_per_sweep"]), int(sweep["phase_offset_frames"])
    pat, direc = sweep["sweep_pattern"], sweep["sweep_direction"]
    _chk(pat in VALID_SWEEP_DIRECTIONS and direc in VALID_SWEEP_DIRECTIONS[pat], "invalid sweep pattern/dir")
    turn = {int(i) for i in sweep.get("turn_slice_indices", ())}
    fwd = [int(i) for i in sweep.get("forward_slice_indices", ())] or [s for s in range(fps) if s not in turn]
    k_adj = frame_idx - phase
    if k_adj < 0 or k_adj >= max(0, (n_frames - phase) // fps) * fps:
        return {"raw_frame": frame_idx, "sweep": None, "slice_idx": None,
                "z_sl": np.nan, "active": False, "reason": "partial_sweep"}
    sweep_idx, slice_idx = divmod(k_adj, fps)
    if slice_idx in turn or slice_idx not in fwd:
        return {"raw_frame": frame_idx, "sweep": sweep_idx, "slice_idx": slice_idx,
                "z_sl": np.nan, "active": False, "reason": "turn"}
    rank = fwd.index(slice_idx)
    asc = (direc in ("up", "sweep-relative") or (direc == "up_first" and sweep_idx % 2 == 0)
           or (direc == "down_first" and sweep_idx % 2 == 1))
    z_sl = np.nan if sweep.get("slice_spacing_mm") in (None, "") else float(
        rank if asc else len(fwd) - 1 - rank
    )
    return {"raw_frame": frame_idx, "sweep": sweep_idx, "slice_idx": slice_idx,
            "z_sl": z_sl, "active": True, "reason": None}


def _validate_grey_map(grey_codes: Sequence[int], grey_linear_levels: Sequence[float],
                       full_scale: float) -> tuple[np.ndarray, np.ndarray, float]:
    _chk(not isinstance(full_scale, bool) and isinstance(full_scale, (int, float, np.number))
         and math.isfinite(float(full_scale)) and float(full_scale) > 0.0, "full_scale must be finite > 0")
    s, rc, rl = float(full_scale), list(grey_codes), list(grey_linear_levels)
    if rc:
        _chk(all(isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in rc), "int codes only")
        codes = np.asarray(rc, dtype=np.int64)
        _chk(bool(codes[0] >= 0 and codes[-1] <= s and np.all(codes[1:] > codes[:-1])), "bad grey_codes")
    if not rl:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), s
    _chk(len(rl) == len(rc) >= 2 and all(not isinstance(v, bool) and isinstance(v, (int, float, np.number))
         for v in rl), "grey_linear_levels must match grey_codes (len >= 2)")
    levels = np.asarray(rl, dtype=np.float64)
    _chk(bool(np.all(np.isfinite(levels)) and levels[0] >= 0.0 and levels[-1] <= s
              and np.all(levels[1:] > levels[:-1])), "bad grey_linear_levels")
    return codes, levels, s


def _grey_bins(levels: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    mids = 0.5 * (levels[:-1] + levels[1:])
    return mids, np.diff(np.concatenate(([0.0], mids, [s])))

def apply_grey_map(linear_img: Any, grey_codes: Sequence[int], grey_linear_levels: Sequence[float],
                   *, full_scale: float, dtype: Any = None) -> np.ndarray:
    codes, levels, s = _validate_grey_map(grey_codes, grey_linear_levels, full_scale)
    dt, x = np.dtype(np.int64 if dtype is None else dtype), np.clip(np.asarray(linear_img, float), 0.0, s)
    if not codes.size:
        return np.asarray(np.maximum(np.ceil(x - 0.5), 0.0) if np.issubdtype(dt, np.integer) else x, dtype=dt)
    return np.asarray(codes[np.searchsorted(_grey_bins(levels, s)[0], x, side="left")], dtype=dt)

def invert_grey_map(code_img: Any, grey_codes: Sequence[int], grey_linear_levels: Sequence[float],
                    *, full_scale: float) -> np.ndarray:
    codes, levels, s = _validate_grey_map(grey_codes, grey_linear_levels, full_scale)
    c = np.clip(np.asarray(code_img, dtype=np.float64), 0.0, s)
    if not codes.size:
        return np.asarray(c, dtype=np.float64)
    lo, hi = ([0.0] if codes[0] > 0 else []), ([s] if codes[-1] < s else [])
    return np.asarray(np.interp(c, np.concatenate((lo, codes.astype(float), hi)),
                                np.concatenate((lo, levels, hi))), dtype=np.float64)

def grey_map_local_step(linear_img: Any, grey_codes: Sequence[int], grey_linear_levels: Sequence[float],
                        *, full_scale: float) -> np.ndarray:
    codes, levels, s = _validate_grey_map(grey_codes, grey_linear_levels, full_scale)
    x = np.clip(np.asarray(linear_img, dtype=np.float64), 0.0, s)
    if not codes.size:
        return np.ones(x.shape, dtype=np.float64)
    mids, widths = _grey_bins(levels, s)
    return np.asarray(widths[np.searchsorted(mids, x, side="left")], dtype=np.float64)


def load_setup(
    path: Path, *, required: Iterable[str] | None = None, allow_empty: bool = False,
    strict_keys: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    schema = FORMATS["setup"]["schema_builder"](
        required=required, allow_empty=allow_empty, strict_keys=strict_keys,
    )
    _validate_schema(raw, schema, "setup")
    for inv in FORMATS["setup"]["invariants"]:
        err = inv["check"](raw)
        _chk(err is None, f"setup: {err}")
    secs = SETUP_FIELDS if (strict_keys or "simulation" in raw) else {
        s: ks for s, ks in SETUP_FIELDS.items() if s != "simulation"
    }
    leg = {"grey_codes": [], "grey_code_counts": [], "grey_linear_levels": [],
           "grey_map_rule": "plain_linear"}
    absent = {f"{s}.{k}" for s, ks in secs.items() for k in ks
              if f"{s}.{k}" in OPTIONAL_SETUP_KEYS and k not in raw[s]}   # optional fields left out: None
    vals = {s: {k: (leg[k] if (s == "camera" and k in leg and k not in raw[s])
                    else None if f"{s}.{k}" in absent
                    else (None if raw[s][k]["value"] == "" else raw[s][k]["value"])) for k in ks}
            for s, ks in secs.items()}
    prov = {f"{s}.{k}": ("estimated" if (s == "camera" and k in leg and k not in raw[s])
                         else "assumed" if f"{s}.{k}" in absent
                         else raw[s][k]["source"]) for s, ks in secs.items() for k in ks}
    return vals, prov


def load_tracker_settings(
    path: Path, *, allow_empty: bool = False, strict_keys: bool = False,
    require_source_manifest: bool = True,
) -> dict[str, dict[str, Any]]:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    schema = FORMATS["tracker"]["schema_builder"](
        allow_empty=allow_empty, strict_keys=strict_keys, require_source_manifest=require_source_manifest,
    )
    _validate_schema(raw, schema, "tracker")
    val = lambda s, k: raw.get(s, {}).get(k, {}).get("value", "")  # optional keys may be absent
    return {s: {k: (None if val(s, k) == "" else val(s, k)) for k in ks} for s, ks in TRACKER_FIELDS.items()}


def _chk_json(kind: str, path: Path) -> dict[str, Any]:
    spec = FORMATS[kind]
    d = _load_json(path)
    _validate_schema(d, spec["json_schema"], kind)
    for inv in spec["invariants"]:
        err = inv["check"](d)
        _chk(err is None, f"{kind}: {err}")
    # Cross-file rule: manifest frame_times_npy sidecar
    if kind == "manifest" and d["timing"].get("frame_times_npy"):
        ft = np.load(resolve_local_path(d["timing"]["frame_times_npy"], Path(path)), allow_pickle=False)
        _chk(ft.ndim == 1 and ft.dtype == np.float64 and ft.shape[0] == d["n_frames"],
             "manifest.timing.frame_times_npy must be 1D float64 of length n_frames")
        _chk(bool(np.all(np.isfinite(ft)) and np.all(ft[1:] > ft[:-1])),
             "manifest.timing.frame_times_npy must be finite and strictly increasing")
    return d


def _chk_csv(kind: str, path: Path) -> None:
    spec = FORMATS[kind]
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    hdr_pat = spec.get("header_comment_pattern")
    if hdr_pat:
        _chk(len(lines) >= 2 and bool(re.fullmatch(hdr_pat, lines[0])),
             f"{kind} must start with header comment matching {hdr_pat}")
        lines = lines[1:]
    rows = list(csv.reader(lines))
    cols = spec["columns"]
    for c in cols:
        _chk(not (set(c) - SUPPORTED_COLUMN_KEYS), f"{kind} column {c.get('name')!r} unsupported spec keys")
    _chk(bool(rows) and rows[0] == [c["name"] for c in cols], f"{kind} header mismatch")
    _chk(len(rows) - 1 >= spec["min_rows"], f"{kind} requires >= {spec['min_rows']} data rows")
    for row in rows[1:]:
        _chk(len(row) == len(cols), f"{kind} row length {len(row)} != {len(cols)}")
        for cell, c in zip(row, cols):
            cname, ctype = c["name"], c["type"]
            if c["optional"] and cell == "":
                continue
            if ctype == "int0":
                try:
                    val = int(cell)
                except ValueError as exc:
                    raise ValueError(f"{kind}.{cname} must be int >= 0, got {cell!r}") from exc
                _chk(val >= 0, f"{kind}.{cname} must be int >= 0")
            elif ctype == "num":
                try:
                    v = float(cell)
                except ValueError as exc:
                    raise ValueError(f"{kind}.{cname} must be finite float, got {cell!r}") from exc
                _chk(math.isfinite(v), f"{kind}.{cname} must be finite float, got {cell!r}")
            elif ctype == "num_or_nan":
                try:
                    v = float(cell)
                except ValueError as exc:
                    raise ValueError(f"{kind}.{cname} must be float or nan, got {cell!r}") from exc
                _chk(math.isfinite(v) or math.isnan(v), f"{kind}.{cname} must be float or nan")
            elif ctype == "str+":
                _chk(bool(cell.strip()), f"{kind}.{cname} must be non-empty str")
            elif ctype.startswith("enum:"):
                opts = ctype[5:].split(",")
                _chk(cell in opts, f"{kind}.{cname} must be in {opts}, got {cell!r}")
            else:
                raise ValueError(f"{kind}.{cname} unknown CSV column type {ctype!r}")
    for inv in spec["invariants"]:
        err = inv["check"](rows[1:])
        _chk(err is None, f"{kind}: {err}")


def _chk_npz(kind: str, path: Path, *, rmeta: dict[str, Any] | None = None) -> dict[str, Any]:
    spec = FORMATS[kind]
    mkey = spec["meta_key"]
    loaded = np.load(path, allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError(f"{kind} ({path}) must be an .npz archive, got {type(loaded).__name__}")
    with loaded as d:
        _chk(mkey in d, f"{kind} missing {mkey}")
        def _rej(tok: str) -> Any:
            raise ValueError(f"{kind}.{mkey}: non-finite JSON constant {tok!r}")
        raw_meta = d[mkey]
        _chk(isinstance(raw_meta, np.ndarray), f"{kind}.{mkey} must be an ndarray, got {type(raw_meta).__name__}")
        meta = json.loads(str(raw_meta.item()), parse_constant=_rej)
        _validate_schema(meta, spec["meta_schema"], f"{kind}.{mkey}")
        _validate_arrays(d, spec["arrays"], meta, kind, rmeta=rmeta)
        for inv in spec["invariants"]:
            err = inv["check"](d, meta)
            _chk(err is None, f"{kind}: {err}")
    return meta


def _chk_render(bundle_dir: Path, truth_path: Path | None = None, archive_path: Path | None = None) -> dict[str, Any]:
    bdir = Path(bundle_dir)
    load_setup(bdir / "setup.toml", required=RUN_SHEET_REQUIRED)
    manifest = _chk_json("manifest", bdir / "manifest.json")
    src, img = manifest["source"], manifest["image"]
    _chk(src["kind"] == "zip_sweep_npz", "render_output manifest.source.kind must be 'zip_sweep_npz'")
    rmeta = _chk_json("render_meta", bdir / "meta.json")
    spf, n_frames = int(src["slices_per_file"]), int(manifest["n_frames"])
    _chk(n_frames % spf == 0, f"render_output n_frames ({n_frames}) not divisible by slices_per_file ({spf})")
    expected = [src["sweep_pattern"].format(sweep=i) for i in range(n_frames // spf)]
    mdtype = np.dtype(img["dtype"])
    init_dims = {"slices_per_file": spf, "height_px": int(img["height_px"]), "width_px": int(img["width_px"])}
    z_open = Path(archive_path) if archive_path is not None else resolve_local_path(src["path"], bdir / "manifest.json")
    with zipfile.ZipFile(z_open) as zf:
        actual = [n for n in zf.namelist() if n.endswith(".npz")]
        missing = [n for n in expected if n not in actual]
        extra = [n for n in actual if n not in expected]
        _chk(not missing and not extra,
             f"render_output frames.zip members mismatch: missing={missing}, extra={extra}")
        for nm in expected:
            with zf.open(nm) as fh:
                loaded = np.load(fh, allow_pickle=False)
                if not isinstance(loaded, np.lib.npyio.NpzFile):
                    raise ValueError(
                        f"render_output.frames.zip:{nm} must be an .npz archive, got {type(loaded).__name__}"
                    )
                with loaded as fn:
                    _validate_arrays(fn, FORMATS["render_output"]["archive_arrays"], {},
                                     f"render_output.frames.zip:{nm}", init_dims=init_dims, manifest_dtype=mdtype)
    tpath = truth_path or bdir.parent / f"{bdir.name}_truth.npz"
    return _chk_npz("render_output", tpath, rmeta=rmeta)


def validate_format(kind: str, path: Path, **kwargs: Any) -> Any:
    """Single generic shape validator for every frozen format in FORMATS."""
    _chk(kind in FORMATS, f"unknown format {kind!r}")
    skind = FORMATS[kind]["kind"]
    if skind == "toml":
        return load_setup(path, **kwargs) if kind == "setup" else load_tracker_settings(path, **kwargs)
    if skind == "json":
        return _chk_json(kind, path)
    if skind == "csv":
        return _chk_csv(kind, path)
    if skind == "render_output":
        return _chk_render(path, kwargs.get("truth_path"), kwargs.get("archive_path"))
    return _chk_npz(kind, path)
