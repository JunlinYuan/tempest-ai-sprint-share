"""Inspect packed frame archives without unpacking, write manifest.json, and open frames."""

from __future__ import annotations

import argparse, datetime, decimal, hashlib, io, json, math, os, re, struct, time, tomllib, zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np, tifffile
from tempest_track.contracts import (
    FORMATS, RUN_SHEET_REQUIRED, _validate_schema, file_sha256, load_setup, manifest_identity,
    resolve_data_path, resolve_local_path, validate_format,
)

_TIF_RE = re.compile(r"^(.*?)(\d+)(\.tiff?)$", re.IGNORECASE)
_NPZ_RE = re.compile(r"^(.*?)(\d+)(\.npz)$", re.IGNORECASE)
_DTYPE_BITS = {"uint8": 8, "uint16": 16, "int16": 16, "float32": 32, "float64": 64}
_EPOCH_ZERO = "1970-01-01T00:00:00.000000000Z"


def _chk(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def parse_chd(raw: bytes, *, start_index: int = 0, count: int | None = None) -> dict[str, Any]:
    """Parse a Phantom .chd header for timestamps, exposure, geometry, and nominal frame rate."""
    _chk(len(raw) >= 44 and raw[:2] == b"CI", "Invalid Phantom .chd header (missing 'CI').")
    _, _, _, _, _, _, _, img_cnt, off_bih, off_setup, _ = struct.unpack_from("<2sHHHiiiiIII", raw, 0)
    _, bi_w, bi_h, _, bi_bpp = struct.unpack_from("<IiiHH", raw, off_bih)
    fr_nom = float(struct.unpack_from("<I", raw, off_setup + 768)[0]) if off_setup + 772 <= len(raw) else 0.0
    st_idx = raw.find(b"ST", off_setup, off_setup + 256)
    _chk(st_idx >= 0, "Phantom .chd missing 'ST' setup marker.")
    pos = off_setup + struct.unpack_from("<H", raw, st_idx + 2)[0]
    n = int(img_cnt) - start_index if count is None else int(count)
    _chk(start_index >= 0 and n > 0, f"Invalid .chd slice start={start_index}, count={n}.")
    times_rel = exposures_us = None
    n_ts, origin_utc, scale = 0, "", 2**32
    while pos + 8 <= len(raw):
        blk_sz, blk_type, _ = struct.unpack_from("<IHH", raw, pos)
        if blk_sz == 0:
            break
        if blk_type == 1002:
            n_ts = (blk_sz - 8) // 8
            _chk(start_index + n <= n_ts, f".chd timestamp block has {n_ts} entries, need {start_index + n}.")
            ticks = np.frombuffer(raw, "<u8", n, pos + 8 + start_index * 8) & ~np.uint64(3)
            t0_tick = int(ticks[0])
            times_rel = (ticks - np.uint64(t0_tick)).astype(np.float64) / scale
            t0 = datetime.datetime.fromtimestamp(t0_tick // scale, datetime.timezone.utc)
            frac_ns = round((t0_tick % scale) / scale * 1e9)
            if frac_ns == 1_000_000_000:
                t0, frac_ns = t0 + datetime.timedelta(seconds=1), 0
            origin_utc = f"{t0.strftime('%Y-%m-%dT%H:%M:%S')}.{frac_ns:09d}Z"
        elif blk_type == 1003:
            _chk(start_index + n <= (blk_sz - 8) // 4, ".chd exposure block shorter than frame range.")
            exp = np.frombuffer(raw, "<u4", n, pos + 8 + start_index * 4).astype(np.float64)
            exposures_us = exp / scale * 1e6
        pos += blk_sz
    _chk(times_rel is not None and exposures_us is not None, ".chd missing block 1002 or 1003.")
    assert times_rel is not None and exposures_us is not None
    _chk(n == 1 or bool(np.all(np.diff(times_rel) > 0)), ".chd timestamps are not strictly increasing.")
    span = float(times_rel[-1] - times_rel[0]) if n > 1 else 0.0
    fps = float((n - 1) / span) if n > 1 else fr_nom
    return {
        "image_count": int(img_cnt), "n_timestamps": n_ts, "width_px": int(bi_w), "height_px": int(bi_h),
        "bit_depth": int(bi_bpp), "frame_rate_hz_nominal": fr_nom, "time_origin_utc": origin_utc,
        "times_rel_s": times_rel, "exposure_us": float(np.median(exposures_us)),
        "frame_rate_hz_unrounded": fps, "dt_s_mean": float(span / (n - 1)) if n > 1 else 1.0 / fps,
    }


def _rate_precision(setup_path: Path, fallback_fps: float) -> tuple[float, float]:
    sec = re.search(r"(?ms)^\[camera\]\s*\n(.*?)(?=^\[|\Z)", setup_path.read_text(encoding="utf-8"))
    pat = r"(?m)^frame_rate_hz\s*=\s*\{[^}\n]*\bvalue\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    m = re.search(pat, sec.group(1)) if sec else None
    if not m:
        return float(fallback_fps), 0.5
    dec = decimal.Decimal(m.group(1))
    return float(dec), 0.5 * (10.0 ** int(dec.as_tuple().exponent))


def _infer_selector(names: list[str], pat: re.Pattern[str], field: str,
                    clip_start: int | None = None) -> tuple[str, int]:
    _chk(bool(names), "Archive contains zero matching frame members.")
    parts = [pat.match(n) for n in names]
    _chk(all(parts), f"Frame member does not end with numeric index: {names[0]}")
    pre, dig0, ext = parts[0].group(1), parts[0].group(2), parts[0].group(3)  # type: ignore[union-attr]
    digs = [p.group(2) for p in parts if p and p.group(1) == pre and p.group(3) == ext]
    _chk(len(digs) == len(names), "Inconsistent member prefix or extension inside archive.")
    d_pre, width = "", len(dig0)
    if len({len(d) for d in digs}) == 1 and not dig0.startswith("0"):
        target = 0 if clip_start is None else int(clip_start)
        for k in range(1, len(dig0) - 3):
            if digs[0][:k] == digs[-1][:k] and int(dig0[k:]) == target:
                d_pre, width = dig0[:k], len(dig0) - k
                break
    start = int(dig0[len(d_pre):])
    fmt = f"{pre}{d_pre}{{{field}:0{width}d}}{ext}"
    _chk([fmt.format(**{field: start + i}) for i in range(len(names))] == names,
         f"Frame indices not contiguous from {start} ({len(names)} members).")
    return fmt, start


def _midpoint_offset(
    setup: dict[str, dict[str, Any]], prov: dict[str, str], exposure_s: float
) -> tuple[str, float, str]:
    meaning = str(setup["camera"]["raw_timestamp_meaning"])
    off_s = float(setup["camera"]["midpoint_offset_s"])
    if meaning == "exposure_midpoint":
        _chk(off_s == 0.0,
             "camera.midpoint_offset_s must be 0 when raw_timestamp_meaning='exposure_midpoint'.")
        return meaning, 0.0, "known"
    if meaning == "exposure_start":
        exp_off = 0.5 * exposure_s
        _chk(abs(off_s - exp_off) <= max(1e-9, 1e-6 * exposure_s),
             f"camera.midpoint_offset_s ({off_s}) != +exposure_s/2 ({exp_off}).")
        return meaning, off_s, "known"
    if meaning == "exposure_end":
        exp_off = -0.5 * exposure_s
        _chk(abs(off_s - exp_off) <= max(1e-9, 1e-6 * exposure_s),
             f"camera.midpoint_offset_s ({off_s}) != -exposure_s/2 ({exp_off}).")
        return meaning, off_s, "known"
    _chk(prov["camera.midpoint_offset_s"] == "estimated",
         "camera.midpoint_offset_s.source must be 'estimated' when raw_timestamp_meaning='unconfirmed'.")
    return meaning, off_s, "estimated"


def _build_manifest(
    setup: dict[str, dict[str, Any]], archive: Path, out_dir: Path, zip_sha: str, kind: str,
    src_extra: dict[str, Any], image: dict[str, Any], timing: dict[str, Any], n_frames: int,
    warnings: list[str],
) -> dict[str, Any]:
    a_res, o_res = archive.resolve(), out_dir.resolve()
    rel = a_res.name if a_res.parent == o_res else os.path.relpath(a_res, o_res)
    src = {"path": rel, "kind": kind, **src_extra,
           "files": [{"path": archive.name, "sha256": zip_sha, "bytes": archive.stat().st_size}]}
    return {"schema_version": "1.0", "dataset_id": str(setup["experiment"]["name"]), "source": src,
            "image": image, "timing": timing, "n_frames": n_frames, "warnings": warnings}


def _ingest_zip_tiff(
    zf: zipfile.ZipFile, archive: Path, zip_sha: str, setup: dict[str, dict[str, Any]],
    prov: dict[str, str], setup_path: Path, out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray | None]:
    names = zf.namelist()
    tifs = sorted(n for n in names if n.lower().endswith((".tif", ".tiff")) and not n.endswith("/"))
    chds = [n for n in names if n.lower().endswith(".chd")]
    facts_p = archive.parent / "source_facts.json"
    facts = validate_format("source_facts", facts_p) if facts_p.exists() else None
    clip_start = int(facts["frame_range"][0]) if (facts and facts["clip_zip_sha256"] == zip_sha) else None
    pattern, start_idx = _infer_selector(tifs, _TIF_RE, "index", clip_start)
    n_frames = len(tifs)
    im0 = tifffile.imread(io.BytesIO(zf.read(tifs[0])))
    im1 = tifffile.imread(io.BytesIO(zf.read(tifs[-1]))) if n_frames > 1 else im0
    _chk(im0.ndim == 2 and im0.shape == im1.shape and im0.dtype == im1.dtype,
         "TIFF frames must be uniform 2D arrays with matching shape and dtype.")
    h_px, w_px, dtype_s = int(im0.shape[0]), int(im0.shape[1]), str(im0.dtype)
    sheet_fps, half_ulp = _rate_precision(setup_path, float(setup["camera"]["frame_rate_hz"]))
    warnings: list[str] = []
    clip_of = chd_cnt = n_ts = hdr_fps = None
    times_out: np.ndarray | None = None
    if chds:
        chd = parse_chd(zf.read(chds[0]), start_index=start_idx, count=n_frames)
        chd_cnt, n_ts, hdr_fps = chd["image_count"], chd["n_timestamps"], chd["frame_rate_hz_nominal"]
        _chk((w_px, h_px) == (chd["width_px"], chd["height_px"]),
             f"TIFF size {(w_px, h_px)} != .chd {(chd['width_px'], chd['height_px'])}.")
        if n_frames != chd_cnt or chd_cnt != n_ts:
            ok = (facts is not None and facts["clip_zip_sha256"] == zip_sha and facts["n_frames"] == n_frames
                  and facts["frame_range"] == [start_idx, start_idx + n_frames - 1]
                  and n_frames < chd_cnt == n_ts)
            _chk(ok, f"Frame count mismatch: zip={n_frames}, chd={chd_cnt}, timestamps={n_ts}.")
            assert facts is not None
            clip_of = {
                "archive_name": facts["source_archive"], "archive_sha256": facts["source_archive_sha256"],
                "run_sheet_name": facts["source_run_sheet"],
                "run_sheet_sha256": facts["source_run_sheet_sha256"],
                "frame_range": facts["frame_range"], "full_archive_image_count": chd_cnt,
            }
        ts_fps = float(chd["frame_rate_hz_unrounded"])
        if hdr_fps > 0 and abs(hdr_fps - ts_fps) > max(1.0, half_ulp):
            warnings.append(f"Nominal .chd rate ({hdr_fps:g} Hz) != timestamp rate ({ts_fps:.6f} Hz).")
        _chk(abs(ts_fps - sheet_fps) <= half_ulp,
             f"Timestamp rate {ts_fps:.6f} Hz disagrees with run sheet {sheet_fps} +/- {half_ulp} Hz.")
        exp_s = float(chd["exposure_us"]) * 1e-6
        meaning, off_s, off_src = _midpoint_offset(setup, prov, exp_s)
        times_out = (chd["times_rel_s"] + off_s).astype(np.float64)
        bpp = int(chd["bit_depth"])
        timing = {
            "time_unit": "s", "epoch": "exposure_midpoint", "raw_timestamp_meaning": meaning,
            "midpoint_offset_s": off_s, "midpoint_offset_source": off_src,
            "time_origin_utc": chd["time_origin_utc"], "t0_s": float(times_out[0]),
            "dt_s": float(chd["dt_s_mean"]), "frame_rate_hz": ts_fps, "exposure_s": exp_s,
            "time_source": "camera_metadata", "frame_times_npy": "frame_times.npy",
        }
    else:
        ts_fps, exp_s = sheet_fps, float(setup["camera"]["exposure_us"]) * 1e-6
        meaning, off_s, off_src = _midpoint_offset(setup, prov, exp_s)
        warnings.append("No Phantom .chd metadata in archive; using run-sheet rate and exposure.")
        bpp = int(setup["camera"].get("bit_depth") or _DTYPE_BITS.get(dtype_s, 8))
        timing = {
            "time_unit": "s", "epoch": "exposure_midpoint", "raw_timestamp_meaning": meaning,
            "midpoint_offset_s": off_s, "midpoint_offset_source": off_src, "time_origin_utc": _EPOCH_ZERO,
            "t0_s": off_s, "dt_s": 1.0 / ts_fps, "frame_rate_hz": ts_fps, "exposure_s": exp_s,
            "time_source": "run_sheet", "frame_times_npy": None,
        }
    src_x = {"member_pattern": pattern, "member_start_index": start_idx,
             **({"clip_of": clip_of} if clip_of else {})}
    img = {"width_px": w_px, "height_px": h_px, "bit_depth": bpp, "dtype": dtype_s}
    manifest = _build_manifest(setup, archive, out_dir, zip_sha, "zip_tiff", src_x, img, timing, n_frames,
                               warnings)
    info = {
        "zip_members": n_frames, "chd_image_count": chd_cnt, "n_timestamps": n_ts, "header_fps": hdr_fps,
        "ts_rate_hz": ts_fps, "sheet_rate_hz": sheet_fps, "half_ulp_hz": half_ulp,
    }
    return manifest, info, times_out


def _ingest_zip_sweep_npz(
    zf: zipfile.ZipFile, archive: Path, zip_sha: str, setup: dict[str, dict[str, Any]],
    prov: dict[str, str], setup_path: Path, out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray | None]:
    npzs = sorted(n for n in zf.namelist() if n.lower().endswith(".npz") and not n.endswith("/"))
    pattern, start = _infer_selector(npzs, _NPZ_RE, "sweep")
    _chk(start == 0, f"zip_sweep_npz sweeps must start at 0, got {start}.")
    with zf.open(npzs[0]) as fh, np.load(fh, allow_pickle=False) as d0:
        shape0, dtype0 = d0["img"].shape, d0["img"].dtype
    _chk(len(shape0) == 3, f"zip_sweep_npz img must be 3D (slices, H, W), got {shape0}.")
    if len(npzs) > 1:
        with zf.open(npzs[-1]) as fh, np.load(fh, allow_pickle=False) as d1:
            _chk(d1["img"].shape == shape0 and d1["img"].dtype == dtype0, "Non-uniform sweep shapes/dtypes.")
    spf, h_px, w_px = int(shape0[0]), int(shape0[1]), int(shape0[2])
    sheet_fps, half_ulp = _rate_precision(setup_path, float(setup["camera"]["frame_rate_hz"]))
    meta_p, warnings = archive.parent / "meta.json", []
    if meta_p.exists():
        rm = validate_format("render_meta", meta_p)
        dt_s = float(rm["slice_dt_s"]) if float(rm["slice_dt_s"]) > 0 else float(rm["dt_frame"]) / spf
        ts_fps, time_src = 1.0 / dt_s, "synthetic"
    else:
        dt_s, ts_fps, time_src = 1.0 / sheet_fps, sheet_fps, "run_sheet"
        warnings.append("No sibling meta.json for zip_sweep_npz; using setup frame_rate_hz.")
    exp_s = float(setup["camera"]["exposure_us"]) * 1e-6
    meaning, off_s, off_src = _midpoint_offset(setup, prov, exp_s)
    bpp = int(setup["camera"].get("bit_depth") or _DTYPE_BITS.get(str(dtype0), 8))
    timing = {
        "time_unit": "s", "epoch": "exposure_midpoint", "raw_timestamp_meaning": meaning,
        "midpoint_offset_s": off_s, "midpoint_offset_source": off_src, "time_origin_utc": _EPOCH_ZERO,
        "t0_s": off_s, "dt_s": dt_s, "frame_rate_hz": ts_fps, "exposure_s": exp_s,
        "time_source": time_src, "frame_times_npy": None,
    }
    manifest = _build_manifest(
        setup, archive, out_dir, zip_sha, "zip_sweep_npz",
        {"sweep_pattern": pattern, "slices_per_file": spf},
        {"width_px": w_px, "height_px": h_px, "bit_depth": bpp, "dtype": str(dtype0)},
        timing, len(npzs) * spf, warnings,
    )
    info = {
        "zip_members": len(npzs), "chd_image_count": None, "n_timestamps": None, "header_fps": None,
        "ts_rate_hz": ts_fps, "sheet_rate_hz": sheet_fps, "half_ulp_hz": half_ulp,
    }
    return manifest, info, None


class FrameStack:
    """Read-only context manager streaming frames from a manifest-backed packed archive."""

    def __init__(
        self, manifest_path: Path | None, *, manifest: dict[str, Any] | None = None,
        archive_path: Path | None = None, times: np.ndarray | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path) if manifest_path is not None else None
        self.manifest: dict[str, Any] = dict(manifest) if manifest is not None else {}
        self._archive_override = Path(archive_path) if archive_path is not None else None
        self._times_override = times
        self._zf: zipfile.ZipFile | None = None
        self._times: np.ndarray | None = None
        self._cache: tuple[int, np.ndarray] | None = None
        self._exp_shape: tuple[int, int] = (0, 0)
        self._exp_dtype: np.dtype[Any] = np.dtype("uint8")

    def __enter__(self) -> FrameStack:
        if self.manifest_path is not None:
            self.manifest = validate_format("manifest", self.manifest_path)
            src, img, tim = self.manifest["source"], self.manifest["image"], self.manifest["timing"]
            arch = resolve_local_path(src["path"], self.manifest_path)
            if tim.get("frame_times_npy"):
                self._times = np.load(resolve_local_path(tim["frame_times_npy"], self.manifest_path),
                                      allow_pickle=False)
            else:
                n = int(self.manifest["n_frames"])
                self._times = float(tim["t0_s"]) + np.arange(n, dtype=np.float64) * float(tim["dt_s"])
        else:
            _chk(self._archive_override is not None and bool(self.manifest),
                 "In-memory FrameStack requires manifest and archive_path.")
            assert self._archive_override is not None
            _validate_manifest_in_memory(self.manifest, self._times_override)
            img, tim, arch = self.manifest["image"], self.manifest["timing"], self._archive_override
            n = int(self.manifest["n_frames"])
            self._times = (
                self._times_override if self._times_override is not None
                else float(tim["t0_s"]) + np.arange(n, dtype=np.float64) * float(tim["dt_s"])
            )
        self._exp_shape = (int(img["height_px"]), int(img["width_px"]))
        self._exp_dtype = np.dtype(img["dtype"])
        self._zf = zipfile.ZipFile(arch, "r")
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._zf is not None:
            self._zf.close()
        self._zf = self._cache = None

    def __len__(self) -> int:
        return int(self.manifest["n_frames"])

    def __getitem__(self, idx: int) -> tuple[float, np.ndarray]:
        assert self._zf is not None and self._times is not None
        n = len(self)
        i = idx + n if idx < 0 else idx
        if not (0 <= i < n):
            raise IndexError(f"Frame index {idx} out of range 0..{n - 1}")
        src = self.manifest["source"]
        if src["kind"] == "zip_tiff":
            mem = src["member_pattern"].format(index=int(src["member_start_index"]) + i)
            try:
                img = tifffile.imread(io.BytesIO(self._zf.read(mem)), maxworkers=1)
            except Exception as exc:
                raise ValueError(f"Frame {i} ({mem}) decode failed: {exc}") from exc
        else:
            sw, sl = divmod(i, int(src["slices_per_file"]))
            if self._cache is None or self._cache[0] != sw:
                mem = src["sweep_pattern"].format(sweep=sw)
                try:
                    with self._zf.open(mem) as fh:
                        with np.load(fh, allow_pickle=False) as d:
                            self._cache = (sw, np.array(d["img"]))
                except Exception as exc:
                    raise ValueError(f"Sweep {sw} ({mem}) decode failed: {exc}") from exc
            img = self._cache[1][sl]
        _chk(
            img.shape == self._exp_shape and img.dtype == self._exp_dtype,
            f"Frame {i} shape/dtype {img.shape}/{img.dtype} disagrees with manifest "
            f"{self._exp_shape}/{self._exp_dtype}.",
        )
        return float(self._times[i]), img

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        for i in range(len(self)):
            yield i, *self[i]


def open_stack(manifest_path: Path) -> FrameStack:
    return FrameStack(manifest_path)


def preview_outputs(args: argparse.Namespace) -> str:
    """Return preview output names, listing frame_times.npy when the archive has timestamps."""
    try:
        setup_path = Path(args.setup)
        arch_arg = getattr(args, "input", None)
        if not arch_arg and setup_path.exists():
            raw = tomllib.loads(setup_path.read_text(encoding="utf-8"))
            arch_arg = raw.get("data", {}).get("archive_path", {}).get("value", "")
        if arch_arg:
            cand = resolve_local_path(arch_arg, setup_path)
            archive = cand if cand.exists() else resolve_data_path(arch_arg)
            if archive.exists() and zipfile.is_zipfile(archive):
                with zipfile.ZipFile(archive, "r") as zf:
                    if any(n.lower().endswith(".chd") for n in zf.namelist()):
                        return "manifest.json, frame_times.npy"
                return "manifest.json"
    except Exception:
        pass
    return "manifest.json, frame_times.npy (when archive has timestamps)"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ingest-verify-frames", action="store_true",
                        help="Decode every frame via open_stack and verify shape/dtype/hash before writing.")
    parser.add_argument("--ingest-sample-frames", type=int, default=None,
                        help="Decode first N frames to time and project full-archive run time.")


def _validate_manifest_in_memory(
    manifest: dict[str, Any], times_out: np.ndarray | None
) -> str:
    """Validate prepared manifest and frame times against frozen FORMATS['manifest'] in memory."""
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    parsed = json.loads(text)
    spec = FORMATS["manifest"]
    _validate_schema(parsed, spec["json_schema"], "manifest")
    for inv in spec["invariants"]:
        err = inv["check"](parsed)
        _chk(err is None, f"manifest: {err}")
    if parsed["timing"].get("frame_times_npy"):
        _chk(times_out is not None, "manifest.timing.frame_times_npy set without frame_times array")
        assert times_out is not None
        _chk(times_out.ndim == 1 and times_out.dtype == np.float64
             and times_out.shape[0] == parsed["n_frames"],
             "manifest.timing.frame_times_npy must be 1D float64 of length n_frames")
        _chk(bool(np.all(np.isfinite(times_out)) and np.all(times_out[1:] > times_out[:-1])),
             "manifest.timing.frame_times_npy must be finite and strictly increasing")
    else:
        _chk(times_out is None, "frame_times array prepared without manifest.timing.frame_times_npy")
    return text


def _verify_all_frames(
    manifest: dict[str, Any], archive: Path, times_out: np.ndarray | None
) -> tuple[str, float]:
    h, tv0 = hashlib.sha256(), time.perf_counter()
    with FrameStack(None, manifest=manifest, archive_path=archive.resolve(), times=times_out) as st:
        for _idx, _t, img in st:
            h.update(np.ascontiguousarray(img).tobytes())
    return h.hexdigest(), time.perf_counter() - tv0


def _sample_frames(
    manifest: dict[str, Any], archive: Path, times_out: np.ndarray | None, count: int
) -> tuple[int, float]:
    with FrameStack(None, manifest=manifest, archive_path=archive.resolve(), times=times_out) as st:
        n_s, ts0 = min(count, len(st)), time.perf_counter()
        for i in range(n_s):
            _ = st[i]
        return n_s, time.perf_counter() - ts0


def run(args: argparse.Namespace) -> int:
    setup_path = Path(args.setup)
    nxt = f"just track --only ingest --setup {args.setup} --preview"
    try:
        setup, prov = load_setup(setup_path, required=RUN_SHEET_REQUIRED)
        sample_n = int(args.ingest_sample_frames) if args.ingest_sample_frames is not None else None
        if sample_n is not None:
            _chk(sample_n > 0, "--ingest-sample-frames must be > 0.")
        arch_arg = args.input or setup["data"]["archive_path"]
        cand = resolve_local_path(arch_arg, setup_path)
        archive = cand if cand.exists() else resolve_data_path(arch_arg)
        _chk(archive.exists(), f"Archive not found: {arch_arg}")
        out_dir = Path(args.out)
        t0, zip_sha = time.perf_counter(), file_sha256(archive)
        with zipfile.ZipFile(archive, "r") as zf:
            manifest, info, times_out = (
                _ingest_zip_tiff(zf, archive, zip_sha, setup, prov, setup_path, out_dir)
                if setup["data"]["camera_file_format"] == "zip_tiff"
                else _ingest_zip_sweep_npz(zf, archive, zip_sha, setup, prov, setup_path, out_dir)
            )
        manifest_text = _validate_manifest_in_memory(manifest, times_out)
        hash_meta_s = time.perf_counter() - t0
        verify_res = (
            _verify_all_frames(manifest, archive, times_out) if args.ingest_verify_frames else None
        )
        sample_line = ""
        if sample_n is not None:
            n_s, dec_s = _sample_frames(manifest, archive, times_out, sample_n)
            proj_s = 3.0 * (hash_meta_s + dec_s * manifest["n_frames"] / n_s)
            rec_s = int(math.ceil(proj_s / 300.0) * 300)
            rec = f"{rec_s // 3600:02d}:{(rec_s % 3600) // 60:02d}:{rec_s % 60:02d}"
            sample_line = (f"\n  sample: n={n_s} decode_sample_s={dec_s:.3f} "
                           f"projected_s={proj_s:.1f} recommended_time={rec}")
        out_dir.mkdir(parents=True, exist_ok=True)
        ft_sha = "none"
        if times_out is not None:
            ft_path = out_dir / "frame_times.npy"
            np.save(ft_path, times_out)
            ft_sha = file_sha256(ft_path)
        mpath = out_dir / "manifest.json"
        mpath.write_text(manifest_text, encoding="utf-8")
        validate_format("manifest", mpath)
        mid = manifest_identity(manifest, mpath)
        verify_line = (
            f"\n  verify: verified_frames={manifest['n_frames']} frames_sha256={verify_res[0]} "
            f"verify_s={verify_res[1]:.3f}" if verify_res is not None else ""
        )
        print(
            f"INGEST ok dataset={manifest['dataset_id']} n_frames={manifest['n_frames']} "
            f"zip_members={info['zip_members']} chd_image_count={info['chd_image_count']} "
            f"n_timestamps={info['n_timestamps']}\n"
            f"  rates: header_fps={info['header_fps']} ts_rate_hz={info['ts_rate_hz']:.9f} "
            f"sheet_rate_hz={info['sheet_rate_hz']} half_ulp_hz={info['half_ulp_hz']}\n"
            f"  hashes: archive_sha256={zip_sha} frame_times_sha256={ft_sha} "
            f"manifest_identity={mid}\n"
            f"  timing: hash_meta_s={hash_meta_s:.3f} manifest={mpath}"
            f"{sample_line}{verify_line}"
        )
        return 0
    except Exception as exc:
        print(f"REFUSED [ingest]: {exc}\nNext: {nxt}")
        return 2
