"""File-identity, parent-archive clip verification, and pinned-reference guard."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Any

from tempest_track._score_realism import check_required_realism, setup_scope
from tempest_track._score_visual import verify_review_file_if_present
from tempest_track.contracts import (
    RUN_SHEET_REQUIRED, dataset_digest, file_sha256, load_setup, manifest_identity,
    resolve_data_path, resolve_local_path, setup_digest, validate_format,
)

LABEL_REQUIRED = {
    "declared_setup": "declared setup, no real frames",
    "declared_setup_with_spot_ref": "simulation only, estimated setup",
}


def _expected_ref_desc(kind: str, render_meta_sha256: str, real_archive_sha256: str | None) -> str:
    if kind == "lab_run":
        return f"lab_run;render_meta_sha256={render_meta_sha256};real_archive_sha256={real_archive_sha256}"
    if kind == "declared_setup_with_spot_ref":
        return (f"declared_setup_with_spot_ref;render_meta_sha256={render_meta_sha256};"
                f"spot_ref_archive_sha256={real_archive_sha256}")
    return f"declared_setup;render_meta_sha256={render_meta_sha256}"


def _check_pinned_reference(rmeta: dict[str, Any], source_kind: str) -> tuple[str, str | None]:
    if "expected_reference_kind" not in rmeta or "expected_real_archive_sha256" not in rmeta:
        raise ValueError("meta.json has no pinned reference (expected_reference_kind / sha256 missing)")
    kind = rmeta["expected_reference_kind"]
    if source_kind == "replay" and kind != "lab_run":
        raise ValueError(f"Replay bundle requires expected_reference_kind='lab_run', got {kind!r}")
    return kind, rmeta["expected_real_archive_sha256"]


def _verify_manifest_files(manifest: dict[str, Any], manifest_path: Path) -> list[Path]:
    src, out = manifest["source"], []
    for entry in src["files"]:
        cand = resolve_local_path(entry["path"], manifest_path)
        p = cand if (src["kind"] == "zip_sweep_npz" or cand.exists()) else resolve_data_path(entry["path"])
        if not p.exists():
            raise ValueError(f"Archive file missing on disk: {p}")
        if p.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"Archive size mismatch for {p.name}: {p.stat().st_size} != {entry['bytes']}")
        got = file_sha256(p)
        if got != entry["sha256"]:
            raise ValueError(f"Archive sha256 mismatch for {p.name}: {got} != {entry['sha256']}")
        out.append(p)
    return out


def _verify_rendered_bundle(
    manifest_path: Path, setup_path: Path, truth_path: Path
) -> dict[str, Any]:
    manifest = validate_format("manifest", manifest_path)
    if manifest["source"]["kind"] != "zip_sweep_npz":
        raise ValueError(f"Expected rendered zip_sweep_npz, got {manifest['source']['kind']!r}")
    _verify_manifest_files(manifest, manifest_path)
    m_sha = manifest_identity(manifest, manifest_path)
    s_sha = setup_digest(setup_path)
    t_sha = file_sha256(truth_path)
    tmeta = validate_format("render_output", manifest_path.parent, truth_path=truth_path)
    if tmeta["manifest_sha256"] != m_sha:
        raise ValueError("Truth manifest_sha256 does not match rendered manifest")
    src_kind = str(tmeta.get("source", ""))
    if src_kind not in ("simulation", "replay"):
        raise ValueError(f"Truth source must be 'simulation' or 'replay', got {src_kind!r}")
    meta_path = manifest_path.parent / "meta.json"
    rmeta = validate_format("render_meta", meta_path)
    rm_sha = file_sha256(meta_path)
    exp_kind, exp_arch = _check_pinned_reference(rmeta, src_kind)
    setup_vals, _ = load_setup(setup_path, required=RUN_SHEET_REQUIRED)
    return {
        "manifest": manifest, "manifest_sha256": m_sha, "setup": setup_vals, "setup_sha256": s_sha,
        "dataset_sha256": dataset_digest(m_sha, s_sha), "truth_sha256": t_sha, "truth_meta": tmeta,
        "source_kind": src_kind, "render_meta": rmeta, "render_meta_sha256": rm_sha,
        "expected_reference_kind": exp_kind, "expected_real_archive_sha256": exp_arch,
        "reference_description": _expected_ref_desc(exp_kind, rm_sha, exp_arch),
    }


def _resolve_parent_zip(name: str, manifest_path: Path, setup: dict[str, Any] | None) -> Path | None:
    cands = [resolve_local_path(name, manifest_path)]
    if setup and setup.get("data", {}).get("archive_path"):
        ap = Path(str(setup["data"]["archive_path"]))
        if ap.name == Path(name).name:
            cands.append(resolve_data_path(ap))
    cands.append(resolve_data_path(name))
    return next((p for p in cands if p.exists()), None)


def verify_real_archive(
    manifest: dict[str, Any], manifest_path: Path, expected_sha: str | None = None, *,
    setup: dict[str, Any] | None = None,
) -> str:
    """Verify real zip_tiff archive bytes and, when a clip satisfies a parent pin, parent zip members."""
    src = manifest["source"]
    if src["kind"] != "zip_tiff" or len(src["files"]) != 1:
        raise ValueError("Real manifest must be a 1-file zip_tiff manifest")
    clip_path = _verify_manifest_files(manifest, manifest_path)[0]
    direct_sha = str(src["files"][0]["sha256"])
    clip_of = src.get("clip_of")
    if not clip_of or (expected_sha is not None and expected_sha == direct_sha):
        return direct_sha
    parent_sha = str(clip_of["archive_sha256"])
    if expected_sha is not None and expected_sha != parent_sha:
        raise ValueError(f"Real archive sha256 mismatch: expected {expected_sha}, got {direct_sha} / {parent_sha}")
    parent_path = _resolve_parent_zip(str(clip_of["archive_name"]), manifest_path, setup)
    if parent_path is None:
        raise ValueError(f"Parent archive {clip_of['archive_name']!r} not found to verify clip_of")
    if file_sha256(parent_path) != parent_sha:
        raise ValueError(f"Parent archive sha256 mismatch for {parent_path.name}")
    f0, f1 = int(clip_of["frame_range"][0]), int(clip_of["frame_range"][1])
    nf = int(manifest["n_frames"])
    if f1 - f0 + 1 != nf:
        raise ValueError(f"clip_of frame_range {(f0, f1)} length != n_frames {nf}")
    pat, start = str(src["member_pattern"]), int(src["member_start_index"])
    with zipfile.ZipFile(clip_path) as zc, zipfile.ZipFile(parent_path) as zp:
        for i in range(nf):
            cn, pn = pat.format(index=start + i), pat.format(index=f0 + i)
            try:
                bc, bp = zc.read(cn), zp.read(pn)
            except KeyError as exc:
                raise ValueError(f"Clip/parent member missing during verification: {exc}") from exc
            if bc != bp:
                raise ValueError(f"Clip member {cn} bytes do not match parent member {pn}")
    return parent_sha


def _check_camera_compat(real_manifest: dict[str, Any], setup: dict[str, Any]) -> None:
    img, tim, cam = real_manifest["image"], real_manifest["timing"], setup["camera"]
    if (int(img["width_px"]), int(img["height_px"]), int(img["bit_depth"])) != (
        int(cam["width_px"]), int(cam["height_px"]), int(cam["bit_depth"])
    ):
        raise ValueError("Real reference image dimensions/bit_depth do not match setup.camera")
    if not math.isclose(float(tim["frame_rate_hz"]), float(cam["frame_rate_hz"]), rel_tol=1e-2):
        raise ValueError("Real reference frame_rate_hz does not match setup.camera")
    if not math.isclose(float(tim["exposure_s"]) * 1e6, float(cam["exposure_us"]), rel_tol=5e-2):
        raise ValueError("Real reference exposure_s does not match setup.camera.exposure_us")


def _verify_realism_consumer(
    rl: dict[str, Any], rl_p: Path, setup: dict[str, Any], rk: str, sk: str, m_sha: str, s_sha: str,
) -> None:
    vr = rl.get("visual_review")
    if rk == "lab_run" and isinstance(vr, dict) and vr.get("review_file"):
        verify_review_file_if_present(vr, realism_path=rl_p, manifest_sha256=m_sha, setup_sha256=s_sha)
    if (err := check_required_realism(rl["checks"], rk, setup_scope(setup)[0], sk, setup=setup,
                                      visual_review=vr, manifest_sha256=m_sha,
                                      require_visual_review=(rk == "lab_run"))) is not None:
        raise ValueError(err)


def verify_guard(
    manifest_path: Path, setup_path: Path, truth_path: Path, realism_path: Path,
    stage_metas: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify rendered frames, truth, pinned meta.json, and realism.json before accuracy scoring."""
    ctx = _verify_rendered_bundle(manifest_path, setup_path, truth_path)
    m_sha = ctx["manifest_sha256"]
    methods = {str(m["method"]) for m in stage_metas}
    if len(methods) != 1:
        raise ValueError(f"Input stage files must share one method, got {sorted(methods)}")
    for sm in stage_metas:
        if sm.get("manifest_sha256") != m_sha:
            raise ValueError(f"Tool manifest_sha256 mismatch: {sm.get('manifest_sha256')} != {m_sha}")
    if not realism_path.exists():
        raise ValueError(f"Missing realism record: {realism_path}")
    realism = validate_format("realism", realism_path)
    if realism["passed"] is not True:
        raise ValueError("realism.json has passed != true")
    for field, exp in (
        ("manifest_sha256", m_sha), ("setup_sha256", ctx["setup_sha256"]),
        ("dataset_sha256", ctx["dataset_sha256"]), ("truth_sha256", ctx["truth_sha256"]),
        ("source_kind", ctx["source_kind"]), ("reference_kind", ctx["expected_reference_kind"]),
        ("reference_description", ctx["reference_description"]),
    ):
        if realism[field] != exp:
            raise ValueError(f"realism.json {field} mismatch: {realism[field]!r} != {exp!r}")
    exp_kind, exp_arch = ctx["expected_reference_kind"], ctx["expected_real_archive_sha256"]
    if exp_kind == "lab_run":
        if (realism.get("visual_review") or {}).get("real_archive_sha256") != exp_arch:
            raise ValueError("lab_run visual_review real_archive_sha256 does not match meta.json pin")
    elif LABEL_REQUIRED[exp_kind] not in str(realism.get("label", "")):
        raise ValueError(f"{exp_kind} realism.json label missing {LABEL_REQUIRED[exp_kind]!r}")
    _verify_realism_consumer(realism, realism_path, ctx["setup"], exp_kind, ctx["source_kind"], m_sha, ctx["setup_sha256"])
    return {**ctx, "realism": realism, "realism_sha256": file_sha256(realism_path), "method": next(iter(methods))}


def verify_real_reference(
    rendered_manifest_path: Path, setup_path: Path, truth_path: Path, *,
    real_manifest_path: Path | None = None, rendered_baseline_tracks: Path | None = None,
    real_baseline_tracks: Path | None = None,
) -> dict[str, Any]:
    """Verify rendered bundle pin and optional real reference + baseline tracks for --realism."""
    ctx = _verify_rendered_bundle(rendered_manifest_path, setup_path, truth_path)
    rm_id, exp_kind, exp_arch = ctx["manifest_sha256"], ctx["expected_reference_kind"], ctx["expected_real_archive_sha256"]
    real_man = real_m_sha = verified_arch = None
    if exp_kind in ("lab_run", "declared_setup_with_spot_ref"):
        if real_manifest_path is None or not real_manifest_path.exists():
            raise ValueError(f"{exp_kind} realism requires --real-manifest")
        real_man = validate_format("manifest", real_manifest_path)
        real_m_sha = manifest_identity(real_man, real_manifest_path)
        if real_m_sha == rm_id:
            raise ValueError("Real reference manifest cannot be the rendered manifest itself")
        verified_arch = verify_real_archive(real_man, real_manifest_path, exp_arch, setup=ctx["setup"])
        if verified_arch != exp_arch:
            raise ValueError(f"Verified real archive {verified_arch} != pinned {exp_arch}")
        if exp_kind == "lab_run":
            _check_camera_compat(real_man, ctx["setup"])
            for label, tr_p, want in (("rendered baseline_tracks", rendered_baseline_tracks, rm_id),
                                      ("real baseline_tracks", real_baseline_tracks, real_m_sha)):
                if tr_p is None or not tr_p.exists():
                    raise ValueError(f"lab_run realism requires {label}")
                tm = validate_format("tracks", tr_p)
                if tm["method"] != "baseline" or tm["manifest_sha256"] != want:
                    raise ValueError(f"{label} method or manifest_sha256 mismatch")
    return {**ctx, "rendered_manifest": ctx["manifest"], "reference_kind": exp_kind,
            "real_manifest": real_man, "real_manifest_sha256": real_m_sha,
            "verified_real_archive_sha256": verified_arch}


def load_verified_baseline_score(
    baseline_score_path: Path, real_manifest_path: Path, *, setup: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load and cryptographically verify a matched-rendered baseline accuracy score for agreement."""
    bscore = validate_format("score", baseline_score_path)
    if bscore.get("report_kind") != "accuracy" or bscore.get("method") != "baseline":
        raise ValueError("--baseline-score must have report_kind='accuracy' and method='baseline'")
    rpath_raw, rsha = bscore.get("realism_record_path"), bscore.get("realism_sha256")
    if not rpath_raw or not rsha:
        raise ValueError("--baseline-score missing realism_record_path or realism_sha256")
    rpath = resolve_local_path(str(rpath_raw), baseline_score_path)
    if not rpath.exists() or file_sha256(rpath) != rsha:
        raise ValueError("Linked realism.json for --baseline-score missing or sha256 mismatch")
    realism = validate_format("realism", rpath)
    if realism["passed"] is not True or realism["reference_kind"] != "lab_run":
        raise ValueError("--baseline-score realism.json must be passed lab_run")
    for field in ("manifest_sha256", "setup_sha256", "dataset_sha256", "truth_sha256"):
        if bscore[field] != realism[field]:
            raise ValueError(f"--baseline-score {field} does not match linked realism.json")
    vr = realism.get("visual_review") or {}
    r_sp = resolve_local_path(str(realism["setup_path"]), rpath)
    r_sp = r_sp if r_sp.exists() else (rpath.parent / "setup.toml")
    if not r_sp.exists() or setup_digest(r_sp) != realism["setup_sha256"]:
        raise ValueError("--baseline-score linked realism setup missing or setup_sha256 mismatch")
    _verify_realism_consumer(realism, rpath, load_setup(r_sp, required=RUN_SHEET_REQUIRED)[0],
                             "lab_run", realism["source_kind"], realism["manifest_sha256"], realism["setup_sha256"])
    real_man = validate_format("manifest", real_manifest_path)
    if vr.get("real_manifest_sha256") != manifest_identity(real_man, real_manifest_path):
        if verify_real_archive(real_man, real_manifest_path, vr.get("real_archive_sha256"), setup=setup) != vr.get("real_archive_sha256"):
            raise ValueError("--baseline-score realism record does not match the scored real run")
    return bscore
