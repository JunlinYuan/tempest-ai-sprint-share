"""Visual-review pairing, key/review verification, and lab_run raw-frame helpers."""

from __future__ import annotations

import inspect, json, os, re
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tempest_track._score_stats import _block_se
from tempest_track._workers import get_cached_stack, resolve_workers, worker_pool
from tempest_track.contracts import file_sha256, manifest_identity, map_raw_frame, resolve_local_path, validate_format
from tempest_track.ingest import open_stack
from tempest_track.measures import InsufficientSweepsError

_SHA64 = re.compile(r"^[0-9a-f]{64}$")
_is_sha = lambda x: bool(_SHA64.match(str(x or "")))

def _scale_u8(img: np.ndarray, sat: float) -> np.ndarray:
    return np.round(np.clip(np.asarray(img, float) / max(float(sat), 1.0), 0.0, 1.0) * 255.0).astype(np.uint8)

def _safe_rel(base: Path, rel: str) -> Path:
    p = Path(rel)
    if not rel or p.is_absolute() or ".." in p.parts or not (base / p).resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Unsafe visual-review path: {rel!r}")
    return base / p

def resolve_visual_key_path(pairs_dir: Path, visual_key: Path | None = None) -> Path:
    kp = visual_key if visual_key is not None else (pairs_dir.parent / f"{pairs_dir.name}.key.json")
    if kp.resolve().is_relative_to(pairs_dir.resolve()):
        raise ValueError(f"--visual-key must resolve outside --visual-pairs-dir: {kp}")
    return kp

def _first_slice_frames(man: dict[str, Any], sw: dict[str, Any]) -> dict[int, int]:
    out: dict[int, int] = {}
    for f in range(int(man["n_frames"])):
        if (sl := map_raw_frame(f, int(man["n_frames"]), sw).get("slice_idx")) is not None: out.setdefault(int(sl), f)
    return out

def write_visual_review_pairs(
    rendered_manifest_path: Path, real_manifest_path: Path, setup: dict[str, Any], pairs_dir: Path, *,
    setup_sha256: str, n_pairs: int = 4, visual_slices: list[int] | None = None, key_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write blinded slice-aligned 8-bit greyscale PNG pairs and unified external key JSON."""
    if n_pairs < 1: raise ValueError(f"--n-pairs must be >= 1, got {n_pairs}")
    kp = resolve_visual_key_path(pairs_dir, key_path)
    rman, lman = validate_format("manifest", rendered_manifest_path), validate_format("manifest", real_manifest_path)
    rm_sha, lm_sha = manifest_identity(rman, rendered_manifest_path), manifest_identity(lman, real_manifest_path)
    sw, sat = setup["sweep"], float(setup["optics"]["saturation_level"])
    rmap, lmap = _first_slice_frames(rman, sw), _first_slice_frames(lman, sw)
    if visual_slices is not None:
        if len(visual_slices) != n_pairs:
            raise ValueError(f"--n-pairs ({n_pairs}) != --visual-slices length ({len(visual_slices)})")
        if missing := [s for s in visual_slices if s not in rmap or s not in lmap]:
            raise ValueError(f"Requested --visual-slices missing in manifests: {missing}")
        chosen = [int(s) for s in visual_slices]
    else:
        cand = list(dict.fromkeys([*(sw.get("lit_slice_indices") or []), *(sw.get("turn_slice_indices") or [])]))
        chosen = [int(s) for s in (cand or range(int(sw["frames_per_sweep"]))) if s in rmap and s in lmap][:n_pairs]
        if len(chosen) < n_pairs: raise ValueError(f"Requested {n_pairs} common slices, found {len(chosen)}")
    pairs_dir.mkdir(parents=True, exist_ok=True)
    case_nm, rng, entries = pairs_dir.resolve().name, np.random.default_rng(int(rm_sha[:8], 16)), []
    with open_stack(rendered_manifest_path) as rs, open_stack(real_manifest_path) as ls:
        for idx, sl in enumerate(chosen, start=1):
            ri, li = _scale_u8(rs[rmap[sl]][1], sat), _scale_u8(ls[lmap[sl]][1], sat)
            (aa, al), (ba, bl) = ((li, "real"), (ri, "rendered")) if bool(rng.integers(0, 2)) else ((ri, "rendered"), (li, "real"))
            pa, pb = pairs_dir / f"pair_{idx:02d}_a.png", pairs_dir / f"pair_{idx:02d}_b.png"
            Image.fromarray(aa, mode="L").save(pa); Image.fromarray(ba, mode="L").save(pb)
            entries.append({"pair": idx, "case": case_nm, "rendered_manifest_sha256": rm_sha, "setup_sha256": setup_sha256,
                            "slice_idx": sl, "a": {"file": pa.name, "kind": al, "sha256": file_sha256(pa)},
                            "b": {"file": pb.name, "kind": bl, "sha256": file_sha256(pb)}})
    key = {"set_name": case_nm, "real_manifest_sha256": lm_sha, "pairs_dir": str(pairs_dir), "pairs": entries}
    kp.parent.mkdir(parents=True, exist_ok=True)
    kp.write_text(json.dumps(key, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return kp, key

def _pair_tuples(pairs: Any, *, key_side: bool) -> tuple[set[tuple[Any, ...]], set[str], set[tuple[str, str]]]:
    if not isinstance(pairs, list) or not pairs: raise ValueError("Visual review/key pairs must be a non-empty list")
    tups, shas, bunds = set(), set(), set()
    for p in pairs:
        if not isinstance(p, dict): raise ValueError("Visual review/key pair entry must be an object")
        a_s = (p.get("a") or {}).get("sha256") if key_side else p.get("a_sha256")
        b_s = (p.get("b") or {}).get("sha256") if key_side else p.get("b_sha256")
        m_s, s_s, sl, cs = p.get("rendered_manifest_sha256"), p.get("setup_sha256"), p.get("slice_idx"), p.get("case")
        if not (all(_is_sha(x) for x in (a_s, b_s, m_s, s_s)) and isinstance(cs, str) and cs.strip()
                and isinstance(sl, int) and not isinstance(sl, bool)):
            raise ValueError("Malformed pair entry in visual review or key")
        tups.add((cs, m_s, s_s, int(sl), a_s, b_s)); shas.update((a_s, b_s)); bunds.add((m_s, s_s))
    if len(shas) != 2 * len(pairs): raise ValueError("Pair PNG hashes must be distinct (2 * len(pairs))")
    return tups, shas, bunds

def _check_rev_fields(rev: dict[str, Any], setup_sha: str, real_m_sha: str, m_sha: str) -> tuple[str, str, list[str], set[tuple[Any, ...]], set[str]]:
    set_nm, reviewer = str(rev.get("set_name") or "").strip(), str(rev.get("reviewer") or "").strip()
    if not set_nm or not reviewer or reviewer.lower() == "renderer": raise ValueError("Visual set_name or reviewer invalid")
    if rev.get("real_manifest_sha256") != real_m_sha: raise ValueError("Visual review real_manifest_sha256 mismatch")
    r_tups, r_shas, r_bunds = _pair_tuples(rev.get("pairs"), key_side=False)
    reviewed, cov = rev.get("reviewed_frame_sha256s"), rev.get("covered_bundles")
    if not isinstance(reviewed, list) or len(reviewed) != len(r_shas) or set(reviewed) != r_shas:
        raise ValueError("reviewed_frame_sha256s do not match review pairs")
    if not (isinstance(cov, list) and all(isinstance(b, dict) and isinstance(b.get("case"), str) and b["case"].strip()
            and _is_sha(b.get("rendered_manifest_sha256")) and _is_sha(b.get("setup_sha256")) for b in cov)):
        raise ValueError("Malformed covered_bundles in visual review")
    all_b = r_bunds | {(str(b["rendered_manifest_sha256"]), str(b["setup_sha256"])) for b in cov}
    if len({m for m, _ in all_b}) != len(all_b): raise ValueError("Conflicting setup_sha256 in visual review")
    if (m_sha, setup_sha) not in all_b: raise ValueError("Bundle (manifest_sha256, setup_sha256) not covered by visual review")
    raw_d = [] if rev.get("open_differences") is None else rev.get("open_differences")
    if not isinstance(raw_d, list): raise ValueError("open_differences must be a list")
    return set_nm, reviewer, [str(d) for d in raw_d], r_tups, r_shas

def verify_visual_review(
    review_path: Path, key_path: Path, *, rendered_manifest_sha256: str, real_manifest_sha256: str,
    real_archive_sha256: str, setup_sha256: str, pairs_dir: Path | None = None, realism_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only verification of unified reviewer JSON against external key & PNG bytes."""
    if not key_path.exists() or not review_path.exists():
        raise ValueError(f"Visual-review file or key missing: {review_path}, {key_path}")
    key, rev = json.loads(key_path.read_text("utf-8")), json.loads(review_path.read_text("utf-8"))
    s_nm, rv, od, r_tups, r_shas = _check_rev_fields(rev, setup_sha256, real_manifest_sha256, rendered_manifest_sha256)
    if str(key.get("set_name") or "").strip() != s_nm or key.get("real_manifest_sha256") != real_manifest_sha256:
        raise ValueError("Visual key set_name or real_manifest_sha256 mismatch")
    base = pairs_dir if pairs_dir is not None else Path(str(key.get("pairs_dir") or ""))
    k_tups, exp_shas, _ = _pair_tuples(key.get("pairs"), key_side=True)
    for p in key["pairs"]:
        for side in ("a", "b"):
            fp = _safe_rel(base, str(p[side]["file"]))
            if not fp.exists() or file_sha256(fp) != p[side]["sha256"]:
                raise ValueError(f"Reviewed pair image missing or modified: {p[side]['file']}")
    if r_tups != k_tups or r_shas != exp_shas: raise ValueError("Visual review pairs do not match key")
    rf = (Path(os.path.relpath(review_path.parent.resolve(), realism_path.parent.resolve())) / review_path.name).as_posix() if realism_path else str(review_path)
    return {"review_file": rf, "review_sha256": file_sha256(review_path), "reviewer": rv,
            "real_manifest_sha256": real_manifest_sha256, "real_archive_sha256": real_archive_sha256,
            "reviewed_frame_sha256s": sorted(exp_shas), "open_differences": od, "passed": len(od) == 0}

def verify_review_file_if_present(
    vr: dict[str, Any], *, realism_path: Path, manifest_sha256: str, setup_sha256: str,
) -> None:
    """Consumer-side digest, pairs, and bundle-membership check when review_file exists locally."""
    if not (rp := resolve_local_path(str(vr["review_file"]), realism_path)).exists(): return
    if file_sha256(rp) != vr["review_sha256"]: raise ValueError(f"Visual review digest mismatch: {rp}")
    _, rv, od, _, psh = _check_rev_fields(json.loads(rp.read_text("utf-8")), setup_sha256,
                                          str(vr["real_manifest_sha256"]), manifest_sha256)
    rec = list(vr["reviewed_frame_sha256s"])
    if rv != vr["reviewer"] or od != list(vr["open_differences"]) or len(rec) != len(psh) or set(rec) != psh:
        raise ValueError("Visual review file fields or pair hashes do not match realism.json")

def _grey_bincount_chunk(task: tuple[Path, list[int], int, int, int]) -> np.ndarray:
    manifest_path, sw_chunk, ph, fps, fs = task
    out = np.zeros((len(sw_chunk), fs + 1), dtype=np.int64)
    st = get_cached_stack(manifest_path)
    for i, sid in enumerate(sw_chunk):
        for off in range(fps):
            out[i] += np.bincount(np.asarray(st[ph + sid * fps + off][1]).ravel(), minlength=fs + 1)
    return out

def grey_code_bincounts_by_sweep(
    manifest_path: Path, setup: dict[str, Any], sweep_ids: tuple[int, int], bit_depth: int,
    *, workers: int | None = 1, _pool: Any = None,
) -> np.ndarray:
    nw = resolve_workers(workers)
    sw, fs = setup["sweep"], (1 << int(bit_depth)) - 1
    ph, fps, s0, s1 = int(sw["phase_offset_frames"]), int(sw["frames_per_sweep"]), *map(int, sweep_ids)
    sids = list(range(s0, s1 + 1))
    if nw == 1 or len(sids) <= 1:
        out = np.zeros((len(sids), fs + 1), dtype=np.int64)
        with open_stack(manifest_path) as st:
            for i, sid in enumerate(sids):
                for off in range(fps):
                    out[i] += np.bincount(np.asarray(st[ph + sid * fps + off][1]).ravel(), minlength=fs + 1)
        return out
    nc = min(nw, len(sids)); q, r = divmod(len(sids), nc)
    tasks = [(manifest_path, sids[i * q + min(i, r):(i + 1) * q + min(i + 1, r)], ph, fps, fs) for i in range(nc)]
    pool_ctx = nullcontext(_pool) if _pool is not None else worker_pool(nc)
    with pool_ctx as pool:
        parts = list(pool.map(_grey_bincount_chunk, tasks))
    return np.vstack(parts) if parts else np.zeros((0, fs + 1), dtype=np.int64)

def grey_code_block_se(counts_by_sweep: np.ndarray, *, corr_block_sweeps: int = 2) -> tuple[np.ndarray | None, int, int]:
    arr = np.asarray(counts_by_sweep, dtype=np.float64)
    if (n_sw := int(arr.shape[0])) < 4: return None, 0, 0
    bl = max(2, min(n_sw // 2, max(2, int(corr_block_sweeps))))
    if (nb := n_sw // bl) < 2: return None, bl, nb
    bc = arr[: nb * bl].reshape(nb, bl, arr.shape[1]).sum(axis=1)
    n_b, n_tot = bc.sum(axis=1), float(bc.sum())
    if n_tot <= 0.0: return None, bl, nb
    p = bc.sum(axis=0) / n_tot
    return _block_se([(bc[b] - p * float(n_b[b])) / n_tot for b in range(nb)]), bl, nb

def _measures_worker_kwargs(fn: Any, workers: int, pool: Any) -> dict[str, Any]:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    has_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw: dict[str, Any] = {}
    if has_var or "workers" in params:
        kw["workers"] = workers
    if pool is not None and (has_var or "_pool" in params):
        kw["_pool"] = pool
    return kw

def compute_lab_frame_extras(
    rend_m: Path, real_m: Path, setup_p: Path, setup: dict[str, Any],
    r_meas: dict[str, Any], l_meas: dict[str, Any], measures_fn: Any, *, corr_block_sweeps: int = 2,
    workers: int | None = 1, _pool: Any = None,
) -> dict[str, Any]:
    """Compute lab_run raw-stack grey-code bincounts/se_block and real split_half_iqr."""
    nw = resolve_workers(workers)
    bd, ex = int(setup["camera"]["bit_depth"]), {"split_half": {"status": "split_half_sweeps_insufficient"}}
    r_sw, l_sw = r_meas["meta"].get("sweep_ids"), l_meas["meta"].get("sweep_ids")
    if not (isinstance(r_sw, list) and len(r_sw) == 2 and isinstance(l_sw, list) and len(l_sw) == 2): return ex
    pool_ctx = nullcontext(_pool) if (_pool is not None or nw == 1) else worker_pool(nw)
    with pool_ctx as pool:
        rc = grey_code_bincounts_by_sweep(rend_m, setup, (r_sw[0], r_sw[1]), bd, workers=nw, _pool=pool)
        lc = grey_code_bincounts_by_sweep(real_m, setup, (l_sw[0], l_sw[1]), bd, workers=nw, _pool=pool)
        se_r, bl_r, nb_r = grey_code_block_se(rc, corr_block_sweeps=corr_block_sweeps)
        se_l, bl_l, nb_l = grey_code_block_se(lc, corr_block_sweeps=corr_block_sweeps)
        ex.update({"rend_grey_counts": rc.sum(axis=0), "real_grey_counts": lc.sum(axis=0),
                   "se_block": None if (se_r is None or se_l is None) else np.sqrt(se_r**2 + se_l**2),
                   "n_blocks_rend": nb_r, "n_blocks_real": nb_l, "block_len_rend": bl_r, "block_len_real": bl_l})
        s0, s1 = int(l_sw[0]), int(l_sw[1]); mid = s0 + (s1 - s0 + 1) // 2
        if (mid - s0) >= 2 and (s1 + 1 - mid) >= 2:
            try:
                mkw = _measures_worker_kwargs(measures_fn, nw, pool)
                sa = lambda rg: (measures_fn(real_m, setup_p, sweep_range=rg, **mkw).get("image") or {}).get(
                    "spot_size_and_axis_ratio") or {}
                s1d, s2d = sa((s0, mid)), sa((mid, s1 + 1))
                ex["split_half"] = {"status": "ok", **{
                    k: {"iqr_h1": float(s1d[k]), "iqr_h2": float(s2d[k]),
                        "split_half_iqr": abs(float(s1d[k]) - float(s2d[k]))}
                    for k in ("size_iqr", "ar_iqr") if s1d.get(k) is not None and s2d.get(k) is not None}}
            except InsufficientSweepsError:
                pass
            except (OSError, ValueError, RuntimeError, BrokenProcessPool):
                raise
            except Exception as exc:
                raise RuntimeError(f"split-half measurement failed: {type(exc).__name__}: {exc}") from exc
    return ex
