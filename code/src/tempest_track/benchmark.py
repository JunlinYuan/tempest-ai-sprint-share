"""Benchmark set packager, manifest writer, staging/visual-key helpers, and `just benchmark` CLI."""
from __future__ import annotations

import argparse, hashlib, json, math, os, re, shutil, tempfile
from pathlib import Path
from typing import Any
import numpy as np

from tempest_track import render as render_mod, replay as replay_mod
from tempest_track.contracts import SIMULATE_REQUIRED, file_sha256, load_setup, manifest_identity, setup_digest, validate_format
MAX_LOCAL_BYTES = 1_000_000_000
PUBLIC_DEV_CASE_IDS, HELD_BACK_CASE_ID = ("dev_0", "dev_1"), "dev_held_back"
DEV_CASE_IDS, FROZEN_CASE_IDS = (*PUBLIC_DEV_CASE_IDS, HELD_BACK_CASE_ID), ("frozen_0", "frozen_1", "frozen_2")
def _this_repo_scope() -> tuple[tuple[Path, ...], Path | None]:
    pkg_root = Path(__file__).resolve().parents[2]
    roots, common_git = {pkg_root}, None
    for anc in (pkg_root, *pkg_root.parents):
        dot = anc / ".git"
        if dot.is_dir():
            roots.add(anc); common_git = dot.resolve(); break
        if dot.is_file():
            roots.add(anc)
            txt = dot.read_text(encoding="utf-8", errors="ignore").strip()
            if txt.startswith("gitdir:"):
                gd = (anc / txt.split(":", 1)[1].strip()).resolve()
                cd_f = gd / "commondir"
                common_git = (gd / cd_f.read_text(encoding="utf-8", errors="ignore").strip()).resolve() if cd_f.is_file() else gd
                roots.add(common_git.parent if common_git.name == ".git" else common_git)
            break
    if common_git is not None and (wt_dir := common_git / "worktrees").is_dir():
        for gf in wt_dir.glob("*/gitdir"):
            wt_git = Path(gf.read_text(encoding="utf-8", errors="ignore").strip())
            if wt_git.is_absolute():
                roots.add(wt_git.parent.resolve())
    return tuple(sorted(roots)), common_git

def _is_inside_this_repo(p: Path) -> bool:
    roots, common_git = _this_repo_scope()
    if any(p.is_relative_to(r) for r in roots):
        return True
    if common_git is not None:
        for anc in (p.parent, *p.parent.parents):
            dot = anc / ".git"
            if dot.is_file():
                txt = dot.read_text(encoding="utf-8", errors="ignore").strip()
                if txt.startswith("gitdir:") and (anc / txt.split(":", 1)[1].strip()).resolve().is_relative_to(common_git):
                    return True
    return False

def _norm_path(p: Path | str) -> Path:
    return Path(p).expanduser().resolve()

def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = _norm_path(a), _norm_path(b)
    return ra.is_relative_to(rb) or rb.is_relative_to(ra)

def _validate_tol_override_file(path: Path) -> None:
    """Validate tolerance_overrides.json structure and refuse private-seed files."""
    p = _norm_path(path)
    if not p.is_file():
        raise ValueError("Refused: --tol-override file not found")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Refused: --tol-override JSON root must be an object")
    if {"salt", "seeds", "replay_stretch_starts", "private_seeds"} & set(raw):
        raise ValueError("Refused: --tol-override must not contain private seed keys")

def validate_output_paths(
    out_pub: Path, out_tr: Path, priv_path: Path | None = None, arch_root: Path | None = None,
    tol_override: Path | None = None,
) -> None:
    """Reject public/private path overlaps before any files are written."""
    if _paths_overlap(out_pub, out_tr):
        raise ValueError("Refused: --out-truth and --out-public must not overlap or nest inside each other")
    if priv_path is not None:
        if _paths_overlap(priv_path, out_pub):
            raise ValueError("Refused: --private-seeds must not overlap --out-public")
        if _paths_overlap(priv_path, out_tr):
            raise ValueError("Refused: --private-seeds must not overlap --out-truth")
    if arch_root is not None:
        if _paths_overlap(arch_root, out_pub):
            raise ValueError("Refused: --archive-root must not overlap --out-public")
        if _paths_overlap(arch_root, out_tr):
            raise ValueError("Refused: --archive-root must not overlap --out-truth")
        if priv_path is not None and _paths_overlap(priv_path, arch_root):
            raise ValueError("Refused: --private-seeds must not overlap --archive-root")
    if tol_override is not None:
        if priv_path is not None and _paths_overlap(tol_override, priv_path):
            raise ValueError("Refused: --tol-override must not point to --private-seeds")
        if _paths_overlap(tol_override, out_tr):
            raise ValueError("Refused: --tol-override must not overlap --out-truth")
        _validate_tol_override_file(tol_override)

def load_private_seeds(
    path_str: str | None, *, required_cases: tuple[str, ...], public_seeds: set[int],
    require_stretches: bool = False, out_public: Path | None = None,
) -> dict[str, Any]:
    """Load private salt, independent non-negative seeds, and optional replay sweep starts outside the repo."""
    if not path_str:
        raise ValueError("Refused: --private-seeds (JSON file outside the repository) is required for held-back/frozen cases")
    p = _norm_path(path_str)
    if _is_inside_this_repo(p):
        raise ValueError("Refused: --private-seeds must lie outside the repository")
    if out_public is not None and _paths_overlap(p, out_public):
        raise ValueError("Refused: --private-seeds must not overlap --out-public")
    if not p.is_file():
        raise ValueError("Refused: --private-seeds file not found")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Refused: --private-seeds JSON root must be an object")
    salt = raw.get("salt")
    if not isinstance(salt, str) or len(salt.strip()) < 8:
        raise ValueError("Refused: --private-seeds requires a non-empty string 'salt' (>= 8 non-space chars)")
    raw_seeds = raw.get("seeds")
    if not isinstance(raw_seeds, dict):
        raise ValueError("Refused: --private-seeds requires a 'seeds' mapping")
    seeds: dict[str, int] = {}
    for cid in required_cases:
        sv = raw_seeds.get(cid)
        if not isinstance(sv, int) or isinstance(sv, bool) or sv < 0:
            raise ValueError(f"Refused: --private-seeds requires a non-negative integer seed for {cid!r}")
        if sv in public_seeds or sv in seeds.values():
            raise ValueError(f"Refused: private seed for {cid!r} collides with another public/private seed")
        seeds[cid] = int(sv)
    starts: dict[str, int] = {}
    if require_stretches:
        raw_st = raw.get("replay_stretch_starts")
        if not isinstance(raw_st, dict):
            raise ValueError("Refused: --private-seeds requires 'replay_stretch_starts' for replay held-back/frozen cases")
        for cid in required_cases:
            st = raw_st.get(cid)
            if not isinstance(st, int) or isinstance(st, bool) or st < 0:
                raise ValueError(f"Refused: --private-seeds requires a non-negative integer replay_stretch_starts[{cid!r}]")
            starts[cid] = int(st)
    return {"salt": salt, "seeds": seeds, "replay_stretch_starts": starts}


def _stale_public_paths(out_pub: Path, stage_pub: Path) -> list[Path]:
    """Return exact manifest-owned paths in out_pub absent from stage_pub."""
    if not out_pub.is_dir():
        return []
    r_pub = out_pub.resolve()
    sm_p = r_pub / "set_manifest.json"
    if not sm_p.is_file() or sm_p.is_symlink():
        return []
    try:
        old = json.loads(sm_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(old, dict):
        return []
    staged_top = {item.name for item in stage_pub.iterdir()} if stage_pub.is_dir() else set()
    rels: list[str] = [str(ent.get("bundle_rel_path") or "") for ent in [*old.get("dev_cases", []), *old.get("frozen_cases", [])]]
    if tov := str(old.get("tolerance_overrides_path") or ""):
        rels.append(tov)
    stale: list[Path] = []
    seen: set[Path] = set()
    for rel in rels:
        rp = Path(rel)
        if not rel or rp.is_absolute() or ".." in rp.parts or not rp.parts:
            continue
        if rp.parts[0] in staged_top or (stage_pub / rp).exists():
            continue
        cur, has_sym = r_pub, False
        for part in rp.parts:
            cur = cur / part
            if cur.is_symlink():
                has_sym = True; break
        if has_sym or not cur.exists():
            continue
        rc = cur.resolve()
        if rc == r_pub or not rc.is_relative_to(r_pub) or rc in seen:
            continue
        seen.add(rc); stale.append(cur)
    return sorted(stale, key=lambda p: (-len(p.parts), str(p)))


class _BuildStage:
    """Transactional same-filesystem staging for public, truth, and archived frozen outputs."""
    def __init__(self, out_pub: Path, out_tr: Path, arch_root: Path | None, set_name: str = "set") -> None:
        self.out_pub, self.out_tr = _norm_path(out_pub), _norm_path(out_tr)
        self.arch_root = _norm_path(arch_root) if arch_root is not None else None
        pub_tag = hashlib.sha256(str(self.out_pub).encode("utf-8")).hexdigest()[:12]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(set_name)).strip("._") or "set"
        self.arch_ns = f"{safe_name}_{pub_tag}"
        self.out_pub.parent.mkdir(parents=True, exist_ok=True); self.out_tr.parent.mkdir(parents=True, exist_ok=True)
        self.pub = Path(tempfile.mkdtemp(prefix=".stage_pub_", dir=self.out_pub.parent))
        self.tr = Path(tempfile.mkdtemp(prefix=".stage_tr_", dir=self.out_tr.parent))
        self._bak_pub = Path(tempfile.mkdtemp(prefix=".stage_bak_pub_", dir=self.out_pub.parent))
        self._bak_tr = Path(tempfile.mkdtemp(prefix=".stage_bak_tr_", dir=self.out_tr.parent))
        self._stage_arch: Path | None = None
        self._bak_arch: Path | None = None
        if self.arch_root is not None:
            self.arch_root.mkdir(parents=True, exist_ok=True)
            self._stage_arch = Path(tempfile.mkdtemp(prefix=".stage_arch_", dir=self.arch_root))
            self._bak_arch = Path(tempfile.mkdtemp(prefix=".stage_bak_arch_", dir=self.arch_root))
        self._pending_arch: list[tuple[str, Path, Path]] = []
        self._created_arch_dirs: list[Path] = []
        self._committed_live: list[tuple[Path, Path]] = []
        self._backed_up_live: list[tuple[Path, Path]] = []
        self._committed = False

    def prepare_archive_dest(self, cid: str) -> tuple[Path, Path]:
        """Validate final archive path (never touching live archive) and return (stage_zip, final_zip)."""
        assert self.arch_root is not None and self._stage_arch is not None
        r_arch, r_pub = self.arch_root, self.out_pub
        ns_dir = r_arch / self.arch_ns
        if ns_dir.parent != r_arch or ns_dir.name != self.arch_ns or ns_dir.is_symlink() or ns_dir.resolve() != ns_dir:
            raise ValueError("Refused: build archive namespace must be a direct non-symlink child of --archive-root")
        raw_cdir = ns_dir / cid
        if raw_cdir.parent != ns_dir or raw_cdir.is_symlink() or raw_cdir.resolve() != raw_cdir:
            raise ValueError(f"Refused: archive directory for {cid!r} must be a direct non-symlink child of build namespace")
        if raw_cdir.is_relative_to(r_pub) or r_pub.is_relative_to(raw_cdir):
            raise ValueError(f"Refused: archive directory for {cid!r} overlaps --out-public")
        dest = raw_cdir / "frames.zip"
        if dest.is_symlink() or dest.resolve() != dest:
            raise ValueError(f"Refused: archive target for {cid!r} must not be a symlink or alias")
        if not dest.is_relative_to(ns_dir) or dest.is_relative_to(r_pub):
            raise ValueError(f"Refused: archive destination for {cid!r} escapes build namespace or overlaps --out-public")
        stage_zip = self._stage_arch / f"{cid}_frames.zip"
        self._pending_arch.append((cid, stage_zip, dest))
        return stage_zip, dest

    def commit(self) -> None:
        self.out_pub.mkdir(parents=True, exist_ok=True); self.out_tr.mkdir(parents=True, exist_ok=True)
        stale_pub = _stale_public_paths(self.out_pub, self.pub)
        try:
            idx = 0
            for cid, stage_zip, dest in self._pending_arch:
                assert self.arch_root is not None and self._bak_arch is not None
                ns_dir = self.arch_root / self.arch_ns
                if not ns_dir.exists():
                    self._created_arch_dirs.append(ns_dir); ns_dir.mkdir(exist_ok=True)
                if not dest.parent.exists():
                    self._created_arch_dirs.append(dest.parent); dest.parent.mkdir(exist_ok=True)
                if dest.exists() or dest.is_symlink():
                    bak = self._bak_arch / f"arch_{idx}_{cid}_frames.zip"
                    idx += 1
                    self._backed_up_live.append((dest, bak))
                    os.rename(dest, bak)
                self._committed_live.append((stage_zip, dest))
                os.rename(stage_zip, dest)
            for dst in stale_pub:
                bak = self._bak_pub / f"stale_{idx}_{dst.name}"
                idx += 1
                self._backed_up_live.append((dst, bak))
                os.rename(dst, bak)
            def _install_item(item: Path, dst_root: Path, bak_root: Path) -> None:
                nonlocal idx
                dst = dst_root / item.name
                if dst.exists() or dst.is_symlink():
                    bak = bak_root / f"live_{idx}_{item.name}"
                    idx += 1
                    self._backed_up_live.append((dst, bak))
                    os.rename(dst, bak)
                self._committed_live.append((item, dst))
                os.rename(item, dst)
            for item in sorted(self.tr.iterdir(), key=lambda p: p.name):
                _install_item(item, self.out_tr, self._bak_tr)
            pub_items = sorted(self.pub.iterdir(), key=lambda p: (p.name == "set_manifest.json", p.name))
            for item in pub_items:
                _install_item(item, self.out_pub, self._bak_pub)
            self._committed = True
        except BaseException:
            if not self._committed:
                self.rollback()
            raise
        self._cleanup_temp()

    def _cleanup_temp(self) -> None:
        for d in (self.pub, self.tr, self._bak_pub, self._bak_tr,
                  *([self._stage_arch] if self._stage_arch else []),
                  *([self._bak_arch] if self._bak_arch else [])):
            shutil.rmtree(d, ignore_errors=True)

    def rollback(self) -> None:
        if self._committed:
            self._cleanup_temp()
            return
        while self._committed_live:
            src, dst = self._committed_live[-1]
            if not (src.exists() or src.is_symlink()):
                if dst.is_dir() and not dst.is_symlink():
                    shutil.rmtree(dst)
                elif dst.exists() or dst.is_symlink():
                    dst.unlink()
            self._committed_live.pop()
        while self._backed_up_live:
            dst, bak = self._backed_up_live[-1]
            if bak.exists() or bak.is_symlink():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.rename(bak, dst)
            self._backed_up_live.pop()
        while self._created_arch_dirs:
            d = self._created_arch_dirs[-1]
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
            self._created_arch_dirs.pop()
        self._pending_arch.clear()
        self._cleanup_temp()
def _dump(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return path


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.formatter_class = lambda prog: argparse.RawDescriptionHelpFormatter(prog, width=80)
    p.add_argument("--part", choices=("replay", "sim"), default="replay", help="Set family.")
    p.add_argument("--reference-kind", choices=render_mod.REFERENCE_KINDS, default="lab_run")
    p.add_argument("--out-public", default=".cache/benchmark/public", help="Public set dir.")
    p.add_argument("--out-truth", default=".cache/benchmark/truth", help="Private truth dir.")
    for f, h in (("--reference-manifest", "Real zip_tiff manifest.json."), ("--archive-root", "Archive root."),
                 ("--pnas-csv", "PNAS track CSV."), ("--alignment-json", "lab_sweep_alignment.json."),
                 ("--sim-init", "Hidden init TOML."), ("--depth-donor", "3D donor setup.toml."),
                 ("--real-baseline-tracks", "Baseline tracks.npz."), ("--tol-override", "Approved tolerances JSON."),
                 ("--private-seeds", "External JSON (outside repo) with private salt, seeds, and replay stretch starts.")):
        p.add_argument(f, help=h)
    for f, kw in (("--dev-sweeps", {"type": int, "default": 100}), ("--frozen-sweeps", {"type": int}),
                  ("--seed-base", {"type": int, "default": 1001}), ("--match-seeds", {"type": int, "default": 1}),
                  ("--dev-only", {"action": "store_true"}),
                  ("--no-noise", {"action": "store_true"})):
        p.add_argument(f, **kw)


def select_visual_slices(vals: dict[str, Any], slice_flux: list[float] | None = None) -> list[int]:
    sw, fps = vals["sweep"], int(vals["sweep"]["frames_per_sweep"])
    lit = [int(i) for i in (sw.get("lit_slice_indices") or sw.get("forward_slice_indices") or range(fps))]
    turn = [int(i) for i in (sw.get("turn_slice_indices") or [])]
    cp = int(np.argmax([slice_flux[i] for i in lit])) if slice_flux and len(slice_flux) >= fps else len(lit) // 2
    out = list(dict.fromkeys([lit[max(0, cp // 2)], lit[cp], lit[min(len(lit) - 1, (cp + len(lit)) // 2)], *turn[:1]]))
    return (out + [s for s in (*lit, *turn, *range(fps)) if s not in out])[: min(4, fps)]


def size_frozen_sweeps(dev_truth_paths: list[Path], *, target_entries: int = 10_000, extra_sweeps: int = 0) -> int:
    yields = []
    for tp in dev_truth_paths:
        with np.load(tp, allow_pickle=False) as d:
            yields.append(float(np.mean(np.sum(np.asarray(d["in_view"], dtype=bool), axis=1))))
    if not yields or float(np.mean(yields)) <= 0.0:
        raise ValueError("BLOCKED: dev in_view yield is zero; cannot size frozen sweeps")
    return int(math.ceil(float(target_entries) / float(np.mean(yields)))) + int(extra_sweeps)

def stage_baseline_tracks(src_tracks_npz: Path, dest_path: Path, expected_manifest_sha256: str) -> Path:
    meta = validate_format("tracks", src_tracks_npz)
    if meta.get("method") != "baseline" or meta.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError(f"tracks.npz method/manifest mismatch: {meta.get('method')!r}, {meta.get('manifest_sha256')}")
    dest_path.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src_tracks_npz, dest_path)
    return dest_path

def merge_visual_keys(per_case_keys: list[tuple[str, Path]], set_pairs_dir: Path, out_key_path: Path, *,
                      set_name: str, setup_sha256: str | None = None) -> dict[str, Any]:
    pairs, real_sha = [], None
    for cid, kp in per_case_keys:
        kd = json.loads(kp.read_text(encoding="utf-8"))
        real_sha = real_sha or kd["real_manifest_sha256"]
        if kd["real_manifest_sha256"] != real_sha:
            raise ValueError(f"Mismatched real_manifest_sha256 in {kp}")
        for p in kd["pairs"]:
            rm_sha, st_sha = p.get("rendered_manifest_sha256") or kd.get("rendered_manifest_sha256"), p.get("setup_sha256") or setup_sha256
            if not rm_sha or not st_sha:
                raise ValueError(f"Missing rendered_manifest_sha256 or setup_sha256 in {kp}")
            pairs.append({"pair": len(pairs) + 1, "case": cid, "rendered_manifest_sha256": rm_sha,
                          "setup_sha256": st_sha, "slice_idx": int(p["slice_idx"]),
                          "a": {**p["a"], "file": f"{cid}/{p['a']['file']}"}, "b": {**p["b"], "file": f"{cid}/{p['b']['file']}"}})
    return json.loads(_dump(out_key_path, {"set_name": set_name, "real_manifest_sha256": real_sha,
                                           "pairs_dir": str(set_pairs_dir), "pairs": pairs}).read_text(encoding="utf-8"))

def enforce_local_budget(root_dir: Path, max_bytes: int = MAX_LOCAL_BYTES, *, existing_dir: Path | None = None) -> int:
    total = sum(p.stat().st_size for p in root_dir.rglob("*") if p.is_file())
    if existing_dir is not None and existing_dir.is_dir():
        replaced_top = {item.name for item in root_dir.iterdir()}
        stale_res = [p.resolve() for p in _stale_public_paths(existing_dir, root_dir)]
        for p in existing_dir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(existing_dir)
            if rel.parts and rel.parts[0] in replaced_top:
                continue
            rp = p.resolve()
            if any(rp == sp or rp.is_relative_to(sp) for sp in stale_res):
                continue
            total += p.stat().st_size
    if total > max_bytes:
        raise ValueError(f"BLOCKED: local directory {existing_dir or root_dir} uses {total} bytes (> {max_bytes})")
    return total

def write_set_manifest(out_public: Path, *, set_name: str, source_kind: str, reference_kind: str, setup_sha256: str,
                       dev_cases: list[dict[str, Any]], held_back_dev_cases: list[str], frozen_cases: list[dict[str, Any]],
                       exclusions: list[dict[str, Any]], tol_override: Path | None = None) -> Path:
    if bad := [cid for cid in held_back_dev_cases if cid not in {c["case_id"] for c in dev_cases}]:
        raise ValueError(f"held_back_dev_cases IDs missing from dev_cases: {bad}")
    payload: dict[str, Any] = {"schema_version": "1.0", "set_name": set_name, "source_kind": source_kind,
                               "reference_kind": reference_kind, "setup_sha256": setup_sha256, "dev_cases": dev_cases,
                               "held_back_dev_cases": list(held_back_dev_cases), "frozen_cases": frozen_cases, "exclusions": exclusions}
    if tol_override is not None:
        _validate_tol_override_file(tol_override)
        dest = out_public / "tolerance_overrides.json"; shutil.copy2(tol_override, dest)
        payload["tolerance_overrides_path"], payload["tolerance_overrides_sha256"] = dest.name, file_sha256(dest)
    return _dump(out_public / "set_manifest.json", payload)


def _render_case(
    args: argparse.Namespace, cid: str, traj: dict[str, Any], n_sw: int, seed: int, tier: str,
    out_pub: Path, out_tr: Path, arch_dest: tuple[Path, Path] | Path | None, *,
    seed_salt: str | None = None, hide_seed: bool = False, setup_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    t_traj, bdir = out_tr / f"{cid}_traj.npz", out_pub / cid
    np.savez_compressed(t_traj, **traj)
    if isinstance(arch_dest, tuple):
        arch_write, arch_final = arch_dest
    else:
        arch_write, arch_final = arch_dest, arch_dest
    r_args = argparse.Namespace(setup=str(setup_path or _norm_path(args.setup)), traj=str(t_traj), out=str(bdir),
                                seed=seed, stride=1, no_noise=bool(args.no_noise), reference_kind=args.reference_kind,
                                reference_manifest=args.reference_manifest, release_tier=tier, brightness_mode="matched",
                                seed_salt=seed_salt, hide_seed=hide_seed,
                                archive_dest=str(arch_final) if (tier == "frozen" and arch_final is not None) else None,
                                archive_write_path=str(arch_write) if (tier == "frozen" and arch_write is not None) else None)
    if render_mod.run(r_args) != 0:
        raise ValueError(f"render failed for {cid}")
    t_dst = out_tr / f"{cid}_truth.npz"
    shutil.move(str(bdir.parent / f"{bdir.name}_truth.npz"), str(t_dst))
    mpath, rpath = bdir / "manifest.json", bdir / "realism.json"
    m_sha = manifest_identity(validate_format("manifest", mpath), mpath)
    if tier == "frozen" and arch_final is not None and arch_write is not None:
        loc, f_sha, extra = "hpcc_scratch", file_sha256(arch_write), {"hpcc_archive_path": str(arch_final)}
    else:
        loc, f_sha, extra = "local", file_sha256(bdir / "frames.zip"), {}
    return ({"case_id": cid, "bundle_rel_path": str(bdir.relative_to(out_pub)), "archive_location": loc,
             "manifest_sha256": m_sha, "frames_zip_sha256": f_sha,
             "realism_sha256": file_sha256(rpath) if rpath.exists() else None, "n_sweeps": int(n_sw),
             "release_tier": tier, **extra}, t_dst)


def package_replay_set(args: argparse.Namespace) -> dict[str, Any]:
    setup_path, out_pub, out_tr = _norm_path(args.setup), _norm_path(args.out_public), _norm_path(args.out_truth)
    arch_root = _norm_path(args.archive_root) if args.archive_root else None
    vals, _ = load_setup(setup_path, required=SIMULATE_REQUIRED)
    run_name, s_sha = str(vals["experiment"]["name"]), setup_digest(setup_path)
    tol_ov = _norm_path(args.tol_override) if args.tol_override else None
    priv_p = _norm_path(args.private_seeds) if getattr(args, "private_seeds", None) else None
    validate_output_paths(out_pub, out_tr, priv_p, arch_root, tol_ov)
    def _excl(rec: dict[str, str], flat_payload: dict[str, Any] | None = None) -> dict[str, Any]:
        ex_stage = _BuildStage(out_pub, out_tr, None, set_name=f"{run_name}_replay")
        try:
            if flat_payload is not None:
                _dump(ex_stage.tr / "replay_flatness.json", flat_payload)
            write_set_manifest(ex_stage.pub, set_name=f"{run_name}_replay", source_kind="replay",
                               reference_kind=args.reference_kind, setup_sha256=s_sha, dev_cases=[],
                               held_back_dev_cases=[], frozen_cases=[], exclusions=[rec])
            enforce_local_budget(ex_stage.pub, existing_dir=out_pub)
            ex_stage.commit()
        except BaseException:
            ex_stage.rollback()
            raise
        return {"status": "excluded", "exclusion": rec}
    if excl := replay_mod.check_planar_exclusion(vals, run_name):
        return _excl(excl)
    if not args.pnas_csv:
        raise ValueError("--part replay requires --pnas-csv")
    pub_seeds = {int(args.seed_base) + i for i in range(len(PUBLIC_DEV_CASE_IDS))}
    priv_cases = (HELD_BACK_CASE_ID,) if args.dev_only else (HELD_BACK_CASE_ID, *FROZEN_CASE_IDS)
    priv = load_private_seeds(getattr(args, "private_seeds", None), required_cases=priv_cases,
                              public_seeds=pub_seeds, require_stretches=True, out_public=out_pub)
    align = replay_mod.load_alignment(Path(args.alignment_json) if args.alignment_json else None, run_name)
    sweeps, ids, xyz_m = replay_mod.load_pnas_tracks(Path(args.pnas_csv), units=str(vals["data"].get("reference_tracks_units") or "mm"))
    spans = replay_mod.find_gap_free_stretches(sweeps, xyz_m, excluded_ref_range=align["fit_sweep_range"], overlap_ref_range=align["verified_overlap_ref_range"])
    dev_req = replay_mod.required_input_sweeps(args.dev_sweeps, vals)
    # Select public dev clips FIRST (independent of private starts), then validate private starts in remaining spans
    pub_spans = replay_mod.select_disjoint_stretches(spans, [dev_req] * len(PUBLIC_DEV_CASE_IDS))
    _, rem_for_priv = replay_mod.reserve_stretches(
        sweeps, spans, {cid: int(sweeps[a]) for cid, (a, _) in zip(PUBLIC_DEV_CASE_IDS, pub_spans)},
        {cid: dev_req for cid in PUBLIC_DEV_CASE_IDS})
    pre_len = {HELD_BACK_CASE_ID: dev_req}
    if not args.dev_only and args.frozen_sweeps:
        f_req_pre = replay_mod.required_input_sweeps(int(args.frozen_sweeps), vals)
        pre_len.update({cid: f_req_pre for cid in FROZEN_CASE_IDS})
    priv_spans, rem_after_dev = replay_mod.reserve_stretches(sweeps, rem_for_priv, priv["replay_stretch_starts"], pre_len)
    dev_span_map = {**dict(zip(PUBLIC_DEV_CASE_IDS, pub_spans)), HELD_BACK_CASE_ID: priv_spans[HELD_BACK_CASE_ID]}
    stage = _BuildStage(out_pub, out_tr, arch_root, set_name=f"{run_name}_replay")
    dev_entries, dev_truths, stretch_log, flat_log = [], [], {}, {}
    try:
        for i, cid in enumerate(DEV_CASE_IDS):
            a, b = dev_span_map[cid]
            is_hb = cid == HELD_BACK_CASE_ID
            seed = priv["seeds"][cid] if is_hb else int(args.seed_base) + i
            traj, xk = replay_mod.build_replay_trajectory(xyz_m[a:b], ids, vals, n_out_sweeps=args.dev_sweeps, seed=seed)
            ent, t_dst = _render_case(args, cid, traj, args.dev_sweeps, seed, "dev", stage.pub, stage.tr, None,
                                      seed_salt=priv["salt"] if is_hb else None, hide_seed=is_hb, setup_path=setup_path)
            with np.load(t_dst, allow_pickle=False) as td:
                flat_log[cid] = replay_mod.check_replay_flatness(xk, vals, truth_pix=td["pix"], truth_in_view=td["in_view"])
            if not flat_log[cid]["passed"]:
                stage.rollback()
                return _excl({"run_name": run_name, "reason": f"replay_truth_flat failed on {cid}",
                              "stand_in_set": f"{run_name}_sim", "evidence_path": ""},
                             flat_payload=flat_log)
            dev_entries.append(ent); dev_truths.append(t_dst)
            stretch_log[cid] = {"ref_sweeps": [int(sweeps[a]), int(sweeps[b - 1])], "seed": seed}
        frozen_entries, frozen_seeds = [], {}
        if not args.dev_only:
            f_sw = int(args.frozen_sweeps) if args.frozen_sweeps else size_frozen_sweeps(dev_truths)
            if args.frozen_sweeps:
                f_span_map = {cid: priv_spans[cid] for cid in FROZEN_CASE_IDS}
            else:
                f_req = replay_mod.required_input_sweeps(f_sw, vals)
                f_span_map, _ = replay_mod.reserve_stretches(
                    sweeps, rem_after_dev, priv["replay_stretch_starts"], {cid: f_req for cid in FROZEN_CASE_IDS})
            for cid in FROZEN_CASE_IDS:
                a, b = f_span_map[cid]
                seed = priv["seeds"][cid]
                traj, xk = replay_mod.build_replay_trajectory(xyz_m[a:b], ids, vals, n_out_sweeps=f_sw, seed=seed)
                adest = stage.prepare_archive_dest(cid) if arch_root is not None else None
                ent, t_dst = _render_case(args, cid, traj, f_sw, seed, "frozen", stage.pub, stage.tr, adest,
                                          seed_salt=priv["salt"], hide_seed=True, setup_path=setup_path)
                with np.load(t_dst, allow_pickle=False) as td:
                    flat_log[cid] = replay_mod.check_replay_flatness(xk, vals, truth_pix=td["pix"], truth_in_view=td["in_view"])
                    in_v_cnt = int(np.sum(td["in_view"]))
                if not flat_log[cid]["passed"]:
                    stage.rollback()
                    return _excl({"run_name": run_name, "reason": f"replay_truth_flat failed on {cid}",
                                  "stand_in_set": f"{run_name}_sim", "evidence_path": ""},
                                 flat_payload=flat_log)
                if (not args.frozen_sweeps or args.reference_kind == "lab_run") and in_v_cnt < 10_000:
                    raise ValueError(f"BLOCKED: frozen case {cid} has < 10_000 in_view entries; increase --frozen-sweeps")
                frozen_entries.append(ent); frozen_seeds[cid] = {"seed": seed, "ref_sweeps": [int(sweeps[a]), int(sweeps[b - 1])]}
            _dump(stage.tr / "frozen_seeds.json", frozen_seeds)
        _dump(stage.tr / "replay_flatness.json", flat_log); _dump(stage.tr / "replay_stretches.json", stretch_log)
        if args.real_baseline_tracks and args.reference_manifest:
            rm_p = Path(args.reference_manifest)
            stage_baseline_tracks(Path(args.real_baseline_tracks), stage.tr / "real_baseline_tracks.npz", manifest_identity(validate_format("manifest", rm_p), rm_p))
        write_set_manifest(stage.pub, set_name=f"{run_name}_replay", source_kind="replay", reference_kind=args.reference_kind,
                           setup_sha256=s_sha, dev_cases=dev_entries, held_back_dev_cases=[HELD_BACK_CASE_ID],
                           frozen_cases=frozen_entries, exclusions=[], tol_override=tol_ov)
        enforce_local_budget(stage.pub, existing_dir=out_pub)
        stage.commit()
    except BaseException:
        stage.rollback()
        raise
    return {"status": "ok", "set_manifest": str(out_pub / "set_manifest.json"), "visual_slices": select_visual_slices(vals)}


def preview_outputs(args: argparse.Namespace) -> str:
    return f"public={args.out_public}/set_manifest.json truth={args.out_truth}/ part={args.part}"
def run(args: argparse.Namespace) -> int:
    try:
        from tempest_track import sim_sets
        out = sim_sets.package_sim_set(args) if args.part == "sim" else package_replay_set(args)
        print(json.dumps(out, indent=2)); return 0
    except (OSError, ValueError) as exc:
        print(f"REFUSED [benchmark]: {exc}\nNext: just benchmark --part {args.part} --preview"); return 2
