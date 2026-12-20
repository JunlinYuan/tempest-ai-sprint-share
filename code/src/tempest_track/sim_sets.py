"""Part 2 simulation benchmark assembly: hidden init TOMLs, planar-to-3D lift, --match & packaging."""
from __future__ import annotations

import argparse, json, math, shutil, tomllib
from pathlib import Path
from typing import Any
import numpy as np, tomli_w

from tempest_track import replay as replay_mod, simulate as sim_mod
from tempest_track.contracts import (
    SIMULATE_REQUIRED, load_setup, manifest_identity, resolve_size_classes, setup_digest, validate_format,
)

PUBLISHED_FORCE_PATH = Path("published_pair_force.json")


def fit_planar_kz(
    vals: dict[str, Any], donor_vals: dict[str, Any], real_slice_spots: list[float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Fit hidden k_z_n_m for planar-to-3D lifting holding donor slice_spacing_mm & sheet_fwhm_mm fixed."""
    sc = resolve_size_classes(vals, require_drag=True)
    m_vec, tgt_v = sc["mass_kg"], float(vals["particles"]["typical_speed_m_s"])
    t_dust = tgt_v**2 / (2.0 * sim_mod.KB_SI * float(np.mean(1.0 / m_vec)))
    dz_m = float(donor_vals["sweep"]["slice_spacing_mm"]) * 1e-3
    sig_sheet_m = float(donor_vals["optics"]["sheet_fwhm_mm"]) * 1e-3 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    residual, src = 0.0, "donor_sheet_sigma"
    if real_slice_spots and len(real_slice_spots) >= 3 and sum(real_slice_spots) > 0:
        w, idx = np.asarray(real_slice_spots, dtype=float), np.arange(len(real_slice_spots), dtype=float)
        mu = float(np.sum(idx * w) / np.sum(w))
        var_tot = float(np.sum(w * (idx - mu) ** 2) / np.sum(w)) * (dz_m**2)
        sig_z_m = math.sqrt(max(var_tot - sig_sheet_m**2, (0.25 * dz_m) ** 2))
        pred = np.exp(-0.5 * ((idx - mu) * dz_m) ** 2 / max(var_tot, 1e-18))
        pred *= float(np.sum(w) / max(float(np.sum(pred)), 1e-18))
        residual, src = float(np.sqrt(np.mean((w - pred) ** 2)) / max(float(np.max(w)), 1e-12)), "lit_slice_profile"
    else:
        sig_z_m = 0.5 * sig_sheet_m
    k_z = float(sim_mod.KB_SI * t_dust / (sig_z_m**2))
    return k_z, {"k_z_n_m": k_z, "sigma_z_m": sig_z_m, "t_dust_est_k": t_dust, "residual": residual, "source": src}


def build_sim_init_toml(
    setup_path: Path, out_init_toml: Path, *, published_force_json: Path = PUBLISHED_FORCE_PATH,
    ref_tracks_csv: Path | None = None, depth_donor: Path | None = None, planar_slice_spots: list[float] | None = None,
) -> dict[str, Any]:
    """Write a hidden simulation init TOML from published_pair_force.json + optional ref z & depth donor."""
    raw = tomllib.loads(setup_path.read_text(encoding="utf-8"))
    vals, _ = load_setup(setup_path, required=SIMULATE_REQUIRED)
    planar = bool(vals["benchmark"].get("planar_only"))
    lift_info: dict[str, Any] | None = None
    if planar and depth_donor is not None:
        d_vals, _ = load_setup(depth_donor, required=SIMULATE_REQUIRED)
        dz_mm, fwhm_mm = float(d_vals["sweep"]["slice_spacing_mm"]), float(d_vals["optics"]["sheet_fwhm_mm"])
        note_d = f"copied from depth donor {depth_donor.name} (planar-to-3D lifting)"
        raw["sweep"]["slice_spacing_mm"] = {"value": dz_mm, "source": "estimated", "note": note_d}
        raw["optics"]["sheet_fwhm_mm"] = {"value": fwhm_mm, "source": "estimated", "note": note_d}
        vals["sweep"]["slice_spacing_mm"], vals["optics"]["sheet_fwhm_mm"] = dz_mm, fwhm_mm
        _, lift_info = fit_planar_kz(vals, d_vals, planar_slice_spots)
    pub = json.loads(published_force_json.read_text(encoding="utf-8"))
    params = pub.get("parameters", pub)
    sc = resolve_size_classes(vals, require_drag=True)
    diams = [float(c["diameter_um"]) for c in vals["particles"]["size_classes"]]
    pair_d = float((pub.get("source_run") or {}).get("pair_diameter_um", pub.get("pair_diameter_um", diams[0])))
    q_idx = min(range(len(diams)), key=lambda i: abs(diams[i] - pair_d))
    q_pair = float(sc["class_charge_factor"][q_idx]) if abs(diams[q_idx] - pair_d) <= 0.5 else 1.0
    lam_m, a_yuk = float(params["lambda_m"]), float(params["A_j_m"]) / (q_pair * q_pair)
    center, c_src = sim_mod._trap_center(vals, {}).tolist(), "camera_lit_midpoint"
    if not planar and ref_tracks_csv is not None and ref_tracks_csv.exists():
        _, ids, xyz_m = replay_mod.load_pnas_tracks(ref_tracks_csv, units=str(vals["data"].get("reference_tracks_units") or "mm"))
        z_fin = xyz_m[..., 2][np.isfinite(xyz_m[..., 2])]
        if z_fin.size:
            c_cnt = sc["class_count"]
            if len(c_cnt) >= 2:
                z_lo = np.sort(z_fin)[: max(1, int(round(float(c_cnt[0]) / float(np.sum(c_cnt)) * z_fin.size)))]
                center[2], c_src = float(np.mean(z_lo)), f"ref_class0_z_mean({ref_tracks_csv.name})"
            else:
                center[2], c_src = float(np.mean(z_fin)), f"ref_z_mean({ref_tracks_csv.name})"
            if len(ids) == int(vals["particles"]["count"]):
                center[0], center[1], c_src = float(np.nanmean(xyz_m[..., 0])), float(np.nanmean(xyz_m[..., 1])), f"ref_xyz({ref_tracks_csv.name})"
    fp: dict[str, Any] = {"potential": "yukawa", "A_yuk_j_m": a_yuk, "lambda_d_m": lam_m, "rc_m": 10.0 * lam_m, "trap_center_m": center}
    if lift_info is not None:
        fp["k_z_n_m"] = float(lift_info["k_z_n_m"])
    note = f"Init from {published_force_json.name} (q_pair={q_pair}); trap_center={c_src}"
    raw.setdefault("simulation", {}).update(
        force_params={"value": fp, "source": "published, unconfirmed", "note": note},
        dust_temperature_k={"value": "", "source": "estimated", "note": "Initialized by simulate --match"})
    out_init_toml.parent.mkdir(parents=True, exist_ok=True); out_init_toml.write_text(tomli_w.dumps(raw), encoding="utf-8")
    return {"init_toml": str(out_init_toml), "force_params": fp, "trap_center_source": c_src, "lift_info": lift_info}


def package_sim_set(args: argparse.Namespace) -> dict[str, Any]:
    """Run --match, simulate + render dev (and optional frozen) cases, and write set_manifest.json."""
    from tempest_track import benchmark as bm_mod

    setup_path, out_pub, out_tr = bm_mod._norm_path(args.setup), bm_mod._norm_path(args.out_public), bm_mod._norm_path(args.out_truth)
    arch_root = bm_mod._norm_path(args.archive_root) if args.archive_root else None
    tol_ov = bm_mod._norm_path(args.tol_override) if args.tol_override else None
    priv_p = bm_mod._norm_path(args.private_seeds) if getattr(args, "private_seeds", None) else None
    bm_mod.validate_output_paths(out_pub, out_tr, priv_p, arch_root, tol_ov)
    n_ms = int(getattr(args, "match_seeds", 1))   # --match runs seed_base+1000.. and seed_base..
    pub_seeds = ({int(args.seed_base) + i for i in range(max(len(bm_mod.PUBLIC_DEV_CASE_IDS), n_ms))}
                 | {int(args.seed_base) + 1000 + j for j in range(n_ms)})
    priv_cases = (bm_mod.HELD_BACK_CASE_ID,) if args.dev_only else (bm_mod.HELD_BACK_CASE_ID, *bm_mod.FROZEN_CASE_IDS)
    priv = bm_mod.load_private_seeds(getattr(args, "private_seeds", None), required_cases=priv_cases,
                                     public_seeds=pub_seeds, require_stretches=False, out_public=out_pub)
    raw_name = str(tomllib.loads(setup_path.read_text(encoding="utf-8"))["experiment"]["name"]["value"])
    stage = bm_mod._BuildStage(out_pub, out_tr, arch_root, set_name=f"{raw_name}_sim")
    try:
        init_p = Path(args.sim_init) if args.sim_init else stage.tr / "sim_init.toml"
        if not args.sim_init:
            build_sim_init_toml(setup_path, init_p, ref_tracks_csv=Path(args.pnas_csv) if args.pnas_csv else None,
                                depth_donor=Path(args.depth_donor) if args.depth_donor else None)
        vals, _ = load_setup(init_p, required=SIMULATE_REQUIRED)
        run_name, s_sha = str(vals["experiment"]["name"]), setup_digest(init_p)
        _, fp, t_dust, hist, ok = sim_mod.match_motion(vals, vals, sweeps=args.dev_sweeps, seed=int(args.seed_base),
                                                       match_seeds=int(getattr(args, "match_seeds", 1)))
        if not ok:
            raise ValueError(f"simulate --match missed tolerance on {run_name}: {hist[-1]['errs']}")
        raw = tomllib.loads(init_p.read_text(encoding="utf-8"))
        note = f"Matched ({len(hist)-1} iters); final errs={hist[-1]['errs']}"
        raw.setdefault("simulation", {}).update(force_params={"value": fp, "source": "fitted", "note": note},
                                                dust_temperature_k={"value": t_dust, "source": "fitted", "note": note})
        matched_p = stage.tr / "matched_setup.toml"; matched_p.write_text(tomli_w.dumps(raw), encoding="utf-8")
        m_vals, _ = load_setup(matched_p, required=SIMULATE_REQUIRED)
        r_args = argparse.Namespace(**{**vars(args), "setup": str(matched_p)})
        dev_entries, dev_truths = [], []
        for i, cid in enumerate(bm_mod.DEV_CASE_IDS):
            is_hb = cid == bm_mod.HELD_BACK_CASE_ID
            seed = priv["seeds"][cid] if is_hb else int(args.seed_base) + i
            ent, t_dst = bm_mod._render_case(r_args, cid, sim_mod.run_simulation(m_vals, sweeps=args.dev_sweeps, seed=seed),
                                             args.dev_sweeps, seed, "dev", stage.pub, stage.tr, None,
                                             seed_salt=priv["salt"] if is_hb else None, hide_seed=is_hb)
            shutil.copy2(matched_p, stage.tr / f"{cid}_source.toml"); dev_entries.append(ent); dev_truths.append(t_dst)
        frozen_entries, frozen_seeds = [], {}
        if not args.dev_only:
            f_sw = int(args.frozen_sweeps) if args.frozen_sweeps else bm_mod.size_frozen_sweeps(dev_truths)
            for cid in bm_mod.FROZEN_CASE_IDS:
                seed = priv["seeds"][cid]
                adest = stage.prepare_archive_dest(cid) if arch_root is not None else None
                ent, t_dst = bm_mod._render_case(r_args, cid, sim_mod.run_simulation(m_vals, sweeps=f_sw, seed=seed),
                                                 f_sw, seed, "frozen", stage.pub, stage.tr, adest,
                                                 seed_salt=priv["salt"], hide_seed=True)
                shutil.copy2(matched_p, stage.tr / f"{cid}_source.toml")
                with np.load(t_dst, allow_pickle=False) as d:
                    if (not args.frozen_sweeps or args.reference_kind == "lab_run") and int(np.sum(d["in_view"])) < 10_000:
                        raise ValueError(f"BLOCKED: frozen case {cid} has < 10_000 in_view entries; increase --frozen-sweeps")
                frozen_entries.append(ent); frozen_seeds[cid] = {"seed": seed, "n_sweeps": f_sw}
            bm_mod._dump(stage.tr / "frozen_seeds.json", frozen_seeds)
        bm_mod._dump(stage.tr / "private_seeds_used.json", {cid: priv["seeds"][cid] for cid in priv_cases})
        if args.real_baseline_tracks and args.reference_manifest:
            rm_p = Path(args.reference_manifest)
            bm_mod.stage_baseline_tracks(Path(args.real_baseline_tracks), stage.tr / "real_baseline_tracks.npz",
                                         manifest_identity(validate_format("manifest", rm_p), rm_p))
        bm_mod.write_set_manifest(stage.pub, set_name=f"{run_name}_sim", source_kind="simulation", reference_kind=args.reference_kind,
                                  setup_sha256=s_sha, dev_cases=dev_entries, held_back_dev_cases=[bm_mod.HELD_BACK_CASE_ID],
                                  frozen_cases=frozen_entries, exclusions=[], tol_override=tol_ov)
        bm_mod.enforce_local_budget(stage.pub, existing_dir=out_pub)
        stage.commit()
    except BaseException:
        stage.rollback()
        raise
    return {"status": "ok", "set_manifest": str(out_pub / "set_manifest.json"), "matched_setup": str(out_tr / "matched_setup.toml"), "visual_slices": bm_mod.select_visual_slices(m_vals)}
