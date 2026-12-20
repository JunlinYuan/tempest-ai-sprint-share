from __future__ import annotations

import argparse, json, math, sys, tomllib
from pathlib import Path
from typing import Any
import numpy as np, pytest, tomli_w

ROOT = Path(__file__).resolve().parents[1]
from tempest_track.cli import main as cli_main  # noqa: E402
from tempest_track.contracts import (  # noqa: E402
    load_setup, map_raw_frame, validate_format,
)
from tempest_track.depth import (  # noqa: E402
    DEPTH_REQUIRED, _spot_variances, depth_from_spots, estimate_chain_position,
    group_active_spots, join_limits, match_sweep_chains, preview_outputs,
)
from tempest_track._sheet_model import SHEET_MODELS, parse_sheet_model, sheet_model_weight  # noqa: E402
from tempest_track.render import FWHM_TO_SIGMA, sheet_exposure_weight  # noqa: E402

BUNDLE = ROOT / "examples" / "shared_sim_15p"
TRUTH = ROOT / "examples" / "shared_sim_15p_truth.npz"
SPOTS_UNITS = {"t_s": "s", "x_px": "px", "y_px": "px", "brightness": "counts",
               "peak": "counts", "size_px": "px"}


def _template_setup(tmp_path: Path, name: str = "setup.toml",
                    overrides: dict[tuple[str, str], Any] | None = None,
                    base_path: Path | None = None) -> tuple[Path, dict[str, Any]]:
    raw = tomllib.loads((base_path or (ROOT / "setups" / "template.toml")).read_text(encoding="utf-8"))
    defaults: dict[tuple[str, str], Any] = {
        ("camera", "bit_depth"): 12, ("camera", "pixel_scale_mm"): [0.04, 0.05],
        ("camera", "frame_rate_hz"): 1000.0, ("camera", "exposure_us"): 400.0,
        ("camera", "origin_m"): [0.01, -0.02, 0.005], ("camera", "axis_signs"): [1, 1, -1],
        ("camera", "grey_codes"): [], ("camera", "grey_code_counts"): [],
        ("camera", "grey_linear_levels"): [], ("camera", "grey_map_rule"): "plain_linear",
        ("sweep", "frames_per_sweep"): 10, ("sweep", "sweep_pattern"): "sawtooth",
        ("sweep", "sweep_direction"): "up", ("sweep", "phase_offset_frames"): 0,
        ("sweep", "forward_slice_indices"): list(range(8)), ("sweep", "turn_slice_indices"): [8, 9],
        ("sweep", "slice_spacing_mm"): 0.15, ("optics", "sheet_fwhm_mm"): 0.36,
        ("optics", "sheet_profile"): "gaussian", ("optics", "spot_sigma_px"): 1.4,
        ("optics", "background_by_slice_counts"): [12.0] * 10, ("optics", "read_noise_counts"): 1.8,
        ("optics", "shot_noise"): False, ("optics", "gain_counts_per_e"): 2.5,
        ("particles", "typical_speed_m_s"): 0.005, ("benchmark", "planar_only"): False,
    }
    if base_path is None:
        for (s, k), v in defaults.items():
            raw[s][k]["value"] = v
    else:
        fps_b = int(raw["sweep"]["frames_per_sweep"]["value"])
        for (s, k), v in defaults.items():
            if raw[s][k]["value"] in ("", []):
                if s == "sweep" and k == "slice_spacing_mm" and base_path.name == "9p.toml":
                    continue
                if s == "optics" and k in ("sheet_fwhm_mm", "sheet_profile") and base_path.name == "9p.toml":
                    continue
                raw[s][k]["value"] = [12.0] * fps_b if k == "background_by_slice_counts" else v
    for (s, k), v in (overrides or {}).items():
        raw[s][k]["value"] = v
    p = tmp_path / name
    p.write_text(tomli_w.dumps(raw), encoding="utf-8")
    vals, _ = load_setup(p, required=DEPTH_REQUIRED)
    return p, vals


def _spots_meta(n_frames: int, setup_path: Path | str = "setup.toml") -> dict[str, Any]:
    return {"manifest_path": "manifest.json", "manifest_sha256": "a" * 64, "setup_path": str(setup_path),
            "method": "truth-as-tool:unit", "n_frames": int(n_frames), "units": dict(SPOTS_UNITS)}


def _save_spots(path: Path, spots: dict[str, np.ndarray], meta: dict[str, Any]) -> Path:
    np.savez_compressed(path, **spots, meta_json=np.array(json.dumps(meta)))
    validate_format("spots", path)
    return path


def _synth_chains(
    vals: dict[str, Any], particles: list[dict[str, float]], n_sweeps: int = 2,
    drop_ranks: set[tuple[int, int]] | None = None, xy_noise: float = 0.0, seed: int = 7,
    sat_above: float | None = None,
) -> tuple[dict[str, np.ndarray], int, list[dict[str, float]]]:
    cam, sw, opt = vals["camera"], vals["sweep"], vals["optics"]
    fps, phase = int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"])
    n_frames = phase + n_sweeps * fps + 2
    dt_f = 1.0 / float(cam["frame_rate_hz"])
    n_fwd = len(sw["forward_slice_indices"])
    duty = 0.0 if n_fwd <= 1 else float(cam["exposure_us"]) * 1e-6 * float(cam["frame_rate_hz"])
    dz, fwhm = sw.get("slice_spacing_mm"), opt.get("sheet_fwhm_mm")
    fwhm_sl = float(fwhm) / float(dz) if (dz and fwhm) else 2.2
    sig_z, prof = fwhm_sl * FWHM_TO_SIGMA, (opt.get("sheet_profile") or "gaussian")
    sig_xy = float(opt["spot_sigma_px"])
    rng = np.random.default_rng(seed)
    cols: dict[str, list[Any]] = {k: [] for k in (
        "frame", "t_s", "x_px", "y_px", "brightness", "peak", "size_px", "saturated")}
    truth_rows: list[dict[str, float]] = []
    for sw_i in range(n_sweeps):
        f_base = phase + sw_i * fps
        fwd_f = [f_base + int(sl) for sl in sw["forward_slice_indices"]]
        z_by_rk = [float(map_raw_frame(f, n_frames, sw)["z_sl"]) for f in fwd_f]
        t_by_rk = [(f + 0.5) * dt_f for f in fwd_f]
        for p in particles:
            z0, vz = p["z_sl"], p.get("vz_sl_per_fr", 0.0)
            use_rk = vals["benchmark"]["planar_only"] and (dz is None)
            coords = list(range(n_fwd)) if use_rk else z_by_rk
            oc = np.argsort(coords)
            c_s, t_s_a = np.asarray(coords, float)[oc], np.asarray(t_by_rk, float)[oc]
            t_lit = float(t_s_a[0]) if n_fwd == 1 else float(np.interp(z0, c_s, t_s_a))
            truth_rows.append({"sweep": sw_i, "t_lit": t_lit, "x_lit": p["x_px"], "y_lit": p["y_px"],
                               "z_sl": z0, "flux": p["flux"]})
            for rk, f in enumerate(fwd_f):
                if drop_ranks and (sw_i, rk) in drop_ranks:
                    continue
                c_rk = float(coords[rk])
                dt = t_by_rk[rk] - t_lit
                zp0 = z0 + vz * (dt / dt_f - 0.5 * duty)
                zp1 = z0 + vz * (dt / dt_f + 0.5 * duty)
                w = sheet_exposure_weight(zp0, zp1, c_rk - 0.5 * duty, c_rk + 0.5 * duty,
                                          sig_z, fwhm_sl, prof)
                b = p["flux"] * w
                if b < 15.0:
                    continue
                pk = b / (2.0 * math.pi * sig_xy * sig_xy)
                sat = bool(sat_above is not None and pk >= sat_above)
                if sat:
                    pk, b = float(sat_above), float(sat_above) * 2.0 * math.pi * sig_xy * sig_xy * 0.75
                x_f = p["x_px"] + p.get("vx_px_s", 0.0) * dt + float(rng.normal(0.0, xy_noise))
                y_f = p["y_px"] + p.get("vy_px_s", 0.0) * dt + float(rng.normal(0.0, xy_noise))
                for k, v in (("frame", f), ("t_s", t_by_rk[rk]), ("x_px", x_f), ("y_px", y_f),
                             ("brightness", b), ("peak", pk), ("size_px", sig_xy), ("saturated", sat)):
                    cols[k].append(v)
    dtypes = {"frame": np.int64, "t_s": np.float64, "x_px": np.float64, "y_px": np.float64,
              "brightness": np.float64, "peak": np.float64, "size_px": np.float64, "saturated": np.bool_}
    return {k: np.asarray(v, dtypes[k]) for k, v in cols.items()}, n_frames, truth_rows


def test_group_active_spots_and_match_chains(tmp_path: Path) -> None:
    _, vals = _template_setup(tmp_path, overrides={("sweep", "phase_offset_frames"): 2})
    spots, nf, _ = _synth_chains(
        vals, [{"x_px": 50.0, "y_px": 50.0, "z_sl": 3.5, "flux": 2000.0}], n_sweeps=1, drop_ranks={(0, 3)})
    # Add partial_sweep frame 0 and turn frame 10.
    extra = {k: np.asarray(v, spots[k].dtype) for k, v in (
        ("frame", [0, 10]), ("t_s", [0.5e-3, 10.5e-3]), ("x_px", [50.0, 50.0]), ("y_px", [50.0, 50.0]),
        ("brightness", [500.0, 500.0]), ("peak", [50.0, 50.0]), ("size_px", [1.4, 1.4]),
        ("saturated", [False, False]))}
    spots2 = {k: np.concatenate([spots[k], extra[k]]) for k in spots}
    by_sw, info_i = group_active_spots(spots2, nf, vals["sweep"])
    assert list(by_sw.keys()) == [0] and 3 not in by_sw[0]
    # fwhm_sl = 2.4 -> bridges 1-slice gap (rank 3 dropped).
    chains_1 = match_sweep_chains(by_sw[0], spots2, info_i, vals, full_scale=4095.0, fwhm_sl=2.4)
    assert len(chains_1) == 1 and list(chains_1[0]) == sorted(chains_1[0])
    # Drop 2 consecutive slices (ranks 3 and 4): split at fwhm_sl=2.4, bridged at fwhm_sl=4.5.
    spots_g2, nf2, _ = _synth_chains(
        vals, [{"x_px": 50.0, "y_px": 50.0, "z_sl": 3.5, "flux": 3000.0}], n_sweeps=1,
        drop_ranks={(0, 3), (0, 4)})
    by2, inf2 = group_active_spots(spots_g2, nf2, vals["sweep"])
    assert len(match_sweep_chains(by2[0], spots_g2, inf2, vals, full_scale=4095.0, fwhm_sl=2.4)) == 2
    assert len(match_sweep_chains(by2[0], spots_g2, inf2, vals, full_scale=4095.0, fwhm_sl=4.5)) == 1
    assert len(match_sweep_chains(by2[0], spots_g2, inf2, vals, full_scale=4095.0, fwhm_sl=None)) == 2
    # Non-uniform slice clock across a bridged gap: another particle observes slice 1 at 1 ms (not 2 ms).
    sp_gap, vals_g = _template_setup(tmp_path, "gap_clk.toml")
    s_gap = {
        "frame": np.array([0, 2, 0, 1, 2], np.int64),
        "t_s": np.array([0.0, 4e-3, 0.0, 1e-3, 4e-3]),
        "x_px": np.array([20.0, 20.0, 80.0, 80.0, 80.0]),
        "y_px": np.array([20.0, 20.0, 80.0, 80.0, 80.0]),
        "brightness": np.array([500.0, 500.0, 500.0, 900.0, 500.0]),
        "peak": np.array([50.0, 50.0, 50.0, 90.0, 50.0]),
        "size_px": np.full(5, 1.4), "saturated": np.zeros(5, np.bool_),
    }
    ag, _ = depth_from_spots(s_gap, _spots_meta(10, sp_gap), vals_g, setup_path=sp_gap)
    assert ag["t_s"].size == 2 and np.allclose(ag["t_s"], 1e-3, atol=1e-6)


def test_short_chains_after_a_chain_end_are_joined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One particle's spots that the matching gate (about 2 px here) leaves as one- or two-spot chains in the slices
    after its chain's end, within 5 sigma (7 px), are joined to that chain; 8 px away a spot stays apart."""
    _, vals = _template_setup(tmp_path)

    def chains(xs: list[float], fr: list[int] | None = None) -> list[list[int]]:
        n, f = len(xs), np.asarray(fr if fr is not None else range(len(xs)), np.int64)
        b = np.array([300.0, 800.0, 1000.0, 800.0, 600.0, 500.0, 400.0, 300.0])[f]
        s = {"frame": f, "t_s": (f + 0.5) * 1e-3, "x_px": np.asarray(xs),
             "y_px": np.full(n, 50.0), "brightness": b, "peak": b / (2.0 * math.pi * 1.4 ** 2),
             "size_px": np.full(n, 1.4), "saturated": np.zeros(n, np.bool_)}
        by_sw, info_i = group_active_spots(s, 12, vals["sweep"])
        return sorted(sorted(int(i) for i in c) for c in match_sweep_chains(
            by_sw[0], s, info_i, vals, full_scale=4095.0, fwhm_sl=2.4))
    one, frag = [50.0] * 5 + [54.0], [50.0] * 5 + [54.0, 54.0, 58.0]  # one spot; a two-spot and a one-spot fragment
    assert chains(one) == [list(range(6))] and chains(frag) == [list(range(8))]
    assert len(chains([50.0] * 5 + [58.0])) == 2
    two = [0, 1, 2, 3, 4, 5, 5]  # two spots compete for one chain end: the nearer joins, in either input order
    assert chains([50.0] * 5 + [54.0, 56.0], two) == [[0, 1, 2, 3, 4, 5], [6]]
    assert chains([50.0] * 5 + [56.0, 54.0], two) == [[0, 1, 2, 3, 4, 6], [5]]
    monkeypatch.setattr("tempest_track.depth._join_short_chains", lambda ch, *a: ch)
    assert len(chains(one)) == 2 and len(chains(frag)) == 3  # the matching gate alone leaves them apart


def test_short_chain_near_two_chain_ends_stays_apart(tmp_path: Path) -> None:
    """A particle seen in one slice, 2.15 and 1.85 px from two other particles' end spots (both within 5 sigma), is
    joined to neither: three chains stay three, also when a fourth particle's spot (17.5 px) then joins one of those
    chains and moves its end. With one end in reach it joins; the tracker limits replace the defaults (5 spot widths,
    2 spots)."""
    _, vals = _template_setup(tmp_path)
    vals["optics"]["spot_sigma_px"] = sig = 0.49389601897617935

    def chains(x: list[float], join: tuple[float, int] | None = None) -> list[list[int]]:
        n = len(x); f = np.array([0, 1, 2, 0, 1, 2, 3, 3][:n], np.int64)
        b = np.array([400.0, 800, 1000, 350, 780, 950, 500, 500][:n])
        s = {"frame": f, "t_s": (f + 0.5) * 1e-3, "x_px": np.asarray(x), "y_px": np.full(n, 20.0),
             "brightness": b, "peak": b, "size_px": np.full(n, 0.494), "saturated": np.zeros(n, np.bool_)}
        by_sw, info_i = group_active_spots(s, 12, vals["sweep"])
        return sorted(sorted(int(i) for i in c) for c in match_sweep_chains(
            by_sw[0], s, info_i, vals, full_scale=4095.0, fwhm_sl=1.844, join=join))
    assert chains([19.4] * 3 + [23.4] * 3 + [21.55]) == [[0, 1, 2], [3, 4, 5], [6]]
    assert chains([19.4] * 3 + [23.4] * 3 + [21.55, 17.5]) == [[0, 1, 2, 7], [3, 4, 5], [6]]
    assert chains([19.4] * 3 + [30.0] * 3 + [21.55]) == [[0, 1, 2, 6], [3, 4, 5]]
    assert chains([19.4] * 3 + [30.0] * 3 + [21.55], join=(2.0, 2)) == [[0, 1, 2], [3, 4, 5], [6]]
    assert join_limits(vals) == (5 * sig, 2)
    assert join_limits(vals, {"join_radius_px": 3.0, "join_max_spots": 4}) == (3.0, 4)


def test_estimate_chain_edge_cases(tmp_path: Path) -> None:
    _, vals = _template_setup(tmp_path)
    spots = {
        "frame": np.array([2, 3, 4], np.int64), "t_s": np.array([2.5e-3, 3.5e-3, 4.5e-3]),
        "x_px": np.array([10.0, 10.6, 11.2]), "y_px": np.array([20.0, 20.0, 20.0]),
        "brightness": np.array([400.0, 900.0, 400.0]), "peak": np.array([40.0, 90.0, 40.0]),
        "size_px": np.array([1.4, 1.4, 1.4]), "saturated": np.array([True, True, True]),
    }
    info_i = {0: (2, 2.0, 2), 1: (3, 3.0, 3), 2: (4, 4.0, 4)}
    # Single-slice chain: t_s == exposure midpoint.
    e1 = estimate_chain_position(np.array([1]), spots, info_i, vals, planar=False, fwhm_sl=2.4,
                                 prof="gaussian", duty=0.4, full_scale=4095.0, n_fwd=8)
    assert e1["t_s"] == pytest.approx(3.5e-3) and e1["z_sl"] == 3.0 and e1["n_slices"] == 1
    # All-saturated fallback: brightness-weighted centroid and max(bs).
    es = estimate_chain_position(np.array([0, 1, 2]), spots, info_i, vals, planar=False, fwhm_sl=2.4,
                                 prof="gaussian", duty=0.4, full_scale=4095.0, n_fwd=8)
    assert es["z_sl"] == pytest.approx(3.0) and es["brightness"] == pytest.approx(900.0)
    # 2-slice ridge preserves unequal weights; typical_speed=0 gives exact weighted mean.
    sp2 = {k: v[:2].copy() for k, v in spots.items()}
    sp2["saturated"][:] = False; sp2["brightness"] = np.array([2000.0, 100.0])
    e_hi = estimate_chain_position(np.array([0, 1]), sp2, info_i, vals, planar=False, fwhm_sl=2.4,
                                   prof="gaussian", duty=0.4, full_scale=4095.0, n_fwd=8)
    sp2b = {k: v.copy() for k, v in sp2.items()}; sp2b["brightness"] = np.array([100.0, 2000.0])
    e_lo = estimate_chain_position(np.array([0, 1]), sp2b, info_i, vals, planar=False, fwhm_sl=2.4,
                                   prof="gaussian", duty=0.4, full_scale=4095.0, n_fwd=8)
    assert e_hi["x_px"] < e_lo["x_px"]
    _, vals0 = _template_setup(tmp_path, "s0.toml", overrides={("particles", "typical_speed_m_s"): 0.0})
    e0 = estimate_chain_position(np.array([0, 1]), sp2, info_i, vals0, planar=False, fwhm_sl=2.4,
                                 prof="gaussian", duty=0.4, full_scale=4095.0, n_fwd=8)
    _, vxy = _spot_variances(np.array([0, 1]), np.array([2, 3]), sp2, vals0, 4095.0)
    w = 1.0 / vxy
    assert e0["x_px"] == pytest.approx(float((w @ sp2["x_px"]) / np.sum(w)))


def test_split_sheet_depth_fit(tmp_path: Path) -> None:
    """Optional optics.sheet_fwhm_up_mm / sheet_fwhm_down_mm: a crossing lit by a split sheet (0.45 mm FWHM half towards
    higher slice index, 0.27 mm the other, slice 0.15 mm) at depth 3.3 slices is fitted at 3.3 with the halves; without
    them the symmetric fit is off by more than 0.1 slice. One half alone, or halves with a tophat sheet, is refused."""
    from tempest_track.depth import _validate_inputs, sheet_halves_sl
    half = {("optics", "sheet_fwhm_up_mm"): 0.45, ("optics", "sheet_fwhm_down_mm"): 0.27}
    _, vals = _template_setup(tmp_path)
    _, v_sp = _template_setup(tmp_path, "split.toml", overrides=half)
    su, sd = sheet_halves_sl(v_sp)
    assert sheet_halves_sl(vals) is None and (su, sd) == pytest.approx((3.0 * FWHM_TO_SIGMA, 1.8 * FWHM_TO_SIGMA))
    n = 8
    b = np.array([1000.0 * sheet_exposure_weight(3.3, 3.3, i - 0.2, i + 0.2, 2.4 * FWHM_TO_SIGMA, 2.4, "gaussian",
                                                 sigma_up=su, sigma_down=sd) for i in range(n)])
    spots = {"frame": np.arange(n, dtype=np.int64), "t_s": (np.arange(n) + 0.5) * 1e-3, "x_px": np.full(n, 10.0),
             "y_px": np.full(n, 20.0), "brightness": b, "peak": b / 10, "size_px": np.full(n, 1.4),
             "saturated": np.zeros(n, bool)}
    info_i = {i: (i, float(i), i) for i in range(n)}
    z = [estimate_chain_position(np.arange(n), spots, info_i, v, planar=False, fwhm_sl=2.4, prof="gaussian",
                                 duty=0.4, full_scale=4095.0, n_fwd=n)["z_sl"] for v in (v_sp, vals)]
    assert z[0] == pytest.approx(3.3, abs=1e-3) and abs(z[1] - 3.3) > 0.1
    empty = {k: np.array([], dtype=spots[k].dtype) for k in spots}
    for bad in ({"sheet_fwhm_up_mm": 0.45, "sheet_fwhm_down_mm": None},
                {"sheet_fwhm_up_mm": 0.45, "sheet_fwhm_down_mm": 0.27, "sheet_profile": "tophat"}):
        with pytest.raises(ValueError, match="go together"):
            _validate_inputs(empty, _spots_meta(10), {**vals, "optics": {**vals["optics"], **bad}})



def test_sheet_exponents_depth_fit(tmp_path: Path) -> None:
    """Optional optics.sheet_exponents: a crossing lit by a split sheet whose upper half is exp(-|d/w|^1.3) is fitted
    at its depth (3.3 slices) with the exponents and off by more than 0.005 slice with Gaussian halves; [2, 2] gives the
    same depth as no exponents, byte for byte."""
    half = {("optics", "sheet_fwhm_up_mm"): 0.45, ("optics", "sheet_fwhm_down_mm"): 0.27}
    _, v_sp = _template_setup(tmp_path, "split.toml", overrides=half)
    v_gg, v_22 = ({**v_sp, "optics": {**v_sp["optics"], "sheet_exponents": e}} for e in ([1.3, 2.0], [2.0, 2.0]))
    su, sd = 3.0 * FWHM_TO_SIGMA, 1.8 * FWHM_TO_SIGMA
    n = 8
    b = np.array([1000.0 * sheet_exposure_weight(3.3, 3.3, i - 0.2, i + 0.2, 2.4 * FWHM_TO_SIGMA, 2.4, "gaussian",
                                                 sigma_up=su, sigma_down=sd, betas=(1.3, 2.0)) for i in range(n)])
    spots = {"frame": np.arange(n, dtype=np.int64), "t_s": (np.arange(n) + 0.5) * 1e-3, "x_px": np.full(n, 10.0),
             "y_px": np.full(n, 20.0), "brightness": b, "peak": b / 10, "size_px": np.full(n, 1.4),
             "saturated": np.zeros(n, bool)}
    info_i = {i: (i, float(i), i) for i in range(n)}
    z = [estimate_chain_position(np.arange(n), spots, info_i, v, planar=False, fwhm_sl=2.4, prof="gaussian",
                                 duty=0.4, full_scale=4095.0, n_fwd=n)["z_sl"] for v in (v_gg, v_sp, v_22)]
    assert z[0] == pytest.approx(3.3, abs=1e-3) and abs(z[1] - 3.3) > 0.005 and z[2] == z[1]

def test_axial_vz_crossings_and_nonzero_bg_near_sat(tmp_path: Path) -> None:
    sp_toml, vals = _template_setup(tmp_path, overrides={
        ("optics", "background_by_slice_counts"): [20.0] * 10, ("camera", "bit_depth"): 8})
    # Both +vz and -vz, plus one clipped/asymmetric crossing.
    pts = [{"x_px": 40.0, "y_px": 40.0, "z_sl": 3.6, "flux": 1200.0, "vz_sl_per_fr": 0.12},
           {"x_px": 90.0, "y_px": 40.0, "z_sl": 3.8, "flux": 1200.0, "vz_sl_per_fr": -0.12},
           {"x_px": 140.0, "y_px": 40.0, "z_sl": 3.7, "flux": 4500.0, "vz_sl_per_fr": 0.10}]
    spots, nf, tr = _synth_chains(vals, pts, n_sweeps=1, sat_above=230.0)
    arrs, _ = depth_from_spots(spots, _spots_meta(nf, sp_toml), vals, setup_path=sp_toml)
    dt_f = 1.0 / float(vals["camera"]["frame_rate_hz"])
    assert arrs["z_sl"].size == 3
    for row_t in tr:
        j = int(np.argmin(np.hypot(arrs["x_px"] - row_t["x_lit"], arrs["y_px"] - row_t["y_lit"])))
        assert abs(float(arrs["z_sl"][j]) - row_t["z_sl"]) <= 0.20
        assert abs(float(arrs["t_s"][j]) - row_t["t_lit"]) / dt_f <= 0.20
    # Nonzero-bg spot just below saturation (peak=234 + bg=20 = 254 < 255, saturated=False): not censored.
    sp_nb, nf_nb, _ = _synth_chains(vals, [{"x_px": 60.0, "y_px": 60.0, "z_sl": 3.3, "flux": 2800.0}],
                                    n_sweeps=1, sat_above=235.0)
    assert not bool(np.any(sp_nb["saturated"]))
    a_nb, _ = depth_from_spots(sp_nb, _spots_meta(nf_nb, sp_toml), vals, setup_path=sp_toml)
    assert abs(float(a_nb["z_sl"][0]) - 3.3) < 0.01 and abs(float(a_nb["brightness"][0]) - 2800.0) < 30.0


def _sp(m: str = "split_gg_quartic", wu: float = 0.08, wd: float = 0.05, bu: float = 1.5, bd: float = 2.0, qu: float = 0.0, qd: float = 0.3) -> dict[str, Any]:
    return dict(model=m, width_up_mm=wu, width_down_mm=wd, beta_up=bu, beta_down=bd, cutoff_up=qu, cutoff_down=qd, turn_span_scale=1.0, turn_center_shift_sl=0.0)


def _sheet_spots(vals: dict[str, Any], pts: list[dict[str, Any]], n_sweeps: int = 2) -> tuple[dict[str, np.ndarray], int]:
    cam, sw = vals["camera"], vals["sweep"]; fps, dt_f, fwd = int(sw["frames_per_sweep"]), 1.0 / float(cam["frame_rate_hz"]), sw["forward_slice_indices"]
    nf, hd = n_sweeps * fps + 1, (0.0 if len(fwd) <= 1 else 0.5 * float(cam["exposure_us"]) * 1e-6 * float(cam["frame_rate_hz"]))
    sm = parse_sheet_model(vals["optics"], float(sw["slice_spacing_mm"]), len(fwd)); assert sm is not None
    rows = []
    for s in range(n_sweeps):
        for sl in fwd:
            f = s * fps + int(sl); zc = float(map_raw_frame(f, nf, sw)["z_sl"])
            for p in pts:
                if (b := p["flux"] * sheet_model_weight(p["z_sl"], p["z_sl"], zc - hd, zc + hd, sm)) < 15.0: continue
                sat = bool(p.get("sat_above") is not None and b >= p["sat_above"]); bo = float(p.get("sat_cap", p["sat_above"])) if sat else b
                rows.append((f, (f + 0.5) * dt_f, p["x_px"], p["y_px"], bo, bo / 10.0, float(vals["optics"]["spot_sigma_px"]), sat))
    keys = (("frame", np.int64), ("t_s", np.float64), ("x_px", np.float64), ("y_px", np.float64), ("brightness", np.float64), ("peak", np.float64), ("size_px", np.float64), ("saturated", np.bool_))
    return {k: np.asarray([r[j] for r in rows], dt) for j, (k, dt) in enumerate(keys)}, nf


def test_sheet_params_known_answer_all_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    sp_toml, vals = _template_setup(tmp_path, overrides={("sweep", "slice_spacing_mm"): 0.10, ("optics", "sheet_fwhm_mm"): 0.12})
    specs = [_sp("sym_gaussian", 0.08, 0.08, 2.0, 2.0, 0.0, 0.0), _sp("split_gaussian", 0.09, 0.06, 2.0, 2.0, 0.0, 0.0), _sp("split_gg", 0.09, 0.06, 1.4, 2.4, 0.0, 0.0), _sp()]
    assert [s["model"] for s in specs] == list(SHEET_MODELS)
    for sp in specs:
        v_sp = {**vals, "optics": {**vals["optics"], "sheet_params": sp}}
        spots, nf = _sheet_spots(v_sp, [{"x_px": 40.0, "y_px": 50.0, "z_sl": 3.35, "flux": 2500.0}], n_sweeps=2)
        arrs, _ = depth_from_spots(spots, _spots_meta(nf, sp_toml), v_sp, setup_path=sp_toml, workers=2)
        assert arrs["sweep"].size == 2 and np.all(np.abs(arrs["z_sl"] - 3.35) < 1e-3) and np.all(np.abs(arrs["brightness"] - 2500.0) / 2500.0 < 5e-3)
    v_th = {**vals, "optics": {**vals["optics"], "sheet_profile": "tophat", "sheet_params": specs[3]}}
    spots_s, nf_s = _sheet_spots(v_th, [{"x_px": 40.0, "y_px": 50.0, "z_sl": 6.75, "flux": 2500.0, "sat_above": 1700.0, "sat_cap": 1500.0},
                                        {"x_px": 100.0, "y_px": 50.0, "z_sl": 3.35, "flux": 2500.0, "sat_above": 15.0, "sat_cap": 90.0}], n_sweeps=2)
    m0 = (spots_s["x_px"] < 70.0) & (spots_s["frame"] < 10); mfb0 = (spots_s["x_px"] > 70.0) & (spots_s["frame"] < 10)
    assert np.any(spots_s["saturated"][m0]) and int(np.sum(~spots_s["saturated"][m0])) >= 2 and int(np.max(spots_s["frame"][m0 & ~spots_s["saturated"]])) < int(np.min(spots_s["frame"][m0 & spots_s["saturated"]]))
    arr_s, _ = depth_from_spots(spots_s, _spots_meta(nf_s, sp_toml), v_th, setup_path=sp_toml, workers=2)
    mf, mb, z_fb = arr_s["x_px"] < 70.0, arr_s["x_px"] > 70.0, float(np.average(spots_s["frame"][mfb0], weights=spots_s["brightness"][mfb0]))
    assert np.sum(mf) == 2 and np.all(np.abs(arr_s["z_sl"][mf] - 6.75) < 1e-3) and np.all(np.abs(arr_s["brightness"][mf] - 2500.0) / 2500.0 < 5e-3)
    assert np.sum(mb) == 2 and np.allclose(arr_s["brightness"][mb], 90.0) and np.allclose(arr_s["z_sl"][mb], z_fb)


def test_sheet_params_interactions_and_other_regimes(tmp_path: Path) -> None:
    sp_toml, vals = _template_setup(tmp_path, overrides={("sweep", "slice_spacing_mm"): 0.10, ("optics", "sheet_fwhm_mm"): 0.12})
    raw_t = tomllib.loads((ROOT / "setups" / "template.tracker.toml").read_text(encoding="utf-8"))
    raw_t["depth"]["symmetric_sheet"]["value"] = True; (tmp_path / "sym.tracker.toml").write_text(tomli_w.dumps(raw_t), encoding="utf-8")
    v_sp = {**vals, "optics": {**vals["optics"], "sheet_params": _sp()}}
    spots, nf = _sheet_spots(v_sp, [{"x_px": 50.0, "y_px": 50.0, "z_sl": 3.35, "flux": 2500.0}], n_sweeps=1)
    a_sym, _ = depth_from_spots(spots, _spots_meta(nf, sp_toml), v_sp, setup_path=tmp_path / "sym.toml")
    assert a_sym["sweep"].size == 1 and abs(float(a_sym["z_sl"][0]) - 3.35) < 1e-3
    v_th = {**v_sp, "optics": {**v_sp["optics"], "sheet_profile": "tophat", "sheet_fwhm_mm": 0.01}}
    sp_h, nf_h = _sheet_spots(v_th, [{"x_px": 50.0, "y_px": 50.0, "z_sl": 6.75, "flux": 3000.0, "sat_above": 1700.0, "sat_cap": 300.0}], n_sweeps=1)
    i_sat = int(np.flatnonzero(sp_h["saturated"])[0])
    sp_dup = {k: np.concatenate([sp_h[k], np.asarray([v], sp_h[k].dtype)]) for k, v in (
        ("frame", sp_h["frame"][i_sat]), ("t_s", sp_h["t_s"][i_sat]), ("x_px", 52.5), ("y_px", 50.0), ("brightness", 1800.0), ("peak", 180.0), ("size_px", 1.4), ("saturated", False))}
    a_cc, _ = depth_from_spots(sp_dup, _spots_meta(nf_h, sp_toml), v_th, setup_path=sp_toml, chain_cleanup=True)
    a_leg, _ = depth_from_spots(sp_dup, _spots_meta(nf_h, sp_toml), {**vals, "optics": {**vals["optics"], "sheet_profile": "tophat", "sheet_fwhm_mm": 0.01}}, setup_path=sp_toml, chain_cleanup=True)
    assert a_cc["sweep"].size == 1 and abs(float(a_cc["z_sl"][0]) - 6.75) < 1e-3 and a_leg["sweep"].size == 2
    sp_dn, v_dn = _template_setup(tmp_path, "dn.toml", overrides={
        ("sweep", "frames_per_sweep"): 16, ("sweep", "forward_slice_indices"): list(range(14)), ("sweep", "turn_slice_indices"): [14, 15], ("sweep", "sweep_direction"): "down",
        ("sweep", "slice_spacing_mm"): 0.08, ("optics", "sheet_fwhm_mm"): 0.24, ("optics", "background_by_slice_counts"): [12.0] * 16, ("camera", "frame_rate_hz"): 2500.0, ("camera", "exposure_us"): 180.0})
    sp_w = _sp("split_gg_quartic", 0.272, 0.048, 1.2, 2.5, 0.0, 0.3); sm_w = parse_sheet_model({"sheet_params": sp_w}, 0.08, 14)
    assert sm_w is not None and abs(sm_w.d_cm) > 0.5 and math.isclose(sm_w.h_up + sm_w.h_down, 4.0, abs_tol=1e-9)
    v_dn_w = {**v_dn, "optics": {**v_dn["optics"], "sheet_params": sp_w}}
    spots_w, nf_w = _sheet_spots(v_dn_w, [{"x_px": 60.0, "y_px": 60.0, "z_sl": 6.35, "flux": 3000.0}], n_sweeps=1)
    a_w, _ = depth_from_spots(spots_w, _spots_meta(nf_w, sp_dn), v_dn_w, setup_path=sp_dn); assert a_w["sweep"].size == 1 and abs(float(a_w["z_sl"][0]) - 6.35) < 1e-3


def test_sheet_params_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _sp("sym_gaussian", 0.12, 0.12, 2.0, 2.0, 0.0, 0.0); bad_sp = {**good, "beta_up": 0.5}
    sp_p, vals = _template_setup(tmp_path, "pl.toml", overrides={("benchmark", "planar_only"): True})
    raw = tomllib.loads(sp_p.read_text(encoding="utf-8")); raw["optics"]["sheet_params"] = {"value": good, "source": "fitted", "note": ""}
    sp_p.write_text(tomli_w.dumps(raw), encoding="utf-8"); vals["optics"]["sheet_params"] = good
    empty = {k: np.empty(0, np.int64 if k == "frame" else np.bool_ if k == "saturated" else np.float64) for k in ("frame", "t_s", "x_px", "y_px", "brightness", "peak", "size_px", "saturated")}
    ep = _save_spots(tmp_path / "e.npz", empty, _spots_meta(12, sp_p))
    with pytest.raises(ValueError, match="needs 3D depth"): depth_from_spots(empty, _spots_meta(12, sp_p), vals, setup_path=sp_p)
    raw["benchmark"]["planar_only"]["value"] = False; raw["optics"]["sheet_params"]["value"] = bad_sp
    bad_p = tmp_path / "bad.toml"; bad_p.write_text(tomli_w.dumps(raw), encoding="utf-8")
    v_bad = {**vals, "benchmark": {**vals["benchmark"], "planar_only": False}, "optics": {**vals["optics"], "sheet_params": bad_sp}}
    with pytest.raises(ValueError, match="beta_up"): depth_from_spots(empty, _spots_meta(12, bad_p), v_bad, setup_path=bad_p)
    for tag, cfg, needle in (("planar", sp_p, "needs 3D depth"), ("bad_beta", bad_p, "beta_up")):
        od = tmp_path / f"out_{tag}"; capsys.readouterr()
        assert cli_main(["track", "--only", "depth", "--setup", str(cfg), "--input", str(ep), "--out", str(od)]) == 2
        out = capsys.readouterr().out; assert "REFUSED [depth]:" in out and needle in out and not od.exists()
