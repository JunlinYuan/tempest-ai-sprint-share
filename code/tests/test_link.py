from __future__ import annotations

import ast, importlib.util, json, sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tomli_w
import tomllib
from trackpy.linking.utils import SubnetOversizeException

from tempest_track import _link_frames, _link_motion, cli, link
from tempest_track.contracts import (
    file_sha256, load_setup, pixels_to_meters, resolve_local_path, tracker_settings_path, validate_format,
)

_SHA = "a" * 64
_POS_UNITS = {"t_s": "s", "x_px": "px", "y_px": "px", "z_sl": "sl", "brightness": "counts"}
# The table of the corrections measured on the simulated 15-particle set (link.correction_scales), read from the tracker of Proposed.
_SCALES = tomllib.loads((Path(__file__).resolve().parents[1] / "setups/proposed/run_1001.tracker.toml").read_text(encoding="utf-8"))["link"]["correction_scales"]["value"]


def _base_setup(*, planar: bool = False, dz_mm: float | None = 0.125, px_mm: Any = 0.05,
                rate_hz: float = 200.0, origin: list[float] | None = None,
                signs: list[int] | None = None) -> dict[str, Any]:
    return {
        "camera": {"pixel_scale_mm": px_mm, "origin_m": origin or [0.0, 0.0, 0.0],
                   "axis_signs": signs or [1, 1, 1]},
        "sweep": {"sweep_rate_hz": rate_hz, "slice_spacing_mm": dz_mm},
        "benchmark": {"planar_only": planar},
    }


def _meta(setup: dict[str, Any], *, planar: bool | None = None, dz_m: float | None = None,
          manifest_path: str = "manifest.json") -> dict[str, Any]:
    pl = (bool(setup["benchmark"]["planar_only"]) or (setup["sweep"]["slice_spacing_mm"] is None)
          if planar is None else planar)
    px = setup["camera"]["pixel_scale_mm"]
    px_m = [p * 1e-3 for p in px] if isinstance(px, list) else float(px) * 1e-3
    s_dz = setup["sweep"]["slice_spacing_mm"]
    dz_val = None if (pl and dz_m is None) else (dz_m if dz_m is not None else float(s_dz) * 1e-3)
    return {
        "manifest_path": manifest_path, "manifest_sha256": _SHA, "method": "truth-as-tool",
        "setup_path": "setup.toml", "units": dict(_POS_UNITS), "planar_only": pl,
        "pixel_scale_m": px_m, "slice_spacing_m": dz_val,
        "origin_m": list(setup["camera"]["origin_m"]), "axis_signs": list(setup["camera"]["axis_signs"]),
    }


def _m_to_img(xyz_m: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ox, oy, oz = meta["origin_m"]
    sx, sy, sz = meta["axis_signs"]
    px = meta["pixel_scale_m"]
    px_x, px_y = (px[0], px[1]) if isinstance(px, list) else (px, px)
    x_px = (xyz_m[:, 0] - ox) / (sx * px_x) - 0.5
    y_px = (xyz_m[:, 1] - oy) / (sy * px_y) - 0.5
    if meta["planar_only"]:
        z_sl = np.full(xyz_m.shape[0], np.nan)
    else:
        z_sl = (xyz_m[:, 2] - oz) / (sz * float(meta["slice_spacing_m"])) - 0.5
    return x_px, y_px, z_sl


def _pos_dict(
    sw: list[int], ts: list[float], xyz_m: np.ndarray, meta: dict[str, Any],
) -> dict[str, np.ndarray]:
    x_px, y_px, z_sl = _m_to_img(xyz_m, meta)
    n = len(sw)
    return {"sweep": np.array(sw, np.int64), "t_s": np.array(ts, float), "x_px": x_px, "y_px": y_px,
            "z_sl": z_sl, "brightness": np.full(n, 500.0), "n_slices": np.ones(n, np.int64)}


def test_preassignment_displacement_cap_and_order() -> None:
    setup = _base_setup(rate_hz=100.0)
    meta = _meta(setup)
    cfg = {"search_radius_mm": 1.0, "memory_sweeps": 0}
    # Fast particle moving +0.8 mm/sweep: frame 0 x=0, frame 1 x=0.8 (predicts 1.6 at frame 2).
    # Frame 2: cand A at 1.85 mm (0.25 mm from pred, 1.05 > 1.0 mm from prev!) and B at 1.20 mm (admissible).
    xyz = np.array([[0.0, 0.0, 0.0], [0.8e-3, 0.0, 0.0], [1.85e-3, 0.0, 0.0], [1.20e-3, 0.0, 0.0]])
    tr, _ = link.link_positions(_pos_dict([0, 1, 2, 2], [0.0, 0.01, 0.02, 0.02], xyz, meta), meta, setup, cfg)
    tid = tr["track_id"]
    assert np.all(tid >= 0) and set(tid.tolist()) == {0, 1}
    assert tid[0] == tid[1] == tid[3] and tid[2] != tid[1]  # rejects 1.85 mm, links 1.20 mm, keeps order
    # All candidates beyond search_radius_mm -> breaks cleanly and starts new track
    xyz_far = np.array([[0.0, 0.0, 0.0], [0.8e-3, 0.0, 0.0], [1.85e-3, 0.0, 0.0]])
    tr2, _ = link.link_positions(_pos_dict([0, 1, 2], [0.0, 0.01, 0.02], xyz_far, meta), meta, setup, cfg)
    assert tr2["track_id"].tolist() == [0, 0, 1]
    # Actual-time residual > sr (even when obs disp <= sr and nominal residual <= sr) must be pruned
    xyz_ot = np.array([[0.0, 0.0, 0.0], [0.9e-3, 0.0, 0.0], [0.85e-3, 0.0, 0.0]])
    tr3, _ = link.link_positions(_pos_dict([0, 1, 2], [0.0, 0.01, 0.029], xyz_ot, meta), meta, setup, cfg)
    assert tr3["track_id"].tolist() == [0, 0, 1]


def test_births_deaths_and_memory_boundary() -> None:
    setup = _base_setup(rate_hz=200.0)
    meta = _meta(setup)
    cfg = {"search_radius_mm": 0.5, "memory_sweeps": 2}
    # P0 survives 2-sweep empty gap (0->3) and breaks across 3-sweep empty gap (3->7); P1 born at 3, length-1
    xyz = np.array([[0.0, 0.0, 0.0], [0.1e-3, 0.0, 0.0], [1.5e-3, 0.0, 0.0], [0.15e-3, 0.0, 0.0]])
    tr, _ = link.link_positions(
        _pos_dict([0, 3, 3, 7], [0.0, 0.015, 0.015, 0.035], xyz, meta), meta, setup, cfg
    )
    assert tr["track_id"][0] == tr["track_id"][1]
    assert tr["track_id"][2] != tr["track_id"][1] and tr["track_id"][3] != tr["track_id"][1]
    # Single-particle dropout (other particle present in sweeps 1,2,4,5,6): survives gap=3, breaks gap=4
    sw = [0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 7]
    ts = [s * 0.005 for s in sw]
    pts = [[0, 0, 0], [2e-3, 0, 0], [2e-3, 0, 0], [2e-3, 0, 0], [0.05e-3, 0, 0], [2e-3, 0, 0],
           [2e-3, 0, 0], [2e-3, 0, 0], [2e-3, 0, 0], [0.1e-3, 0, 0], [2e-3, 0, 0]]
    tr2, _ = link.link_positions(_pos_dict(sw, ts, np.array(pts, float), meta), meta, setup, cfg)
    tid2 = tr2["track_id"]
    assert tid2[0] == tid2[4] and tid2[9] != tid2[4]
    assert len({int(tid2[i]) for i in (1, 2, 3, 5, 6, 7, 8, 10)}) == 1
    # Two-gate boundary across 1-sweep gap (delta_s=2, sr=1 mm): v=0 rejects 1.5 mm (pred sphere=1 mm);
    # moving v=0.75 mm/sw links 1.5 mm (pred=1.5, obs=1.5<=2 mm) and rejects 2.1 mm (obs=2.1>2 mm cap)
    cfg1 = {"search_radius_mm": 1.0, "memory_sweeps": 2}
    xyz_v0 = np.array([[0.0, 0.0, 0.0], [1.5e-3, 0.0, 0.0]])
    tr_v0, _ = link.link_positions(_pos_dict([0, 2], [0.0, 0.01], xyz_v0, meta), meta, setup, cfg1)
    assert tr_v0["track_id"].tolist() == [0, 1]
    xyz_mv = np.array([[0.0, 0.0, 0.0], [0.75e-3, 0.0, 0.0], [2.85e-3, 0.0, 0.0], [2.25e-3, 0.0, 0.0]])
    tr_mv, _ = link.link_positions(
        _pos_dict([0, 1, 3, 3], [0.0, 0.005, 0.015, 0.015], xyz_mv, meta), meta, setup, cfg1
    )
    tmv = tr_mv["track_id"]
    assert tmv[0] == tmv[1] == tmv[3] and tmv[2] != tmv[1]


def test_occluded_3d_crossing_and_noisy_triangle_turnaround() -> None:
    setup = _base_setup(rate_hz=200.0)
    meta = _meta(setup)
    cfg = {"search_radius_mm": 0.6, "memory_sweeps": 2}
    # 1. Head-on 3D crossing (cross at s=2.5): P0 (+0.20 mm/sw) occluded at s=3; zero-vel NN would swap
    sw, ts, pts, gt = [], [], [], []
    for s in range(6):
        if s != 3:
            sw.append(s); ts.append(s * 0.005); pts.append([(-0.5 + 0.2 * s) * 1e-3, 0.0, 0.0]); gt.append(0)
        sw.append(s); ts.append(s * 0.005); pts.append([(0.5 - 0.2 * s) * 1e-3, 0.0, 0.0]); gt.append(1)
    tr, _ = link.link_positions(_pos_dict(sw, ts, np.array(pts), meta), meta, setup, cfg)
    tid = tr["track_id"]
    gt_a = np.array(gt)
    assert len(set(tid[gt_a == 0].tolist())) == 1 and len(set(tid[gt_a == 1].tolist())) == 1
    assert tid[gt_a == 0][0] != tid[gt_a == 1][0]
    # 2. Noisy triangle turnaround (dt alternates 0.5 ms and 9.5 ms) with existing and newly born tracks
    rng = np.random.default_rng(7)
    t_tri = [0.0045, 0.0050, 0.0145, 0.0150, 0.0245, 0.0250]  # short 0.5 ms turnaround then 9.5 ms
    sw_t, ts_t, pts_t, gt_t = [], [], [], []
    for k, tv in enumerate(t_tri):
        # P0 present from sweep 0 (existing); P1 born at k=1; P2 born at k=2 before short turnaround
        for pid, x0 in ((0, 0.0), (1, 1.5e-3)):
            if pid == 1 and k == 0:
                continue
            sw_t.append(k); ts_t.append(tv); gt_t.append(pid)
            pts_t.append([x0 + 0.02 * tv + rng.normal(0, 5e-6), rng.normal(0, 5e-6), rng.normal(0, 25e-6)])
    for k in (2, 3, 4, 5):
        tv = t_tri[k]
        sw_t.append(k); ts_t.append(tv); gt_t.append(2)
        pts_t.append([3.0e-3 + 0.02 * tv + rng.normal(0, 5e-6), rng.normal(0, 5e-6), rng.normal(0, 25e-6)])
    tr_t, _ = link.link_positions(_pos_dict(sw_t, ts_t, np.array(pts_t), meta), meta, setup, cfg)
    gt_ta = np.array(gt_t)
    for p_id in (0, 1, 2):
        assert len(set(tr_t["track_id"][gt_ta == p_id].tolist())) == 1
    # 3. Unequal acquisition interval ranking (+40 mm/s; true cand at t=0.006, decoy at t=0.009 near nominal)
    xyz_u = np.array([[0.0, 0.0, 0.0], [0.20e-3, 0.0, 0.0], [0.40e-3, 0.0, 0.0], [0.24e-3, 0.0, 0.0]])
    tr_u, _ = link.link_positions(
        _pos_dict([0, 1, 2, 2], [0.0, 0.005, 0.009, 0.006], xyz_u, meta), meta, setup, cfg
    )
    tu = tr_u["track_id"]
    assert tu[0] == tu[1] == tu[3] and tu[2] != tu[1]
    # 4. Discriminators: (a) 2-sweep fallback vs raw noisy turnaround; (b) v_max clamp; (c) dt1 <= 0 guard
    # (a) Short 0.5 ms turnaround with -0.08 mm x-noise: 2-sweep fallback picks +0.39 mm over decoy -0.05 mm
    xyz_fb = np.array([[0.0, 0.0, 0.0], [0.19e-3, 0.0, 0.0], [0.12e-3, 0.0, 0.0],
                       [-0.05e-3, 0.0, 0.0], [0.39e-3, 0.0, 0.0]])
    tr_fb, _ = link.link_positions(
        _pos_dict([0, 1, 2, 3, 3], [0.0, 0.0095, 0.0100, 0.0195, 0.0195], xyz_fb, meta), meta, setup, cfg
    )
    assert tr_fb["track_id"][0] == tr_fb["track_id"][1] == tr_fb["track_id"][2] == tr_fb["track_id"][4]
    assert tr_fb["track_id"][3] != tr_fb["track_id"][2]
    # (b) Speed clamp (sr=0.4 mm -> v_max=0.08 m/s): +0.39 mm in 2.6 ms gives unclamped 0.15 m/s vs 0.08 m/s
    cfg_cl = {"search_radius_mm": 0.4, "memory_sweeps": 1}
    xyz_cl = np.array([[0.0, 0.0, 0.0], [0.39e-3, 0.0, 0.0], [0.77e-3, 0.0, 0.0], [0.60e-3, 0.0, 0.0]])
    tr_cl, _ = link.link_positions(
        _pos_dict([0, 1, 2, 2], [0.0, 0.0026, 0.0052, 0.0052], xyz_cl, meta), meta, setup, cfg_cl
    )
    assert tr_cl["track_id"][0] == tr_cl["track_id"][1] == tr_cl["track_id"][3]
    assert tr_cl["track_id"][2] != tr_cl["track_id"][1]
    # (c) Non-positive dt1 <= 0 at sweep 2 must keep previous v=+0.04 m/s (picks +0.19 mm over decoy -0.13 mm)
    xyz_np = np.array([[0.0, 0.0, 0.0], [0.20e-3, 0.0, 0.0], [-0.05e-3, 0.0, 0.0],
                       [-0.13e-3, 0.0, 0.0], [0.19e-3, 0.0, 0.0]])
    tr_np, _ = link.link_positions(
        _pos_dict([0, 1, 2, 3, 3], [0.0, 0.005, 0.004, 0.010, 0.010], xyz_np, meta), meta, setup, cfg
    )
    assert tr_np["track_id"][0] == tr_np["track_id"][1] == tr_np["track_id"][2] == tr_np["track_id"][4]
    assert tr_np["track_id"][3] != tr_np["track_id"][2]


def test_planar_simulated_planar_and_anisotropic_non15p() -> None:
    cfg = {"search_radius_mm": 0.4, "memory_sweeps": 1}
    # Native planar (slice_spacing_mm=None) and simulated planar (planar_only=True, slice_spacing_mm=0.15)
    for dz_mm, meta_dz in ((None, None), (0.15, None), (0.15, 0.15e-3)):
        s = _base_setup(planar=True, dz_mm=dz_mm, px_mm=[0.03, 0.06], rate_hz=100.0,
                        origin=[0.002, -0.001, 0.005], signs=[-1, 1, -1])
        m = _meta(s, planar=True, dz_m=meta_dz)
        xyz = np.array([[0.002, -0.001, 0.0], [0.00215, -0.0009, 0.0], [0.0023, -0.0008, 0.0]])
        tr, tm = link.link_positions(_pos_dict([0, 1, 2], [0.0, 0.01, 0.02], xyz, m), m, s, cfg)
        assert tm["planar_only"] is True and np.all(np.isnan(tr["z_sl"]))
        assert tr["track_id"].tolist() == [0, 0, 0]
    # Non-15p 3D anisotropic scale, negative signs, nonzero origin, 100 Hz
    s3 = _base_setup(planar=False, dz_mm=0.2, px_mm=[0.03, 0.06], rate_hz=100.0,
                     origin=[0.002, -0.001, 0.005], signs=[-1, 1, -1])
    m3 = _meta(s3)
    xyz3 = np.array([[0.002, -0.001, 0.005], [0.0021, -0.0009, 0.0051], [0.0022, -0.0008, 0.0052]])
    tr3, _ = link.link_positions(_pos_dict([0, 1, 2], [0.0, 0.01, 0.02], xyz3, m3), m3, s3, cfg)
    assert tr3["track_id"].tolist() == [0, 0, 0]


def test_axis_scales_physical_cap_and_swap_prevention() -> None:
    """axis_scales_m keeps physical raw-step/prediction caps in unscaled meters while ranking by per-axis precision."""
    setup = _base_setup(rate_hz=100.0)
    meta = _meta(setup)
    cfg = {"search_radius_mm": 1.0, "memory_sweeps": 0}
    # Physical cap refusal: 1.65 mm > 1.5 * R from prev (even if z-scaled small) MUST still be refused!
    xyz_cap = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.8e-3], [0.0, 0.0, 2.45e-3]])
    tr_cap, m_cap = link.link_positions(_pos_dict([0, 1, 2], [0.0, 0.01, 0.02], xyz_cap, meta), meta, setup,
                                        cfg | {"axis_scales_m": [1e-5, 1e-5, 2e-4]})
    assert tr_cap["track_id"].tolist() == [0, 0, 1] and m_cap["axis_scales_m"] == [1e-5, 1e-5, 2e-4]
    # Swap prevention: 2 particles at x=0 and x=0.18 mm; at frame 2 noisy z shifts true match by 0.35 mm in z
    # while lateral error is 0.02 mm; isotropic swaps, axis_scales_m=[1e-5, 1e-5, 2e-4] keeps true identities.
    xyz_sw = np.array([
        [0.0, 0.0, 0.0], [0.18e-3, 0.0, 0.35e-3],
        [0.0, 0.0, 0.0], [0.18e-3, 0.0, 0.35e-3],
        [0.02e-3, 0.0, 0.34e-3], [0.16e-3, 0.0, 0.01e-3],
    ])
    pos = _pos_dict([0, 0, 1, 1, 2, 2], [0.0, 0.0, 0.01, 0.01, 0.02, 0.02], xyz_sw, meta)
    tr_iso, m_iso = link.link_positions(pos, meta, setup, cfg)
    tr_sc, _ = link.link_positions(pos, meta, setup, cfg | {"axis_scales_m": [1e-5, 1e-5, 2e-4]})
    assert "axis_scales_m" not in m_iso
    assert tr_iso["track_id"][4] == tr_iso["track_id"][1]  # isotropic swapped
    assert tr_sc["track_id"][4] == tr_sc["track_id"][0] and tr_sc["track_id"][5] == tr_sc["track_id"][1]


def test_axis_scales_crowded_subnet_adaptive_retry_prunes_physically(monkeypatch: pytest.MonkeyPatch) -> None:
    """F6: during adaptive retry of an oversize scaled subnet, pruning uses physical Euclidean miss (not scaled z cost),
    so a 0.85 mm z-miss (scaled 0.085 mm) is pruned before a 0.40 mm xy-miss (scaled 0.40 mm)."""
    setup = _base_setup(rate_hz=100.0)
    meta = _meta(setup)
    monkeypatch.setattr(link._BoundedLinker, "MAX_SUB_NET_SIZE", 2)
    # Frame 0: 3 sources in one crowded subnet within sr=1.0 mm:
    # S0=(0,0,0), S1=(0.7,0,0), S2=(0,0,0.85) -> connected component of size 3 > MAX_SUB_NET_SIZE=2.
    # Frame 1: D0=(0.40,0,0) (0.40 mm xy from S0, 0.30 mm from S1), D1=(0,0,0.85) (0.85 mm z from S0 -> scaled 0.085 mm!, 0.0 mm from S2),
    # D2=(0.7,0.35,0) (0.35 mm from S1). When adaptive retry shrinks cur below 0.85 mm, S0->D1 MUST be pruned physically
    # so S0 links to D0 (0.40 mm), S1 to D2 (0.35 mm), and S2 to D1 (0.0 mm).
    xyz = np.array([
        [0.0, 0.0, 0.0], [0.7e-3, 0.0, 0.0], [0.0, 0.0, 0.85e-3],
        [0.40e-3, 0.0, 0.0], [0.0, 0.0, 0.85e-3], [0.7e-3, 0.35e-3, 0.0],
    ])
    pos = _pos_dict([0, 0, 0, 1, 1, 1], [0.0, 0.0, 0.0, 0.01, 0.01, 0.01], xyz, meta)
    tr, _ = link.link_positions(pos, meta, setup, {"search_radius_mm": 1.0, "memory_sweeps": 0, "axis_scales_m": [1e-5, 1e-5, 1e-4]})
    tids = tr["track_id"].tolist()
    assert tids[3] == tids[0] and tids[4] == tids[2] and tids[5] == tids[1]


def test_empty_new_keys_positive_brightness_matches_main_crowded_subnet(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2: with the three new keys empty and brightness_weight > 0, assign_links delegates to TrackPy's subnet_linker
    with the legacy null cost even on a 20-source crowded subnet (> TrackPy's 15-source adaptive cap, <= 30)."""
    setup = _base_setup(rate_hz=100.0)
    meta = _meta(setup)
    rng = np.random.default_rng(11)
    n_p = 20  # 16..30 competing sources: triggers TrackPy adaptive 15-source cap, below regular 30-source cap
    sw, ts, pts, br = [], [], [], []
    # Frames 0..3 establish brightness history (>=3 sweeps with nonzero scatter) and velocities; frame 4 crowds all 20
    # particles into one connected subnet within sr=1.0 mm with competing brightnesses.
    base_x = np.linspace(0.0, 0.45e-3 * (n_p - 1), n_p)  # 0.45 mm spacing: < sr=1.0 mm (20-source subnet > 15), > adaptive_stop=0.20 mm
    for f in range(5):
        for i in range(n_p):
            sw.append(f); ts.append(f * 0.01)
            dx = 0.02e-3 * f + (float(rng.normal(0, 0.04e-3)) if f == 4 else 0.0)
            dy = float(rng.normal(0, 0.03e-3)) if f == 4 else 0.0
            pts.append([base_x[i] + dx, dy, 0.0])
            br.append(200.0 + 30.0 * i + [0.0, 5.0, -5.0, 2.0, -3.0][f])
    pos = _pos_dict(sw, ts, np.array(pts, float), meta)
    pos["brightness"] = np.array(br, float)
    cfg = {"search_radius_mm": 1.0, "memory_sweeps": 0, "brightness_weight": 0.08}

    # Spy on instance subnet_linker and link.subnet_linker_numba to prove unscaled + brightness_weight > 0 delegates
    # directly to TrackPy's adaptive subnet_linker (never the custom scaled _solve loop).
    seen_sizes: list[int] = []
    orig_init = link._BoundedLinker.__init__
    def _wrap_init(self, **kw):
        orig_init(self, **kw)
        orig_sl = self.subnet_linker
        def _spy(s, d, sr_arg):
            seen_sizes.append(len(s))
            return orig_sl(s, d, sr_arg)
        self.subnet_linker = _spy
    monkeypatch.setattr(link._BoundedLinker, "__init__", _wrap_init)
    monkeypatch.setattr(link, "subnet_linker_numba", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scaled solver used")))
    tr_branch, m_branch = link.link_positions(pos, meta, setup, cfg, b_window=5)
    assert max(seen_sizes) == n_p  # 20-source subnet routed through TrackPy's subnet_linker (not custom _solve)
    assert "axis_scales_m" not in m_branch and "stitch_max_gap_sweeps" not in m_branch and m_branch["brightness_weight"] == 0.08

    # Compare against main's exact legacy assign_links implementation
    class _MainLegacyLinker(link.Linker):
        def __init__(self, *, vel_map, dt_sweep, b_stat, b_weight, **kw):
            self._vel_map, self._dt_sweep, self._b_stat, self._w = vel_map, dt_sweep, b_stat, b_weight
            super().__init__(**kw)
        def assign_links(self):
            sr = float(self.search_range[0]) if np.ndim(self.search_range) else float(self.search_range)
            spl, dpl = [], []
            for src_set, dst_set in self.subnets:
                keep_s, keep_d = set(), set()
                for sp in src_set:
                    v, t0 = self._vel_map.get(int(sp.track.id)), float(sp.extra_data["t_s"])
                    st = self._b_stat.get(int(sp.track.id)) if self._w > 0 else None
                    cands = []
                    for dp, _ in sp.forward_cands:
                        if float(np.linalg.norm(dp.pos - sp.pos)) > int(dp.t - sp.t) * sr: continue
                        dt = float(dp.extra_data["t_s"]) - t0
                        dt_e = dt if dt > 0 else int(dp.t - sp.t) * self._dt_sweep
                        pred_p = sp.pos if v is None else sp.pos + v * dt_e
                        if (d_p := float(np.linalg.norm(dp.pos - pred_p))) <= sr:
                            if st is not None:
                                d_p = sr * link.math.hypot(d_p / sr, self._w * (float(dp.extra_data["b"]) - st[0]) / st[1])
                            cands.append((dp, d_p))
                    sp.forward_cands = sorted(cands, key=lambda p: p[1])
                    if sp.forward_cands: keep_s.add(sp); keep_d.update(dp for dp, _ in sp.forward_cands)
                    else: spl.append(sp); dpl.append(None)
                for dp in dst_set - keep_d: spl.append(None); dpl.append(dp)
                if keep_s:
                    null = self.search_range if self._w <= 0 else max([sr] + [d for s_ in keep_s for _, d in s_.forward_cands]) * (1 + 1e-9)
                    sn_s, sn_d = self.subnet_linker(keep_s, keep_d, null); spl.extend(sn_s); dpl.extend(sn_d)
            spl.extend(self.subnets.lost); dpl.extend([None] * len(self.subnets.lost))
            return spl, dpl

    monkeypatch.setattr(link, "_BoundedLinker", lambda *, axis_scales=None, relax_raw_cap=True, **kw: _MainLegacyLinker(**kw))
    tr_main, _ = link.link_positions(pos, meta, setup, cfg, b_window=5)
    assert np.array_equal(tr_branch["track_id"], tr_main["track_id"])


def test_stitch_0gap_opposing_1pt_distractor_and_independent_mode() -> None:
    """stitch_max_gap_sweeps runs independently with final_trim_px empty: stitches 0-gap fast step, rejects opposing
    velocities and 1-point distractors, and records optional meta_json flag."""
    setup = _base_setup(rate_hz=200.0)
    meta = _meta(setup)
    # Build 2 oscillating background tracks (35 sweeps -> >=30 pre-stitch accel samples, a_sd ~ 2 m/s^2) + test tracks
    sw, ts, pts, br = [], [], [], []
    rng = np.random.default_rng(3)
    for k, y0 in ((0, 5.0e-3), (1, 10.0e-3)):
        for s in range(35):
            sw.append(s); ts.append(s * 0.005)
            osc = 0.8e-3 * np.sin(2.0 * np.pi * s / 20.0 + k)
            pts.append([osc + float(rng.normal(0, 1e-5)), y0 + float(rng.normal(0, 1e-5)), float(rng.normal(0, 1e-5))])
            br.append(500.0 + float(rng.normal(0, 15.0)))
    # Test track A: constant speed 0.445 mm/sweep on s=0..9 and s=10..19, with a 0.47 mm step at 9->10 (> sr=0.45 mm ->
    # raw-step cap breaks 9->10, 9->11 (0.4575>0.45), and 9->12 (0.4533>0.45) into two 10-pt halves in tr_off!)
    for s in range(20):
        x = 0.445e-3 * s + (0.025e-3 if s >= 10 else 0.0)
        sw.append(s); ts.append(s * 0.005); pts.append([x, 0.0, 0.0]); br.append(700.0)
    # Test track B (opposing velocities): moving +0.44 mm/sw for s=0..4, then -0.44 mm/sw from x=2.76 for s=6..10 (dx/2=0.50>0.45 -> unlinked in Pass 1)
    for s in range(5):
        sw.append(s); ts.append(s * 0.005); pts.append([0.44e-3 * s, -5.0e-3, 0.0]); br.append(600.0)
    for s in range(6, 11):
        sw.append(s); ts.append(s * 0.005); pts.append([2.76e-3 - 0.44e-3 * (s - 6), -5.0e-3, 0.0]); br.append(600.0)
    # Test track C (1-point distractor): track ends at s=4 (v=+0.44), single 1-pt at s=5 (dx=0.46>0.45 -> unlinked in Pass 1; no velocity -> MUST NOT stitch!)
    for s in range(5):
        sw.append(s); ts.append(s * 0.005); pts.append([0.44e-3 * s, -10.0e-3, 0.0]); br.append(600.0)
    sw.append(5); ts.append(5 * 0.005); pts.append([2.22e-3, -10.0e-3, 0.0]); br.append(600.0)

    pos = _pos_dict(sw, ts, np.array(pts, float), meta); pos["brightness"] = np.array(br, float)
    cfg = {"search_radius_mm": 0.45, "memory_sweeps": 2}
    tr_off, m_off = link.link_positions(pos, meta, setup, cfg)
    tr_0, m_0 = link.link_positions(pos, meta, setup, cfg | {"stitch_max_gap_sweeps": 0})
    tr_1, m_1 = link.link_positions(pos, meta, setup, cfg | {"stitch_max_gap_sweeps": 1})
    assert "stitch_max_gap_sweeps" not in m_off and m_0["stitch_max_gap_sweeps"] == 0 and m_1["stitch_max_gap_sweeps"] == 1
    # Track A (y=0): two 10-pt halves without stitch, stitched into 1 track even at stitch_max_gap_sweeps=0!
    y_m = pixels_to_meters(tr_0["x_px"], tr_0["y_px"], tr_0["z_sl"], meta)[1]
    assert np.unique(tr_off["track_id"][np.abs(y_m) < 1e-3]).size == 2
    assert np.unique(tr_0["track_id"][np.abs(y_m) < 1e-3]).size == 1
    # Track B (y=-5mm, opposing velocities) is 2 tracks in Pass 1 and stays 2 tracks at stitch_max_gap_sweeps=1
    assert np.unique(tr_off["track_id"][np.abs(y_m + 5e-3) < 1e-3]).size == 2
    assert np.unique(tr_1["track_id"][np.abs(y_m + 5e-3) < 1e-3]).size == 2
    # Track C (y=-10mm, 1-point distractor) stays 2 tracks (1-pt never stitched AND not dropped since final_trim_px is empty!)
    c_mask = np.abs(y_m + 10e-3) < 1e-3
    assert int(np.sum(c_mask)) == 6 and np.unique(tr_1["track_id"][c_mask]).size == 2


def test_young_brightness_keeps_a_particle_from_its_one_sweep_duplicate() -> None:
    """A dim duplicate beside a steadily moving bright particle is nearer to the particle's next position, which is
    brighter than usual: without link.young_brightness the duplicate's one-sweep track pays no brightness cost and takes
    the particle over (the real 15-particle video, sweep 541); with it the particle keeps its track to the end."""
    setup = _base_setup(rate_hz=100.0)
    meta = _meta(setup)
    n, s_dup, rng = 12, 8, np.random.default_rng(3)
    x = 0.10e-3 * np.arange(n)
    x[s_dup + 1:] += 0.04e-3  # the particle turns a little, so its own prediction misses by 40 um
    xyz = np.column_stack([x, np.zeros(n), np.zeros(n)])
    b = 1500.0 + 60.0 * rng.standard_normal(n)
    b[s_dup + 1] = 2400.0
    dup = np.array([[x[s_dup + 1] - 0.02e-3, 0.02e-3, 0.0]])
    pos = _pos_dict([*range(n), s_dup], [0.01 * s for s in (*range(n), s_dup)], np.vstack([xyz, dup]), meta)
    pos["brightness"] = np.append(b, 400.0)
    cfg = {"search_radius_mm": 0.3, "memory_sweeps": 1, "brightness_weight": 0.2}
    own = {on: link.link_positions(pos, meta, setup, cfg | {"young_brightness": on}, b_window=7)[0]["track_id"] for on in (None, True)}
    assert own[None][s_dup + 1] == own[None][n] != own[None][0]  # the duplicate's track takes the particle over
    assert np.all(own[True][:n] == own[True][0]) and own[True][n] != own[True][0]


def test_edge_trim_drops_a_spot_whose_particle_has_left_the_frame() -> None:
    """A particle drifts out through the left edge: link.edge_trim drops the position pinned to the edge and the one with
    less than half the light, and keeps the dimmed one whose centre is still inside. A track never seen away from the edge
    loses only its pinned position."""
    setup = _base_setup(rate_hz=100.0)
    setup["optics"] = {**setup.get("optics", {}), "spot_sigma_px": 1.0}
    setup["camera"] |= {"width_px": 64, "height_px": 64}
    n = 20
    tr = {"frame": np.r_[np.arange(n), 0, 1], "track_id": np.r_[np.zeros(n, int), 1, 1], "y_px": np.full(n + 2, 30.0),
          "x_px": np.r_[np.linspace(20.0, 3.0, n - 3), 0.1, 0.3, -0.5, 63.2, 63.5],
          "brightness": np.r_[np.full(n - 3, 1000.0), 600.0, 400.0, 900.0, 300.0, 300.0]}
    assert link._in_frame(tr, setup, 7).tolist() == [True] * (n - 2) + [False, False, True, False]


def test_identity_odds_undoes_exchanges_at_a_close_pass() -> None:
    """link.identity_odds: two particles of different brightness cross; linked with their rows exchanged from the crossing
    on, or for one sweep in it, they get them back; rightly linked tracks, and tracks too short
    to measure the noise on, stay as they are. With equal brightness the smoother paths decide. The input row order does not matter."""
    n, rng = 320, np.random.default_rng(5)
    s = np.arange(n)
    noise = lambda: 2e-6 * rng.standard_normal((n, 3))
    a = np.column_stack([-8e-3 + 0.05e-3 * s, np.zeros(n), np.zeros(n)]) + noise()
    b = np.column_stack([8e-3 - 0.05e-3 * s, np.full(n, 0.1e-3), np.zeros(n)]) + noise()
    xyz, frame, right = np.vstack([a, b]), np.r_[s, s], np.r_[np.zeros(n, int), np.ones(n, int)]
    lum = np.r_[1000 * np.exp(0.03 * rng.standard_normal(n)), 700 * np.exp(0.03 * rng.standard_normal(n))]
    run = lambda tid, br=lum, o=slice(None): link._untangle({"frame": frame[o], "track_id": tid[o], "brightness": br[o]}, xyz[o], 0.45e-3, 3, 7, 20.0)
    late, once = np.where(frame >= 160, 1 - right, right), np.where(frame == 160, 1 - right, right)
    for linked in (right, late, once):
        assert run(linked).tolist() == right.tolist()
    o = rng.permutation(2 * n)
    assert run(late, o=o).tolist() == right[o].tolist()
    assert run(late, 900 * np.exp(0.03 * rng.standard_normal(2 * n))).tolist() == right.tolist()
    short = np.abs(frame - 160) < 12
    assert run(late, o=short).tolist() == late[short].tolist()


def test_second_search_fills_a_sweep_two_merged_spots_hid() -> None:
    """link.second_search_odds: two particles pass within one spot of each other and the sweep is linked as one merged position:
    the second search puts the missing particle where it was and corrects the other. A missing sweep with no light stays missing."""
    n, nsl, sig, rng = 60, 9, 0.8, np.random.default_rng(1)
    cfg = {"sig0": sig, "nx": 64, "ny": 48, "n_fwd": nsl, "thr": 20.0, "has_map": False, "full_scale": 65535, "gain": 0.0, "shot_n": False, "read_n": 4.0}
    at = lambda k, t: ((8.0 + 0.8 * t, 20.0 + 0.04 * (t - 30) ** 2 / 10, 4.0), (56.0 - 0.8 * t, 21.0, 4.5), (40.0, 40.0, 4.0))[k]
    lum, gone = (900.0, 700.0, 800.0), 20  # the third particle is dark in sweep `gone`
    weight = lambda c, z: np.exp(-0.5 * ((c - z) / 1.0) ** 2)
    def read(s: int) -> tuple[np.ndarray, ...]:
        ck = np.arange(nsl, dtype=float); tk = s + (ck - 4.0) * 0.02; yy, xx = np.mgrid[0:48, 0:64]; im = np.random.default_rng(s).normal(0, 4.0, (nsl, 48, 64))
        for k in range(3):
            if (k, s) == (2, gone): continue
            for j, w in enumerate(lum[k] * weight(ck, at(k, s)[2])):
                x, y, _ = at(k, tk[j]); im[j] += w / (2 * np.pi * sig ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))
        return tk, ck, im, np.zeros(im.shape, bool), np.zeros(nsl)
    rows = [(s, k, *(np.array(at(k, s)) + rng.normal(0, 0.03, 3)), lum[k] * np.exp(rng.normal(0, 0.03))) for s in range(n) for k in range(3)]
    merged = 30  # x 32.0 and 32.0: one position between the two, with the light of both
    rows = [r for r in rows if (r[0], r[1]) not in ((merged, 1), (gone, 2))]
    i = next(i for i, r in enumerate(rows) if r[:2] == (merged, 0)); rows[i] = (merged, 0, 32.0, 20.45, 4.2, 1600.0)
    a = np.array(rows); tr = {"frame": a[:, 0].astype(int), "track_id": a[:, 1].astype(int), "t_s": a[:, 0], "x_px": a[:, 2], "y_px": a[:, 3], "z_sl": a[:, 4], "brightness": a[:, 5]}
    ss = link.SecondSearch(tr, read, weight, cfg, 7)
    assert ss.run(20.0) == 1
    out = ss.tracks(); assert out["frame"].size == a.shape[0] + 1 and not np.any((out["frame"] == gone) & (out["track_id"] == 2))
    for k in (0, 1):
        j = np.flatnonzero((out["frame"] == merged) & (out["track_id"] == k)); assert j.size == 1
        assert np.abs([out[c][j[0]] for c in ("x_px", "y_px", "z_sl")] - np.array(at(k, merged))).max() < 0.2
        assert out["brightness"][j[0]] == pytest.approx(lum[k], rel=0.15)


def test_second_search_runs_from_the_command_line_on_its_own_frames(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The link stage opens the frames its positions came from, writes valid tracks with the count of filled sweeps, and refuses
    another manifest and a tracker without the final-track step."""
    ex = Path("examples/shared_sim_15p").resolve(); s_p, tp = tmp_path / "run.toml", tomllib.loads(Path("setups/template.tracker.toml").read_text(encoding="utf-8"))
    s_p.write_bytes((ex / "setup.toml").read_bytes()); man = json.loads((ex / "manifest.json").read_text())
    sha = link.C.manifest_identity(man, ex / "manifest.json"); sv, _ = load_setup(s_p); pm = _meta(sv, manifest_path=str(ex / "manifest.json"))
    val = {"detect": {"threshold_counts": 10.0, "diameter_px": 5, "minmass": 20.0}, "kinematics": {"smoothing_window_s": 0.08},
           "link": {"search_radius_mm": 0.55, "final_trim_px": 2.5, "final_min_sweeps": 1, "brightness_weight": 0.1, "second_search_odds": 20}}
    def go(sha256: str, out: str = "o", **lk: Any) -> int:
        for sec, kv in {**val, "link": {**val["link"], **lk}}.items():
            for k, v in kv.items(): tp[sec][k]["value"] = v
        tracker_settings_path(s_p).write_text(tomli_w.dumps(tp), encoding="utf-8"); m = {**pm, "manifest_sha256": sha256}
        np.savez(tmp_path / "positions.npz", **_pos_dict([0, 2], [0.0, 0.01], np.array([[1e-3, 1e-3, 1e-3]] * 2), m), meta_json=np.asarray(json.dumps(m)))
        return cli.main(["track", "--only", "link", "--setup", str(s_p), "--input", str(tmp_path), "--out", str(tmp_path / out)])
    assert go(sha) == 0 and validate_format("tracks", tmp_path / "o/tracks.npz")["second_search_filled"] == 0
    assert go("b" * 64) == 2 and "not the manifest of these positions" in capsys.readouterr().out
    assert go(sha, final_trim_px="", final_min_sweeps="") == 2 and "link.final_trim_px" in capsys.readouterr().out
    # The four corrections after linking switched on: no track of 60 rows, so the same valid tracks (the wiring and the guard).
    on = {"join_cut_tracks": True, "refit_odds": 20, "motion_exchange_odds": 20, "edge_drop_probability": 0.4, "correction_scales": dict(_SCALES)}
    assert go(sha, "on", final_trim_px=2.5, final_min_sweeps=1, **on) == 0 and validate_format("tracks", tmp_path / "on/tracks.npz")
    off, got = np.load(tmp_path / "o/tracks.npz"), np.load(tmp_path / "on/tracks.npz")
    assert sorted(off.files) == sorted(got.files) and all(np.array_equal(off[k], got[k]) for k in off.files)


def _rows_to_tracks(rows: list[tuple[float, ...]], rate_hz: float = 200.0) -> dict[str, np.ndarray]:
    """Rows (sweep, track, x_px, y_px, z_sl, brightness) as tracks columns, each row at the start of its sweep."""
    a = np.array(rows, float)
    return {"frame": a[:, 0].astype(np.int64), "t_s": a[:, 0] / rate_hz, "x_px": a[:, 2], "y_px": a[:, 3], "z_sl": a[:, 4],
            "track_id": a[:, 1].astype(np.int64), "brightness": a[:, 5]}


def _frames(at: Any, lum: tuple[float, ...], dark: set[tuple[int, int]], nx: int = 64, ny: int = 48, nsl: int = 9, sig: float = 0.8) -> tuple[Any, ...]:
    """Synthetic frames as in the second-search test: particle k at at(k, t) (px, px, slices), lit by a sheet one slice wide, none in (k, sweep) of dark.
    Returns look: (read, weight, detector settings)."""
    cfg = {"sig0": sig, "nx": nx, "ny": ny, "n_fwd": nsl, "thr": 20.0, "has_map": False, "full_scale": 65535, "gain": 0.0, "shot_n": False, "read_n": 4.0}
    weight = lambda c, z: np.exp(-0.5 * ((c - z) / 1.0) ** 2)
    def read(s: int) -> tuple[np.ndarray, ...]:
        ck = np.arange(nsl, dtype=float); tk = s + (ck - 4.0) * 0.02; yy, xx = np.mgrid[0:ny, 0:nx]; im = np.random.default_rng(s).normal(0, 4.0, (nsl, ny, nx))
        for k in range(len(lum)):
            if (k, s) in dark: continue
            for j, w in enumerate(lum[k] * weight(ck, at(k, s)[2])):
                x, y, _ = at(k, tk[j]); im[j] += w / (2 * np.pi * sig ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))
        return tk, ck, im, np.zeros(im.shape, bool), np.zeros(nsl)
    return read, weight, cfg


def test_join_cut_tracks_joins_one_particle_and_keeps_two_apart() -> None:
    """link.join_cut_tracks (2 particles, 120 sweeps): a track cut at sweep 60, with that sweep's row in both pieces, is one track again with no
    sweep doubled (rows next to the cut may be left out to smooth it). Two particles that end and start at the same place, the second twice as bright,
    stay two."""
    n, rng, meta = 120, np.random.default_rng(2), _meta(_base_setup())
    at = lambda k, s: (40.0 + 0.5 * s, (60.0, 140.0)[k] + 0.002 * (s - 60) ** 2, (4.0, 5.0)[k])
    row = lambda s, k, tid, lum: (s, tid, *(np.array(at(k, s)) + rng.normal(0, 0.02, 3)), lum * np.exp(rng.normal(0, 0.03)))
    rows = [row(s, 0, 0, 500.0) for s in range(61)] + [row(s, 0, 1, 500.0) for s in range(60, n)]
    rows += [row(s, 1, 2, 500.0) for s in range(60)] + [row(s, 1, 3, 1000.0) for s in range(60, n)]
    out = link._join_cut_tracks(_rows_to_tracks(rows), meta, 200, 200, _SCALES)
    a = out["y_px"] < 100
    f = out["frame"][a]
    assert np.unique(out["track_id"][a]).size == 1 and np.unique(f).size == f.size and set(range(n)) - set(f.tolist()) <= {59, 60, 61}
    assert np.unique(out["track_id"][~a]).size == 2


def test_motion_exchange_puts_back_rows_exchanged_at_a_close_pass() -> None:
    """link.motion_exchange_odds (2 particles, 400 sweeps, enough for each track's own equations from 300 rows): two particles in a harmonic trap
    with a repulsive pair force pass each other every 50 sweeps. Rows exchanged from inside the pass at sweep 150 on, or for 2 sweeps inside it,
    are put back; rightly linked tracks stay as they are."""
    n, rng, meta = 400, np.random.default_rng(3), _meta(_base_setup())
    w2, c = (2 * np.pi / 100) ** 2, np.array([5.0, 5.0, 0.5])  # mm and sweeps
    x = np.array([[6.0, 5.0, 0.6], [6.0, 5.0, 0.4]])
    v = np.array([[0.0, 2.0, 0.0], [0.0, -2.0, 0.0]]) * 2 * np.pi / 100
    acc = lambda x: -w2 * (x - c) + 2e-5 * (x - x[::-1]) / np.linalg.norm(x[0] - x[1]) ** 3
    xs = []
    for _ in range(n):  # velocity Verlet, one step per sweep
        xs.append(x.copy()); a0 = acc(x); x = x + v + 0.5 * a0; v = v + 0.5 * (a0 + acc(x))
    xyz = np.concatenate([np.array(xs)[:, k] for k in (0, 1)]) * 1e-3 + 2e-6 * rng.standard_normal((2 * n, 3))
    frame, right = np.r_[np.arange(n), np.arange(n)], np.r_[np.zeros(n, int), np.ones(n, int)]
    px = _m_to_img(xyz, meta)
    lum = np.r_[np.full(n, 1000.0), np.full(n, 700.0)] * np.exp(0.03 * rng.standard_normal(2 * n))
    run = lambda tid: _link_motion.exchange_by_motion(_rows_to_tracks(list(zip(frame, tid, *px, lum))), meta, 1 / 200, n, 20.0, _SCALES)["track_id"]
    for linked in (right, np.where(frame >= 151, 1 - right, right), np.where((frame >= 150) & (frame < 152), 1 - right, right)):
        assert run(linked).tolist() == right.tolist()


def test_refit_moves_fills_and_drops_rows_by_the_frames() -> None:
    """link.refit_odds (3 particles, 80 sweeps; the third always alone, for the spot model): a row put 1.5 px off its spot is moved back; a sweep
    missing where the particle's light is gets filled; a sweep missing where the particle is dark and its neighbour, 1 px away, explains the light
    alone stays missing, although the path predicts the particle there; a last row with no light under it is dropped."""
    n, rng = 80, np.random.default_rng(4)
    at = lambda k, t: ((26.4 + 0.14 * t, 20.0 + 0.0005 * (t - 40) ** 2, 4.0), (37.6 - 0.14 * t, 21.0, 4.5), (20.0 + 0.3 * t, 38.0, 3.5 + 0.0125 * t))[k]
    lum, gone = (900.0, 700.0, 800.0), 40
    look = _frames(at, lum, {(0, gone)} | {(2, s) for s in range(71, n)})
    rows = [(s, k, *(np.array(at(k, s)) + rng.normal(0, 0.03, 3)), lum[k] * np.exp(rng.normal(0, 0.03))) for s in range(n) for k in range(3)]
    rows = [r for r in rows if (r[0], r[1]) not in ((gone, 0), (gone, 2)) and not (r[1] == 2 and r[0] > 71)]
    i = next(i for i, r in enumerate(rows) if r[:2] == (20, 2)); rows[i] = (20, 2, rows[i][2] + 1.5, *rows[i][3:])
    out = _link_frames.refit_odd_rows(_rows_to_tracks(rows), _meta(_base_setup()), look, 1 / 200, n, 20.0, _SCALES)
    at_row = lambda k, s: np.flatnonzero((out["track_id"] == k) & (out["frame"] == s))
    for s in (20, gone):
        j = at_row(2, s); assert j.size == 1 and np.abs([out[c][j[0]] - v for c, v in zip(("x_px", "y_px", "z_sl"), at(2, s))]).max() < 0.2
    assert at_row(0, gone).size == 0 and at_row(2, 71).size == 0 and at_row(2, 70).size == 1 and out["frame"].size == len(rows)


def test_edge_drop_removes_a_row_whose_centre_left_the_image() -> None:
    """link.edge_drop_probability (3 particles, 80 sweeps; no particle ever alone, so the spot model keeps the detector's width): a particle leaves
    through the left edge; its row at sweep 50, measured at -0.3 px but centred at -1.0 px, is dropped; its row at sweep 46, centred 0.2 px inside, is
    kept, and so is every other row."""
    n, rng = 80, np.random.default_rng(6)
    at = lambda k, t: ((14.0 - 0.3 * t, 24.0, 4.0), (10.0 + 0.01 * t, 18.0, 4.5), (10.0, 28.0 - 0.01 * t, 3.5))[k]
    lum = (900.0, 700.0, 800.0)
    rows = [(s, k, *(np.array(at(k, s)) + rng.normal(0, 0.03, 3)), lum[k] * np.exp(rng.normal(0, 0.03))) for s in range(n) for k in range(3)]
    rows = [r for r in rows if r[1] or r[0] <= 46] + [(50, 0, -0.3, 24.0, 4.0, 500.0)]
    tr = _rows_to_tracks(rows)
    out = _link_frames.drop_edge_rows(tr, _meta(_base_setup()), _frames(at, lum, set()), 1 / 200, n, 7, 0.4, _SCALES)
    assert out["frame"].size == tr["frame"].size - 1 and not np.any((out["track_id"] == 0) & (out["frame"] == 50))


def test_correction_settings_are_checked() -> None:
    """The four corrections are off when absent; each is refused without its prerequisite or a table entry it reads, on a planar setup, and out of range."""
    base = {"final_trim_px": 2.5, "second_search_odds": 20, "correction_scales": _SCALES}
    on = {"join_cut_tracks": True, "refit_odds": 20, "motion_exchange_odds": 20, "edge_drop_probability": 0.4}
    assert link._correction_settings(base, False, None) == {} and link._correction_settings({**base, **on}, False, ("look",)) == on
    for cfg, planar, msg in [({**base, "refit_odds": 20}, True, "link.refit_odds need depth"),
                             ({"correction_scales": _SCALES, "join_cut_tracks": True}, False, "link.final_trim_px"),
                             ({**base, "second_search_odds": None, "edge_drop_probability": 0.4}, False, "need link.second_search_odds"),
                             ({**base, "correction_scales": {k: v for k, v in _SCALES.items() if k != "close_pass_px"}, "motion_exchange_odds": 20}, False,
                              "misses close_pass_px, read by link.motion_exchange_odds"),
                             ({**base, "edge_drop_probability": 1.0}, False, "link.edge_drop_probability must lie"),
                             ({**base, "refit_odds": 0.5}, False, "link.refit_odds and"),
                             ({**base, "correction_scales": {**_SCALES, "row_noise": [0.05, 0.05]}, "refit_odds": 20}, False, "row_noise must be three")]:
        with pytest.raises(ValueError, match=msg):
            link._correction_settings(cfg, planar, ("look",))
