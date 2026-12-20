"""Covering tests for tempest_track._score_stats."""

from __future__ import annotations

import numpy as np
import pytest

from tempest_track._score_stats import (
    estimate_bin_corr_time, histogram_block_se, smooth_kinematics, tile_force_intervals,
)


def test_smoothing_kernels_quadratic_and_pnas_cubic() -> None:
    dt = 0.005
    t = np.arange(15, dtype=np.float64) * dt
    x = np.column_stack([10.3 + 1.5 * t + 1.2 * t**2, -5.7 - 0.8 * t + 0.5 * t**2, np.zeros_like(t)])
    for kern, win in (("savgol_poly2", 0.01), ("pnas_quartic", 0.02)):
        v, a, ok = smooth_kinematics(x, dt, kern, win)
        assert np.any(ok) and np.allclose(v[ok, 0], 1.5 + 2.4 * t[ok], atol=1e-12) and np.allclose(a[ok, 0], 2.4, atol=1e-11)
    with pytest.raises(ValueError):
        smooth_kinematics(x, dt, "pnas_quartic", 2 * dt)
    vc, _, okc = smooth_kinematics(((t - t[7]) ** 3)[:, None], dt, "pnas_quartic", 4 * dt)
    assert okc[7] and abs(float(vc[7, 0]) - dt * dt) <= 1e-15


@pytest.mark.parametrize(
    ("avg_tool", "t_shift", "expect_ok"),
    [
        ({"method": "interval_mean", "window_s": 0.005, "alignment": "backward"}, 0.0, True),
        ({"method": "interval_mean", "window_s": 0.005, "alignment": "backward"}, 0.0005, False),
        ({"method": "interval_mean", "window_s": 0.015, "alignment": "backward"}, 0.0, True),
        ({"method": "interval_mean", "window_s": 0.010, "alignment": "centered"}, 0.0, True),
        ({"method": "interval_mean", "window_s": 0.015, "alignment": "centered"}, 0.0, False),
    ],
)
def test_tile_force_intervals(avg_tool: dict, t_shift: float, expect_ok: bool) -> None:
    dt = 0.005
    t_tr = (np.arange(20) + 0.5) * dt
    av = np.ones(20, dtype=bool); av[0] = False
    tiles, _ = tile_force_intervals(t_tr + t_shift, avg_tool, t_tr,
                                    {"method": "interval_mean", "window_s": dt, "alignment": "backward"}, av)
    assert (tiles is not None and len(tiles) > 0) is expect_ok


def test_bin_corr_time_and_complete_block_histogram_se() -> None:
    dt, rng = 0.005, np.random.default_rng(7)
    sw_iid = np.repeat(np.arange(100), 15)
    c_iid = rng.normal(0.0, 0.15, size=sw_iid.size)
    assert estimate_bin_corr_time(c_iid, sw_iid, dt)[0] <= 3.0 * dt
    sw_alt = np.repeat(np.arange(80), 4)
    assert estimate_bin_corr_time(np.where((sw_alt % 2) == 0, 0.05, 0.55), sw_alt, dt)[0] == pytest.approx(dt, rel=1e-12, abs=0.0)
    sw_dw = np.repeat(np.arange(200), 10)
    c_dw = np.where((sw_dw // 20) % 2 == 0, 0.05, 0.55)
    assert estimate_bin_corr_time(c_dw, sw_dw, dt)[0] >= 5.0 * dt
    res_dw = histogram_block_se(c_dw, sw_dw, dt, tol_bin=0.10)
    assert res_dw["available"] and len(res_dw["bin_passed"]) == 10 and not res_dw["bin_passed"][0] and not res_dw["bin_passed"][5]
    assert max(res_dw["se"]) > np.sqrt(10.0 * 0.1 * 0.9 / sw_dw.size)
    assert estimate_bin_corr_time(np.zeros(100), np.repeat(np.arange(20), 5), dt)[0] == pytest.approx(dt, rel=1e-12, abs=0.0)
    # Complete-block rule: 3 sweeps -> unavailable; 4 sweeps -> available; empty blocks skipped; 1-sweep unavailable
    sw3, sw4 = np.repeat(np.arange(3), 70), np.repeat(np.arange(4), 50)
    r3 = histogram_block_se(np.where((sw3 % 2) == 0, 0.05, 0.55), sw3, dt)
    assert not r3["available"] and r3["passed"] is None and r3["bin_passed"] is None
    r4 = histogram_block_se(np.where((sw4 % 2) == 0, 0.05, 0.55), sw4, dt)
    assert r4["available"] and r4["n_blocks"] == 2
    r_gap = histogram_block_se(rng.random(20), np.concatenate([np.zeros(10, int), np.full(10, 50, int)]), dt)
    assert r_gap["available"] and r_gap["n_blocks"] == 2
    assert not histogram_block_se(rng.random(5), np.zeros(5, int), dt)["available"]
    # Exact 9,999 vs 10,000 switch: 9,999 uses max(0.10, 3*SE) (>0.10 under dwell), 10,000 uses exact 0.10
    sw_10k = np.repeat(np.arange(100), 100)
    c_10k = np.where((sw_10k // 10) % 2 == 0, 0.05, 0.55)
    r_9999 = histogram_block_se(c_10k[:9999], sw_10k[:9999], dt)
    r_10000 = histogram_block_se(c_10k, sw_10k, dt)
    assert any(t > 0.10 for t in r_9999["effective_tol"]) and all(t == pytest.approx(0.10) for t in r_10000["effective_tol"])
    # Single-side >= 10,000 still uses 3*SE
    sw_big = np.repeat(np.arange(1000), 10)
    r_one = histogram_block_se(c_iid[:150], sw_iid[:150], dt, ref_coords=c_iid[:150],
                               ref_sweeps=sw_iid[:150], parent_positions=(rng.random(10000), sw_big))
    assert r_one["tool_source"] == "parent" and r_one["n_tool"] == 10000 and r_one["n_ref"] == 150
    assert any(t > 0.10 for t in r_one["effective_tol"])
    # Paired short-sample: 1 occupied tool block vs many ref blocks MUST withhold (per-side nonempty block gate)
    sw_ref50 = np.repeat(np.arange(50), 60)
    c_ref50 = rng.random(sw_ref50.size)
    sel_3 = sw_ref50 < 3
    r_short = histogram_block_se(c_ref50[sel_3], sw_ref50[sel_3], dt, ref_coords=c_ref50, ref_sweeps=sw_ref50, paired=True)
    assert not r_short["available"] and r_short["passed"] is None and r_short["n_blocks_tool"] == 1 and r_short["n_blocks_ref"] >= 2
    assert r_short["n_blocks"] == 1
    # One complete block reads 1 on both sides (the counts come from the helper that decides): two sweeps, block width two
    sw2 = np.repeat(np.arange(2), 60)
    r2 = histogram_block_se(c_ref50[:120], sw2, dt, ref_coords=c_ref50[:120], ref_sweeps=sw2, paired=True)
    assert not r2["available"] and (r2["n_blocks_tool"], r2["n_blocks_ref"], r2["n_blocks"]) == (1, 1, 1)
