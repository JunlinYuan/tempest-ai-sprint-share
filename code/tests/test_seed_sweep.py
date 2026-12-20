"""Tests for tools/seed_sweep.py and tools/collect_seed_sweep.py."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from tempest_track import measures as measures_mod
from tempest_track import render as render_mod
from tempest_track import simulate as sim_mod
from tempest_track.contracts import SIMULATE_REQUIRED, load_setup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import collect_seed_sweep as COLLECT
from tools import seed_sweep as SWEEP

SRC_SETUP = ROOT / "examples/shared_sim_15p_source.toml"


def test_parse_seed_spec_valid_and_invalid() -> None:
    assert SWEEP.parse_seed_spec("1001") == [1001]
    assert SWEEP.parse_seed_spec("1001-1003,1010,1005-1006") == [1001, 1002, 1003, 1010, 1005, 1006]
    for bad in ("", " ", "1005-1001", "1001,1001", "1001-1003,1002", "abc", "1-2-3", "1,"):
        with pytest.raises(ValueError):
            SWEEP.parse_seed_spec(bad)


def test_motion_from_sim_traj_matches_rendered_truth(tmp_path: Path) -> None:
    vals, _ = load_setup(SRC_SETUP, required=SIMULATE_REQUIRED)
    traj = sim_mod.run_simulation(vals, sweeps=25, seed=101, burn_in_s=0.05)
    direct = SWEEP.motion_from_sim_traj(traj, vals)

    _, tr, _, _ = render_mod.render_trajectory(vals, traj, seed=101, noise=False, brightness_mode="matched")
    truth_p = tmp_path / "case_truth.npz"
    np.savez(truth_p, **tr)
    via_measures, _ = measures_mod._motion_from_tracks(truth_p, vals, already_smoothed=False)

    assert direct["particle_count"] == 15.0
    for key in ("typical_spacing_mm", "speed_spread_m_s", "accel_spread_m_s2", "close_pass_rate_hz", "depth_spread_mm"):
        assert math.isclose(float(direct[key]), float(via_measures[key]), rel_tol=1e-12, abs_tol=1e-12), key


def test_seed_sweep_cli_motion_and_task_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "records"
    rc = SWEEP.main([
        "--setup", str(SRC_SETUP),
        "--out-dir", str(out_dir),
        "--level", "motion",
        "--sweeps", "25",
        "--seeds", "201-203",
        "--task-index", "1",
        "--burn-in-s", "0.05",
    ])
    assert rc == 0
    rec_p = out_dir / "seed_202.json"
    assert rec_p.is_file()
    assert not (out_dir / "frames").exists()
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["status"] == "ok" and rec["seed"] == 202 and rec["level"] == "motion" and rec["sweeps"] == 25
    assert rec["timings_s"]["simulate"] > 0.0 and rec["timings_s"]["motion"] >= 0.0
    assert rec["motion"]["particle_count"] == 15.0
    for k in ("typical_spacing_mm", "speed_spread_m_s", "accel_spread_m_s2", "close_pass_rate_hz", "depth_spread_mm"):
        assert rec["motion"][k] is not None and math.isfinite(rec["motion"][k])
    assert (out_dir / "campaign.json").is_file()
    assert rec["hostname"] and rec["cpu_family"] and rec["setup_sha256"] and rec["source_setup_sha256"]

    # Reusing out_dir with the IDENTICAL seed set proceeds (e.g. another task of the same campaign)
    rc_same = SWEEP.main([
        "--setup", str(SRC_SETUP),
        "--out-dir", str(out_dir),
        "--level", "motion",
        "--sweeps", "25",
        "--seeds", "201-203",
        "--task-index", "0",
        "--burn-in-s", "0.05",
    ])
    assert rc_same == 0 and (out_dir / "seed_201.json").is_file()

    # Reusing out_dir with a DIFFERENT seed set refuses clearly and leaves campaign.json unchanged
    capsys.readouterr()
    rc_diff = SWEEP.main([
        "--setup", str(SRC_SETUP),
        "--out-dir", str(out_dir),
        "--level", "motion",
        "--sweeps", "25",
        "--seeds", "201-204",
        "--task-index", "3",
        "--burn-in-s", "0.05",
    ])
    err = capsys.readouterr().err
    assert rc_diff == 1
    assert "[201, 202, 203]" in err and "[201, 202, 203, 204]" in err and "fresh --out-dir" in err
    assert not (out_dir / "seed_204.json").exists()
    assert json.loads((out_dir / "campaign.json").read_text(encoding="utf-8"))["expected_seeds"] == [201, 202, 203]

    # Standalone --seed against a multi-seed campaign.json also refuses (exact set mismatch)
    rc_single = SWEEP.main([
        "--setup", str(SRC_SETUP),
        "--out-dir", str(out_dir),
        "--level", "motion",
        "--sweeps", "25",
        "--seed", "202",
        "--burn-in-s", "0.05",
    ])
    err_s = capsys.readouterr().err
    assert rc_single == 1
    assert "[201, 202, 203]" in err_s and "[202]" in err_s and "fresh --out-dir" in err_s

    # Sparse large-span seed lists format without materializing range()
    assert SWEEP._fmt_seed_list([1, 2, 3, 4, 5, 6, 10**12]) == "[1, 2, 3, 4, 5, 6, 1000000000000]"
    assert SWEEP._fmt_seed_list(list(range(1001, 1011))) == "1001-1010 (n=10)"

    # --chunk-size slices seeds cleanly for one array task in a fresh directory
    chunk_dir = tmp_path / "records_chunk"
    rc2 = SWEEP.main([
        "--setup", str(SRC_SETUP),
        "--out-dir", str(chunk_dir),
        "--level", "motion",
        "--sweeps", "25",
        "--seeds", "301-304",
        "--task-index", "1",
        "--chunk-size", "2",
        "--burn-in-s", "0.05",
    ])
    assert rc2 == 0
    assert (chunk_dir / "seed_303.json").is_file() and (chunk_dir / "seed_304.json").is_file()
    assert not (chunk_dir / "seed_301.json").exists() and not (chunk_dir / "seed_302.json").exists()
    assert (chunk_dir / "campaign.json").is_file()


def test_keep_tracks_reproduces_motion_without_resimulating(tmp_path: Path) -> None:
    out_dir = tmp_path / "tracks_out"
    rc = SWEEP.main([
        "--setup", str(SRC_SETUP),
        "--out-dir", str(out_dir),
        "--level", "motion",
        "--sweeps", "25",
        "--seed", "501",
        "--keep-tracks",
        "--burn-in-s", "0.05",
    ])
    assert rc == 0
    rec = json.loads((out_dir / "seed_501.json").read_text(encoding="utf-8"))
    assert rec["tracks_path"] == "seed_501_tracks.npz" and rec["tracks_sha256"]
    tracks_p = out_dir / rec["tracks_path"]
    assert tracks_p.is_file()
    assert rec["hostname"] and rec["cpu_family"] and rec["setup_sha256"] and rec["source_setup_sha256"]

    vals, _ = load_setup(SRC_SETUP, required=SIMULATE_REQUIRED)
    bm, sw = vals["benchmark"], vals["sweep"]
    with np.load(tracks_p, allow_pickle=False) as d:
        assert {"t", "xyz", "in_view", "ids", "size_class", "mass_kg", "meta_json"}.issubset(d.files)
        meta = json.loads(str(d["meta_json"].item()))
        assert meta["seed"] == 501 and meta["cpu_family"] == rec["cpu_family"] and meta["setup_sha256"] == rec["setup_sha256"]
        recomp = measures_mod.motion_statistics(
            d["t"], d["xyz"], d["in_view"].astype(bool),
            planar_only=False,
            sweep_rate_hz=float(sw["sweep_rate_hz"]),
            reference_window_s=float(bm["reference_window_s"]),
            reference_window_kernel=str(bm["reference_window_kernel"]),
            close_pass_distance_mm=float(bm["close_pass_distance_mm"]),
            v=None, a=None,
        )
    for k in ("typical_spacing_mm", "speed_spread_m_s", "accel_spread_m_s2", "close_pass_rate_hz", "depth_spread_mm"):
        assert math.isclose(float(recomp[k]), float(rec["motion"][k]), rel_tol=1e-12, abs_tol=1e-12), k


def test_collector_coverage_unknown_campaign_record_and_mixed_cpu_families(tmp_path: Path) -> None:
    # 1. Without --expected-seeds and without campaign.json: coverage must be UNKNOWN (never ok=N/N)
    no_camp = tmp_path / "no_camp"
    no_camp.mkdir()
    for seed, host, fam in (
        (1001, "skl-056", "Intel Xeon Gold 6148 (GenuineIntel family=6 model=85)"),
        (1002, "amr-193", "AMD EPYC 7H12 (AuthenticAMD family=23 model=49)"),
    ):
        (no_camp / f"seed_{seed}.json").write_text(json.dumps({
            "schema_version": "1.0", "seed": seed, "level": "motion", "sweeps": 600,
            "setup_sha256": "a" * 64, "source_setup_sha256": "b" * 64,
            "hostname": host, "cpu_family": fam, "status": "ok",
            "motion": {"particle_count": 15.0, "typical_spacing_mm": 1.0 + 0.01 * (seed - 1001)},
            "timings_s": {"simulate": 18.0, "motion": 0.6, "total": 18.6},
        }), encoding="utf-8")

    s_unk = COLLECT.collect_records(no_camp)
    assert s_unk["coverage_known"] is False
    assert s_unk["expected_seeds_source"] == "unknown"
    assert s_unk["n_expected"] is None and s_unk["n_ok"] == 2
    assert s_unk["mixed_cpu_families"] is True
    assert set(s_unk["node_families"]) == {
        "Intel Xeon Gold 6148 (GenuineIntel family=6 model=85)",
        "AMD EPYC 7H12 (AuthenticAMD family=23 model=49)",
    }
    md_unk = COLLECT.format_markdown(s_unk)
    assert "coverage=UNKNOWN" in md_unk and "ok=2/2" not in md_unk
    assert "WARNING — mixed CPU families" in md_unk
    assert "Intel Xeon Gold 6148" in md_unk and "AMD EPYC 7H12" in md_unk

    # 2. With campaign.json present (no --expected-seeds CLI flag), missing seeds are automatically listed
    (no_camp / "campaign.json").write_text(json.dumps({
        "schema_version": "1.0", "expected_seeds": [1001, 1002, 1003, 1004],
    }), encoding="utf-8")
    s_camp = COLLECT.collect_records(no_camp)
    assert s_camp["coverage_known"] is True
    assert s_camp["expected_seeds_source"] == "campaign_record"
    assert s_camp["n_expected"] == 4 and s_camp["n_ok"] == 2 and s_camp["n_failed"] == 2
    assert [f["seed"] for f in s_camp["failed_tasks"]] == [1003, 1004]
    assert all(f["status"] == "missing" for f in s_camp["failed_tasks"])
    md_camp = COLLECT.format_markdown(s_camp)
    assert "ok=2/4" in md_camp and "seed `1003` (missing)" in md_camp and "seed `1004` (missing)" in md_camp


def _write_fake_real_csv(path: Path, n_sweeps: int = 60, n_particles: int = 3) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "particle", "x", "y", "z"])
        for s in range(n_sweeps):
            t = s / 200.0
            for p in range(n_particles):
                x = 1.0 * p + 0.12 * math.sin(2.0 * math.pi * 2.5 * t + p) + 0.02 * (s // 20)
                y = 0.8 * (p % 2) + 0.10 * math.cos(2.0 * math.pi * 3.0 * t + 0.5 * p)
                z = 0.25 * (p - 1) + 0.03 * math.sin(2.0 * math.pi * 1.5 * t + p)
                w.writerow([s, p, f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])


def test_collector_stats_failed_tasks_real_blocks_and_chain(tmp_path: Path) -> None:
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    # Two ok chain records, one failed record, one missing expected seed (104), and one unexpected extra seed (999)
    for seed, sp, acc, tool_a, base_a, img_pass, pair_pct in (
        (101, 1.00, 0.40, 0.020, 0.080, "pass", 6.0),
        (102, 1.20, 0.50, 0.030, 0.060, "fail", None),
    ):
        rec = {
            "schema_version": "1.0",
            "seed": seed,
            "level": "chain",
            "sweeps": 20,
            "setup_sha256": "a" * 64,
            "status": "ok",
            "motion": {
                "particle_count": 15.0,
                "typical_spacing_mm": sp,
                "speed_spread_m_s": 0.03,
                "accel_spread_m_s2": acc,
                "close_pass_rate_hz": 40.0 + seed - 101,
                "depth_spread_mm": 0.20,
            },
            "tool_test": {
                "passed": False,
                "force_terms": {
                    "pair": {"rmse_n": 1e-15 if pair_pct else None, "spread_n": 2e-14 if pair_pct else None,
                             "pct_spread": pair_pct, "passed": pair_pct is not None, "reason": "" if pair_pct else "uncovered"},
                    "trap_xy_class0": {"rmse_n": 2e-15, "spread_n": 4e-14, "pct_spread": 5.0 + seed - 101, "passed": True, "reason": ""},
                },
                "metrics": {"accel_rms_ref_window_m_s2": tool_a, "link_f1": 0.99},
            },
            "baseline_test": {
                "passed": False,
                "force_terms": {
                    "pair": {"rmse_n": None, "spread_n": None, "pct_spread": None, "passed": False, "reason": "uncovered"},
                    "trap_xy_class0": {"rmse_n": 3e-15, "spread_n": 4e-14, "pct_spread": 7.5, "passed": True, "reason": ""},
                },
                "metrics": {"accel_rms_ref_window_m_s2": base_a, "link_f1": 0.98},
            },
            "comparison": {"accel_reduction_pct": 100.0 * (base_a - tool_a) / base_a},
            "realism": {
                "reference_kind": "lab_run",
                "passed": False,
                "checks": {
                    "motion": {"typical_spacing_mm": {"value": sp, "target": 1.05, "tolerance": 0.1, "unit": "mm", "result": "pass"}},
                    "images": {"spot_sigma_px": {"value": 0.49, "target": 0.49, "tolerance": 0.05, "unit": "px", "result": img_pass}},
                    "subpixel_hist": {"subpixel_hist_x": {"value": 0.20, "target": 0.0, "tolerance": 0.1, "unit": "bin_diff", "result": "fail"}},
                },
            },
            "timings_s": {"simulate": 1.0, "render": 2.0, "total": 5.0 + seed - 101},
        }
        (rec_dir / f"seed_{seed}.json").write_text(json.dumps(rec), encoding="utf-8")

    (rec_dir / "seed_103.json").write_text(
        json.dumps({"seed": 103, "level": "chain", "sweeps": 20, "setup_sha256": "a" * 64, "status": "failed", "error": "boom"}),
        encoding="utf-8",
    )
    # Extra unexpected seed must NOT contaminate stats or mask missing seed 104
    (rec_dir / "seed_999.json").write_text(
        json.dumps({
            "schema_version": "1.0", "seed": 999, "level": "chain", "sweeps": 20, "setup_sha256": "a" * 64,
            "status": "ok", "motion": {"typical_spacing_mm": 99.0}, "timings_s": {"total": 1.0},
        }),
        encoding="utf-8",
    )

    real_csv = tmp_path / "real.csv"
    _write_fake_real_csv(real_csv, n_sweeps=60, n_particles=3)

    out_json = tmp_path / "summary.json"
    out_md = tmp_path / "summary.md"
    rc = COLLECT.main([
        "--records-dir", str(rec_dir),
        "--expected-seeds", "101-104",
        "--real-tracks", str(real_csv),
        "--setup", str(SRC_SETUP),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    assert rc == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["n_expected"] == 4 and summary["n_ok"] == 2 and summary["n_failed"] == 2
    assert summary["unexpected_seeds"] == [999]
    assert {(f["seed"], f["status"]) for f in summary["failed_tasks"]} == {(103, "failed"), (104, "missing")}

    sp_stat = summary["motion"]["typical_spacing_mm"]
    assert sp_stat["n"] == 2
    assert math.isclose(sp_stat["mean"], 1.10, rel_tol=1e-12)
    assert math.isclose(sp_stat["sd"], math.sqrt(0.02), rel_tol=1e-12)
    assert sp_stat["min"] == 1.00 and sp_stat["max"] == 1.20

    rb = summary["real_blocks"]
    assert rb["n_blocks"] == 3 and rb["block_sweeps"] == 20 and rb["total_sweeps"] == 60
    assert rb["summary"]["particle_count"]["mean"] == 3.0
    assert rb["summary"]["typical_spacing_mm"]["n"] == 3

    ch = summary["chain"]
    assert math.isclose(ch["tool_test"]["accel_rms_ref_window_m_s2"]["mean"], 0.025, rel_tol=1e-12)
    assert math.isclose(ch["baseline_test"]["accel_rms_ref_window_m_s2"]["mean"], 0.070, rel_tol=1e-12)
    assert math.isclose(ch["accel_reduction_pct"]["mean"], 62.5, rel_tol=1e-12)
    assert ch["tool_force_terms"]["pair"]["pct_spread"]["n"] == 1
    assert ch["tool_force_terms"]["trap_xy_class0"]["pct_spread"]["n"] == 2
    assert math.isclose(ch["tool_force_terms"]["trap_xy_class0"]["pct_spread"]["mean"], 5.5, rel_tol=1e-12)
    assert ch["realism"]["images"]["spot_sigma_px"]["n_pass"] == 1
    assert ch["realism"]["images"]["spot_sigma_px"]["n_total"] == 2

    md = out_md.read_text(encoding="utf-8")
    assert "Motion Scatter: 2 Simulation Seeds vs 3 Consecutive Real Blocks (20 sweeps each)" in md
    assert "Chain Test Measurements (2 Seeds, Ours vs Baseline)" in md
    assert "Per-Term Force Errors (2 Seeds, % Spread)" in md
    assert "seed `103` (failed): boom" in md
    assert "seed `104` (missing): record file missing" in md
    assert "Unexpected seed files excluded: 999" in md

    # Mismatched seed inside filename must be reported as seed_mismatch and excluded
    mis_rec = json.loads((rec_dir / "seed_102.json").read_text(encoding="utf-8"))
    mis_rec["seed"] = 888
    (rec_dir / "seed_102.json").write_text(json.dumps(mis_rec), encoding="utf-8")
    mis_sum = COLLECT.collect_records(rec_dir, expected_seeds=[101, 102])
    assert mis_sum["n_ok"] == 1 and mis_sum["n_failed"] == 1
    assert mis_sum["failed_tasks"][0]["status"] == "seed_mismatch"
    mis_rec["seed"] = 102
    (rec_dir / "seed_102.json").write_text(json.dumps(mis_rec), encoding="utf-8")

    # Mixed [simulation] parameters (identical setup_digest, different source_setup_sha256) must be refused
    sim_dir = tmp_path / "mixed_sim"
    alt_setup = tmp_path / "alt_source.toml"
    alt_setup.write_text(
        SRC_SETUP.read_text(encoding="utf-8").replace("value = 18000000.0", "value = 19000000.0"),
        encoding="utf-8",
    )
    SWEEP.run_one_seed(setup_path=SRC_SETUP, out_dir=sim_dir, seed=401, sweeps=25, level="motion", burn_in_s=0.05)
    SWEEP.run_one_seed(setup_path=alt_setup, out_dir=sim_dir, seed=402, sweeps=25, level="motion", burn_in_s=0.05)
    r401 = json.loads((sim_dir / "seed_401.json").read_text(encoding="utf-8"))
    r402 = json.loads((sim_dir / "seed_402.json").read_text(encoding="utf-8"))
    assert r401["setup_sha256"] == r402["setup_sha256"]
    assert r401["source_setup_sha256"] != r402["source_setup_sha256"]
    with pytest.raises(ValueError, match="Mixed source_setup_sha256"):
        COLLECT.collect_records(sim_dir, expected_seeds=[401, 402])


def test_real_blocks_skip_sparse_block_and_chain_rejects_stale_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Block 1 (sweeps 20..39) has only 1 sweep -> unusable smoothing window, skipped while blocks 0 & 2 succeed
    csv_p = tmp_path / "sparse.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "particle", "x", "y", "z"])
        for s in [*range(0, 20), 25, *range(40, 60)]:
            t = s / 200.0
            for p in range(3):
                w.writerow([s, p, f"{p + 0.1 * math.sin(10 * t):.6f}", f"{0.5 * p:.6f}", f"{0.2 * p:.6f}"])
    rb = COLLECT.compute_real_block_motion(csv_p, SRC_SETUP, block_sweeps=20)
    assert rb["n_blocks"] == 2 and rb["n_blocks_skipped"] == 1 and rb["n_blocks_total"] == 3

    # Stale score file under --keep-frames must be unlinked and score refusal (rc=2) must fail
    out_dir = tmp_path / "keep"
    stale_dir = out_dir / "frames" / "seed_101"
    stale_dir.mkdir(parents=True)
    stale_score = stale_dir / "tool_score_test.json"
    stale_score.write_text('{"passed": true, "metrics": {}}\n', encoding="utf-8")

    seen_render_argv: list[list[str]] = []

    def fake_cli(argv: list[str]) -> int:
        if argv[0] == "render":
            seen_render_argv.append(list(argv))
            case_dir = Path(argv[argv.index("--out") + 1])
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "setup.toml").write_text(SRC_SETUP.read_text(encoding="utf-8"), encoding="utf-8")
            (case_dir / "manifest.json").write_text("{}", encoding="utf-8")
            (case_dir.parent / f"{case_dir.name}_truth.npz").write_bytes(b"x")
            return 0
        if argv[0] == "track":
            td = Path(argv[argv.index("--out") + 1])
            td.mkdir(parents=True, exist_ok=True)
            (td / "tracks.npz").write_bytes(b"x")
            return 0
        if argv[0] == "score":
            return 2  # refusal: writes nothing; stale file must already be unlinked
        return 0

    import os as _os
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    if hasattr(_os, "sched_getaffinity"):
        monkeypatch.setattr(_os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    monkeypatch.setattr(SWEEP.cli_mod, "main", fake_cli)
    monkeypatch.setattr(SWEEP, "validate_format", lambda _k, _p: {})
    monkeypatch.setattr(SWEEP, "manifest_identity", lambda _m, _p: "c" * 64)
    with pytest.raises(RuntimeError, match="refused or failed"):
        SWEEP.run_one_seed(
            setup_path=SRC_SETUP,
            out_dir=out_dir,
            seed=101,
            sweeps=25,
            level="chain",
            burn_in_s=0.05,
            keep_frames=True,
            tracker_settings=ROOT / "setups/template.tracker.toml",
        )
    assert not stale_score.exists()
    assert seen_render_argv and "--workers" in seen_render_argv[0]
    assert int(seen_render_argv[0][seen_render_argv[0].index("--workers") + 1]) == 4
    rec = json.loads((out_dir / "seed_101.json").read_text(encoding="utf-8"))
    assert rec["status"] == "failed"


def test_chain_tracker_needs_explicit_or_sibling(tmp_path: Path) -> None:
    """No silent fallback to setups/<name>.tracker.toml (it holds the real-frame choices)."""
    sp = tmp_path / "src.toml"
    sp.write_bytes(SRC_SETUP.read_bytes())
    with pytest.raises(ValueError, match="pass --tracker-settings"):
        SWEEP._resolve_tracker_template(sp, {}, None)
    sib = tmp_path / "src.tracker.toml"
    sib.write_text("", encoding="utf-8")
    assert SWEEP._resolve_tracker_template(sp, {}, None) == sib
