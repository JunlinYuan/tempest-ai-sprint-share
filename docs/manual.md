> Development reference at `9d14749a`, with the paragraph on the sweeps the link score counts from `7fc1dfef` and the linking corrections from `44633594`. Paths and commands assume the original checkout. For this distribution, the [code guide](../code/README.md) gives the paths and commands. The `forces` stage estimates effective forces from tracks.
# TEMPEST Track Manual

## Quick Start

1. Install dependencies with `uv sync` (Python 3.12+, `uv` only).
2. Preview any action with `just <cmd> --preview` (or `uv run -m tempest_track <cmd> --preview`).
3. Copy `setups/template.toml` and `setups/template.tracker.toml` side by side (`<name>.toml`, `<name>.tracker.toml`).
4. Run `just check` (manual, templates, `examples/real_15p/`, diff map) and `just test --for-diff`.
5. See `docs/contracts.md` for frozen formats, SI units, sweep mapping, and module entry points.

## New Experiment Recipe

New setup/tracker files, no code changes: `just calibrate` -> `just simulate --match` and `just render` -> `just track --method baseline` (rendered and real) -> `just score --realism` -> `just tune` -> `just track` -> `just score`.

## HPCC Batch Submission

Run heavy compute commands on MSU HPCC (`account=general`, walltime `<= 04:00:00`) via `tools/hpcc/submit --preview --time HH:MM:SS [--cpus N] [--mem SIZE] [--name TAG] [--wait] -- <command> [args...]`. See `docs/hpcc-notes.md` for sizing, isolation, and handoff rules.

## Number to Climb (Per Stage)

Every `just score` invocation prints its governing `CLIMB` line first. Target brackets apply to small clouds (9..15 particles) and ~100-particle clouds (80..120); at other counts detect, depth, link and kinematics report measurements ungraded, while forces and the whole chain, whose PRD rows carry no bracket, are graded. The whole-chain gate `mean(r_s) - sd(r_s, ddof=1) >= 0.30` is our operational reading of PRD section 4 (`at least 30% below, by more than the spread across seeds`).

| Stage (`meta_key`) | Governing climb metric | Unit | Small (9..15p) | Large (80..120p) | Applicability |
|---|---|---|---|---|---|
| `detect` (`meta_json`) | `max(pos_rms_x_px, pos_rms_y_px)` | px | rec/prec>=0.99, xy<=0.10 px | rec/prec>=0.97, xy<=0.10 px | sim (all); replay (hist report-only); real (spots_per_lit_frame <=10%) |
| `depth` (`meta_json`) | `pos_rms_z_sl [planar: xy px]` | sl | rec/prec>=0.99, dup=0, xy<=0.10, z<=0.20 | rec/prec>=0.97, dup=0, xy<=0.10, z<=0.20 | sim (all); replay (z hist report-only) |
| `link` (`meta_json`) | `swaps_per_100_close_passes` | per 100 cp | F1>=0.995, swaps<=0.5 | F1>=0.98, swaps<=2.0 | sim & replay |
| `kinematics` (`meta_json`) | `accel_rms_ref / accel_spread_ref` | % spread | vel<=5%, accel<=15% spread | vel<=5%, accel<=15% spread | sim at the truth's times (other clocks: printed, comparisons missing); replay report-only |
| `forces` (`fit_json`) | `max_term(rmse / term_spread)` | % spread | pair, and trap per size class, <=10% spread | pair, and trap per size class, <=10% spread | sim 3D only (replay & planar unavailable); any particle count |
| `whole chain` (`meta_json`) | `mean(r_s) accel reduction vs baseline` | % | mean-sd>=30%, S_base<=S_tool | mean-sd>=30%, S_base<=S_tool | sim (>=2 distinct seeds); operational reading of PRD s4 |
| `agreement` (`meta_json`) | `max_axis_agree_pos_rms_m / identical_link_fraction / count_match_fraction` | m / frac | Real: <=tol_axis, links>=99.5%; Base: cnt/links>=99% | Real: <=tol_axis, links>=99.5%; Base: cnt/links>=99% | real frames (reference_tracks.csv); agreement never accuracy |

### Scorer Protocol Constants, Companions, Diagnostics, and Recipes

- **Sprint 1 protocol constants:** matching radius `min(5.0*sigma*min(px_x,px_y), 0.45*d_cp)`, `r_z = min(2.0*FWHM/dz, max(1.0, 0.45*d_cp/dz))`, `TRUE_LINK_MAX_GAP = 3` sweeps, `PRD_POS_RMS_MAX_PX = 0.10`, `PRD_Z_RMS_MAX_SL = 0.20`, `PRD_REAL_SPOTS_TOL = 0.10`, `REALISM_MAX_SWEEPS = 50`. Depth's moving/static split uses truth in-sweep displacement above each sweep's truth median over scored particles. Kinematics and force spreads come from the set's full eligible truth; off-grid uniform clocks (printed, their comparisons missing; requires >= 3 timestamps in truth range and truth stretches >= 2) grade coverage over distinct eligible truth cells, and unsmoothed acceleration compares the deterministic part only.
- **Sweeps the link score counts:** `breaks`, `link_f1` and the link `coverage` count only the sweeps from the first to the last row of `tracks.npz` (a set without rows: every sweep). The link diagnostics hold `sweeps_counted` (first and last), `sweeps_left_out` (the sweeps outside them in which the truth has a particle in view) and `true_links_left_out`; the label names them when `sweeps_left_out` is above 0. Two sets are comparable in these three measures only on the same `sweeps_counted`. The pass decision uses F1 over all true links given to the scorer (`comparisons.link_f1`).
- **Diagnostics & realism notes:** Scored runs (known-answer, agreement, real-spots) write `<out_stem>_diagnostics.json` as `{"report_kind", "label", "stage_results": {<stage>: complete StageResult}}` (no cross-stage merge); `diagnostics.comparisons` lists each required comparison of the set with its state (`passed`, `failed`, `not applicable`, `missing`): a missing one fails the stage, an unlisted one is not graded. With several size classes the trap rows are per class of the matched truth particle (`trap_xy_class<c>`, `trap_z_class<c>`), the pair row is the curve before the charge factors, and a track marked unassigned (`size_class < 0`) is not compared. Realism runs record per-side histogram `(N, source)` and applied bin tolerance in `checks.subpixel_hist[*].note` (`n_samples = min(N_1, N_2)`), and every realism row ends with `; ops=<compact json>` (`stat`, `sweeps`; `slice_idx`/`max_target` on slice rows; `se_block` on grey-code frequency; `iqr_h1`/`iqr_h2`/`split_half_iqr` on IQR rows; `bins`/`n_tool`/`n_ref` on histograms). Realism row specs and visual-review defaults follow `docs/thrusts/f-benchmark-sets/interfaces.md` §1 (`--max-sweeps 0` measures all complete sweeps).
- **Agreement `CLIMB` examples:** `CLIMB [agreement-real: max_axis_agree_pos_rms_m (axis=x)]: 2.1e-06 m` · `CLIMB [agreement-baseline: identical_link_fraction]: 0.996` · `CLIMB [agreement-unaligned: count_match_fraction]: 1` · `CLIMB [detect-real: rel_count_diff]: 0.02`.
- **Worked recipes (use `--preview` to see every resolved companion and output):**
  1. Test measurement (no realism record): `just score --test --setup <bundle>/setup.toml --input <out_dir> --truth <bundle>_truth.npz --out .cache/score.json` -> writes `score.json` + `score_diagnostics.json` (exit `0` pass, `1` fail, `2` refused).
  2. Guarded accuracy: `just score --setup <bundle>/setup.toml --input <out_dir> --truth <bundle>_truth.npz --out .cache/score.json` (requires passing `realism.json` and pinned `meta.json`; exit `2` refused on unpinned `examples/shared_sim_15p`).
  3. Real-frames agreement: `just score --setup <run>.toml --input <out_dir> --truth reference_tracks.csv --real-manifest <real>/manifest.json --ref-sweep-offset 0 --baseline-score base.json --out .cache/agr.json` -> writes `agr.json`, `agr_diagnostics.json`, `differences.csv` (`--real-manifest` optional when manifest sits beside `--truth` or `--setup`).
  4. Realism step 1 (write blinded pairs): `just score --realism [--public-realism] --setup <bundle>/setup.toml --truth <bundle>_truth.npz --real-manifest <real>/manifest.json --visual-pairs-dir .cache/pairs [--n-pairs 1 --visual-slices <s_idx>] [--visual-key <path>.key.json] [--max-sweeps 50] --out <bundle>/realism.json` -> writes `realism.json` (`passed=false`, exit `1`), `pairs/pair_*.png`, and external `<key>.json`.
  5. Realism step 2 (read-only verify set/single review): `just score --realism [--public-realism] --setup <bundle>/setup.toml --truth <bundle>_truth.npz --real-manifest <real>/manifest.json --visual-pairs-dir .cache/pairs [--visual-key <set>.key.json] --visual-review review.json --out <bundle>/realism.json` -> verifies all `2 * len(pairs)` PNG/key bytes and stores `review_file` relative to `realism.json` (exit `0` pass).

Minimal unified `--visual-review` JSON example (single case = set of 1; additional cases list `{"case", "rendered_manifest_sha256", "setup_sha256"}` in `covered_bundles`):

```json
{
  "set_name": "pairs",
  "reviewer": "build-reviewer",
  "real_manifest_sha256": "<64-hex>",
  "pairs": [{"case": "pairs", "rendered_manifest_sha256": "<64-hex>", "setup_sha256": "<64-hex>", "slice_idx": 4, "a_sha256": "<64-hex>", "b_sha256": "<64-hex>"}],
  "reviewed_frame_sha256s": ["<pair_01_a_sha256>", "<pair_01_b_sha256>"],
  "covered_bundles": [],
  "open_differences": []
}
```

## Baseline (`just track --method baseline`)

TrackPy + SPIFF baseline behind frozen `spots.npz`, `positions.npz`, `tracks.npz`.

| Key | Rule | Unit | Omission | Description |
|---|---|---|---|---|
| `trackpy_params.diameter_xy` | `odd>=3` | px | required | 2D/3D lateral TrackPy diameter |
| `trackpy_params.diameter_z` | `odd>=3` | sl | req if N_fwd>1 | 3D axial TrackPy diameter |
| `trackpy_params.minmass_2d` | `num>=0` | counts | required | 2D linear-count minmass |
| `trackpy_params.minmass_3d` | `num>=0` | counts | required | 3D linear-count minmass |
| `trackpy_params.search_range_mm` | `num>0` | mm | required | Max sweep-to-sweep link distance |
| `trackpy_params.memory_sweeps` | `int>=0` | sweeps | required | Max missed sweeps bridged |
| `trackpy_params.separation_xy` | `num>0` | px | optional (d+1) | Min lateral feature separation |
| `trackpy_params.separation_z` | `num>0` | sl | optional (d+1) | Min axial feature separation |
| `trackpy_params.noise_size` | `num>=0` | px | optional (1) | Gaussian bandpass smoothing size |
| `trackpy_params.smoothing_size` | `odd>=3` | px | optional (d) | Background boxcar size |
| `trackpy_params.percentile` | `pct` | % | optional (64) | Peak brightness percentile cut |
| `trackpy_params.threshold` | `num>=0` | counts | optional (None) | Min bandpass pixel threshold |
| `trackpy_params.preprocess` | `bool` | — | optional (true) | Enable TrackPy bandpass filter |
| `trackpy_params.max_iterations` | `int>=1` | — | optional (10) | Max centroid refine iterations |
| `trackpy_params.topn` | `int>=1` | — | optional (None) | Keep top N spots per frame/sweep |
| `spiff_params.enabled` | `bool` | — | required | Apply empirical-CDF SPIFF flattening |
| `spiff_params.axes` | `axes` | — | req if enabled | Axes to flatten (z skipped planar) |
| `spiff_params.n_bins` | `int>=2` | bins | optional (64) | SPIFF CDF histogram bin count |
| `spiff_params.min_samples` | `int>=1` | spots | optional (500) | Min unsaturated spots to fit CDF |
| `spiff_params.cdf_path` | `str` | — | optional (None) | Frozen SPIFF CDF .npz path |
| `spiff_params.cdf_sha256` | `sha64` | — | req if cdf_path | SHA-256 of frozen SPIFF CDF |

- **Shared example:** `just track --method baseline --setup examples/shared_sim_15p/setup.toml --baseline-tracker docs/thrusts/e-baseline/results/shared_sim_15p.tracker.toml --out data/work/e-baseline/shared_sim_15p` then `just score --test`.
- **HPCC timing:** `tools/hpcc/submit --preview --time 00:25:00 -- track --method baseline --setup setups/15p.toml --baseline-sample-sweeps 200`.
- **Settings fit:** `uv run docs/thrusts/e-baseline/results/fit_baseline_settings.py --run 15p --manifest <manifest.json> --pnas-csv <cleared.csv>`.

## Commands

Every `just <cmd>` forwards to `uv run -m tempest_track <cmd>` with identical options.

### `calibrate`

```text
usage: tempest-track calibrate [-h] [--preview] [--setup SETUP] [--camera-only]
                               [--tracks TRACKS] [--alignment ALIGNMENT]
                               [--scale-from SCALE_FROM]
                               [--target-count TARGET_COUNT]
                               [--brightness-from BRIGHTNESS_FROM]
                               [--link-scales-from LINK_SCALES_FROM]
                               [--corrections-from CORRECTIONS_FROM]
                               [--reference-camera-setup REFERENCE_CAMERA_SETUP]
                               [--class-brightness-json CLASS_BRIGHTNESS_JSON]
                               [--record-out RECORD_OUT]
                               [--sweep-range SWEEP_RANGE] [--spot-optics]
                               [--camera-response] [--depth-model]
                               [--tracker-from TRACKER_FROM]
                               [--tracker-record TRACKER_RECORD] [--shape-fits]
                               [--sheet-shape] [--manifest MANIFEST] [--out OUT]

Measure setup values and first tracker settings.

options:
  -h, --help            show this help message and exit
  --preview             Print action without writing.
  --setup SETUP         Experiment setup TOML.
  --camera-only         Calibrate sweep/camera/optics only.
  --tracks TRACKS       Tracks for the motion values (reference CSV, tracks.npz,
                        truth).
  --alignment ALIGNMENT
                        Thrust E's lab_sweep_alignment.json (origin and axis
                        signs).
  --scale-from SCALE_FROM
                        Calibrated base setup to scale (own mode, with --target-
                        count).
  --target-count TARGET_COUNT
                        Particle count of the scaled setup.
  --brightness-from BRIGHTNESS_FROM
                        A tool run's tracks.npz (link.brightness_weight empty):
                        writes link.brightness_weight into the tracker beside
                        --setup (own mode).
  --link-scales-from LINK_SCALES_FROM
                        A Pass-1 tool run's tracks.npz (Pass-2 link keys empty):
                        writes link.axis_scales_m, brightness_weight,
                        young_brightness, edge_trim, identity_odds,
                        second_search_odds and stitch_max_gap_sweeps into the
                        tracker beside --setup (own mode).
  --corrections-from CORRECTIONS_FROM
                        With --link-scales-from only: a tracker file whose
                        link.join_cut_tracks, refit_odds, motion_exchange_odds,
                        edge_drop_probability and correction_scales are copied
                        (without it the five are written empty).
  --reference-camera-setup REFERENCE_CAMERA_SETUP
                        Verified reference setup TOML for borrowed map.
  --class-brightness-json CLASS_BRIGHTNESS_JSON
                        Optional measured class-brightness JSON (e.g. 15p).
  --record-out RECORD_OUT
                        Output path for the measurement record JSON.
  --sweep-range SWEEP_RANGE
                        Optional half-open sweep slice A:B (e.g. 0:100).
  --spot-optics         Own mode: fit optics.spot_shape_params (angle_deg,
                        y_defocus/aspect_ratio, log_ar_sweep_sd) from isolated
                        spots in --manifest; needs --setup, --out (!=--setup),
                        --record-out.
  --camera-response     Own mode: fit camera.response_params from --manifest
                        (--setup, --out, --record-out).
  --depth-model         Own mode: fit optics.sheet_params + rescaled
                        spot_flux_counts from frames alone (--setup, --manifest,
                        --tracker-from, --out, --record-out).
  --tracker-from TRACKER_FROM
                        Source .tracker.toml (for --camera-response handoff or
                        --depth-model).
  --tracker-record TRACKER_RECORD
                        Calibration record JSON paired with --tracker-from for
                        --depth-model (default: <tracker_stem>.json).
  --shape-fits          Also measure the optional spot width law and split sheet
                        (optics.spot_sigma_focus_px ...).
  --sheet-shape         Diagnostic, opt-in: measure the sheet's shape per half
                        (optics.sheet_fwhm_up_mm, sheet_fwhm_down_mm,
                        sheet_exponents): track depth, fit the crossing profile,
                        repeat until stable. It failed its Gaussian-control
                        depth check (docs/jobs/sheet-calibrate/report.md); check
                        the printed rounds, convergence and chi2/dof before
                        using it. Its result is in the written setup and the
                        record's meta.sheet_shape (its rounds[0].assumed: the
                        starting widths); the record's image holds preliminary
                        camera measurements. From frames and setup only:
                        --camera-only --sheet-shape on a calibrated setup with
                        its tracker file.
  --manifest MANIFEST   Optional ingest manifest.json path.
  --out OUT             Output calibrated setup TOML path.

Camera-only recipe (exit 0/1/2):
  just calibrate --camera-only --setup=examples/real_15p/15p.toml --record-out=.cache/r.json --out=.cache/s.toml
  uv run python -m tools.independent_verify_camera --manifest=examples/real_15p/manifest.json --setup=.cache/s.toml --record-json=.cache/r.json --out=.cache/v.json
  uv run python -m tools.closure_camera --setup=.cache/s.toml --record-json=.cache/r.json --out=.cache/c.json
  HPCC: tools/hpcc/run_camera_calibration.sh --preview
Full recipe (camera, motion, first tracker settings; motion from --tracks, else the setup's
reference tracks, else TrackPy on the frames):
  just calibrate --setup=setups/15p.toml --manifest=<ingest>/manifest.json --record-out=.cache/r.json --alignment=docs/thrusts/e-baseline/results/lab_sweep_alignment.json --out=.cache/15p.toml
  HPCC: tools/hpcc/run_full_calibration.sh --preview
Scaled setup (constant areal density):
  just calibrate --scale-from=setups/15p.toml --target-count=100 --out=setups/100p.toml
  uv run python -m tools.proof_calibrate --preview
Brightness weight of the link cost (after one run with it empty):
  just calibrate --setup=<name>.toml --brightness-from=<run>/tracks.npz
Pass-2 link scales, brightness weight, and short-gap stitching (after one Pass-1 run; HPCC sequence: docs/thrusts/linking-2x/results/README.md):
  just calibrate --setup=<name>.toml --link-scales-from=<run>/tracks.npz [--corrections-from=<tracker.toml>]
  --corrections-from copies link.join_cut_tracks, refit_odds, motion_exchange_odds, edge_drop_probability and correction_scales
    from that tracker file (the simulated 15-particle set only: setups/proposed/run_1001.tracker.toml);
    without it, for a planar setup or without link.final_trim_px, the five are written empty (corrections off).
  Cleanup & Pass 2: only full 3D calibrate sets depth.chain_cleanup=true and resets Pass-2/brightness keys (--scale-from,
    --camera-response, planar keep theirs); rerun Pass 1 + --link-scales-from after full 3D recalibration or setup/tracker changes.
Spot optics (own mode; writes optics.spot_shape_params + width law, leaves sheet/tracker intact):
  just calibrate --spot-optics --setup=setups/15p.toml --manifest=<ingest>/manifest.json --sweep-range 0:4800 --out=.cache/15p_spot.toml --record-out=.cache/spot_record.json
  Probe render: just render --setup=.cache/15p_spot.toml --traj=<traj.npz> --out=.cache/r1 --reference-kind=lab_run --reference-manifest=<ingest>/manifest.json
  Planar detect check (copy one populated <setup>.tracker.toml beside both <before|after>.toml, verify identical
    with shasum -a 256; note detect.py:62 also reads spot_shape_params.aspect_ratio from --setup):
    just track --only detect --setup=<before|after>.toml --input=<ingest>/manifest.json --out=.cache/det_<before|after>
  Limits: assumes no configured pixel_crosstalk; planar mode keeps log_ar_sweep_sd off (1 spot per crossing).
  Record JSON keys: ['manifest_sha256', 'n_crossings', 'n_isolated_spots', 'records', 'region_band_diagnostic', 'sweep_range']
Camera response (camera.response_params; omit the table to keep response off; calibrate writes it when fitted):
  - comb_bin_edges: Rolling 9-code local bin-width weights from grey_code_counts ('off'|'full').
  - shot_noise_model: Spot shot-noise draw ('gamma' continuous stand-in).
  - temporal_read_noise_counts: Per-frame Gaussian read noise SD in linear counts (>=0).
  - fpn_sigma_counts: Static per-pixel Gaussian dark offset SD (>=0; seed (seed,37)).
  - dark_spatial_quad: Empty or 6 floats [c0,a_x,b_x,a_y,b_y,c_xy] on centered [-0.5,0.5] coords.
  - dark_slice_offsets: Empty or length frames_per_sweep per-slice dark offsets.
  Cutoffs: comb(|w-1|>0.15, >5.0 SE, n>=50), sat_top>=100 px, dark_pos>=1e-04.
  Two-step: calibrate --camera-only --sweep-range A:B -> calibrate --camera-response --sweep-range A:B.
Depth sheet model (optics.sheet_params; omit for legacy rendering and depth.py; overrides depth.symmetric_sheet in exposure fit when >= 2 unsaturated spots exist while grouping uses optics.sheet_fwhm_mm; verification covers upward sawtooth scans only; exposure_crlb unchanged):
  Keys (9): model, width_up_mm, width_down_mm, beta_up, beta_down, cutoff_up, cutoff_down, turn_span_scale, turn_center_shift_sl; models=['sym_gaussian', 'split_gaussian', 'split_gg', 'split_gg_quartic']; width_sl=[0.15, 5.0], beta=[0.8, 6.0], cutoff=[0.0, 0.6], turn_scale=[0.2, 5.0].
  Command: just calibrate --depth-model --setup <pre.toml> --manifest <manifest.json> --tracker-from <t.tracker.toml> [--tracker-record <t.json>] --out <out.toml> --record-out <rec.json>.
  General order: run --camera-only then --camera-response (add --tracker-from to refresh tracker); then fit --spot-optics and --depth-model (no --tracks needed).
```

### `tune`

```text
usage: tempest-track tune [-h] [--preview] [--setup SETUP] [--jobs JOBS]
                          [--workers WORKERS] [--dev-dir DEV_DIR] [--out OUT]

Tune tracker settings (<name>.tracker.toml) on dev sets.

options:
  -h, --help         show this help message and exit
  --preview          Print action without writing.
  --setup SETUP      Experiment setup TOML.
  --jobs JOBS        Candidate chains run at the same time.
  --workers WORKERS  Worker processes per parallel stage (default: allocated
                     cores; 1 = serial).
  --dev-dir DEV_DIR  Development datasets directory.
  --out OUT          Output directory for the tuned tracker file and
                     tune_summary.json.
```

### `simulate`

```text
usage: tempest-track simulate [-h] [--preview] [--setup SETUP] [--sweeps SWEEPS]
                              [--burn-in-s BURN_IN_S]
                              [--matched-setup-out MATCHED_SETUP_OUT]
                              [--match-seeds MATCH_SEEDS] [--match]
                              [--motion-setup MOTION_SETUP] [--out OUT]
                              [--seed SEED]

Simulate true trajectories with saved forces.

options:
  -h, --help            show this help message and exit
  --preview             Print action without writing.
  --setup SETUP         Experiment setup TOML.
  --sweeps SWEEPS       Number of full sweeps to record.
  --burn-in-s BURN_IN_S
                        Override equilibration duration in seconds.
  --matched-setup-out MATCHED_SETUP_OUT
                        Write hidden setup TOML with fitted [simulation]
                        (required for --match).
  --match-seeds MATCH_SEEDS
                        --match on the mean of this many seeds (default 1: one
                        run).
  --match               Match calibrated motion values.
  --motion-setup MOTION_SETUP
                        Calibrated setup TOML with motion values for --match.
  --out OUT             Output truth_traj.npz path.
  --seed SEED           Random seed.

Supported [simulation] force_params keys (strict; unknown keys refused):
  Common: rc_m [m]: Pair cutoff radius; k_xy_n_m [N/m]: Horizontal trap stiffness (opt for --match); k_z_n_m [N/m]: Vertical trap stiffness (opt for 3D --match)
  Yukawa: A_yuk_j_m [J*m]: Yukawa strength q^2/(4*pi*eps_0); lambda_d_m [m]: Yukawa screening length
  LJ: eps_j [J]: Lennard-Jones well depth; sigma_m [m]: Lennard-Jones length scale
  Optional: potential [-]: Pair potential: 'yukawa' (default) or 'lj'; trap_center_m [m]: [xc, yc, zc] trap centre (default: camera/lit mid); thermal_enabled [-]: Enable Langevin thermal force (default: true); n_substeps [-]: Override BAOAB substeps per output frame; burn_in_s [s]: Override equilibration duration before t=0; gravity_m_s2 [m/s^2]: Gravitational acceleration g_z >= 0 (default: 9.80665); height_sd_m [m]: One per size class: SD of each particle's own equilibrium height about its class layer (default none: one height per class; drawn once per run, own random stream); dust_temperature_z_k [K]: Dust temperature of the vertical (z) motion only (default none: simulation.dust_temperature_k on all three axes); fitted by simulate --match to each class's depth motion within a particle when particles.class_depth_sd_mm is set; lambda_d_class_m [m]: One per size class: that class's Yukawa screening length; the pair of classes a and b uses sqrt(lambda_a lambda_b) (Yu et al., PNAS 2025, Materials and Methods) in place of lambda_d_m, its force minus the derivative of its own potential (default none: lambda_d_m for every pair); yukawa only; k_xy_class_factor [-]: One per size class: multiplies that class's horizontal trap stiffness (charge factor x k_xy_n_m) (default none: 1 for every class); simulate --match fits it, first class fixed at 1, to each class's rms radius over the first class's when particles.class_rms_radius_mm is set; dust_temperature_z_class_factor [-]: One per size class: multiplies the vertical dust temperature (dust_temperature_z_k, else dust_temperature_k) for that class (default none: 1 for every class); height_wander_sd_m [m]: One per size class: SD of a slow, smooth wander of each particle's vertical equilibrium (an Ornstein-Uhlenbeck process of time height_wander_time_s followed with a lag of the same time: autocorrelation (1 + t/tau) exp(-t/tau), little power at the vertical oscillation; own random stream, stationary from the start), applied as the force charge factor x k_z_n_m x wander and recorded as the term 'wander' (random forcing, like 'thermal': not in the recorded acceleration a) (default none: no wander); needs height_wander_time_s; height_wander_time_s [s]: One per size class: time tau of that wander (> 0; unused where the SD is 0); wake_charge_fraction [-]: Ion wake (Yu et al., PNAS 2025, SI Eq. S21): the positive charge under each particle as a fraction q~ of the particle's charge magnitude (SI Fig. S2: 0.5); the force on i from j and j's wake is no longer minus the force on j from i (default none: no wake); needs wake_distance_m and wake_cutoff; yukawa only; wake_distance_m [m]: Ion wake: distance h of the wake below its particle (> 0; the lab's model: 0.3 x the Debye length, Shu, Li, Yu, Burton, arXiv:2602.16074, p. 9); wake_cutoff [-]: Ion wake: dimensionless cutoff b (> 0) of SI Eq. S21 that keeps the wake attraction finite near the wake (SI Fig. S2: 0.2); charge_height_length_m [m]: Charge against height (SI Eq. S17): the pair force uses each particle's charge times (l - z)/(l - charge_height_ref_m) at its current height z, with l this length (SI Fig. S2: 1 mm; the trap keeps the class charge) (default none: charges do not change with height); needs charge_height_ref_m; charge_height_ref_m [m]: Charge against height: the height z at which the class charges (A_yuk_j_m and charge_factor) apply (Fig. 4 of the paper: z = 0.03 mm); charge_floor_c [C]: Charge against height: smallest charge magnitude (SI Eq. S17: 8e-16 C) (default none: no floor other than zero); omega_z_rad_s [rad/s]: Effective gas-frame angular velocity about trap z-axis (default: 0.0); surrogate for vortical ion-drag circulation driven by the electrode magnet (Yu et al., PNAS 2025, doi:10.1073/pnas.2505725122, p. 5 & M&M p. 7 of 8; paper gives no rate; +7.11 rad/s is clip-average dust rotation measured on public 15p tracks). Implements azimuthal drive m*gamma*omega_z*r_xy (exact steady-state equivalence holds only for that force law); forces.py subtracts still-gas drag, so omitted swirl is partially absorbed by the force fit (not residual-only)
```

### `render`

```text
usage: tempest-track render [-h] [--preview] [--setup SETUP] [--no-noise]
                            [--reference-kind {lab_run,declared_setup,declared_setup_with_spot_ref}]
                            [--reference-manifest REFERENCE_MANIFEST]
                            [--release-tier {dev,frozen}]
                            [--brightness-mode {random,matched}]
                            [--workers WORKERS] [--traj TRAJ] [--out OUT]
                            [--seed SEED] [--stride STRIDE]

Render truth_traj.npz into frames.zip, manifest.json, meta.json, setup.toml, and <out>_truth.npz.

options:
  -h, --help            show this help message and exit
  --preview             Print action without writing.
  --setup SETUP         Experiment setup TOML.
  --no-noise            Disable Poisson shot noise and Gaussian read noise.
  --reference-kind {lab_run,declared_setup,declared_setup_with_spot_ref}
                        Optional realism reference kind to pin in meta.json
                        (expected_reference_kind).
  --reference-manifest REFERENCE_MANIFEST
                        Real run's ingest manifest.json (for lab_run or
                        declared_setup_with_spot_ref).
  --release-tier {dev,frozen}
                        Bundle tier: 'dev' keeps integer render_seed; 'frozen'
                        writes render_seed=null.
  --brightness-mode {random,matched}
                        Particle brightness draw: 'random' log-normal or
                        'matched' per-class quantiles.
  --workers WORKERS     Worker processes for parallel sweep rendering (default:
                        1 = serial; bounded by Slurm allocation and affinity).
  --traj TRAJ           Input truth_traj.npz path.
  --out OUT             Output bundle directory.
  --seed SEED           Random seed.
  --stride STRIDE       Trajectory snapshot stride.

Thrust C/F render scope (refused with exit 2 outside scope):
  - optics.spot_shape == 'gaussian' (Airy/elliptical belong to Thrust K)
  - --stride == 1 and truth_traj source in ('simulation', 'replay') at camera frame cadence
Real-reference pinning in meta.json (optional; required by score --realism):
  - --reference-kind lab_run|declared_setup_with_spot_ref requires --reference-manifest
    pointing to a single-file zip_tiff ingest manifest.json; lab_run also requires
    source setup data.source_manifest_sha256 == manifest_identity(--reference-manifest).
  - --reference-kind declared_setup forbids --reference-manifest (pins archive sha as null).
Spot optics (optics.spot_shape_params; empty keeps legacy path):
  - angle_deg: Fixed tilt deg [-90, 90] rotating both orthogonal width axes.
  - y_defocus: 3D vertical defocus {slope_px_per_sl >= 0, focus_sl} paired with optics.spot_sigma_focus_y_px.
  - aspect_ratio: Planar vertical-to-horizontal width ratio (> 0); mutually exclusive with y_defocus.
  - log_ar_sweep_sd: Crossing-to-crossing SD of log(sigma_x/sigma_y) (>= 0); seed (run_seed, 19, pid, sweep).
  Bounds: min_width=0.2 px, switch=0.45 px (6x6/10x10), min_crossings=20, min_planar_spots=50, keep>2.0 SE.
```

### `track`

```text
usage: tempest-track track [-h] [--preview] [--setup SETUP] [--input INPUT]
                           [--out OUT]
                           [--only {ingest,calibrate,detect,depth,link,kinematics,forces,baseline,simulate,render,score}]
                           [--method {tool,baseline}] [--workers WORKERS]
                           [--ingest-verify-frames]
                           [--ingest-sample-frames INGEST_SAMPLE_FRAMES]
                           [--detect-no-grey-invert] [--forces-assign-only]
                           [--forces-tracks FORCES_TRACKS]
                           [--forces-assignment FORCES_ASSIGNMENT]
                           [--baseline-tracker BASELINE_TRACKER]
                           [--baseline-sample-sweeps BASELINE_SAMPLE_SWEEPS]
                           [--baseline-spiff-cdf BASELINE_SPIFF_CDF]

Run the chain to forces (ours or --method baseline), or one stage (--only).

options:
  -h, --help            show this help message and exit
  --preview             Print action without writing.
  --setup SETUP         Experiment setup TOML.
  --input INPUT         Input archive/manifest or upstream stage file.
  --out OUT             Output directory for stage files.
  --only {ingest,calibrate,detect,depth,link,kinematics,forces,baseline,simulate,render,score}
                        Run one stage on its upstream file.
  --method {tool,baseline}
                        Chain to run (default: chain.default_method of the
                        tracker settings file).
  --workers WORKERS     Worker processes for parallel stages (default: allocated
                        cores; 1 = serial).

ingest options:
  --ingest-verify-frames
                        Decode every frame via open_stack and verify
                        shape/dtype/hash before writing.
  --ingest-sample-frames INGEST_SAMPLE_FRAMES
                        Decode first N frames to time and project full-archive
                        HPCC walltime.

detect options:
  --detect-no-grey-invert
                        Skip camera grey-level map inversion (raw-code control).

forces options:
  C>=2 requires --forces-tracks (defaults to sibling tracks.npz) unless
  --forces-assignment has method='supplied_truth', tracks_sha256=null, and
  zero unassigned tracks; kinematics track_ids must be a subset of non-
  spurious tracks track_ids. class_assignment.json top keys: schema_version,
  manifest_sha256, setup_sha256, tracks_sha256, observable, method,
  class_count, status, reason, separability, tracks; row keys: track_id,
  size_class, mass_kg, margin, n_sweeps, status, reason.

  --forces-assign-only  Write class_assignment.json only.
  --forces-tracks FORCES_TRACKS
                        Tracks NPZ for C>=2 assignment & neighbor exclusion.
  --forces-assignment FORCES_ASSIGNMENT
                        Existing class_assignment.json to load.

baseline options:
  --baseline-tracker BASELINE_TRACKER
                        Tracker TOML (default: sibling .tracker.toml).
  --baseline-sample-sweeps BASELINE_SAMPLE_SWEEPS
                        Time N sweeps (no writes).
  --baseline-spiff-cdf BASELINE_SPIFF_CDF
                        Optional frozen SPIFF CDF .npz path.
```

### `score`

```text
usage: tempest-track score [-h] [--preview] [--setup SETUP]
                           [--whole-chain-seeds WHOLE_CHAIN_SEEDS]
                           [--ref-sweep-offset REF_SWEEP_OFFSET]
                           [--baseline-score BASELINE_SCORE]
                           [--real-manifest REAL_MANIFEST]
                           [--visual-pairs-dir VISUAL_PAIRS_DIR]
                           [--visual-review VISUAL_REVIEW]
                           [--max-sweeps MAX_SWEEPS] [--n-pairs N_PAIRS]
                           [--visual-slices VISUAL_SLICES]
                           [--visual-key VISUAL_KEY] [--public-realism]
                           [--workers WORKERS] [--input INPUT] [--truth TRUTH]
                           [--realism] [--test]
                           [--realism-record REALISM_RECORD] [--out OUT]

Score tool outputs (default, --realism, or --test).

options:
  -h, --help            show this help message and exit
  --preview             Print action without writing.
  --setup SETUP         Experiment setup TOML.
  --whole-chain-seeds WHOLE_CHAIN_SEEDS
                        JSON listing paired multi-seed whole-chain cases.
  --ref-sweep-offset REF_SWEEP_OFFSET
                        Sweep offset aligning tool sweep 0 to lab CSV.
  --baseline-score BASELINE_SCORE
                        Matched-rendered baseline accuracy score.json.
  --real-manifest REAL_MANIFEST
                        Real zip_tiff manifest.json for lab_run, spot_ref, or
                        agreement.
  --visual-pairs-dir VISUAL_PAIRS_DIR
                        Blinded PNG pairs dir (step 1 writes, step 2 reads).
  --visual-review VISUAL_REVIEW
                        Reviewer JSON for visual-review step 2.
  --max-sweeps MAX_SWEEPS
                        Max sweeps for --realism image measures (0 = all
                        complete sweeps).
  --n-pairs N_PAIRS     Blinded visual-review pair count (default 4 or
                        len(--visual-slices)).
  --visual-slices VISUAL_SLICES
                        Comma-separated sweep slice indices for visual-review
                        pairs.
  --visual-key VISUAL_KEY
                        External visual-review key JSON path (outside --visual-
                        pairs-dir).
  --public-realism      Omit local truth_path from realism.json.
  --workers WORKERS     Worker processes for parallel --realism image measures
                        (default: 1 = serial; bounded by Slurm allocation and
                        affinity).
  --input INPUT         Tool output directory or single-stage file.
  --truth TRUTH         Hidden truth.npz or lab reference tracks CSV.
  --realism             Run realism checks and write realism.json.
  --test                Measure test errors without realism record.
  --realism-record REALISM_RECORD
                        Path to passed realism.json for accuracy/tuning.
  --out OUT             Output JSON path.

See docs/manual.md for Number to Climb, companion resolver, and worked recipes.
```

### `benchmark`

```text
usage: tempest-track benchmark [-h] [--preview] [--setup SETUP]
                               [--part {replay,sim}]
                               [--reference-kind {lab_run,declared_setup,declared_setup_with_spot_ref}]
                               [--out-public OUT_PUBLIC] [--out-truth OUT_TRUTH]
                               [--reference-manifest REFERENCE_MANIFEST]
                               [--archive-root ARCHIVE_ROOT]
                               [--pnas-csv PNAS_CSV]
                               [--alignment-json ALIGNMENT_JSON]
                               [--sim-init SIM_INIT] [--depth-donor DEPTH_DONOR]
                               [--real-baseline-tracks REAL_BASELINE_TRACKS]
                               [--tol-override TOL_OVERRIDE]
                               [--private-seeds PRIVATE_SEEDS]
                               [--dev-sweeps DEV_SWEEPS]
                               [--frozen-sweeps FROZEN_SWEEPS]
                               [--seed-base SEED_BASE]
                               [--match-seeds MATCH_SEEDS] [--dev-only]
                               [--no-noise]

Build and package Part 1 replay or Part 2 simulation benchmark sets.

options:
  -h, --help            show this help message and exit
  --preview             Print action without writing.
  --setup SETUP         Experiment setup TOML.
  --part {replay,sim}   Set family.
  --reference-kind {lab_run,declared_setup,declared_setup_with_spot_ref}
  --out-public OUT_PUBLIC
                        Public set dir.
  --out-truth OUT_TRUTH
                        Private truth dir.
  --reference-manifest REFERENCE_MANIFEST
                        Real zip_tiff manifest.json.
  --archive-root ARCHIVE_ROOT
                        HPCC archive root.
  --pnas-csv PNAS_CSV   PNAS track CSV.
  --alignment-json ALIGNMENT_JSON
                        lab_sweep_alignment.json.
  --sim-init SIM_INIT   Hidden init TOML.
  --depth-donor DEPTH_DONOR
                        3D donor setup.toml.
  --real-baseline-tracks REAL_BASELINE_TRACKS
                        Thrust E tracks.npz.
  --tol-override TOL_OVERRIDE
                        Approved tolerances JSON.
  --private-seeds PRIVATE_SEEDS
                        External JSON (outside repo) with private salt, seeds,
                        and replay stretch starts.
  --dev-sweeps DEV_SWEEPS
  --frozen-sweeps FROZEN_SWEEPS
  --seed-base SEED_BASE
  --match-seeds MATCH_SEEDS
  --dev-only
  --no-noise
```

### `test`

```text
usage: tempest-track test [-h] [--preview] [--for-diff] [--base BASE]
                          [--workers WORKERS]
                          ...

Run pytest suite, or diff-reachable tests with --for-diff.

positional arguments:
  pytest_args        Extra arguments for pytest.

options:
  -h, --help         show this help message and exit
  --preview          Print action without writing.
  --for-diff         Run only tests reachable from git diff.
  --base BASE        Git ref when working tree is clean.
  --workers WORKERS  Test processes (pytest-xdist, one BLAS thread each; capped
                     at allocated cores); 1 = serial.
```

### `check`

```text
usage: tempest-track check [-h] [--preview] [--json-out JSON_OUT]

Verify manual parity, templates, real example, and diff map.

options:
  -h, --help           show this help message and exit
  --preview            Print action without writing.
  --json-out JSON_OUT  JSON report output path.
```

## Experiment Setup (`setups/template.toml`)

| Key | Default | Formula / Source | Description |
|---|---|---|---|
| `data.archive_path` | `''` | given | Single archive file; bundle-local for zip_sweep_npz, else TEMPEST_DATA_DIR/repo |
| `data.camera_file_format` | `''` | given | zip_tiff (.cine.zip) or zip_sweep_npz (frames.zip) |
| `data.run_sheet_path` | `''` | given | Optional .xlsx run sheet path; empty if synthetic |
| `data.reference_tracks_path` | `''` | given | Optional lab CSV or tracks.npz (e.g. public PNAS version, unconfirmed) |
| `data.reference_tracks_units` | `'mm'` | estimated | Position units in reference CSV (mm or m) |
| `data.reference_tracks_frame` | `'sweep'` | estimated | Meaning of frame column in reference CSV (sweep or frame) |
| `data.source_manifest_sha256` | `''` | measured | 64-hex manifest_identity of frames used by calibrate (empty before calibration) |
| `data.source_archive_sha256` | `''` | measured | SHA-256 of the camera archive the pinned manifest reads; calibrate --brightness-from accepts another window only of this archive (empty before calibration) |
| `experiment.name` | `''` | given | Short setup identifier |
| `experiment.gas` | `''` | published, unconfirmed | Background neutral gas species (e.g. argon) |
| `experiment.pressure_pa` | `''` | from the run sheet | Gas pressure in Pa |
| `experiment.gas_temperature_k` | `''` | estimated | Neutral gas temperature in K (used by Epstein drag formula) |
| `experiment.voltage_v` | `''` | from the run sheet | Optional RF drive voltage in V (empty for non-RF setups) |
| `experiment.epstein_accommodation` | `''` | estimated | Epstein accommodation coefficient delta (recorded when drag is computed) |
| `camera.width_px` | `''` | measured | Frame width in pixels (columns) |
| `camera.height_px` | `''` | measured | Frame height in pixels (rows) |
| `camera.bit_depth` | `''` | measured | Pixel bit depth (8 or 12) |
| `camera.pixel_scale_mm` | `''` | from the run sheet | Lateral pixel size in mm/px (scalar or [x, y] pair) |
| `camera.frame_rate_hz` | `''` | from the run sheet | Nominal camera frame rate in Hz |
| `camera.exposure_us` | `''` | measured | Frame exposure duration in microseconds |
| `camera.raw_timestamp_meaning` | `''` | estimated | Raw timestamp meaning: exposure_start, exposure_midpoint, exposure_end, or unconfirmed |
| `camera.midpoint_offset_s` | `''` | estimated | Clock offset in s to exposure midpoint (0 for exposure_midpoint; estimated per setup when unconfirmed) |
| `camera.origin_m` | `[0.0, 0.0, 0.0]` | estimated | Lower cell-boundary origin [x0, y0, z0] in m relative to reference frame |
| `camera.axis_signs` | `[1, 1, 1]` | estimated | Signs [+1/-1] mapping image (+col, +row, +z_sl) to physical (+x, +y, +z) |
| `camera.grey_codes` | `[]` | estimated | Measured sorted camera codes in 0..S (always kept on every estimator path) |
| `camera.grey_code_counts` | `[]` | estimated | Measured pixel count per code in grey_codes (0 allowed for unsampled codes >=c_d) |
| `camera.grey_linear_levels` | `[]` | estimated | Linear intensity in [0, S] per code, or empty when no inverse exists (plain linear) |
| `camera.grey_map_rule` | `'plain_linear'` | estimated | Grey-level map rule (plain_linear, sparse_rank_smooth_tail(c_dense=<c_d>,top=S) validated on gamma 2.2/Rec. 709, or linear fallback; tail not validated if raw levels > file codes) |
| `sweep.frames_per_sweep` | `''` | from the run sheet | Camera frames per sweep period |
| `sweep.sweep_rate_hz` | `''` | from the run sheet | Sweep scan rate in Hz from run sheet |
| `sweep.sweep_pattern` | `''` | estimated | sawtooth or triangle |
| `sweep.sweep_direction` | `''` | estimated | sawtooth: up/down/sweep-relative; triangle: up_first/down_first/sweep-relative |
| `sweep.phase_offset_frames` | `''` | estimated | Raw frame index where sweep 0 starts (sweep-relative index 0) |
| `sweep.forward_slice_indices` | `[]` | estimated | Sweep-relative slice indices in 0..frames_per_sweep-1 for the forward pass |
| `sweep.turn_slice_indices` | `[]` | estimated | Sweep-relative slice indices belonging to the turn/flyback (disjoint from forward) |
| `sweep.lit_slice_indices` | `[]` | estimated | Sweep-relative slice indices holding lit particle spots |
| `sweep.slice_spacing_mm` | `''` | from the run sheet | Depth spacing in mm/slice; empty for planar tracking (estimated in simulated planar sets) |
| `optics.sheet_fwhm_mm` | `''` | estimated | Laser-sheet FWHM thickness in mm |
| `optics.sheet_profile` | `''` | estimated | gaussian or tophat |
| `optics.spot_sigma_px` | `''` | measured | Point-spread width sigma in pixels |
| `optics.spot_shape` | `''` | estimated | gaussian, airy, or elliptical |
| `optics.spot_shape_params` | `{}` | estimated | Optional shape parameters (e.g. aspect_ratio, angle_deg) |
| `optics.spot_flux_counts` | `''` | measured | Integrated linear counts of an in-sheet class-0 (reference-class) spot |
| `optics.brightness_sd` | `''` | measured | Log-normal spread of per-particle brightness |
| `optics.saturation_level` | `''` | measured | Pixel clipping count (255 for 8-bit, 4095 for 12-bit) |
| `optics.background_by_slice_counts` | `[]` | measured | Mean background counts at each sweep-relative slice position (length frames_per_sweep) |
| `optics.read_noise_counts` | `''` | measured | Background noise standard deviation in counts |
| `optics.shot_noise` | `True` | estimated | Whether Poisson shot noise is enabled in rendering |
| `optics.gain_counts_per_e` | `1.0` | estimated | Camera conversion gain in counts per photoelectron (1.0 when unconfirmed) |
| `optics.spots_per_lit_frame` | `''` | measured | Mean detected spots per lit frame |
| `optics.saturated_fraction` | `''` | measured | Fraction of spots containing a saturated pixel |
| `optics.spot_sigma_focus_px` | `''` | measured | Optional spot width law sigma(z) = sqrt(s0^2 + k^2 (z - z_f)^2): s0, the in-focus width in pixels (empty: every spot drawn at spot_sigma_px) |
| `optics.spot_defocus_px_per_sl` | `''` | measured | Optional spot width law: k, width growth in pixels per slice away from focus (set with spot_sigma_focus_px and spot_focus_sl) |
| `optics.spot_focus_sl` | `''` | measured | Optional spot width law: z_f, the depth in slices where spots are narrowest |
| `optics.spot_sigma_sweep_sd_px` | `''` | measured | Optional SD in pixels of one width offset per particle and sweep (needs the spot width law; empty: none) |
| `optics.sheet_fwhm_up_mm` | `''` | measured | Optional split sheet: FWHM in mm of the sheet half towards higher slice index (set with sheet_fwhm_down_mm; calibrate --shape-fits measures both; the renderer and the depth fit use them; empty: symmetric sheet_fwhm_mm) |
| `optics.sheet_fwhm_down_mm` | `''` | measured | Optional split sheet: FWHM in mm of the sheet half towards lower slice index |
| `optics.sheet_exponents` | `''` | measured | Optional shape of the split sheet's halves: [beta_up, beta_down], each half exp(-/d / w/^beta) with the FWHM of sheet_fwhm_up_mm or sheet_fwhm_down_mm (needs both; beta = 2 is the Gaussian half, below 2 a narrower core and heavier tails; each in [0.5, 8]). calibrate --sheet-shape measures them with both half-widths; --shape-fits alone clears them. The renderer and the depth fit use them. Empty or [2, 2]: Gaussian halves |
| `optics.brightness_crossing_sd` | `''` | measured | Optional log-normal spread of brightness per sheet crossing, one per size class: a factor drawn per particle and sweep (median 1; empty or zero: none) |
| `optics.brightness_sweep_sd` | `''` | measured | Optional log-normal spread of brightness per sweep, shared by every particle of that sweep (median 1; empty or zero: none) |
| `optics.pixel_crosstalk` | `''` | measured | Optional pixel crosstalk: the shares of each pixel's signal that appear in its +x, -x, +y and -y neighbour (x columns, y rows), applied to the noiseless image before noise; four values summing below 1 (empty or zero: none); truth's expected peak and localization bound use the spot as drawn |
| `optics.spot_skew_px` | `''` | measured | Optional lopsided spots (needs the spot width law): [b_x, c_x, b_y, c_y] in px; on each axis the spot is a split Gaussian with its mode at the particle, width sigma - k below and sigma + k above, k = b + c * (z_f - z) below the focus depth z_f and b + a * c * (z - z_f) above it (b in px, c in px per slice, z and z_f in slices, a = spot_skew_above_focus; k kept within 0.9 sigma). Positive k puts more light on the + side (x columns, y rows). Empty or zero: round spots. Truth's expected peak and localization bound use the spot as drawn |
| `optics.spot_skew_above_focus` | `''` | measured | Optional factor a >= 0 on the spot skew's growth above the focus depth (spot_skew_px): 1 or empty, the same growth on both sides of focus; 0, growth only below focus |
| `optics.spot_sigma_focus_y_px` | `''` | measured | Optional in-focus spot width along y in px (needs the spot width law): the y axis follows sigma_y(z) = sqrt(s0y^2 + k^2 (z - z_f)^2) plus the same per-sweep offset, x keeps spot_sigma_focus_px (empty: round spots). Truth's expected peak and localization bound use the spot as drawn |
| `optics.spot_x_exponent` | `''` | measured | Optional flat-topped spot profile along x (needs the spot width law): [beta_far, d_far, beta_near, d_near]; x is the symmetric exp(-/t / w/^beta) with the law's width as its SD, beta = beta_far at depth below focus d = z_f - z >= d_far slices, beta_near at d <= d_near, linear between (exponents in [2, 10]; 2 is the Gaussian, larger is flatter-topped; d_far > d_near; no x skew with it). y keeps its profile. Truth's expected peak and localization bound use the spot as drawn. Empty, or both exponents 2: Gaussian |
| `particles.count` | `''` | from the run sheet | Number of particles in the cloud |
| `particles.density_kg_m3` | `''` | published, unconfirmed | Shared particle material density in kg/m^3 |
| `particles.size_classes` | `[]` | published, unconfirmed | Particle size classes (class 0 is reference: charge_factor=1.0, relative_brightness=1.0) |
| `particles.typical_speed_m_s` | `''` | estimated | Characteristic particle speed in m/s |
| `particles.typical_spacing_mm` | `''` | estimated | Mean nearest-neighbour spacing in mm |
| `particles.depth_spread_mm` | `''` | estimated | Cloud depth standard deviation in mm |
| `particles.close_pass_rate_hz` | `''` | estimated | Close-pass encounters per second |
| `particles.class_depth_sd_mm` | `[]` | measured | Optional, one per size class: depth standard deviation of the class's height layer in mm (layer thickness, from tracks; simulate --match fits the vertical dust temperature to it) |
| `particles.class_height_sd_mm` | `[]` | measured | Optional, one per size class: standard deviation of the mean heights of the class's particles in mm (from tracks; simulate --match sets each class's own-height spread to it) |
| `particles.class_rms_radius_mm` | `[]` | measured | Optional, one per size class: root mean square horizontal distance of the class's particles from the cloud centroid in mm (from tracks; simulate --match fits each further class's horizontal trap factor to its ratio to the first class's) |
| `forces.terms` | `['pair', 'trap']` | estimated | Conservative force terms to fit (drag is subtracted from setup, never fitted) |
| `benchmark.planar_only` | `False` | estimated | True for planar tracking/scoring (empty slice_spacing_mm, or simulated planar sets scored x/y only) |
| `benchmark.close_pass_distance_mm` | `''` | estimated | Pair separation threshold defining a close pass in mm (immutable benchmark setting) |
| `benchmark.reference_window_s` | `''` | estimated | Fixed scorer reference smoothing window duration in seconds |
| `benchmark.reference_window_kernel` | `''` | estimated | Fixed scorer reference smoothing kernel name (e.g. savgol_poly2) |
| `benchmark.scaling_rule` | `''` | estimated | Empty for real runs; explicit scaling rule for synthetic 100-particle setups |
| `benchmark.tol_spacing` | `0.1` | estimated | Realism relative tolerance for particle spacing |
| `benchmark.tol_speed` | `0.15` | estimated | Realism relative tolerance for speed spread |
| `benchmark.tol_accel` | `0.15` | estimated | Realism relative tolerance for acceleration spread |
| `benchmark.tol_depth_close_pass` | `0.2` | estimated | Realism relative tolerance for depth spread and close-pass rate |
| `benchmark.tol_image` | `0.1` | estimated | Realism relative tolerance for image measures |
| `benchmark.tol_saturated_near_zero` | `0.02` | estimated | Absolute tolerance for saturated_fraction when near zero |
| `benchmark.tol_background_near_zero` | `0.5` | estimated | Absolute tolerance in grey levels for background when near zero |
| `benchmark.tol_moving_px` | `0.05` | estimated | Renderer moving-particle noiseless centroid tolerance in pixels |
| `benchmark.tol_subpixel_bin` | `0.1` | estimated | Sub-pixel histogram bin tolerance (flat = 1.0) |
| `benchmark.scored_crlb_max_px` | `0.1` | given | Max Cramer-Rao centre bound (px) defining a scored exposure; equals the PRD position target |
| `simulation.force_params` | `{}` | estimated | Simulation force parameters (kept with hidden truth) |
| `simulation.dust_temperature_k` | `''` | estimated | Simulation dust kinetic/bath temperature in K (distinct from neutral gas_temperature_k) |

## Tracker Settings (`setups/template.tracker.toml`)

| Key | Default | Formula / Source | Description |
|---|---|---|---|
| `chain.default_method` | `'baseline'` | guardrail_1 | tool when every module met targets, else baseline |
| `chain.source_manifest_sha256` | `''` | from_calibrate_manifest | 64-hex manifest_identity of frames calibrate used (empty before calibration) |
| `detect.threshold_counts` | `''` |  | Minimum background-subtracted peak counts |
| `detect.diameter_px` | `''` |  | Detector feature diameter in pixels (odd integer) |
| `detect.minmass` | `''` |  | Minimum integrated spot mass in counts |
| `detect.split_limit_px` | `''` |  | Optional. Two maxima closer than this in one frame are one spot (empty: 4 spot widths) |
| `depth.join_radius_px` | `''` |  | Optional. A short chain in the slice next to a chain end, this close laterally, is that particle's light (empty: 5 spot widths) |
| `depth.join_max_spots` | `''` |  | Optional. Longest chain, in spots, that is joined to a longer chain's end (empty: 2; calibrate writes the sheet thickness in slices, rounded up, at least 2) |
| `depth.symmetric_sheet` | `''` |  | Optional. true: the depth fit uses the symmetric sheet of optics.sheet_fwhm_mm even when the setup holds the split sheet (optics.sheet_fwhm_up_mm, sheet_fwhm_down_mm, sheet_exponents), which the renderer still reads (empty or false: the depth fit uses the split sheet when present); ignored by the exposure fit when optics.sheet_params is populated |
| `depth.chain_cleanup` | `''` |  | Optional. true: enable 3D intra-sweep chain cleanup (wing-duplicate removal, axial-tail joining, and brightness-dip / lateral-jump chain splitting; planar setups skip it; empty or false: off, matching prior behavior); chain_cleanup = true with optics.sheet_params is not covered by the depth test |
| `link.search_radius_mm` | `''` |  | Maximum sweep-to-sweep displacement for linking in mm |
| `link.memory_sweeps` | `3` | default_memory_sweeps | Maximum missed sweeps bridged by the linker |
| `link.final_trim_px` | `''` |  | Optional. Set to run the final-track step: a piece end this close laterally (and, with depth, within depth.join_max_spots slices in depth) to another piece in the same sweep is dropped, interleaved pieces (or a piece inside a gap another piece bridges) are merged when that lowers the linker's own cost (summed squared link lengths; an unlinked start costs the search radius squared) and every link the merge creates lies within the search radius of the merged track's motion prediction (the linker's prediction gate), optional short-gap stitching runs if link.stitch_max_gap_sweeps is set, and pieces shorter than final_min_sweeps are dropped unless they touch the first or last sweep (empty: no step, though link.stitch_max_gap_sweeps still runs alone if set; calibrate writes 5 spot widths) |
| `link.final_min_sweeps` | `''` |  | Optional. Shortest piece the final-track step keeps, as the span in sweeps from its first to its last position (a bridged gap counts, so two positions across a gap can reach it) (empty: 1; calibrate writes 3, the fewest sweeps that give an acceleration when no sweep is missing) |
| `link.final_exchange_sweeps` | `''` |  | Optional, with link.final_exchange_sd; needs the final-track step. Set to check identities at encounters after the final-track step: an encounter is a run of sweeps in which two tracks come within link.search_radius_mm laterally (runs at most memory_sweeps + 1 apart are one); each track's depth (not planar) and brightness are averaged over this many sweeps before and after it, memory_sweeps sweeps left out either side; when every signal that separates the two tracks before by link.final_exchange_sd pooled standard deviations fits the exchanged tracks better after, the two tracks exchange their rows from the sweep in the encounter that leaves both smoothest (empty: no check) |
| `link.final_exchange_sd` | `''` |  | Optional, with link.final_exchange_sweeps: the separation before an encounter, in pooled standard deviations, at which depth or brightness takes part in the identity check (empty: no check) |
| `link.final_exchange_min_signals` | `''` |  | Optional, with link.final_exchange_sweeps: how many signals (depth, brightness; brightness only when planar) must separate the two tracks before an encounter and all favour the exchange (empty: 1, any one signal that separates them) |
| `link.brightness_weight` | `''` |  | Optional. Weight of brightness continuity in the link cost: a candidate costs R sqrt((d/R)^2 + (w (b - b_track)/s_track)^2), b_track and s_track the median and robust scatter of the track's last 2hw + 1 brightness observations (hw the kinematics half window; across a gap they span more sweeps); no brightness gate, but where tracks compete a particle whose links are all brightness-inconsistent can be left unlinked (empty or 0: no term). The full calibrate leaves it empty; calibrate --brightness-from <tool run>/tracks.npz writes isotropic sigma/R, and calibrate --link-scales-from <tool run>/tracks.npz writes geom_mean(max(axis_scales_m, max(axis_scales_m)/3))/R |
| `link.young_brightness` | `''` |  | Optional, with link.brightness_weight. true: a track with too few observations for a brightness scatter of its own (fewer than 3) uses the median relative scatter of the tracks so far, so a dim duplicate spot seen for one or two sweeps beside a particle cannot take the particle's next position (empty or false: such a track pays no brightness cost). Written true by calibrate --link-scales-from <tool run>/tracks.npz |
| `link.edge_trim` | `''` |  | Optional. true: positions of particles whose centre has left the frame while their spot still lights its edge rows are dropped before the final-track step: those pinned to the frame edge (within 0.001 px, where the detector puts a centre it cannot place outside), and those within 3 spot sigmas of the edge with less than half the median brightness of their track's observations nearest in time away from the edge (a centre on the edge leaves half of its light on the sensor); a track with fewer than 3 such observations loses only pinned positions (empty or false: all stay and can join a particle entering nearby). Written true by calibrate --link-scales-from <tool run>/tracks.npz |
| `link.identity_odds` | `''` |  | Optional, at least 1; needs the final-track step and link.brightness_weight. Set to check identities at close passes, the last part of the final-track step: a close pass is a run of sweeps in which two tracks come within link.search_radius_mm (runs at most memory_sweeps + 1 apart are one). The two tracks exchange their rows from one sweep in the pass on, or for at most memory_sweeps + 1 sweeps inside it, when that is at least this many times likelier than the rows as linked, judged by each track's brightness before and after the pass and by how smooth both paths are, each in the noise measured on the run's own tracks away from any pass (empty: no check). calibrate --link-scales-from <tool run>/tracks.npz writes 20 |
| `link.second_search_odds` | `''` |  | Optional, at least 1; needs the final-track step, link.brightness_weight, depth and the frames. Set to look again, inside the final-track step and before its identity checks, for each sweep a track misses between two of its positions: the pixels of that sweep are fitted with the particles whose tracks pass there, each a spot of optics.spot_sigma_px lit by the sheet, near the path through its track's two positions on each side and with its track's median brightness, both in the noise the same prediction has on the run's own tracks. The sweep is filled when the particle is at least this many times likelier to be there than not, and positions of particles it was merged with are corrected (empty: missed sweeps stay missed). calibrate --link-scales-from <tool run>/tracks.npz writes 20, or leaves it empty for a planar setup or without the final-track step |
| `link.axis_scales_m` | `''` |  | Optional. Per-axis prediction scales in meters (length 2 planar, 3 in 3D) for ranking eligible linker candidates in uniform meters scaled by min(s_eff)/s_eff (s_eff = max(axis_scales_m, max(axis_scales_m)/3), capping ranking anisotropy at 3:1) while keeping search, prediction cap, and adaptive stop in unscaled meters; short-gap stitching also uses s_eff (3:1 cap selected on the pinned dev-inspected 100p seed: full Part-2 capped configuration trap_shift 0.0855 vs earlier uncapped isotropic-weight 0.05518 configuration 0.1922, gate 0.10 — two configurations, not an isolated cap-only test), while stored axis_scales_m stays uncapped at 3:1 (localization-floored); when set, raw steps above step_sweeps * R are permitted only when velocity predicts within 0.5 * R and raw step stays within (step_sweeps + 0.5) * R (empty: isotropic, legacy raw-step cap). Written by calibrate --link-scales-from <tool run>/tracks.npz from unambiguous Pass-1 links floored by localization noise |
| `link.stitch_max_gap_sweeps` | `''` |  | Optional. Maximum missing-sweep gap (>= 0, calibrated up to the dynamical window keeping midpoint uncertainty below half 10th-percentile spacing) for single-pass post-link short-gap stitching of non-overlapping track ends with measured velocities on both sides, midpoint/acceleration/brightness agreement (using the same 3:1-capped s_eff = max(axis_scales_m, max(axis_scales_m)/3) when axis_scales_m is set, selected on the pinned dev-inspected 100p seed: full Part-2 capped configuration trap_shift 0.0855 vs earlier uncapped isotropic-weight 0.05518 configuration 0.1922, gate 0.10 — two configurations, not an isolated cap-only test), and 2:1 margin (empty: off; works independently when link.final_trim_px is empty; kinematics still splits gaps above memory_sweeps). Written by calibrate --link-scales-from <tool run>/tracks.npz |
| `link.join_cut_tracks` | `''` |  | Optional, true, false or empty; needs link.correction_scales entries inside_px and cut_brightness_log. true: one particle whose track was cut on one spot becomes one track again: a piece of at least 5 rows that starts between 1 sweep before and 3 sweeps after another piece of at least 5 rows ends, both ends at least inside_px inside the image, where the path through the cut bends no more than 6 times the run's bend scatter (0.5 added per row left out; up to 2 rows at the end of the first piece and at the start of the second may be dropped to smooth it) and the median log brightness of 14 rows on each side agrees within cut_brightness_log; the cheapest joins first, each piece end used once (empty or false: off). Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.refit_odds` | `''` |  | Optional, at least 1; needs link.second_search_odds and the link.correction_scales entries listed there. Set to fit again in the pixels of its sweep, with up to 3 neighbours and other light held fixed, each row that is odd for its track (beyond 6 of the run's scatter from the cubic through two rows on each side, or from its brightness level), using the equations of motion and the spot width against depth learnt from the run: a missing row is filled, or a row moved by at least move_min, when both the fit with its predicted path and brightness and the fit of the pixels alone prefer that by this many times; a row the fit puts outside the image is dropped, and so is one whose light is not needed and whose track has no row within 4 sweeps (20 ms at 200 Hz) on one side. Then sweeps missing inside tracks (gaps up to 6 sweeps, 30 ms) and the two rows at each track end are fitted the same way (empty: off). Entries read: edge_noise_px, model_edge_px, model_alone_px, top_speed_px, neighbour_margin_px, light_margin_px, same_place, spot_log_width_px, row_noise, motion_row_noise, prediction_floor, prediction_cap, hold_noise, model_prior_px, move_min, pair_ranges_mm, pair_min_mm, short_track_brightness_log, slice_light_counts. Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.motion_exchange_odds` | `''` |  | Optional, at least 1; needs the link.correction_scales entries close_pass_px, pair_ranges_mm and pair_min_mm. Set to test who is who at every close pass (two tracks within close_pass_px) with the equations of motion learnt from the run (trap, drag and rotation terms and pair-force terms over the ranges pair_ranges_mm; a track with 300 rows, 1.5 s at 200 Hz, also gets its own): the two tracks exchange their rows from one sweep of the pass on when that is at least this many times likelier than the rows as linked, by the paths and the brightness and depth levels over 40 to 320 sweeps (0.2 to 1.6 s at 200 Hz) on each side together; or for at most 4 sweeps inside the pass when the paths alone favour that by e^3 times more, looked for only where both paths are rough by e^5 times more; the best change first, then all is judged again, at most 12 rounds (empty: off). Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.edge_drop_probability` | `''` |  | Optional, above 0 and below 1; needs link.second_search_odds and the link.correction_scales entries edge_band_px, inside_px, edge_noise_px, edge_start_px, edge_others_px, edge_floor, model_edge_px, model_alone_px, model_prior_px, row_noise, motion_row_noise, pair_ranges_mm, pair_min_mm, short_track_brightness_log, slice_light_counts. Set to drop rows within edge_band_px of the image edge whose centre, fitted in the frames with the particles near by and the track's brightness, lies outside the image with at least this probability; the surest first, the rows of the same track within 8 sweeps judged again without it (empty: off; 0.5 on the simulated 15-particle set). Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.correction_scales` | `''` |  | Optional; needed by link.join_cut_tracks, link.refit_odds, link.motion_exchange_odds and link.edge_drop_probability, each reading only its own entries (named in their notes). A table of numbers, all above 0 unless said: edge_band_px, inside_px, close_pass_px, edge_noise_px, edge_start_px, model_edge_px, model_alone_px, edge_others_px, neighbour_margin_px, light_margin_px (px); top_speed_px (px per sweep); same_place (px and slices); spot_log_width_px (two numbers, log px, the smaller first, any sign); row_noise, motion_row_noise, prediction_floor, move_min (three numbers each: px, px, slices); prediction_cap (in the scatter's units); edge_floor, hold_noise, model_prior_px (px and slices); pair_ranges_mm (one or more, mm, rising); pair_min_mm (mm); cut_brightness_log, short_track_brightness_log (log brightness); slice_light_counts (counts). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). The values in setups/proposed/run_1001.tracker.toml were measured on the simulated 15-particle set only; another setup must measure its own: the camera group (pixel entries) scales with the spot width (0.47 px there) and the search radius (10.1 px there), the noise group (row_noise, motion_row_noise, prediction_floor, edge_floor, hold_noise, model_prior_px, move_min) with one measured row noise (0.036 is 0.72 of 0.05), the particle group (pair entries) with the particles' size and spacing. Windows in code assume 200 Hz: 7, 8 and 12 sweeps (35, 40, 60 ms), levels over 40 to 320 sweeps (0.2 to 1.6 s), 50, 60 and 300 rows (0.25, 0.3, 1.5 s) (empty: none) |
| `kinematics.smoothing_window_s` | `''` |  | Tracker kinematics smoothing window in seconds |
| `kinematics.averaging_window_s` | `''` |  | Force/acceleration averaging window in seconds |
| `baseline.settings_source` | `'estimated'` |  | from Justin, fitted, or estimated (not modified by tune) |
| `baseline.trackpy_params` | `{}` |  | TrackPy locate/link parameters for baseline chain |
| `baseline.spiff_params` | `{}` |  | SPIFF correction parameters for baseline chain |

## Frozen Contracts (`docs/contracts.md`)

| Contract | Owner | Input | Output | Example |
|---|---|---|---|---|
| `setup` | B (calibrate) | frames + run sheet | `<name>.toml` | `examples/real_15p/15p.toml` |
| `tracker` | B / K | setup | `<name>.tracker.toml` | `examples/real_15p/15p.tracker.toml` |
| `manifest` | B (ingest) | archive | `manifest.json` | `examples/real_15p/manifest.json` |
| `truth_traj` | C / F | setup | `truth_traj.npz` | `shared example (thrust C)` |
| `render_output` | C (render) | truth_traj + setup | `<out>/ + <out>_truth.npz` | `shared example` |
| `spots` | G (detect) | manifest + setup + tracker | `spots.npz` | `module output` |
| `positions` | H (depth) | spots + setup | `positions.npz` | `module output` |
| `tracks` | I / E | positions + setup + tracker | `tracks.npz` | `module output` |
| `kinematics` | J (kinematics) | tracks + setup + tracker | `kinematics.npz` | `module output` |
| `forces` | J (forces) | kinematics + setup | `forces.npz` | `module output` |
| `realism` | D (score --realism) | dataset + setup + truth | `realism.json` | `scorer output` |
| `score` | D (score) | stage output + truth/ref | `score.json` | `scorer output` |
| `reference_tracks` | B / D / E | lab CSV | `reference_tracks.csv` | `lab tracks` |
| `differences` | D (score) | tracks + reference | `differences.csv` | `scorer output` |
