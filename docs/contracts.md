> Development reference at `9d14749a`. Paths and commands assume the original checkout. For this distribution use the [code guide](../code/README.md).
# Inter-Module File Contracts (Frozen)

Every module exchanges plain files in the formats below. Thrust A checks format shape only (`src/tempest_track/contracts.py`: names, array shapes, dtypes, units, enums, and frame identity); content accuracy, realism arithmetic, and Constraint 1 gating belong to `score` (thrust D). Formats freeze when thrust A merges and change only with the lead's approval in one branch with every affected example (`docs/thrust-rules.md` rule 3).

## 1. Shared Conventions

1. **Coherent SI units and interval-averaged forces.** Physical arrays use `m`, `s`, `m/s`, `m/s^2`, `kg`, and `N` (`F = m * a` factor `1.0`); image arrays use 0-based pixel/slice centres (`px`, `sl`) and `counts`. Every standalone stage and truth `.npz` file carries a `units` dict checked against expected units per dimensional field; rendered sweep image members inside `frames.zip` hold raw `img` counts only (`counts` unit implicit, declared in Section 3). Setup files keep run-sheet units (`mm`, `us`, `Hz`, `um`, `Pa`, `K`, `V`, `kg/m^3`, `s^-1`). Gas drag is a per-class setup value (`particles.size_classes[*].drag_coeff_s_inv`), never a fitted term (`"drag"` is forbidden in `forces.terms`). On `forces.npz`, every term is averaged over the same `averaging` window (`centered` `[t-w/2, t+w/2]`, `backward` `[t-w, t]`, or `forward` `[t, t+w]`): `f_drag` is subtracted per track using its class drag rate before fitting `terms`, `f_total = f_drag + sum(f_<term>)`, and `f_residual = mass_kg[:, None] * a - f_total` using per-track `mass_kg` (`NaN` where `size_class == -1`). On simulation `truth_traj.npz`, `f_total = sum(f_<term>) = mass_kg[None, :, None] * a_avg` on `avg_valid` entries (all terms interval-averaged over `averaging`, including `f_drag` and `f_thermal`). Pair-force curves (`pair_f_n` vs `pair_r_m`) are signed reciprocal radial forces (`> 0` repulsive along `(r_i - r_j) / |r_i - r_j|`).
2. **Spatial registration (`tempest_track.contracts.pixels_to_meters`).** `positions.npz` and `tracks.npz` store `(x_px, y_px, z_sl)` plus `origin_m = [x0, y0, z0]` (lower cell boundary `x_px = y_px = z_sl = -0.5`), `axis_signs = [sx, sy, sz]` (`±1`), `pixel_scale_m` (scalar or `[px_x, px_y]`), `slice_spacing_m`, and `planar_only`. For stationary cameras: `x_m = x0 + sx * (x_px + 0.5) * px_x`, `y_m = y0 + sy * (y_px + 0.5) * px_y`, `z_m = z0 + sz * (z_sl + 0.5) * slice_spacing_m` (or `NaN` when `planar_only = true`). `axis_signs` is applied once here, never inside `map_raw_frame`.
3. **Clock and exposure midpoint.** `time_origin_utc` in `manifest.json` is the shared wall-clock origin; all downstream `t_s` are seconds since that origin. Camera frame times use `epoch = "exposure_midpoint"`, converted once as `t_midpoint = t_raw + midpoint_offset_s` (`exposure_start: +exposure_s/2`, `exposure_midpoint: 0.0` [nonzero rejected], `exposure_end: -exposure_s/2`, `unconfirmed` -> `midpoint_offset_source = "estimated"`). `midpoint_offset_s` is camera-specific (calibrated or estimated per setup, never a code default). `manifest.timing.frame_rate_hz` keeps the unrounded rate derived from timestamps. If `frame_times_npy` is present, it is a finite, strictly increasing 1D `float64` seconds array of length `n_frames` (checked directly via `ft[1:] > ft[:-1]`) taking precedence over `t0_s + i * dt_s`. Full archives satisfy `n_frames == chd.ImageCount`; clipped archives (`source.clip_of` present) satisfy `n_frames <= chd.ImageCount` and slice `.chd` timestamps `[member_start_index : member_start_index + n_frames]`.
4. **Sweep mapping (`tempest_track.contracts.map_raw_frame`).** One sweep is one monotonic laser-sheet pass of `frames_per_sweep` raw frames. All sweep-indexed setup lists (`forward_slice_indices`, `turn_slice_indices`, `lit_slice_indices`, `background_by_slice_counts`) use **sweep-relative** indices `slice_idx = (frame_idx - phase_offset_frames) % frames_per_sweep` in `0 .. frames_per_sweep - 1`. Leading (`k_adj < 0`) and trailing incomplete frames have `active = false, reason = "partial_sweep"`; frames in `turn_slice_indices` have `active = false, reason = "turn"`. Remaining `N_fwd` `forward_slice_indices` map linearly to slice-index coordinate `z_sl` in `0 .. N_fwd - 1`: ascending for `up`, `sweep-relative`, `up_first` (even `sweep`), or `down_first` (odd `sweep`); descending for `down`, `down_first` (even `sweep`), or `up_first` (odd `sweep`). `up`/`down` are defined in slice-index coordinates (`z_sl`), never lab coordinates. In `frames.zip` (`frame_XXXX.npz`), `img` axis 0 is raw acquisition order (`slice_idx`). Planar runs set `slice_spacing_mm = ""` (`z_sl = NaN`); a planar run's simulated set sets an estimated `slice_spacing_mm` (`source = "estimated"`) with `benchmark.planar_only = true` so it renders in 3D and scores in x/y only without forces.
5. **Input binding and paths.** `manifest_identity(manifest, manifest_path)` hashes `source.kind`, sorted `source.files` digests, frame-selection fields (`member_pattern` + `member_start_index` or `sweep_pattern` + `slices_per_file`), `image`, `timing`, `n_frames`, and `frame_times_npy` bytes (raises if `frame_times_npy` is set without `manifest_path`). `setup_digest(setup_path)` hashes all public setup sections (omitting `[simulation]`); tracker settings live in `<name>.tracker.toml` so tuning never alters `setup_digest`. `ingest` (thrust B) computes archive checksums into `manifest.json`; ordinary tracking stages (`detect`..`forces`) carry `manifest_sha256` (64-hex) without rehashing archives; plain `score` (thrust D) hashes the frame archive(s) it opens against the checksums in `manifest.json` before printing accuracy numbers (PRD section 3). Frame-derived calibration outputs record `source_manifest_sha256` (`[data]` in `<name>.toml`, `[chain]` in `<name>.tracker.toml`; empty before calibration), and rendered hidden truth `<bundle>_truth.npz` carries `manifest_sha256` in `meta_json`. When a rendered benchmark set is produced with `--reference-kind`, its `meta.json` pins `expected_reference_kind` (`lab_run`, `declared_setup`, or `declared_setup_with_spot_ref`) and `expected_real_archive_sha256` (`source.files[0].sha256` of the ingested single-file `zip_tiff` reference manifest for `lab_run` and `declared_setup_with_spot_ref`, or `null` for `declared_setup`); for `lab_run`, `render` refuses unless the source setup's `data.source_manifest_sha256` equals that manifest's `manifest_identity` (while `score` verifies archive bytes on disk). Unpinned bundles without these two optional fields remain valid `render_output`, but `score --realism` (thrust D) refuses to issue a passing realism record for them. **Bundle-local paths** (`manifest.json` `source.path` & `frame_times_npy`, and `setup.toml` `data.archive_path` when bundle-local or `zip_sweep_npz`) resolve strictly via `resolve_local_path(rel, owner_path)` with no env/cwd fallback; **external paths** (raw archives, `run_sheet_path`, `reference_tracks_path`) resolve via `resolve_data_path(raw, repo_root)` (`TEMPEST_DATA_DIR`, then repo root).
6. **Benchmark packaging (thrust F) and joins (thrust D).** A public benchmark directory holds `frames.zip` (frame `.npz` files only), `meta.json`, `manifest.json`, public `setup.toml` (omitting `[simulation]`, empty `reference_tracks_path`), `realism.json` (no local `truth_path`), and optional `frame_times.npy`; hidden `<bundle>_truth.npz` stays apart. Scorer joins tool outputs to truth by physical time `t_s` and matched particle identity, compares sweep-indexed lab CSVs by sweep, and computes `coverage` over all particle-times eligible under truth and `benchmark.reference_window_s`.
7. **Worked example (sweep, clock, negative depth sign).** Given `frames_per_sweep = 4`, `phase_offset_frames = 1`, `sweep_pattern = "triangle"`, `sweep_direction = "down_first"`, `turn_slice_indices = [0]`, `forward_slice_indices = [1, 2, 3]`, `slice_spacing_mm = 0.125`, `origin_m = [0, 0, 0.001]`, `axis_signs = [1, 1, -1]`, `t_raw = 0.0005 s`, `exposure_s = 0.0001 s` (`exposure_start`), raw `frame_idx = 2` (`n_frames = 9`) gives `k_adj = 1`, `sweep = 0`, `slice_idx = 1` (active rank 0 of 3, descending on even sweep -> `z_sl = 2.0`), `t_s = 0.0005 + 0.00005 = 0.00055 s`, and `z_m = 0.001 + (-1) * (2.0 + 0.5) * 0.000125 = 0.0006875 m`.
8. **Drawn vs scored exposures (PRD section 3).** Rendered `<bundle>_truth.npz` lists every **drawn exposure** — every particle drawn on any rendered frame (forward-scan or turn alike, with no forward-frame or centre-in-XY-view filter) whose expected noiseless pixel peak **on the sensor** (over integer sensor pixels within the spot's rendered support) satisfies `exp_peak >= 1.0` count — in `exp_raw_frame`, `exp_truth_id`, `exp_x_px`, `exp_y_px`, `exp_intensity`, `exp_peak`, `exp_crlb_x_px`, `exp_crlb_y_px`, and `exp_scored`. Forward vs turn status is not stored as a separate field: it follows deterministically from `exp_raw_frame` and the setup through `contracts.map_raw_frame` (`active = true` for forward-scan frames, `reason = "turn"` for turn frames, and `reason = "partial_sweep"` for partial-sweep frames, on which the renderer draws no particles). One function owned by `render` (`tempest_track.render.exposure_crlb`) computes `(exp_crlb_x_px, exp_crlb_y_px)` in linear intensity **over the pixels on the sensor** $W = [\max(c_0-\text{half}, 0), \min(c_0+\text{half}, n_x-1)] \times [\max(r_0-\text{half}, 0), \min(r_0+\text{half}, n_y-1)]$ ($c_0 = \text{round}(x_0)$, $r_0 = \text{round}(y_0)$, $\text{half} = \lceil 4\sigma_{\text{px}}\rceil + 1$ for a round spot; for a spot drawn with a shape, `optics.spot_sigma_focus_y_px` or `optics.spot_skew_px`, or with `optics.pixel_crosstalk`, $W$ and $\mu_i$ are the spot as drawn, `tempest_track.render._drawn_spot`: its window, plus a one-pixel ring when crosstalk is active, clipped to the sensor) from the unclipped expected image of **that spot alone on its background** $\mu_{\text{alone}}(r, c) = \mu_i(r, c) + b_{\text{sl}}$ (no neighbours and no clipping, so saturated and blended exposures stay scored on purpose): $\sqrt{(I^{-1})_{xx}}, \sqrt{(I^{-1})_{yy}}$ from the $3 \times 3$ Fisher matrix $I_{ab} = \sum_{(r,c) \in W} (\partial_a \mu_i)(\partial_b \mu_i) / V(r, c)$ for $\theta = (x_0, y_0, N_{\text{flux}})$ with variance $V(r, c) = g\max(\mu_{\text{alone}}(r, c), 0)\cdot\mathbb{I}[\text{shot\_noise \& noise}] + (\sigma_{\text{read}}^2\text{ if noise else }0) + \Delta_{\text{grey}}^2/12$, where $g = \text{optics.gain\_counts\_per\_e}$ (`counts/e-`) and $\Delta_{\text{grey}}$ is the local step of the camera's grey-level map (`contracts.grey_map_local_step` at $\mu_{\text{alone}}$ when `camera.grey_linear_levels` is non-empty, plain `1.0` when empty; singular, non-positive-definite, or empty-support $I$ yields `inf` so `exp_scored = false`). When `camera.response_params` is populated, `exposure_crlb` uses the active camera model's deterministic dark field $b_{\text{active}}(r, c)$ (`dark_spatial_quad + dark_slice_offsets`, falling back to $b_{\text{sl}}$ when empty) so $\mu_{\text{active}}(r, c) = \mu_i(r, c) + b_{\text{active}}(r, c)$ and $V(r, c) = g\max(\mu_i(r, c), 0)\cdot\mathbb{I}[\text{shot\_noise \& noise}] + ((\sigma_{\text{temporal}}^2 + \sigma_{\text{fpn}}^2)\text{ if noise else }0) + \Delta_{\text{active}}(\mu_{\text{active}}(r, c))^2/12$ (averaging fixed pixel offsets across recordings; empty or absent `camera.response_params` stays bit for bit on the formula above). An exposure is **scored** (`exp_scored = true`) iff `max(exp_crlb_x_px, exp_crlb_y_px) <= benchmark.scored_crlb_max_px` (which equals the PRD section 4 position target, `0.10 px` for these runs; an eligibility rule, not an error forecast). Matching detections to drawn exposures and per-class score reporting (scoring forward-scan exposures for recall/position/histograms and printing turn-frame exposures separately as neither hit nor false alarm) belong to `score` (thrust D, PRD section 3).
9. **Grey-level map (`contracts.{apply_grey_map, invert_grey_map, grey_map_local_step}`, `greymap.{histogram_from_manifest, estimate_grey_map}`).** Setup fields `camera.{grey_codes, grey_code_counts, grey_linear_levels, grey_map_rule}` record the camera's histogram and grey-level map on `[0, S]` (`S = 2**bit_depth - 1`). `grey_codes` and `grey_code_counts` always hold the run's measured histogram (`source = "measured"`) on every estimator path; `grey_linear_levels` holds the inverse and is either empty (no inverse = plain linear; `grey_map_rule` names why) or equal in length to `grey_codes`. Legacy setups omitting all four keys load under `strict_keys=False` as plain linear (`[], [], [], "plain_linear"`, `source = "estimated"`) without modifying files or `setup_digest`; `allow_empty` / run-sheet setups allow all four `""`; partial presence or partial population is rejected. Empty `grey_linear_levels` pairs only with `plain_linear`, `insufficient_coverage_linear_fallback`, or `unmapped_nonlinear_linear_fallback`, and all helpers and readers treat empty `grey_linear_levels` (even alongside populated measured `grey_codes`) as plain linear. `apply_grey_map` and `grey_map_local_step` share one midpoint-bin helper (`mids = 0.5 * (L[:-1] + L[1:])`, outer bin edges `[0, S]`, `widths = np.diff([0, *mids, S])`): `apply_grey_map` clips to `[0, S]`, defaults to `dtype=np.int64`, and snaps midpoint ties to the lower code (empty levels: half-down `np.maximum(np.ceil(x - 0.5), 0)` for integer dtypes, matching populated ties); `grey_map_local_step` clips to `[0, S]` and returns positive `float64` bin widths (`1.0` everywhere for empty levels per item 8; clipped midpoint-bin widths for populated levels, so interior codes `< c_d` have width `1.0` while clipped endpoints `0` and `S` have `0.5 * d[0]` and `0.5 * d[-1]`). `invert_grey_map` clips to `[0, S]` and returns `float64` (empty levels: identity; populated levels: piecewise linear across stored codes, inserting `(0, 0)` or `(S, S)` only when code `0` or `S` is absent). Worked helper examples on `S = 10`: (a) `codes=[0, 3, 10], levels=[0.0, 2.0, 10.0]` -> `apply([0, 1.0, 1.1, 2.0, 6.0, 6.1, 12]) = [0, 0, 3, 3, 3, 10, 10]`, `invert([0, 3, 6, 10]) = [0.0, 2.0, 5.428571..., 10.0]`, `local_step([0, 1.0, 1.1, 2.0, 6.0, 6.1, 10]) = [1.0, 1.0, 5.0, 5.0, 5.0, 4.0, 4.0]`; (b) missing endpoints `codes=[1, 3, 9], levels=[1.0, 3.0, 9.0]` -> `widths=[2.0, 4.0, 4.0]`, `invert([0, 1, 9, 10]) = [0.0, 1.0, 9.0, 10.0]`; (c) offset endpoints `codes=[0, 3, 10], levels=[1.0, 3.0, 9.0]` -> `widths=[2.0, 4.0, 4.0]`, `invert([0, 3, 10]) = [1.0, 3.0, 9.0]` (no duplicate anchor inserted). `histogram_from_manifest(manifest_path)` reads `image.bit_depth` from `manifest.json` and streams integer frames via `ingest.open_stack` into one fixed-length `int64` `np.bincount` array, refusing float or out-of-range frames with `REFUSED: unavailable: ...` and a `Next:` line (rule 24). `estimate_grey_map(hist, bit_depth)` classifies in four scale-free steps inside occupied support `[c_min, c_max]` (`min_span = max(16, round(0.10*S))`, dense-run length `R = max(12, round(0.06*S))`, `max_dark_c = max(2, round(0.02*S))`, `ols_window = max(12, round(0.08*c_d))`, `plain_miss_max = 0.05`, `dense_occ_min = 0.90`): (1) `< 2` codes, `span < min_span`, or no dense run `>= R` -> `insufficient_coverage_linear_fallback`; (2) zero gaps or missing fraction `<= 0.05` with no contiguous gap `>= 2` -> `plain_linear`; (3) dense run `>= R` starting before the first gap or occupancy on `[c_d, c_max]` `< 0.90` -> `unmapped_nonlinear_linear_fallback`; (4) require `c_min <= max_dark_c`, thinning missing rates `miss_rate_lo > miss_rate_hi` over `[c_min, mid)` vs `[mid, c_d)` (`mid = (c_min + c_d) // 2`), and `>= 2` occupied codes in `[c_d - ols_window, c_d]` -> `sparse_rank_smooth_tail(c_dense=<c_d>,top=S)`, else `insufficient_coverage_linear_fallback`. Below `c_d`, observed codes receive unit-step linear ranks (`0..x_d`); from `c_d..S`, every integer code (including unsampled `count = 0` bright codes) follows `L(c) = x_d + (S - x_d) * ((c/S)^p - (c_d/S)^p) / (1 - (c_d/S)^p)` with `p > 0` uniquely solved from `L(c_d + 1) - L(c_d) = s_d` (`s_d` = OLS rank-vs-code slope on `[c_d - ols_window, c_d]`, clamped to `(1e-6, 1]`; worked 8-bit `gamma = 2.2`: `c_d=122, x_d=50, s_d=0.8602, p=2.332, L(255)-L(254)=2.278` vs `2.195`, clipped top bin width `1.139` vs `1.097`, max level error `0.97%` at `c=190`, max tail bin-width error `5.70%` at `c=123`). **Validated range & preconditions:** the smooth dense tail was validated at `<= 5%` level and `<= 10%` local-step error on `gamma 2.2` and `Rec. 709` curves (other curves such as logarithmic transfers are outside the validated step bound); histogram estimation assumes smooth dark-to-bright illumination and raw ADC depth equal to file bit depth (`source = "estimated"` on all inferred levels; supply a ramp-derived `"given"` map when illumination is patterned or raw ADC depth differs); downstream noise and CRLB calculations must express `optics.gain_counts_per_e` and `camera.grey_linear_levels` on the same linear-intensity scale.

10. **Particle size classes (`particles.density_kg_m3`, `particles.size_classes`, `contracts.resolve_size_classes`).** A run's particles share one material density `particles.density_kg_m3` (`kg/m^3`) and list one or more classes in `particles.size_classes` (`{diameter_um, count, drag_coeff_s_inv, drag_source, charge_factor, charge_factor_source, relative_brightness, relative_brightness_source, source, note}`). Class `0` is the reference class by definition (`charge_factor == 1.0`, `relative_brightness == 1.0`; list the reference class first). When `size_classes` is non-empty, `sum(count)` equals `particles.count`, and any class with `drag_source == "computed"` and numeric `drag_coeff_s_inv` requires all `EPSTEIN_KEYS` (`experiment.{gas, pressure_pa, gas_temperature_k, epstein_accommodation}`, `particles.density_kg_m3`). Every reader computes class masses $m_c = \rho \frac{\pi}{6}(d_c \cdot 10^{-6})^3$ through the single helper `tempest_track.contracts.resolve_size_classes(vals, *, require_drag=True)`, which returns both class-indexed arrays (`class_diameter_um`, `class_count`, `class_mass_kg`, `class_drag_coeff_s_inv`, `class_charge_factor`, `class_relative_brightness`) and canonical particle-order arrays (`size_class`, `mass_kg`, `drag_coeff_s_inv`, `charge_factor`, `relative_brightness`). `optics.spot_flux_counts` holds the **class-0** linear brightness; for mixed runs, `calibrate` (thrust B) backs out class-0 brightness by dividing the measured linear mean brightness by the count-weighted mean `relative_brightness` from `resolve_size_classes`. `truth_traj.npz`, `render_output` `<out>_truth.npz`, and `forces.npz` carry per-particle 1D arrays `size_class` `(N,)` `int` and `mass_kg` `(N,)` `float` (`units["mass_kg"] = "kg"`); `truth_traj` and `render_output` require `size_class >= 0` and finite `mass_kg > 0`, while `forces` also permits `size_class == -1` paired with `NaN` `mass_kg` for unassigned tracks.

## 2. Module Entry Points and Shared Reader Protocol

`cli.py` dispatches lazily to `tempest_track.<target>.run(args) -> int` and calls optional `add_arguments(parser)` on top-level targets and on the active `track --only <stage>` module (stage flags use `--<stage>-...` prefixes so help/manual rendering never collides). `just track --only <module>` accepts all ten PRD section 2 modules (`ingest`, `calibrate`, `detect`, `depth`, `link`, `kinematics`, `forces`, `simulate`, `render`, `score`), routing `calibrate`, `simulate`, `render`, and `score` directly to their top-level parsers and handlers. `track --out` is a directory holding canonical stage files (`manifest.json`, `spots.npz`, `positions.npz`, `tracks.npz`, `kinematics.npz`, `forces.npz`).

| Target module | Thrust | Inputs | Outputs |
|---|---|---|---|
| `tempest_track.ingest` | B | archive + `--setup` | `<out>/manifest.json` + `open_stack(manifest_path)` |
| `tempest_track.calibrate` | B | `--setup` (run-sheet), optional `--manifest` | calibrated `<name>.toml` + `<name>.tracker.toml` |
| `tempest_track.simulate` | C | `--setup` (+ `--match` with calibrated motion values) | `truth_traj.npz` |
| `tempest_track.render` | C | `--traj`, `--setup`, `--seed`, `--stride` | `<out>/{frames.zip,meta.json,manifest.json,setup.toml}` + `<out>_truth.npz` |
| `tempest_track.score` | D | `--setup`, `--input`, `--truth`, `--realism` / `--test` | `score.json` or `realism.json` (+ `differences.csv` on real agreement) |
| `tempest_track.baseline` | E | archive/manifest + `--setup` + `<name>.tracker.toml` | `<out>/{manifest.json,spots.npz,positions.npz,tracks.npz}` |
| `tempest_track.detect` | G | `manifest.json` + `--setup` + `<name>.tracker.toml` | `<out>/spots.npz` |
| `tempest_track.depth` | H | `spots.npz` + `--setup` | `<out>/positions.npz` |
| `tempest_track.link` | I | `positions.npz` + `--setup` + `<name>.tracker.toml` | `<out>/tracks.npz` |
| `tempest_track.kinematics` | J | `tracks.npz` + `--setup` + `<name>.tracker.toml` | `<out>/kinematics.npz` |
| `tempest_track.forces` | J | `kinematics.npz` + `--setup` | `<out>/forces.npz` |
| `tempest_track.pipeline` | K | archive/manifest + `--setup` + `<name>.tracker.toml` | `<out>/{manifest.json..forces.npz}` |
| `tempest_track.tune` | K | `--setup` + `<name>.tracker.toml`, `--dev-dir` | updated `<name>.tracker.toml` + tuning `score.json` |

**Reader (`tempest_track.ingest.open_stack(manifest_path)`):** context manager with `len(stack) == n_frames`, `stack[i] -> (t_s, img_2d)`, `iter(stack) -> (frame_idx, t_s, img_2d)`. For `zip_sweep_npz`, `sweep = i // slices_per_file`, `slice = i % slices_per_file`, reading `img[slice]` from `sweep_pattern.format(sweep=sweep)` inside `frames.zip`.

<!-- BEGIN GENERATED FORMAT TABLES -->

## 3. Frozen File Formats (Generated from `src/tempest_track/schemas.py`)

### `setup.toml` (`setups/template.toml`)

Entry envelope: {`value`, `source`, `note`} (`additionalProperties: false`).

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `data.archive_path` | string+ | — | — | run-sheet + calibrated | Single archive file; bundle-local for zip_sweep_npz, else TEMPEST_DATA_DIR/repo |
| `data.run_sheet_path` | string+ | — | — | optional | Optional .xlsx run sheet path; empty if synthetic |
| `data.camera_file_format` | `zip_tiff \| zip_sweep_npz` | — | — | run-sheet + calibrated | zip_tiff (.cine.zip) or zip_sweep_npz (frames.zip) |
| `data.reference_tracks_path` | string+ | — | — | optional | Optional lab CSV or tracks.npz (e.g. public PNAS version, unconfirmed) |
| `data.reference_tracks_units` | `mm \| m` | — | — | calibrated | Position units in reference CSV (mm or m) |
| `data.reference_tracks_frame` | `sweep \| frame` | — | — | calibrated | Meaning of frame column in reference CSV (sweep or frame) |
| `data.source_manifest_sha256` | sha256 | — | — | calibrated | 64-hex manifest_identity of frames used by calibrate (empty before calibration) |
| `data.source_archive_sha256` | sha256 | — | — | optional | SHA-256 of the camera archive the pinned manifest reads; calibrate --brightness-from accepts another window only of this archive (empty before calibration) |
| `experiment.name` | string+ | — | — | run-sheet + calibrated | Short setup identifier |
| `experiment.gas` | string+ | — | — | when drag computed | Background neutral gas species (e.g. argon) |
| `experiment.pressure_pa` | number > 0 | — | Pa | when drag computed / run-sheet | Gas pressure in Pa |
| `experiment.gas_temperature_k` | number > 0 | — | K | when drag computed | Neutral gas temperature in K (used by Epstein drag formula) |
| `experiment.voltage_v` | number | — | V | optional | Optional RF drive voltage in V (empty for non-RF setups) |
| `experiment.epstein_accommodation` | number > 0 | — | — | when drag computed | Epstein accommodation coefficient delta (recorded when drag is computed) |
| `camera.width_px` | integer > 0 | — | px | run-sheet + calibrated | Frame width in pixels (columns) |
| `camera.height_px` | integer > 0 | — | px | run-sheet + calibrated | Frame height in pixels (rows) |
| `camera.bit_depth` | integer > 0 | — | bits | run-sheet + calibrated | Pixel bit depth (8 or 12) |
| `camera.pixel_scale_mm` | number > 0 or list[number > 0][2] | — | mm/px | run-sheet + calibrated | Lateral pixel size in mm/px (scalar or [x, y] pair) |
| `camera.frame_rate_hz` | number > 0 | — | Hz | run-sheet + calibrated | Nominal camera frame rate in Hz |
| `camera.exposure_us` | number > 0 | — | us | run-sheet + calibrated | Frame exposure duration in microseconds |
| `camera.raw_timestamp_meaning` | `exposure_start \| exposure_midpoint \| exposure_end \| unconfirmed` | — | — | run-sheet + calibrated | Raw timestamp meaning: exposure_start, exposure_midpoint, exposure_end, or unconfirmed |
| `camera.midpoint_offset_s` | number | — | s | run-sheet + calibrated | Clock offset in s to exposure midpoint (0 for exposure_midpoint; estimated per setup when unconfirmed) |
| `camera.origin_m` | list[number][3] | — | m | calibrated | Lower cell-boundary origin [x0, y0, z0] in m relative to reference frame |
| `camera.axis_signs` | list[`-1 \| 1`][3] | — | — | calibrated | Signs [+1/-1] mapping image (+col, +row, +z_sl) to physical (+x, +y, +z) |
| `camera.grey_codes` | list[integer >= 0] | — | counts | calibrated | Measured sorted camera codes in 0..S (always kept on every estimator path) |
| `camera.grey_map_rule` | string+ | — | — | calibrated | Grey-level map rule (plain_linear, sparse_rank_smooth_tail(c_dense=<c_d>,top=S) validated on gamma 2.2/Rec. 709, or linear fallback; tail not validated if raw levels > file codes) |
| `camera.grey_code_counts` | list[integer >= 0] | — | pixels | calibrated | Measured pixel count per code in grey_codes (0 allowed for unsampled codes >=c_d) |
| `camera.grey_linear_levels` | list[number >= 0] | — | counts | calibrated | Linear intensity in [0, S] per code, or empty when no inverse exists (plain linear) |
| `camera.response_params` | object | — | — | optional |  |
| `sweep.frames_per_sweep` | integer > 0 | — | frames | run-sheet + calibrated | Camera frames per sweep period |
| `sweep.sweep_rate_hz` | number > 0 | — | Hz | run-sheet + calibrated | Sweep scan rate in Hz from run sheet |
| `sweep.sweep_pattern` | `sawtooth \| triangle` | — | — | calibrated | sawtooth or triangle |
| `sweep.sweep_direction` | `up \| down \| up_first \| down_first \| sweep-relative` | — | — | calibrated | sawtooth: up/down/sweep-relative; triangle: up_first/down_first/sweep-relative |
| `sweep.phase_offset_frames` | integer >= 0 | — | frames | calibrated | Raw frame index where sweep 0 starts (sweep-relative index 0) |
| `sweep.forward_slice_indices` | list[integer >= 0] | — | — | calibrated | Sweep-relative slice indices in 0..frames_per_sweep-1 for the forward pass |
| `sweep.turn_slice_indices` | list[integer >= 0] | — | — | calibrated | Sweep-relative slice indices belonging to the turn/flyback (disjoint from forward) |
| `sweep.lit_slice_indices` | list[integer >= 0] | — | — | calibrated | Sweep-relative slice indices holding lit particle spots |
| `sweep.slice_spacing_mm` | number > 0 | — | mm/sl | optional | Depth spacing in mm/slice; empty for planar tracking (estimated in simulated planar sets) |
| `optics.sheet_fwhm_mm` | number > 0 | — | mm | when non-planar | Laser-sheet FWHM thickness in mm |
| `optics.sheet_profile` | `gaussian \| tophat` | — | — | calibrated | gaussian or tophat |
| `optics.spot_sigma_px` | number > 0 | — | px | calibrated | Point-spread width sigma in pixels |
| `optics.spot_shape` | `gaussian \| airy \| elliptical` | — | — | calibrated | gaussian, airy, or elliptical |
| `optics.spot_shape_params` | object | — | — | calibrated | Optional shape parameters (e.g. aspect_ratio, angle_deg) |
| `optics.spot_flux_counts` | number > 0 | — | counts | calibrated | Integrated linear counts of an in-sheet class-0 (reference-class) spot |
| `optics.brightness_sd` | number >= 0 | — | — | calibrated | Log-normal spread of per-particle brightness |
| `optics.saturation_level` | number > 0 | — | counts | calibrated | Pixel clipping count (255 for 8-bit, 4095 for 12-bit) |
| `optics.background_by_slice_counts` | list[number] | — | counts | calibrated | Mean background counts at each sweep-relative slice position (length frames_per_sweep) |
| `optics.read_noise_counts` | number >= 0 | — | counts | calibrated | Background noise standard deviation in counts |
| `optics.shot_noise` | boolean | — | — | calibrated | Whether Poisson shot noise is enabled in rendering |
| `optics.gain_counts_per_e` | number > 0 | — | counts/e- | calibrated | Camera conversion gain in counts per photoelectron (1.0 when unconfirmed) |
| `optics.spots_per_lit_frame` | number >= 0 | — | — | calibrated | Mean detected spots per lit frame |
| `optics.saturated_fraction` | number >= 0 | — | — | calibrated | Fraction of spots containing a saturated pixel |
| `optics.spot_sigma_focus_px` | number > 0 | — | px | optional | Optional spot width law sigma(z) = sqrt(s0^2 + k^2 (z - z_f)^2): s0, the in-focus width in pixels (empty: every spot drawn at spot_sigma_px) |
| `optics.spot_defocus_px_per_sl` | number >= 0 | — | px/sl | optional | Optional spot width law: k, width growth in pixels per slice away from focus (set with spot_sigma_focus_px and spot_focus_sl) |
| `optics.spot_focus_sl` | number | — | sl | optional | Optional spot width law: z_f, the depth in slices where spots are narrowest |
| `optics.spot_sigma_sweep_sd_px` | number >= 0 | — | px | optional | Optional SD in pixels of one width offset per particle and sweep (needs the spot width law; empty: none) |
| `optics.sheet_fwhm_up_mm` | number > 0 | — | mm | optional | Optional split sheet: FWHM in mm of the sheet half towards higher slice index (set with sheet_fwhm_down_mm; calibrate --shape-fits measures both; the renderer and the depth fit use them; empty: symmetric sheet_fwhm_mm) |
| `optics.sheet_fwhm_down_mm` | number > 0 | — | mm | optional | Optional split sheet: FWHM in mm of the sheet half towards lower slice index |
| `optics.sheet_exponents` | list[number >= 0] | — | — | optional | Optional shape of the split sheet's halves: [beta_up, beta_down], each half exp(-/d / w/^beta) with the FWHM of sheet_fwhm_up_mm or sheet_fwhm_down_mm (needs both; beta = 2 is the Gaussian half, below 2 a narrower core and heavier tails; each in [0.5, 8]). calibrate --sheet-shape measures them with both half-widths; --shape-fits alone clears them. The renderer and the depth fit use them. Empty or [2, 2]: Gaussian halves |
| `optics.spot_x_exponent` | list[number] | — | — | optional | Optional flat-topped spot profile along x (needs the spot width law): [beta_far, d_far, beta_near, d_near]; x is the symmetric exp(-/t / w/^beta) with the law's width as its SD, beta = beta_far at depth below focus d = z_f - z >= d_far slices, beta_near at d <= d_near, linear between (exponents in [2, 10]; 2 is the Gaussian, larger is flatter-topped; d_far > d_near; no x skew with it). y keeps its profile. Truth's expected peak and localization bound use the spot as drawn. Empty, or both exponents 2: Gaussian |
| `optics.brightness_crossing_sd` | list[number >= 0] | — | — | optional | Optional log-normal spread of brightness per sheet crossing, one per size class: a factor drawn per particle and sweep (median 1; empty or zero: none) |
| `optics.brightness_sweep_sd` | number >= 0 | — | — | optional | Optional log-normal spread of brightness per sweep, shared by every particle of that sweep (median 1; empty or zero: none) |
| `optics.pixel_crosstalk` | list[number >= 0] | — | — | optional | Optional pixel crosstalk: the shares of each pixel's signal that appear in its +x, -x, +y and -y neighbour (x columns, y rows), applied to the noiseless image before noise; four values summing below 1 (empty or zero: none); truth's expected peak and localization bound use the spot as drawn |
| `optics.spot_skew_px` | list[number] | — | px | optional | Optional lopsided spots (needs the spot width law): [b_x, c_x, b_y, c_y] in px; on each axis the spot is a split Gaussian with its mode at the particle, width sigma - k below and sigma + k above, k = b + c * (z_f - z) below the focus depth z_f and b + a * c * (z - z_f) above it (b in px, c in px per slice, z and z_f in slices, a = spot_skew_above_focus; k kept within 0.9 sigma). Positive k puts more light on the + side (x columns, y rows). Empty or zero: round spots. Truth's expected peak and localization bound use the spot as drawn |
| `optics.spot_skew_above_focus` | number >= 0 | — | — | optional | Optional factor a >= 0 on the spot skew's growth above the focus depth (spot_skew_px): 1 or empty, the same growth on both sides of focus; 0, growth only below focus |
| `optics.spot_sigma_focus_y_px` | number > 0 | — | px | optional | Optional in-focus spot width along y in px (needs the spot width law): the y axis follows sigma_y(z) = sqrt(s0y^2 + k^2 (z - z_f)^2) plus the same per-sweep offset, x keeps spot_sigma_focus_px (empty: round spots). Truth's expected peak and localization bound use the spot as drawn |
| `optics.sheet_params` | object | — | — | optional |  |
| `particles.count` | integer > 0 | — | — | run-sheet + calibrated | Number of particles in the cloud |
| `particles.density_kg_m3` | number > 0 | — | kg/m^3 | when drag computed / calibrated | Shared particle material density in kg/m^3 |
| `particles.size_classes` | list[object][>=1] | — | — | calibrated | Particle size classes (class 0 is reference: charge_factor=1.0, relative_brightness=1.0) |
| `particles.size_classes[*].diameter_um` | number > 0 | — | um | calibrated | Particle diameter |
| `particles.size_classes[*].count` | integer > 0 | — | — | calibrated | Particles in class |
| `particles.size_classes[*].drag_coeff_s_inv` | number >= 0 | — | s^-1 | calibrated | Gas drag rate |
| `particles.size_classes[*].drag_source` | `from the run sheet \| measured \| estimated \| assumed \| computed \| given \| published, unconfirmed \| published, ambiguous \| fitted` | — | — | calibrated | Drag provenance |
| `particles.size_classes[*].charge_factor` | number > 0 | — | — | calibrated | Charge ratio q_c/q_0 |
| `particles.size_classes[*].charge_factor_source` | `from the run sheet \| measured \| estimated \| assumed \| computed \| given \| published, unconfirmed \| published, ambiguous \| fitted` | — | — | calibrated | Charge src |
| `particles.size_classes[*].relative_brightness` | number > 0 | — | — | calibrated | Brightness ratio b_c/b_0 |
| `particles.size_classes[*].relative_brightness_source` | `from the run sheet \| measured \| estimated \| assumed \| computed \| given \| published, unconfirmed \| published, ambiguous \| fitted` | — | — | calibrated | Brightness src |
| `particles.size_classes[*].source` | `from the run sheet \| measured \| estimated \| assumed \| computed \| given \| published, unconfirmed \| published, ambiguous \| fitted` | — | — | calibrated | Class provenance |
| `particles.size_classes[*].note` | string | — | — | calibrated | Class note |
| `particles.typical_speed_m_s` | number >= 0 | — | m/s | calibrated | Characteristic particle speed in m/s |
| `particles.typical_spacing_mm` | number > 0 | — | mm | calibrated | Mean nearest-neighbour spacing in mm |
| `particles.depth_spread_mm` | number >= 0 | — | mm | when non-planar | Cloud depth standard deviation in mm |
| `particles.close_pass_rate_hz` | number >= 0 | — | Hz | calibrated | Close-pass encounters per second |
| `particles.class_depth_sd_mm` | list[number >= 0] | — | mm | optional | Optional, one per size class: depth standard deviation of the class's height layer in mm (layer thickness, from tracks; simulate --match fits the vertical dust temperature to it) |
| `particles.class_height_sd_mm` | list[number >= 0] | — | mm | optional | Optional, one per size class: standard deviation of the mean heights of the class's particles in mm (from tracks; simulate --match sets each class's own-height spread to it) |
| `particles.class_rms_radius_mm` | list[number >= 0] | — | mm | optional | Optional, one per size class: root mean square horizontal distance of the class's particles from the cloud centroid in mm (from tracks; simulate --match fits each further class's horizontal trap factor to its ratio to the first class's) |
| `forces.terms` | list[string+] | — | — | calibrated | Conservative force terms to fit (drag is subtracted from setup, never fitted) |
| `benchmark.planar_only` | boolean | — | — | calibrated | True for planar tracking/scoring (empty slice_spacing_mm, or simulated planar sets scored x/y only) |
| `benchmark.close_pass_distance_mm` | number > 0 | — | mm | calibrated | Pair separation threshold defining a close pass in mm (immutable benchmark setting) |
| `benchmark.reference_window_s` | number > 0 | — | s | calibrated | Fixed scorer reference smoothing window duration in seconds |
| `benchmark.reference_window_kernel` | string+ | — | — | calibrated | Fixed scorer reference smoothing kernel name (e.g. savgol_poly2) |
| `benchmark.scaling_rule` | string+ | — | — | optional | Empty for real runs; explicit scaling rule for synthetic 100-particle setups |
| `benchmark.tol_spacing` | number in [0, 0.1] | — | — | calibrated | Realism relative tolerance for particle spacing |
| `benchmark.tol_speed` | number in [0, 0.15] | — | — | calibrated | Realism relative tolerance for speed spread |
| `benchmark.tol_accel` | number in [0, 0.15] | — | — | calibrated | Realism relative tolerance for acceleration spread |
| `benchmark.tol_depth_close_pass` | number in [0, 0.2] | — | — | calibrated | Realism relative tolerance for depth spread and close-pass rate |
| `benchmark.tol_image` | number in [0, 0.1] | — | — | calibrated | Realism relative tolerance for image measures |
| `benchmark.tol_saturated_near_zero` | number in [0, 0.02] | — | — | calibrated | Absolute tolerance for saturated_fraction when near zero |
| `benchmark.tol_background_near_zero` | number >= 0 | — | counts | calibrated | Absolute tolerance in grey levels for background when near zero |
| `benchmark.tol_moving_px` | number in [0, 0.05] | — | px | calibrated | Renderer moving-particle noiseless centroid tolerance in pixels |
| `benchmark.tol_subpixel_bin` | number in [0, 0.1] | — | — | calibrated | Sub-pixel histogram bin tolerance (flat = 1.0) |
| `benchmark.scored_crlb_max_px` | number > 0 | — | px | calibrated | Max Cramer-Rao centre bound (px) defining a scored exposure; equals the PRD position target |
| `simulation.force_params` | object | — | — | optional | Simulation force parameters (kept with hidden truth) |
| `simulation.dust_temperature_k` | number > 0 | — | K | optional | Simulation dust kinetic/bath temperature in K (distinct from neutral gas_temperature_k) |

- **Invariant (`setup_background_and_slice_bounds`):** When frames_per_sweep is set: populated background_by_slice_counts length equals frames_per_sweep; slice indices in 0..frames_per_sweep-1; forward/turn disjoint (empty turn_slice_indices permitted).
- **Invariant (`setup_grey_level_map`):** Grey-map fields all absent (legacy), all empty, or valid equal codes/counts (in 0..S, sum>0 unless count source='given') with empty (linear/fallback) or equal len>=2 levels.
- **Invariant (`setup_size_classes`):** Non-empty size_classes sum to particles.count; class 0 has charge_factor=1.0 and relative_brightness=1.0; computed numeric drag requires all EPSTEIN_KEYS.
- **Invariant (`setup_optional_fields`):** Spot width law (spot_sigma_focus_px, spot_defocus_px_per_sl, spot_focus_sl) all set or all absent/empty; spot_sigma_sweep_sd_px and spot_sigma_focus_y_px only with the law; sheet_fwhm_up_mm and sheet_fwhm_down_mm both set or both absent/empty; particles.class_depth_sd_mm, class_height_sd_mm and class_rms_radius_mm, and optics.brightness_crossing_sd, when set, hold one value per size class; optics.pixel_crosstalk, when set, holds four shares (+x, -x, +y, -y) summing below 1; optics.spot_skew_px, when set and not all zero, holds four numbers and needs the spot width law; optics.spot_skew_above_focus, when set, is a number >= 0; optics.sheet_exponents, when set, holds two exponents in [0.5, 8] and needs the split sheet; optics.spot_x_exponent, when set, holds [beta_far, d_far, beta_near, d_near] with exponents in [2, 10] and d_far > d_near; unless both exponents are 2 it needs the spot width law and no x skew; data.source_archive_sha256 absent or empty means a setup pinned without its archive; camera.response_params absent or empty keeps legacy rendering and exposure_crlb; optics.sheet_params absent keeps legacy rendering, depth.py, and setup_digest; empty keeps legacy rendering and depth.py; populated overrides renderer and depth.py exposure-fit light-sheet keys (taking precedence over depth.symmetric_sheet; requires >= 2 unsaturated observations; spot grouping still uses optics.sheet_fwhm_mm; verification covers upward sawtooth scans only) while leaving exposure_crlb unchanged.

### `<name>.tracker.toml` (`setups/template.tracker.toml`)

Entry envelope: `[chain]`, `[detect]`, `[depth]`, `[link]`, `[kinematics]`: {`value`, `formula`, `tuned`, `note`} (`additionalProperties: false`); `[baseline]`: {`value`, `note`} (`additionalProperties: false`).

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `chain.default_method` | `tool \| baseline` | — | — | required (optional in template) | tool when every module met targets, else baseline |
| `chain.source_manifest_sha256` | sha256 | — | — | required (optional in template) | 64-hex manifest_identity of frames calibrate used (empty before calibration) |
| `detect.threshold_counts` | number | — | counts | required (optional in template) | Minimum background-subtracted peak counts |
| `detect.diameter_px` | integer > 0 | — | px | required (optional in template) | Detector feature diameter in pixels (odd integer) |
| `detect.minmass` | number >= 0 | — | counts | required (optional in template) | Minimum integrated spot mass in counts |
| `detect.split_limit_px` | number > 0 | — | px | optional | Optional. Two maxima closer than this in one frame are one spot (empty: 4 spot widths) |
| `depth.join_radius_px` | number > 0 | — | px | optional | Optional. A short chain in the slice next to a chain end, this close laterally, is that particle's light (empty: 5 spot widths) |
| `depth.join_max_spots` | integer > 0 | — | spots | optional | Optional. Longest chain, in spots, that is joined to a longer chain's end (empty: 2; calibrate writes the sheet thickness in slices, rounded up, at least 2) |
| `depth.symmetric_sheet` | boolean | — | — | optional | Optional. true: the depth fit uses the symmetric sheet of optics.sheet_fwhm_mm even when the setup holds the split sheet (optics.sheet_fwhm_up_mm, sheet_fwhm_down_mm, sheet_exponents), which the renderer still reads (empty or false: the depth fit uses the split sheet when present); ignored by the exposure fit when optics.sheet_params is populated |
| `depth.chain_cleanup` | boolean | — | — | optional | Optional. true: enable 3D intra-sweep chain cleanup (wing-duplicate removal, axial-tail joining, and brightness-dip / lateral-jump chain splitting; planar setups skip it; empty or false: off, matching prior behavior); chain_cleanup = true with optics.sheet_params is not covered by the depth test |
| `link.search_radius_mm` | number > 0 | — | mm | required (optional in template) | Maximum sweep-to-sweep displacement for linking in mm |
| `link.memory_sweeps` | integer >= 0 | — | sweeps | required (optional in template) | Maximum missed sweeps bridged by the linker |
| `link.final_trim_px` | number > 0 | — | px | optional | Optional. Set to run the final-track step: a piece end this close laterally (and, with depth, within depth.join_max_spots slices in depth) to another piece in the same sweep is dropped, interleaved pieces (or a piece inside a gap another piece bridges) are merged when that lowers the linker's own cost (summed squared link lengths; an unlinked start costs the search radius squared) and every link the merge creates lies within the search radius of the merged track's motion prediction (the linker's prediction gate), optional short-gap stitching runs if link.stitch_max_gap_sweeps is set, and pieces shorter than final_min_sweeps are dropped unless they touch the first or last sweep (empty: no step, though link.stitch_max_gap_sweeps still runs alone if set; calibrate writes 5 spot widths) |
| `link.final_min_sweeps` | integer > 0 | — | sweeps | optional | Optional. Shortest piece the final-track step keeps, as the span in sweeps from its first to its last position (a bridged gap counts, so two positions across a gap can reach it) (empty: 1; calibrate writes 3, the fewest sweeps that give an acceleration when no sweep is missing) |
| `link.final_exchange_sweeps` | integer > 0 | — | sweeps | optional | Optional, with link.final_exchange_sd; needs the final-track step. Set to check identities at encounters after the final-track step: an encounter is a run of sweeps in which two tracks come within link.search_radius_mm laterally (runs at most memory_sweeps + 1 apart are one); each track's depth (not planar) and brightness are averaged over this many sweeps before and after it, memory_sweeps sweeps left out either side; when every signal that separates the two tracks before by link.final_exchange_sd pooled standard deviations fits the exchanged tracks better after, the two tracks exchange their rows from the sweep in the encounter that leaves both smoothest (empty: no check) |
| `link.final_exchange_sd` | number > 0 | — | — | optional | Optional, with link.final_exchange_sweeps: the separation before an encounter, in pooled standard deviations, at which depth or brightness takes part in the identity check (empty: no check) |
| `link.final_exchange_min_signals` | integer > 0 | — | — | optional | Optional, with link.final_exchange_sweeps: how many signals (depth, brightness; brightness only when planar) must separate the two tracks before an encounter and all favour the exchange (empty: 1, any one signal that separates them) |
| `link.brightness_weight` | number >= 0 | — | — | optional | Optional. Weight of brightness continuity in the link cost: a candidate costs R sqrt((d/R)^2 + (w (b - b_track)/s_track)^2), b_track and s_track the median and robust scatter of the track's last 2hw + 1 brightness observations (hw the kinematics half window; across a gap they span more sweeps); no brightness gate, but where tracks compete a particle whose links are all brightness-inconsistent can be left unlinked (empty or 0: no term). The full calibrate leaves it empty; calibrate --brightness-from <tool run>/tracks.npz writes isotropic sigma/R, and calibrate --link-scales-from <tool run>/tracks.npz writes geom_mean(max(axis_scales_m, max(axis_scales_m)/3))/R |
| `link.young_brightness` | boolean | — | — | optional | Optional, with link.brightness_weight. true: a track with too few observations for a brightness scatter of its own (fewer than 3) uses the median relative scatter of the tracks so far, so a dim duplicate spot seen for one or two sweeps beside a particle cannot take the particle's next position (empty or false: such a track pays no brightness cost). Written true by calibrate --link-scales-from <tool run>/tracks.npz |
| `link.edge_trim` | boolean | — | — | optional | Optional. true: positions of particles whose centre has left the frame while their spot still lights its edge rows are dropped before the final-track step: those pinned to the frame edge (within 0.001 px, where the detector puts a centre it cannot place outside), and those within 3 spot sigmas of the edge with less than half the median brightness of their track's observations nearest in time away from the edge (a centre on the edge leaves half of its light on the sensor); a track with fewer than 3 such observations loses only pinned positions (empty or false: all stay and can join a particle entering nearby). Written true by calibrate --link-scales-from <tool run>/tracks.npz |
| `link.identity_odds` | number > 0 | — | — | optional | Optional, at least 1; needs the final-track step and link.brightness_weight. Set to check identities at close passes, the last part of the final-track step: a close pass is a run of sweeps in which two tracks come within link.search_radius_mm (runs at most memory_sweeps + 1 apart are one). The two tracks exchange their rows from one sweep in the pass on, or for at most memory_sweeps + 1 sweeps inside it, when that is at least this many times likelier than the rows as linked, judged by each track's brightness before and after the pass and by how smooth both paths are, each in the noise measured on the run's own tracks away from any pass (empty: no check). calibrate --link-scales-from <tool run>/tracks.npz writes 20 |
| `link.second_search_odds` | number > 0 | — | — | optional | Optional, at least 1; needs the final-track step, link.brightness_weight, depth and the frames. Set to look again, inside the final-track step and before its identity checks, for each sweep a track misses between two of its positions: the pixels of that sweep are fitted with the particles whose tracks pass there, each a spot of optics.spot_sigma_px lit by the sheet, near the path through its track's two positions on each side and with its track's median brightness, both in the noise the same prediction has on the run's own tracks. The sweep is filled when the particle is at least this many times likelier to be there than not, and positions of particles it was merged with are corrected (empty: missed sweeps stay missed). calibrate --link-scales-from <tool run>/tracks.npz writes 20, or leaves it empty for a planar setup or without the final-track step |
| `link.axis_scales_m` | list[number > 0][>=2] | — | m | optional | Optional. Per-axis prediction scales in meters (length 2 planar, 3 in 3D) for ranking eligible linker candidates in uniform meters scaled by min(s_eff)/s_eff (s_eff = max(axis_scales_m, max(axis_scales_m)/3), capping ranking anisotropy at 3:1) while keeping search, prediction cap, and adaptive stop in unscaled meters; short-gap stitching also uses s_eff (3:1 cap selected on the pinned dev-inspected 100p seed: full Part-2 capped configuration trap_shift 0.0855 vs earlier uncapped isotropic-weight 0.05518 configuration 0.1922, gate 0.10 — two configurations, not an isolated cap-only test), while stored axis_scales_m stays uncapped at 3:1 (localization-floored); when set, raw steps above step_sweeps * R are permitted only when velocity predicts within 0.5 * R and raw step stays within (step_sweeps + 0.5) * R (empty: isotropic, legacy raw-step cap). Written by calibrate --link-scales-from <tool run>/tracks.npz from unambiguous Pass-1 links floored by localization noise |
| `link.stitch_max_gap_sweeps` | integer >= 0 | — | sweeps | optional | Optional. Maximum missing-sweep gap (>= 0, calibrated up to the dynamical window keeping midpoint uncertainty below half 10th-percentile spacing) for single-pass post-link short-gap stitching of non-overlapping track ends with measured velocities on both sides, midpoint/acceleration/brightness agreement (using the same 3:1-capped s_eff = max(axis_scales_m, max(axis_scales_m)/3) when axis_scales_m is set, selected on the pinned dev-inspected 100p seed: full Part-2 capped configuration trap_shift 0.0855 vs earlier uncapped isotropic-weight 0.05518 configuration 0.1922, gate 0.10 — two configurations, not an isolated cap-only test), and 2:1 margin (empty: off; works independently when link.final_trim_px is empty; kinematics still splits gaps above memory_sweeps). Written by calibrate --link-scales-from <tool run>/tracks.npz |
| `link.join_cut_tracks` | boolean | — | — | optional | Optional, true, false or empty; needs link.correction_scales entries inside_px and cut_brightness_log. true: one particle whose track was cut on one spot becomes one track again: a piece of at least 5 rows that starts between 1 sweep before and 3 sweeps after another piece of at least 5 rows ends, both ends at least inside_px inside the image, where the path through the cut bends no more than 6 times the run's bend scatter (0.5 added per row left out; up to 2 rows at the end of the first piece and at the start of the second may be dropped to smooth it) and the median log brightness of 14 rows on each side agrees within cut_brightness_log; the cheapest joins first, each piece end used once (empty or false: off). Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.refit_odds` | number > 0 | — | — | optional | Optional, at least 1; needs link.second_search_odds and the link.correction_scales entries listed there. Set to fit again in the pixels of its sweep, with up to 3 neighbours and other light held fixed, each row that is odd for its track (beyond 6 of the run's scatter from the cubic through two rows on each side, or from its brightness level), using the equations of motion and the spot width against depth learnt from the run: a missing row is filled, or a row moved by at least move_min, when both the fit with its predicted path and brightness and the fit of the pixels alone prefer that by this many times; a row the fit puts outside the image is dropped, and so is one whose light is not needed and whose track has no row within 4 sweeps (20 ms at 200 Hz) on one side. Then sweeps missing inside tracks (gaps up to 6 sweeps, 30 ms) and the two rows at each track end are fitted the same way (empty: off). Entries read: edge_noise_px, model_edge_px, model_alone_px, top_speed_px, neighbour_margin_px, light_margin_px, same_place, spot_log_width_px, row_noise, motion_row_noise, prediction_floor, prediction_cap, hold_noise, model_prior_px, move_min, pair_ranges_mm, pair_min_mm, short_track_brightness_log, slice_light_counts. Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.motion_exchange_odds` | number > 0 | — | — | optional | Optional, at least 1; needs the link.correction_scales entries close_pass_px, pair_ranges_mm and pair_min_mm. Set to test who is who at every close pass (two tracks within close_pass_px) with the equations of motion learnt from the run (trap, drag and rotation terms and pair-force terms over the ranges pair_ranges_mm; a track with 300 rows, 1.5 s at 200 Hz, also gets its own): the two tracks exchange their rows from one sweep of the pass on when that is at least this many times likelier than the rows as linked, by the paths and the brightness and depth levels over 40 to 320 sweeps (0.2 to 1.6 s at 200 Hz) on each side together; or for at most 4 sweeps inside the pass when the paths alone favour that by e^3 times more, looked for only where both paths are rough by e^5 times more; the best change first, then all is judged again, at most 12 rounds (empty: off). Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.edge_drop_probability` | number > 0 | — | — | optional | Optional, above 0 and below 1; needs link.second_search_odds and the link.correction_scales entries edge_band_px, inside_px, edge_noise_px, edge_start_px, edge_others_px, edge_floor, model_edge_px, model_alone_px, model_prior_px, row_noise, motion_row_noise, pair_ranges_mm, pair_min_mm, short_track_brightness_log, slice_light_counts. Set to drop rows within edge_band_px of the image edge whose centre, fitted in the frames with the particles near by and the track's brightness, lies outside the image with at least this probability; the surest first, the rows of the same track within 8 sweeps judged again without it (empty: off; 0.5 on the simulated 15-particle set). Needs depth (refused when planar) and the final-track step; runs after it, the four corrections in the order join, refit, exchange, edge drop, and the tracks are numbered again by first appearance. Does nothing when no track of the run has 60 rows (0.3 s at 200 Hz). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). Measured by several automatic attempts, each scored on simulated runs with known true positions, for fewer identity swaps on the simulated 15-particle set only (1,976 sweeps at 200 Hz; setups/proposed/run_1001.tracker.toml) |
| `link.correction_scales` | object | — | — | optional | Optional; needed by link.join_cut_tracks, link.refit_odds, link.motion_exchange_odds and link.edge_drop_probability, each reading only its own entries (named in their notes). A table of numbers, all above 0 unless said: edge_band_px, inside_px, close_pass_px, edge_noise_px, edge_start_px, model_edge_px, model_alone_px, edge_others_px, neighbour_margin_px, light_margin_px (px); top_speed_px (px per sweep); same_place (px and slices); spot_log_width_px (two numbers, log px, the smaller first, any sign); row_noise, motion_row_noise, prediction_floor, move_min (three numbers each: px, px, slices); prediction_cap (in the scatter's units); edge_floor, hold_noise, model_prior_px (px and slices); pair_ranges_mm (one or more, mm, rising); pair_min_mm (mm); cut_brightness_log, short_track_brightness_log (log brightness); slice_light_counts (counts). calibrate --link-scales-from copies it from the tracker file --corrections-from names (empty without that option, for a planar setup or without link.final_trim_px). The values in setups/proposed/run_1001.tracker.toml were measured on the simulated 15-particle set only; another setup must measure its own: the camera group (pixel entries) scales with the spot width (0.47 px there) and the search radius (10.1 px there), the noise group (row_noise, motion_row_noise, prediction_floor, edge_floor, hold_noise, model_prior_px, move_min) with one measured row noise (0.036 is 0.72 of 0.05), the particle group (pair entries) with the particles' size and spacing. Windows in code assume 200 Hz: 7, 8 and 12 sweeps (35, 40, 60 ms), levels over 40 to 320 sweeps (0.2 to 1.6 s), 50, 60 and 300 rows (0.25, 0.3, 1.5 s) (empty: none) |
| `kinematics.smoothing_window_s` | number > 0 | — | s | required (optional in template) | Tracker kinematics smoothing window in seconds |
| `kinematics.averaging_window_s` | number > 0 | — | s | required (optional in template) | Force/acceleration averaging window in seconds |
| `baseline.settings_source` | `from Justin \| fitted \| estimated` | — | — | required (optional in template) | from Justin, fitted, or estimated (not modified by tune) |
| `baseline.trackpy_params` | object | — | — | required (optional in template) | TrackPy locate/link parameters for baseline chain |
| `baseline.spiff_params` | object | — | — | required (optional in template) | SPIFF correction parameters for baseline chain |

### `manifest.json`

Adding a third container format requires adding one `source.kind` branch in `FORMATS`.

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `schema_version` | string+ | — | — | required |  |
| `dataset_id` | string+ | — | — | required |  |
| `n_frames` | integer > 0 | — | — | required |  |
| `warnings` | list[string] | — | — | required |  |
| `source.path` | string+ | — | — | required |  |
| `source.kind` | `zip_tiff \| zip_sweep_npz` | — | — | required |  |
| `source.files` | list[object] | — | — | required | List of entries |
| `source.files[*].path` | string+ | — | — | required | Archive path |
| `source.files[*].sha256` | sha256 | — | — | required | SHA-256 |
| `source.files[*].bytes` | integer > 0 | — | B | required | Size |
| `source.member_pattern` | string+ | — | — | optional |  |
| `source.member_start_index` | integer >= 0 | — | — | optional |  |
| `source.sweep_pattern` | string+ | — | — | optional |  |
| `source.slices_per_file` | integer > 0 | — | — | optional |  |
| `source.clip_of.archive_name` | string+ | — | — | required when `source.clip_of` is present |  |
| `source.clip_of.archive_sha256` | sha256 | — | — | required when `source.clip_of` is present |  |
| `source.clip_of.run_sheet_name` | string+ | — | — | required when `source.clip_of` is present |  |
| `source.clip_of.run_sheet_sha256` | sha256 | — | — | required when `source.clip_of` is present |  |
| `source.clip_of.frame_range` | list[integer >= 0][2] | — | — | required when `source.clip_of` is present |  |
| `source.clip_of.full_archive_image_count` | integer > 0 | — | — | required when `source.clip_of` is present |  |
| `source.member_pattern` | string+ | — | — | when `kind='zip_tiff'` |  |
| `source.member_start_index` | integer >= 0 | — | — | when `kind='zip_tiff'` |  |
| `source.sweep_pattern` | string+ | — | — | when `kind='zip_sweep_npz'` |  |
| `source.slices_per_file` | integer > 0 | — | — | when `kind='zip_sweep_npz'` |  |
| `image.width_px` | integer > 0 | — | px | required |  |
| `image.height_px` | integer > 0 | — | px | required |  |
| `image.bit_depth` | integer > 0 | — | bits | required |  |
| `image.dtype` | string+ | — | — | required |  |
| `timing.time_unit` | `s` | — | — | required |  |
| `timing.epoch` | `exposure_midpoint` | — | — | required |  |
| `timing.raw_timestamp_meaning` | `exposure_start \| exposure_midpoint \| exposure_end \| unconfirmed` | — | — | required |  |
| `timing.midpoint_offset_s` | number | — | s | required |  |
| `timing.midpoint_offset_source` | `known \| estimated` | — | — | required |  |
| `timing.time_origin_utc` | string+ | — | — | required |  |
| `timing.t0_s` | number | — | s | required |  |
| `timing.dt_s` | number > 0 | — | s | required |  |
| `timing.frame_rate_hz` | number > 0 | — | Hz | required | Unrounded rate |
| `timing.exposure_s` | number > 0 | — | s | required |  |
| `timing.time_source` | `camera_metadata \| run_sheet \| nominal_header \| synthetic` | — | — | required |  |
| `timing.frame_times_npy` | string+ \| null | — | — | optional | Optional 1D float64 sidecar |
| `timing.midpoint_offset_s` | `0` | — | — | when `raw_timestamp_meaning='exposure_midpoint'` |  |
| `timing.midpoint_offset_source` | `'estimated'` | — | — | when `raw_timestamp_meaning='unconfirmed'` |  |

### `source_facts.json`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `source_archive` | string+ | — | — | required |  |
| `source_archive_sha256` | sha256 | — | — | required |  |
| `source_run_sheet` | string+ | — | — | required |  |
| `source_run_sheet_sha256` | sha256 | — | — | required |  |
| `clip_zip_name` | string+ | — | — | required |  |
| `clip_zip_bytes` | integer > 0 | — | B | required |  |
| `clip_zip_sha256` | sha256 | — | — | required |  |
| `frame_range` | list[integer >= 0][2] | — | — | required |  |
| `n_frames` | integer > 0 | — | — | required |  |
| `image_count` | integer > 0 | — | — | required |  |
| `width_px` | integer > 0 | — | px | required |  |
| `height_px` | integer > 0 | — | px | required |  |
| `bit_depth` | integer > 0 | — | bits | required |  |
| `time_origin_utc` | string+ | — | — | required |  |
| `exposure_us` | number > 0 | — | us | required |  |
| `dt_min_us` | number > 0 | — | us | required |  |
| `dt_median_us` | number > 0 | — | us | required |  |
| `dt_max_us` | number > 0 | — | us | required |  |
| `dt_mean_us` | number > 0 | — | us | required |  |
| `frame_rate_hz_unrounded` | number > 0 | — | Hz | required |  |
| `dt_s_mean` | number > 0 | — | s | required |  |
| `frame_times_sha256` | sha256 | — | — | required |  |
| `run_sheet_values` | object+ | — | — | required |  |

### `meta.json` (rendered bundle metadata)

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `camera` | object | — | — | required |  |
| `origin` | list[number][3] | — | m | required |  |
| `n_frames` | integer > 0 | — | — | required |  |
| `dt_frame` | number > 0 | — | s | required |  |
| `render_seed` | integer \| null | — | — | required | null if frozen |
| `seed_sha256` | sha256 | — | — | required |  |
| `release_tier` | `dev \| frozen` | — | — | required |  |
| `units` | object+ | — | — | required |  |
| `slice_dt_s` | number >= 0 | — | s | required |  |
| `sweep_pattern` | `sawtooth \| triangle` | — | — | required |  |
| `sweep_direction` | `up \| down \| up_first \| down_first \| sweep-relative` | — | — | required |  |
| `turn_slice_indices` | list[integer >= 0] | — | — | required |  |
| `expected_reference_kind` | `lab_run \| declared_setup \| declared_setup_with_spot_ref` | — | — | optional | Optional pinned realism reference kind (required by score --realism) |
| `expected_real_archive_sha256` | sha256 \| null | — | — | optional | Expected real archive sha256 (lab_run/spot_ref) or null (declared_setup) |
| `render_seed` | null | — | — | when `release_tier='frozen'` |  |
| `expected_real_archive_sha256` | sha256 \| null | — | — | when `expected_reference_kind` present | Expected real archive sha256 (lab_run/spot_ref) or null (declared_setup) |
| `expected_reference_kind` | `lab_run \| declared_setup \| declared_setup_with_spot_ref` | — | — | when `expected_real_archive_sha256` present | Optional pinned realism reference kind (required by score --realism) |
| `expected_real_archive_sha256` | sha256 | — | — | when `expected_reference_kind` in ['lab_run', 'declared_setup_with_spot_ref'] |  |
| `expected_real_archive_sha256` | null | — | — | when `expected_reference_kind='declared_setup'` |  |

### `realism.json`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `schema_version` | string+ | — | — | required |  |
| `dataset_id` | string+ | — | — | required |  |
| `manifest_sha256` | sha256 | — | — | required |  |
| `setup_sha256` | sha256 | — | — | required |  |
| `dataset_sha256` | sha256 | — | — | required |  |
| `truth_sha256` | sha256 | — | — | required |  |
| `source_kind` | `replay \| simulation` | — | — | required |  |
| `reference_kind` | `lab_run \| declared_setup \| declared_setup_with_spot_ref` | — | — | required |  |
| `setup_path` | string+ | — | — | required |  |
| `reference_description` | string+ | — | — | required |  |
| `label` | string | — | — | required |  |
| `passed` | boolean | — | — | required |  |
| `checks.motion` | list[object] | — | — | required | List of entries |
| `checks.motion[*].name` | string+ | — | — | required |  |
| `checks.motion[*].reference` | string+ | — | — | required |  |
| `checks.motion[*].value` | number \| null | — | — | required |  |
| `checks.motion[*].target` | number \| null | — | — | required |  |
| `checks.motion[*].tolerance` | number >= 0 \| null | — | — | required |  |
| `checks.motion[*].unit` | string | — | — | required |  |
| `checks.motion[*].comparison` | string+ | — | — | required |  |
| `checks.motion[*].result` | `pass \| fail \| unavailable` | — | — | required |  |
| `checks.motion[*].reason` | string | — | — | required |  |
| `checks.motion[*].n_samples` | integer >= 0 | — | — | optional | Optional sample count |
| `checks.motion[*].note` | string | — | — | optional | Optional note |
| `checks.motion[*].value` | number | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.motion[*].target` | number | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.motion[*].tolerance` | number >= 0 | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.motion[*].unit` | string+ | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.images` | list[object] | — | — | required | List of entries |
| `checks.images[*].name` | string+ | — | — | required |  |
| `checks.images[*].reference` | string+ | — | — | required |  |
| `checks.images[*].value` | number \| null | — | — | required |  |
| `checks.images[*].target` | number \| null | — | — | required |  |
| `checks.images[*].tolerance` | number >= 0 \| null | — | — | required |  |
| `checks.images[*].unit` | string | — | — | required |  |
| `checks.images[*].comparison` | string+ | — | — | required |  |
| `checks.images[*].result` | `pass \| fail \| unavailable` | — | — | required |  |
| `checks.images[*].reason` | string | — | — | required |  |
| `checks.images[*].n_samples` | integer >= 0 | — | — | optional | Optional sample count |
| `checks.images[*].note` | string | — | — | optional | Optional note |
| `checks.images[*].value` | number | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.images[*].target` | number | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.images[*].tolerance` | number >= 0 | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.images[*].unit` | string+ | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.subpixel_hist` | list[object] | — | — | required | List of entries |
| `checks.subpixel_hist[*].name` | string+ | — | — | required |  |
| `checks.subpixel_hist[*].reference` | string+ | — | — | required |  |
| `checks.subpixel_hist[*].value` | number \| null | — | — | required |  |
| `checks.subpixel_hist[*].target` | number \| null | — | — | required |  |
| `checks.subpixel_hist[*].tolerance` | number >= 0 \| null | — | — | required |  |
| `checks.subpixel_hist[*].unit` | string | — | — | required |  |
| `checks.subpixel_hist[*].comparison` | string+ | — | — | required |  |
| `checks.subpixel_hist[*].result` | `pass \| fail \| unavailable` | — | — | required |  |
| `checks.subpixel_hist[*].reason` | string | — | — | required |  |
| `checks.subpixel_hist[*].n_samples` | integer >= 0 | — | — | optional | Optional sample count |
| `checks.subpixel_hist[*].note` | string | — | — | optional | Optional note |
| `checks.subpixel_hist[*].value` | number | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.subpixel_hist[*].target` | number | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.subpixel_hist[*].tolerance` | number >= 0 | — | — | when `result` in ['pass', 'fail'] |  |
| `checks.subpixel_hist[*].unit` | string+ | — | — | when `result` in ['pass', 'fail'] |  |
| `created_utc` | string+ | — | — | required |  |
| `code_revision` | string+ | — | — | required |  |
| `truth_path` | string+ | — | — | optional | Optional local truth path (public policy in thrust F) |
| `visual_review.review_file` | string+ | — | — | required when `visual_review` is present |  |
| `visual_review.review_sha256` | sha256 | — | — | required when `visual_review` is present |  |
| `visual_review.reviewer` | string+ | — | — | required when `visual_review` is present |  |
| `visual_review.real_manifest_sha256` | sha256 | — | — | required when `visual_review` is present |  |
| `visual_review.real_archive_sha256` | sha256 | — | — | required when `visual_review` is present |  |
| `visual_review.reviewed_frame_sha256s` | list[sha256][>=2] | — | — | required when `visual_review` is present |  |
| `visual_review.open_differences` | list[string+] | — | — | required when `visual_review` is present |  |
| `visual_review.passed` | boolean | — | — | required when `visual_review` is present |  |

- **Invariant (`realism_visual_review_gate`):** lab_run with passed=true requires visual_review passed=true and open_differences=[].

### `score.json`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `schema_version` | string+ | — | — | when `status` present |  |
| `status` | `'refused'` | — | — | when `status` present |  |
| `command` | string+ | — | — | when `status` present |  |
| `owner_thread` | string+ | — | — | when `status` present |  |
| `reason` | string+ | — | — | when `status` present |  |
| `next_command` | string+ | — | — | when `status` present |  |
| `schema_version` | string+ | — | — | when not (`status` present) |  |
| `report_kind` | `accuracy \| tuning \| test \| agreement` | — | — | when not (`status` present) |  |
| `dataset_id` | string+ | — | — | when not (`status` present) |  |
| `input_path` | string+ | — | — | when not (`status` present) |  |
| `input_manifest_sha256` | sha256 | — | — | when not (`status` present) |  |
| `manifest_path` | string+ | — | — | when not (`status` present) |  |
| `manifest_sha256` | sha256 | — | — | when not (`status` present) |  |
| `setup_path` | string+ | — | — | when not (`status` present) |  |
| `setup_sha256` | sha256 | — | — | when not (`status` present) |  |
| `dataset_sha256` | sha256 | — | — | when not (`status` present) |  |
| `source_kind` | `replay \| simulation \| real` | — | — | when not (`status` present) |  |
| `truth_path` | string+ | — | — | when not (`status` present) |  |
| `truth_sha256` | sha256 \| null | — | — | when not (`status` present) |  |
| `realism_record_path` | string+ \| null | — | — | when not (`status` present) |  |
| `realism_sha256` | sha256 \| null | — | — | when not (`status` present) |  |
| `comparison_basis` | `sweep \| time` | — | — | when not (`status` present) |  |
| `method` | string+ | — | — | when not (`status` present) |  |
| `label` | string | — | — | when not (`status` present) |  |
| `passed` | boolean | — | — | when not (`status` present) |  |
| `metrics` | object+ | — | — | when not (`status` present) |  |
| `track_stats.n_tracks` | integer >= 0 \| null | — | — | when not (`status` present) |  |
| `track_stats.n_detections` | integer >= 0 \| null | — | — | when not (`status` present) |  |
| `track_stats.mean_track_length_sweeps` | number >= 0 \| null | — | sweeps | when not (`status` present) | Mean length |
| `track_stats.coverage` | number >= 0 \| null | — | — | when not (`status` present) |  |
| `track_stats.breaks` | integer >= 0 \| null | — | — | when not (`status` present) |  |
| `track_stats.swaps` | integer >= 0 \| null | — | — | when not (`status` present) |  |
| `unavailable_metrics` | object | — | — | when not (`status` present) |  |
| `tracker_settings_path` | string+ | — | — | when not (`status` present) |  |
| `code_revision` | string+ | — | — | when not (`status` present) |  |
| `created_utc` | string+ | — | — | when not (`status` present) |  |
| `source_kind` | `replay \| simulation` | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `truth_sha256` | sha256 | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `realism_record_path` | string+ | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `realism_sha256` | sha256 | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.accel_rms_ref_window_m_s2` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.accel_rms_unsmoothed_m_s2` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.accel_spread_ref_window_m_s2` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.detect_precision` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.detect_recall` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.force_term_rmse_n` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.force_term_spread_n` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.link_f1` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.pos_rms_x_px` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.pos_rms_y_px` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.pos_rms_z_sl` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.subpixel_hist_x` | null or number or list[number][>=1] | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.subpixel_hist_y` | null or number or list[number][>=1] | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.subpixel_hist_z` | null or number or list[number][>=1] | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.swaps_per_100_close_passes` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.vel_rms_ref_window_m_s` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `metrics.vel_rms_unsmoothed_m_s` | number \| null | — | — | when `report_kind` in ['accuracy', 'tuning'] |  |
| `source_kind` | `replay \| simulation` | — | — | when `report_kind='test'` |  |
| `realism_record_path` | null | — | — | when `report_kind='test'` |  |
| `realism_sha256` | null | — | — | when `report_kind='test'` |  |
| `metrics.accel_rms_ref_window_m_s2` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.accel_rms_unsmoothed_m_s2` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.accel_spread_ref_window_m_s2` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.detect_precision` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.detect_recall` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.force_term_rmse_n` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.force_term_spread_n` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.link_f1` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.pos_rms_x_px` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.pos_rms_y_px` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.pos_rms_z_sl` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.subpixel_hist_x` | null or number or list[number][>=1] | — | — | when `report_kind='test'` |  |
| `metrics.subpixel_hist_y` | null or number or list[number][>=1] | — | — | when `report_kind='test'` |  |
| `metrics.subpixel_hist_z` | null or number or list[number][>=1] | — | — | when `report_kind='test'` |  |
| `metrics.swaps_per_100_close_passes` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.vel_rms_ref_window_m_s` | number \| null | — | — | when `report_kind='test'` |  |
| `metrics.vel_rms_unsmoothed_m_s` | number \| null | — | — | when `report_kind='test'` |  |
| `source_kind` | `'real'` | — | — | when `report_kind='agreement'` |  |
| `realism_record_path` | null | — | — | when `report_kind='agreement'` |  |
| `realism_sha256` | null | — | — | when `report_kind='agreement'` |  |
| `metrics.agree_pair_force_rms_n` | number \| null | — | — | when `report_kind='agreement'` |  |
| `metrics.agree_pos_rms_x_m` | number \| null | — | — | when `report_kind='agreement'` |  |
| `metrics.agree_pos_rms_y_m` | number \| null | — | — | when `report_kind='agreement'` |  |
| `metrics.agree_pos_rms_z_m` | number \| null | — | — | when `report_kind='agreement'` |  |
| `metrics.differences_path` | string+ \| null | — | — | when `report_kind='agreement'` |  |
| `metrics.identical_link_fraction` | number \| null | — | — | when `report_kind='agreement'` |  |

- **Invariant (`score_unavailable_metrics_match_nulls`):** Non-refused unavailable_metrics keys equal null keys in metrics/track_stats.

### `spots.npz`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `meta_json.manifest_path` | string+ | — | — | required | Input manifest (relative: to this file) |
| `meta_json.manifest_sha256` | sha256 | — | — | required | Manifest identity |
| `meta_json.method` | string+ | — | — | required | Producing method |
| `meta_json.setup_path` | string+ | — | — | required | Setup path |
| `meta_json.units` | object+ | — | — | required | Unit per dimensional array |
| `meta_json.n_frames` | integer > 0 | — | — | required |  |
| `frame` | int | (M) | — | required | Raw frame idx |
| `t_s` | float | (M) | s | required | Midpoint time |
| `x_px` | float | (M) | px | required | x centroid |
| `y_px` | float | (M) | px | required | y centroid |
| `brightness` | real | (M) | counts | required | Spot mass |
| `peak` | real | (M) | counts | required | Peak count (int or float) |
| `size_px` | float | (M) | px | required | Spot radius, finite >= 0; NaN = width not measured (saturated, split from a close pair, or fit fallback): use optics.spot_sigma_px |
| `saturated` | bool | (M) | — | required | Clipped |

### `positions.npz`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `meta_json.manifest_path` | string+ | — | — | required | Input manifest (relative: to this file) |
| `meta_json.manifest_sha256` | sha256 | — | — | required | Manifest identity |
| `meta_json.method` | string+ | — | — | required | Producing method |
| `meta_json.setup_path` | string+ | — | — | required | Setup path |
| `meta_json.units` | object+ | — | — | required | Unit per dimensional array |
| `meta_json.planar_only` | boolean | — | — | required | Planar flag |
| `meta_json.pixel_scale_m` | number > 0 or list[number > 0][2] | — | m/px | required | Pixel scale |
| `meta_json.slice_spacing_m` | number > 0 \| null | — | m/sl | required | Slice spacing |
| `meta_json.origin_m` | list[number][3] | — | m | required | Origin |
| `meta_json.axis_signs` | list[`-1 \| 1`][3] | — | — | required | Image-to-lab signs |
| `sweep` | int | (M) | — | required | Sweep idx |
| `t_s` | float | (M) | s | required | Time |
| `x_px` | float | (M) | px | required | x centroid |
| `y_px` | float | (M) | px | required | y centroid |
| `z_sl` | float | (M) | sl | required | Depth slice (NaN planar) |
| `brightness` | real | (M) | counts | required | Brightness |
| `n_slices` | int | (M) | — | required | Lit slices |

- **Invariant (`positions_planar_z_nan`):** When planar_only is true, all z_sl are NaN.

### `tracks.npz`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `meta_json.manifest_path` | string+ | — | — | required | Input manifest (relative: to this file) |
| `meta_json.manifest_sha256` | sha256 | — | — | required | Manifest identity |
| `meta_json.method` | string+ | — | — | required | Producing method |
| `meta_json.setup_path` | string+ | — | — | required | Setup path |
| `meta_json.units` | object+ | — | — | required | Unit per dimensional array |
| `meta_json.planar_only` | boolean | — | — | required | Planar flag |
| `meta_json.pixel_scale_m` | number > 0 or list[number > 0][2] | — | m/px | required | Pixel scale |
| `meta_json.slice_spacing_m` | number > 0 \| null | — | m/sl | required | Slice spacing |
| `meta_json.origin_m` | list[number][3] | — | m | required | Origin |
| `meta_json.axis_signs` | list[`-1 \| 1`][3] | — | — | required | Image-to-lab signs |
| `meta_json.brightness_weight` | number > 0 | — | — | optional | link.brightness_weight, present only when the term was on |
| `meta_json.axis_scales_m` | list[number > 0][>=2] | — | m | optional | link.axis_scales_m, present only when per-axis scaling was on |
| `meta_json.stitch_max_gap_sweeps` | integer >= 0 | — | sweeps | optional | link.stitch_max_gap_sweeps, present only when short-gap stitching was on |
| `meta_json.second_search_filled` | integer >= 0 | — | sweeps | optional | Missed sweeps that link.second_search_odds filled, present only when it was on |
| `meta_json.setup_sha256` | sha256 | — | — | optional | SHA-256 of the setup file at link time (written by link) |
| `frame` | int | (M) | — | required | Sweep idx |
| `t_s` | float | (M) | s | required | Time |
| `x_px` | float | (M) | px | required | x centroid |
| `y_px` | float | (M) | px | required | y centroid |
| `z_sl` | float | (M) | sl | required | Depth slice (NaN planar) |
| `track_id` | int | (M) | — | required | Track ID (-1 spurious) |
| `brightness` | real | (M) | counts | required | Brightness |

- **Invariant (`tracks_planar_z_nan`):** When planar_only is true, all z_sl are NaN.

### `kinematics.npz`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `meta_json.manifest_path` | string+ | — | — | required | Input manifest (relative: to this file) |
| `meta_json.manifest_sha256` | sha256 | — | — | required | Manifest identity |
| `meta_json.method` | string+ | — | — | required | Producing method |
| `meta_json.setup_path` | string+ | — | — | required | Setup path |
| `meta_json.units` | object+ | — | — | required | Unit per dimensional array |
| `meta_json.averaging.method` | string+ | — | — | required | Averaging method |
| `meta_json.averaging.window_s` | number > 0 | — | s | required | Window |
| `meta_json.averaging.alignment` | `centered \| backward \| forward` | — | — | required | Alignment |
| `meta_json.dt_s` | number > 0 | — | s | required |  |
| `meta_json.planar_only` | boolean | — | — | required |  |
| `t_s` | float | (K) | s | required | Time grid |
| `track_ids` | int | (N) | — | required | Track IDs |
| `valid` | bool | (K, N) | — | required | Valid mask |
| `x` | float | (K, N, 3) | m | required | Position |
| `v` | float | (K, N, 3) | m/s | required | Velocity |
| `a` | float | (K, N, 3) | m/s^2 | required | Acceleration |

- **Invariant (`kinematics_planar_valid_xy_z_nan`):** When planar_only is true, valid x/v/a entries have finite XY and NaN Z.

### `forces.npz`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `fit_json.manifest_path` | string+ | — | — | required | Input manifest (relative: to this file) |
| `fit_json.manifest_sha256` | sha256 | — | — | required | Manifest identity |
| `fit_json.method` | string+ | — | — | required | Producing method |
| `fit_json.setup_path` | string+ | — | — | required | Setup path |
| `fit_json.units` | object+ | — | — | required | Unit per dimensional array |
| `fit_json.status` | `ok \| unavailable` | — | — | required |  |
| `fit_json.unavailable_reason` | string | — | — | required |  |
| `fit_json.terms` | list[string+] | — | — | required |  |
| `fit_json.coefficients` | object | — | — | required |  |
| `fit_json.term_se` | object | — | — | required |  |
| `fit_json.unresolved_terms` | object | — | — | required |  |
| `fit_json.rms_residual_n` | number >= 0 \| null | — | N | required |  |
| `fit_json.unexplained_fraction` | number >= 0 \| null | — | — | required |  |
| `fit_json.averaging.method` | string+ | — | — | required | Averaging method |
| `fit_json.averaging.window_s` | number > 0 | — | s | required | Window |
| `fit_json.averaging.alignment` | `centered \| backward \| forward` | — | — | required | Alignment |
| `fit_json.planar_only` | boolean | — | — | required |  |
| `fit_json.unavailable_reason` | string+ | — | — | when `status='unavailable'` |  |
| `fit_json.terms` | list[empty] | — | — | when `status='unavailable'` |  |
| `t_s` | float | (K) | s | required | Time grid |
| `track_ids` | int | (N) | — | required | Track IDs |
| `size_class` | int | (N) | — | required | Size-class idx (-1/NaN unassigned) |
| `mass_kg` | float | (N) | kg | required | Particle mass (-1/NaN unassigned) |
| `valid` | bool | (K, N) | — | required | Valid mask |
| `f_drag` | float | (K, N, 3) | N (`f`) | when `status='ok'` | Gas drag |
| `f_total` | float | (K, N, 3) | N (`f`) | when `status='ok'` | Total force |
| `f_residual` | float | (K, N, 3) | N (`f`) | when `status='ok'` | Residual |
| `f_{term}` | float | (K, N, 3) | N (`f`) | when `status='ok'` | Effective force for each fitted term |
| `rem_r_m` | float | (R) | m (`r`) | when `status='ok'` | Remainder r |
| `rem_f_n` | float | (R) | N (`f`) | when `status='ok'` | Remainder f |
| `rem_se_n` | float | (R) | N (`f`) | when `status='ok'` | Remainder SE |
| `pair_r_m` | float | (P) | m (`r`) | when `status='ok'` & `'pair'` in `terms` | Pair r |
| `pair_f_n` | float | (P) | N (`f`) | when `status='ok'` & `'pair'` in `terms` | Pair f |
| `pair_se_n` | float | (P) | N (`f`) | when `status='ok'` & `'pair'` in `terms` | Pair SE |

- **Invariant (`forces_term_se_or_unresolved`):** When status=='ok', each fitted term has numeric term_se or non-empty unresolved_terms.
- **Invariant (`forces_size_class_mass`):** size_class >= 0 iff finite mass_kg > 0; size_class == -1 iff NaN mass_kg; < -1 refused.

### `truth_traj.npz`

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `meta_json.source` | `simulation \| replay` | — | — | required |  |
| `meta_json.seed` | integer \| null | — | — | required |  |
| `meta_json.dt_s` | number > 0 | — | s | required |  |
| `meta_json.averaging.method` | string+ | — | — | required | Averaging method |
| `meta_json.averaging.window_s` | number > 0 | — | s | required | Window |
| `meta_json.averaging.alignment` | `centered \| backward \| forward` | — | — | required | Alignment |
| `meta_json.terms` | list[string+] | — | — | required |  |
| `meta_json.units` | object+ | — | — | required |  |
| `meta_json.averaging.method` | string+ | — | — | when `source='simulation'` | Averaging method |
| `meta_json.averaging.window_s` | number > 0 | — | s | when `source='simulation'` | Window |
| `meta_json.averaging.alignment` | `centered \| backward \| forward` | — | — | when `source='simulation'` | Alignment |
| `meta_json.terms` | list[string+][>=2] | — | — | when `source='simulation'` |  |
| `t` | float | (K) | s | required | Times |
| `ids` | int | (N) | — | required | IDs |
| `size_class` | int | (N) | — | required | Size-class idx |
| `mass_kg` | float | (N) | kg | required | Particle mass |
| `x` | float | (K, N, 3) | m | required | Position |
| `v` | float | (K, N, 3) | m/s | required | Vel |
| `a` | float | (K, N, 3) | m/s^2 | required | Accel |
| `avg_valid` | bool | (K, N) | — | when `source='simulation'` | Averaging mask |
| `a_avg` | float | (K, N, 3) | m/s^2 | when `source='simulation'` | Interval-avg accel |
| `f_total` | float | (K, N, 3) | N | when `source='simulation'` | Total interval force |
| `f_{term}` | float | (K, N, 3) | N | when `source='simulation'` | Per-term force |

- **Invariant (`truth_traj_size_class_mass`):** All size_class >= 0 and all mass_kg finite > 0.

### `render_output` (`<bundle>/` + `<bundle>_truth.npz`)

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `meta_json.manifest_sha256` | sha256 | — | — | required |  |
| `meta_json.visibility_rule` | string+ | — | — | required |  |
| `meta_json.units` | object+ | — | — | required |  |
| `meta_json.source` | `simulation \| replay` | — | — | optional |  |
| `meta_json.averaging.method` | string+ | — | — | required when `meta_json.averaging` is present | Averaging method |
| `meta_json.averaging.window_s` | number > 0 | — | s | required when `meta_json.averaging` is present | Window |
| `meta_json.averaging.alignment` | `centered \| backward \| forward` | — | — | required when `meta_json.averaging` is present | Alignment |
| `meta_json.terms` | list[string+] | — | — | optional |  |
| `meta_json.averaging.method` | string+ | — | — | when `source='simulation'` | Averaging method |
| `meta_json.averaging.window_s` | number > 0 | — | s | when `source='simulation'` | Window |
| `meta_json.averaging.alignment` | `centered \| backward \| forward` | — | — | when `source='simulation'` | Alignment |
| `meta_json.terms` | list[string+][>=2] | — | — | when `source='simulation'` |  |
| `frames.zip:img` | manifest_dtype | (slices_per_file, height_px, width_px) | counts (implicit; no `units` dict) | required | Every frames.zip sweep NPZ img matching manifest shape and dtype |
| `t` | float | (K) | s | required | Sweep times |
| `ids` | int | (N) | — | required | Particle IDs |
| `size_class` | int | (N) | — | required | Size-class idx |
| `mass_kg` | float | (N) | kg | required | Particle mass |
| `xyz` | float | (K, N, 3) | m | required | Lab positions |
| `pix` | float | (K, N, 3) | px | required | Image coords (x, y in px; z in sl) |
| `in_view` | bool | (K, N) | — | required | In-view mask |
| `brightness` | real | (N) | counts | required | Nominal brightness |
| `v` | float | (K, N, 3) | m/s | required | Velocity |
| `a` | float | (K, N, 3) | m/s^2 | required | Accel |
| `exp_raw_frame` | int | (M_exp) | — | required | Exposure frame idx |
| `exp_truth_id` | int | (M_exp) | — | required | Exposure particle ID |
| `exp_x_px` | float | (M_exp) | px | required | Exposure x |
| `exp_y_px` | float | (M_exp) | px | required | Exposure y |
| `exp_intensity` | real | (M_exp) | counts | required | Exposure intensity |
| `exp_peak` | float | (M_exp) | counts | required | Expected noiseless on-sensor pixel peak above bg (>= 1) |
| `exp_crlb_x_px` | float | (M_exp) | px | required | Cramer-Rao bound on x centre (3x3 Fisher) |
| `exp_crlb_y_px` | float | (M_exp) | px | required | Cramer-Rao bound on y centre (3x3 Fisher) |
| `exp_scored` | bool | (M_exp) | — | required | Scored flag: max(crlb_x, crlb_y) <= scored_crlb_max_px |
| `t_lit` | float | (K, N) | s | when `slice_dt_s > 0` | Lit time |
| `pix_at_lit` | float | (K, N, 3) | px | when `slice_dt_s > 0` | Coords at t_lit (x, y in px; z in sl) |
| `avg_valid` | bool | (K, N) | — | when `source='simulation'` | Averaging mask |
| `a_avg` | float | (K, N, 3) | m/s^2 | when `source='simulation'` | Interval-avg accel |
| `f_total` | float | (K, N, 3) | N | when `source='simulation'` | Total interval force |
| `f_{term}` | float | (K, N, 3) | N | when `source='simulation'` | Per-term force |

- **Invariant (`render_output_size_class_mass`):** All size_class >= 0 and all mass_kg finite > 0.

### `reference_tracks.csv`

Min rows: `1`.

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `frame` | int0 | — | — | required | Sweep/frame idx |
| `particle` | int0 | — | — | required | Track ID |
| `x` | num | — | setup | required | x coord |
| `y` | num | — | setup | required | y coord |
| `z` | num_or_nan | — | setup | required | z coord (nan ok planar) |
| `brightness` | num | — | counts | required | Spot brightness |

### `differences.csv`

Min rows: `0`. Line 1 matches `^# manifest_sha256=[0-9a-f]{64}$`.

| Field | Type / Dtype | Shape | Unit | Required / When | Description |
|---|---|---|---|---|---|
| `sweep` | int0 | — | — | required | Source sweep |
| `dest_sweep` | int0 | — | — | optional | Dest sweep |
| `t_s` | num | — | s | required | Sweep time |
| `tool_track_id` | str+ | — | — | optional | Tool ID |
| `ref_track_id` | str+ | — | — | optional | Ref ID |
| `next_tool_track_id` | str+ | — | — | optional | Dest tool ID |
| `next_ref_track_id` | str+ | — | — | optional | Dest ref ID |
| `dx_m` | num | — | m | optional | x residual |
| `dy_m` | num | — | m | optional | y residual |
| `dz_m` | num_or_nan | — | m | optional | z residual ('' or nan planar) |
| `kind` | enum:position,missing_ref,extra_tool,link_mismatch,swap | — | — | required | Disagreement kind |

- **Invariant (`differences_row_kind_ids`):** position needs tool & ref ID; missing_ref needs ref ID; extra_tool needs tool ID; link_mismatch/swap need dest_sweep + tool & ref IDs.

<!-- END GENERATED FORMAT TABLES -->
