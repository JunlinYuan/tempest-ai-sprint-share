# Eight simulated recordings of 15 particles

[Setup, frames and scoring](../README.md) · [Tracking from frames through joining and scoring](../code/WORKFLOW.md)

The motion comes from a molecular dynamics simulation. We modeled the images on the lab’s 17 V, 0.75 Pa run. Each folder from `run_1001` through `run_1008` holds one random start. Each recording lasts three seconds and contains 600 sweeps, or 12,000 frames, with ten large and five small particles.

## Coordinates

The camera records 4,000 frames per second at 288 pixels wide by 224 high. Each upward sawtooth sweep takes 20 frames, so there are 200 sweeps per second. Frame 0 within each sweep is the flyback. Frames 1 through 19 are forward slices 0 through 18. One pixel spans 0.0439 mm and one slice spans 0.1253 mm. Image indices are row then column. Track coordinates are x then y, with x increasing to the right and y increasing down the image. The centre of the top-left pixel is `(0, 0)`. Fractional pixel coordinates are allowed.

Each CSV observation represents one particle in one sweep, before conversion to millimetres or interpolation to a common time. In the lab rerun, the 16 slices start at raw frame 2. For a fractional depth `z`, the exposure time in frame units within the sweep is `z + 2` and the forward slice coordinate is `z + 1`.

## What the numbers mean

- We used the trajectories from these eight practice runs while developing our tool, the second search included. None of them was among the 80 runs on which the setting of the linking corrections was chosen or the 32 on which it was checked; all eight were scored again with the corrections.
- The reported numbers are our own measurements.
- The saved tracks `ours` and `lab` give the values in the tables when they are scored with the [worked score](../README.md#check-our-tracks).
- Neither tracker reads the true positions. An independent check of our tracker at `bdb01b64` on run 1001 found identical tracks with and without those files.

The paths below are relative to the repository root. The ten rows in `data/results/per_run.json` are the scorer’s raw values for each run. The key `ours` means Proposed, and the key `lab` means our run of the original lab pipeline. In the diagnostics, the scores are under `stage_results`.

- `depth.metrics` gives root mean square position errors in pixels for x and y and in slices for z. The scorer pairs positions within a sweep at the time the light sheet reached each particle. The value of `depth.subpixel_hist_z` in the tables is `depth.diagnostics.histogram_details.z.max_abs_diff`, the largest absolute bin difference between the estimated and true fractional depths.
- `kinematics.metrics` gives the velocity and acceleration errors over the 0.08 s second-order Savitzky–Golay smoothing window in m/s and m/s². The tables use the two names containing `rms_ref_window`.
- `link.track_stats` gives the number of tracks, missed true links (`breaks`) and links whose endpoints do not match the same true particle (`swaps`). The link F1 score in `link.metrics.link_f1` combines precision and recall. Breaks, link F1 and `link.track_stats.coverage` count only the sweeps from the first to the last position of the tracks. `link.diagnostics` names these sweeps (`sweeps_counted`) and the number of true links outside them (`true_links_left_out`). Two sets can be compared in these three measures only over the same counted sweeps. The pass decision uses the link F1 over all true links given to the scorer, `link.diagnostics.comparisons.link_f1`.

## Files in each run

You can open each NPZ file with NumPy. A three-component vector is ordered x, y, z. When present, `meta_json` is a string containing the units and details of the data source, geometry or averaging method. Paths in these headers are relative to the file holding them.

### Images and settings

- `case/frames.zip` contains `sweep_0000.npz` through `sweep_0599.npz`. Each `img` array holds 20 unsigned 8-bit frames in acquisition order, with shape (20, 224, 288).
- `case/manifest.json` gives the file checksum, image dimensions and frame times. `case/meta.json` gives the camera geometry, origin, scan direction and random seed.
- `case/setup.toml` describes this simulated camera and experiment. `case/setup.tracker.toml` holds tracking settings from an earlier practice run of the tool, without the second search and without the linking corrections. `case_source.toml` includes the physical model and simulation settings. We removed the paths to the original camera archive, run sheet and reference tracks. The comparison reads the simulated data here.

### True positions and motion

`traj.npz` holds 12,001 simulation samples at 0.00025 s intervals, including the final endpoint. `case_truth.npz` holds the corresponding truth for the 600 sweeps and a separate list of drawn exposures.

- In both files, `t` gives seconds, `ids` identifies the 15 particles along the particle axis, `size_class` indexes the size groups and `mass_kg` gives masses. The position in metres is `x` in the trajectory and `xyz` in the sweep truth. The arrays `v` and `a` give velocity and acceleration in m/s and m/s². The sweep samples use the middle forward frame.
- `a_avg` gives acceleration averaged over the preceding interval, and `avg_valid` marks usable averages. The interval is one simulation sample in the trajectory and one sweep in the sweep truth. All forces are in newtons. `f_total` is the total, `f_pair` the interaction between particles, `f_trap` the confinement, `f_drag` the gas drag, `f_thermal` the thermal forcing and `f_wander` the contribution from wandering motion.
- In the sweep truth, `pix` gives the middle-frame coordinates in pixels, pixels and slices. `in_view` marks visibility and `brightness` gives each particle’s nominal brightness. A direct position comparison uses `t_lit` and `pix_at_lit`. These give the illumination time and coordinates for each sweep and particle.
- Each exposure has a raw frame index `exp_raw_frame`, true particle identifier `exp_truth_id`, and image centre `exp_x_px`, `exp_y_px`. The integrated signal is `exp_intensity` and the expected peak above background is `exp_peak`. The Cramér–Rao localization bounds `exp_crlb_x_px` and `exp_crlb_y_px` are in pixels. `exp_scored` tells you which exposures have both bounds at or below `benchmark.scored_crlb_max_px` in the run setup.

### Tracks and derived quantities

`baseline` is a separate reference tracker covering all 600 sweeps. `ours` and `lab` contain the final comparison over 599 sweeps. We joined track pieces before shortening our tracks to the comparison window. In the lab rerun we used a search range of 29 in the lab tracker’s coordinate units, kept up to 15 detections per volume, used depth thresholds of 14 and 5, removed tracks shorter than five sweeps and applied the same joining rule. The file `lab/joined.csv` contains the resulting pixel coordinates in the [CSV format](#example-input-rows).

- `baseline/spots.npz` lists detections by raw `frame`. The time is `t_s` in seconds. The centre is `x_px`, `y_px`. The integrated signal is `brightness`, the peak count is `peak`, the radius in pixels is `size_px` and `saturated` flags clipping.
- In each method folder, `positions.npz` gives `sweep`, `t_s`, `x_px`, `y_px`, depth `z_sl` in forward slices, `brightness` and the number of lit slices `n_slices`. The converter puts zero there when the count is unavailable. In `tracks.npz`, `frame` is the sweep index and `track_id` identifies the track. The other fields are `t_s`, `x_px`, `y_px`, `z_sl` and `brightness`. `case_baseline_tracks.npz` and `baseline/tracks.npz` hold the same tracks with paths relative to their respective locations.
- Each `kinematics.npz` gives times `t_s`, track identifiers `track_ids`, a usable-sample mask `valid` and the fitted position `x`, velocity `v` and acceleration `a` in metres, m/s and m/s².
- `baseline/forces.npz` uses the same `t_s`, `track_ids` and `valid` convention. It includes inferred `size_class` and `mass_kg`. In run 1006, the original baseline fit was underdetermined. Its `fit_json` reports `unavailable`, so this file contains no fitted force or curve arrays. The simulated forces in `traj.npz` and `case_truth.npz` are still present. In the other seven runs, the file also contains the fitted effective forces `f_total`, `f_drag`, `f_pair`, `f_trap` and unexplained `f_residual` in newtons. The pair curve gives distance `pair_r_m`, force `pair_f_n` and standard error `pair_se_n`. The corresponding remainder values are `rem_r_m`, `rem_f_n` and `rem_se_n`. The string `fit_json` describes the model, units and fit.
- `baseline/class_assignment.json` records inferred size classes and their supporting measurements. `baseline/chain_summary.json` lists the processing stages and output files relative to the package root.

## Code and limitations

The [tool](../code/README.md) was exported from `9d14749a`, with the link score of `7fc1dfef` and the linking corrections of `44633594`. The saved tracks `ours` and those in [final_scoring](final_scoring/README.md) were made by the tracker at `6318fca4`, which has the same tracking code, with the [settings of Proposed](../code/setups/proposed/run_1001.tracker.toml); the commands of this repository cut them to the shared sweeps and derived the kinematics. Run 1001 from its frames with this export and the two reference files gives the same arrays. The tracker settings in each `case/` folder are not those of Proposed.

The file `code/setups/15p_fit_spiff_cdf.npz` supplies the baseline correction for bias within a pixel or slice. The arrays `spots_x` and `spots_y` give cumulative distributions for individual spots. The arrays `x`, `y` and `z` give them for the reconstructed positions.

The two reference files that belong in `code/src/tempest_track/_vendor/` come from [annacgilbert/TEMPEST-model-bake-off](https://github.com/annacgilbert/TEMPEST-model-bake-off/tree/57b38bceb0d33aee47b8670bbcc7b4ac0f76aadd) at `57b38bceb0d33aee47b8670bbcc7b4ac0f76aadd`, under `burton-sprint/src/burton_sprint/synth_images.py` (included here) and `burton-sprint/mdtrack/mdtrack.py` (not included here).

This folder contains the eight simulated practice runs and, in [final_scoring](final_scoring/README.md), the tracks of Proposed on the 20 unseen runs. The lab's software, the raw recordings and the remaining simulations are not included.

A separate realism check compared the baseline tracker’s depth estimates on real camera sweeps 4800–9599 with those on simulated runs 1009–1024. The largest bin difference was 0.10375 for the histogram of the fractional part of depth within a slice (limit 0.10) and 0.25049 for the histogram of depth across the full scan (limit 0.15). These compare real and simulated recordings. In the earlier screen a reviewer picked the real image in six of eight pairs. The later blind test used 268 pairs. The eight practice runs alone do not reproduce these separate checks.

## Example input rows

| Column | Units and origin |
|---|---|
| First column | Row index, under an empty heading. |
| `frame`, `particle` | Zero-based sweep and stable particle ID. |
| `x`, `y` | Pixels from the centre of the top-left pixel, right and down. |
| `z` | Slices from the first included forward image, on the original frame grid. |
| `mass` | Integrated brightness in the tracker’s units. |

The first two observations in [the lab trial file](run_1001/lab/joined.csv) use a leading row index.

```csv
,frame,particle,x,y,z,mass
0,0,0,132.4601069757076,167.35112547359037,10.42901716068642,881.0
1,0,1,184.2536215734344,141.23439937597504,5.543403164698026,982.0
```

| Argument | Meaning in the eight supplied lab examples |
|---|---|
| `--fps 20` | Each sweep has 20 raw frames. |
| `--begin 2` | The first image in the lab volume is raw frame 2 of each sweep. |
| `--first-forward 1` | The scan starts at raw frame 1 after the flyback. |
| `0 598` | These inclusive sweep indices cover the common window. The lab output skips the last sweep. |

## Terms

- A sweep is one pass of the scanning sheet. A slice is one camera image within the sweep.
- A break is a reference link that the reconstruction misses. The real-video table separately identifies links whose endpoints cannot be matched.
- A swap connects observations of different particles.
- Joining connects track fragments to form a longer trajectory.
- Held-out R² measures how well the force model predicts its own targets on time blocks left out of training.
