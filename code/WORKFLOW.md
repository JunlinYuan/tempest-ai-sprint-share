# Tracking from frames

## Run Proposed

The commands run in `code/` after the [setup](../README.md#setup), with `mdtrack.py`, the reference file that the README names, in place. This practice check uses the [fitted setup](setups/proposed/run_1001.toml) and [tracker settings](setups/proposed/run_1001.tracker.toml). We fitted the camera response and light-sheet profile from run 1001 and calibrated linking on its first-pass tracks. The tracker settings also switch on the second search for missed sweeps (`link.second_search_odds = 20`) and the four linking corrections (the five `[link]` entries `join_cut_tracks`, `refit_odds`, `motion_exchange_odds`, `edge_drop_probability` and `correction_scales`). These files carry the fitted values, so the example runs without another fit. The scoring reference uses the original geometry.

```sh
case_dir=../data/run_1001/case
cfg=setups/proposed/run_1001.toml
work=$(mktemp -d) &&
uv run --frozen --no-dev -m tempest_track track --method tool --workers 2 --setup "$cfg" --input "$case_dir/manifest.json" --out "$work/full" &&
uv run --frozen --no-dev tools/tracks_to_csv.py "$work/full/tracks.npz" "$work/pieces.csv" &&
(uv run --frozen --no-dev tools/join_adapter.py "$work/pieces.csv" "$work/joined.csv" "$work/join.json" --n 15 --first-sweep 0 --last-sweep 599 || test "$?" = 3) &&
uv run --frozen --no-dev tools/join_tracks.py "$work/full/tracks.npz" "$work/join.json" "$work/common" &&
cp "$work/full/positions.npz" "$work/common/" &&
uv run --frozen --no-dev tools/trim_window.py tracks "$work/common/tracks.npz" 0 598 &&
uv run --frozen --no-dev tools/trim_window.py positions "$work/common/positions.npz" 0 598 &&
uv run --frozen --no-dev -m tempest_track track --only kinematics --setup "$cfg" --input "$work/common/tracks.npz" --out "$work/common" &&
uv run --frozen --no-dev -m tempest_track score --test --setup "$case_dir/setup.toml" --input "$work/common" --truth ../data/run_1001/case_truth.npz --out "$work/score.json"
```

For run 1001, the join reports 16 identities and exits 3. A late start prevents a force input, but the simulation scorer can still measure track errors. The commands accept that join status and continue through the shared window. The score exits 1. `$work/score_diagnostics.json` gives depth RMS 0.030655 slices, 0 breaks, 0 swaps and 16 tracks. These are practice results, and they equal the scores of the saved tracks in `../data/run_1001/ours`. The scores on the 20 further runs use separate runs.

`uv run --frozen --no-dev -m tempest_track calibrate --help` lists the other calibrations. The calibration sequence fits the camera response with `--camera-response`, then the light sheet with `--depth-model`. On a working copy of the first-pass setup, `uv run --frozen --no-dev -m tempest_track calibrate --setup setup.toml --link-scales-from first/tracks.npz --corrections-from setups/proposed/run_1001.tracker.toml` writes the linking options to `setup.tracker.toml`. For a setup with depth and the final-track step it also switches on the second search and copies the five entries of the linking corrections from the file that `--corrections-from` names. These were measured on the simulated 15-particle set only. Without `--corrections-from` the five are written empty and the corrections stay off. The real-video settings, not included here, leave the second search and the corrections off.

## Regression checks

The 32 tests in the depth, linking and kinematics modules passed. Two of them cover the second search and five the linking corrections. The other four modules cover camera response, score metrics, score statistics and seed sweeps. `uv run --frozen -m pytest tests` runs all seven modules; they passed too. Without `mdtrack.py` the score metrics and seed sweep modules do not load, and four tests in the camera response, depth and linking modules fail.

```sh
uv sync --frozen
uv run --frozen -m pytest tests/test_depth.py tests/test_link.py tests/test_kinematics.py
```
