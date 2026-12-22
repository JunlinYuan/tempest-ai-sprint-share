# Particle tracking for the TEMPEST Burton sprint

**Proposed** is the particle tracker we built for the [TEMPEST Burton sprint](https://github.com/annacgilbert/TEMPEST-model-bake-off/blob/main/burton-sprint/README.md). The example scores the saved tracks of Proposed on one of the eight simulated practice recordings.

Two files written by colleagues come from [annacgilbert/TEMPEST-model-bake-off](https://github.com/annacgilbert/TEMPEST-model-bake-off/tree/57b38bceb0d33aee47b8670bbcc7b4ac0f76aadd) at commit `57b38bceb0d33aee47b8670bbcc7b4ac0f76aadd`. `synth_images.py` is Anna Gilbert's renderer, included with her permission as `code/src/tempest_track/_vendor/synth_images.py`: an unchanged copy of `burton-sprint/src/burton_sprint/synth_images.py`. `mdtrack.py` is not included: it is `burton-sprint/mdtrack/mdtrack.py` in that repository. Copy it into `code/src/tempest_track/_vendor/`. The simulator is built on it, and the tracker and scorer call it, so without it the `tempest_track` command does not start, not even with `--help`, and `tools/seed_sweep.py` and `tools/collect_seed_sweep.py` do not run. The tests `test_score_metrics.py` and `test_seed_sweep.py` do not load, and four tests in `test_camera_response.py`, `test_depth.py` and `test_link.py` fail. The setup, the frame reading below and the tools `to_tracks.py`, `trim_window.py`, `tracks_to_csv.py`, `join_tracks.py` and `join_adapter.py` do not need it. Some of our files contain short passages adapted from these two files of [annacgilbert/TEMPEST-model-bake-off](https://github.com/annacgilbert/TEMPEST-model-bake-off/tree/57b38bceb0d33aee47b8670bbcc7b4ac0f76aadd) at `57b38bce`. The steps that cut a pixel window around a spot and integrate a Gaussian over each pixel in `code/src/tempest_track/_render_parallel.py` and `code/src/tempest_track/render.py`, and the same integral in `code/tests/test_camera_response.py`, follow `synth_images.py`; the steps that sum the pair forces over all particle pairs in `code/src/tempest_track/simulate.py` follow `mdtrack.py`.

## What this repository holds

- [code](code/README.md): the tracker, simulator, renderer and scorer, the setup and tracker settings, conversion tools and tests.
- [data](data/README.md): eight simulated practice recordings of 15 particles with their frames, settings and true positions, and the tracks of Proposed, of our run of the lab's original tracking pipeline and of a reference tracker; the tracks, force inputs and force scores of Proposed on 20 further simulated runs.
- [docs](docs/manual.md): the development manual of the commands and settings, and the [file formats](docs/contracts.md); some of their recipes name files and commands of the development tree that are not included, and the runnable commands are below and in the [workflow](code/WORKFLOW.md).
- `real_video/15p/published/0.75Pa15p_cleared.csv`: the lab's published tracks of the real 15-particle recording, an unchanged copy of the file in the public repository of the PNAS 2025 paper ([wyu54/many-body-force-infer](https://github.com/wyu54/many-body-force-infer/blob/b067cca3bcd02ae40314b498a0c7c5f397447a4a/0.75Pa15p_cleared.csv)).

## What is not included, and why

- The lab's camera recordings and run sheets, its tracking code and notebooks, and every track, force or image made from the real recordings, other than the published tracks above: they are the lab's unpublished material.
- The lab's own tracks and the results of the lab's corrected tracking code: they are the lab's work.
- The frames and true positions of the 20 further simulated runs and of the other simulated sets: they were kept outside Git, in a private folder that also holds the lab's recordings.
- `mdtrack.py`, described above: it is our colleague's work.
- The sprint's internal records (plans, briefs, decisions, reviews, reports and slides): they were written for the team.

## Setup
The checkout takes about 620 MB. The commands below need a clone of this repository, or its extracted ZIP, with each `frames.zip` left packed, `uv` installed and, for every `tempest_track` command, `mdtrack.py` in `code/src/tempest_track/_vendor/`. They start in this folder.
```sh
cd code
uv sync --frozen --no-dev
```
The remaining commands run in `code`. A setup that fails can be repeated in a clean shell after `unset PYTHONPATH PYTHONHOME`, with `uv sync --frozen --no-dev` there.

## Check our tracks
With `mdtrack.py` in place, the practice score exits with status 1. `check.json` records `passed: false`. In `check_diagnostics.json`, `stage_results` gives about 0.030655 slices of depth error, 0 breaks and 0 swaps.
```sh
uv run --frozen --no-dev -m tempest_track score --test --setup ../data/run_1001/case/setup.toml --input ../data/run_1001/ours --truth ../data/run_1001/case_truth.npz --out check.json
```

## Read the frames (optional)
```sh
uv run --frozen --no-dev python - <<'PY'
import io, zipfile, numpy as np
frames = []
with zipfile.ZipFile("../data/run_1001/case/frames.zip") as z:
    for name in sorted(z.namelist()):
        frames.append(np.load(io.BytesIO(z.read(name)))["img"])
video = np.concatenate(frames)   # (12000, 224, 288), uint8, in recording order
print(video.shape, video.dtype)
PY
```

## Score your own tracks
The tracks go in `../data/run_1001/mine.csv` with header `,frame,particle,x,y,z,mass`: the leading row index, zero-based sweep, particle ID, full-image pixel coordinates, depth in slices and integrated brightness. In a clean checkout, `cp ../data/run_1001/lab/joined.csv ../data/run_1001/mine.csv` puts the sample there.
`z` is 0 at the first included forward image and increases by one per raw frame. Fractional slices are allowed. Reversed, resampled or skipped slices are given on that original grid. `--begin` is the first image’s zero-based raw frame index within the sweep.
```sh
out=$(mktemp -d ../data/run_1001/mine.XXXXXX) &&
uv run --frozen --no-dev tools/to_tracks.py ../data/run_1001/mine.csv ../data/run_1001/baseline/tracks.npz ../data/run_1001/case/manifest.json "$out" --fps 20 --begin 2 --first-forward 1 &&
uv run --frozen --no-dev tools/trim_window.py tracks "$out"/tracks.npz 0 598 &&
uv run --frozen --no-dev tools/trim_window.py positions "$out"/positions.npz 0 598 &&
uv run --frozen --no-dev -m tempest_track track --only kinematics --setup ../data/run_1001/case/setup.toml --input "$out"/tracks.npz --out "$out" &&
uv run --frozen --no-dev -m tempest_track score --test --setup ../data/run_1001/case/setup.toml --input "$out" --truth ../data/run_1001/case_truth.npz --out "$out/mine_1001.json"
```
The lab trial also returns exit 1 and writes `$out/mine_1001_diagnostics.json`. The supplied lab CSV comes from our run of the original lab pipeline (predictor order as in the lab’s code, z diameter 3) and gives 0.127708 slices, 6 breaks and 5 swaps. The lab's code is not included here. The same flags and window serve all eight examples, with `1001` replaced throughout.

The [data details](data/DETAILS.md) give the [CSV field table](data/DETAILS.md#example-input-rows), and the [workflow](code/WORKFLOW.md#run-proposed) runs Proposed from the frames.
