# Tracks of Proposed on the 20 unseen runs

These files hold the tracks behind the column **Proposed** of the final scoring. The tracker is the one in [code](../../code/README.md), with the [settings of Proposed](../../code/setups/proposed/run_1001.tracker.toml), fitted on practice run 1001 apart from those of the linking corrections, and the second search for missed sweeps and the linking corrections on.

| Here | Contents |
|---|---|
| `run_1801` to `run_1816`, `run_2801` to `run_2804` | `positions.npz`, `tracks.npz` and `kinematics.npz` of each run, after the common joining step, on the sweeps that all trackers cover: 0 to 598 in the short runs and 0 to 1974 in the long runs. The [file formats](../DETAILS.md#tracks-and-derived-quantities) are those of the practice runs. |
| `force/sim_<run>_proposed_0.75Pa15p.csv` | The input of the paper’s force program for each long run, positions in millimetres. |
| `force/fold_scores.json` | The 80 held-out scores: 4 runs, 10 time blocks, 2 fits per block. |

In `data/`, `shasum -a 256 -c SHA256SUMS` checks the files against the [list of checksums](../SHA256SUMS).

## Score the tracks

The frames, the settings and the true positions of these runs are not included in this repository. The commands below expect them as one ZIP per run, `simulations/final_scoring/seed_<run>.zip` under the folder that `HANDOFF_DATA` names, and run in `code/` after the [setup](../../README.md#setup), with the two reference files that the README names in place.

```sh
run=1801
work=$(mktemp -d) &&
unzip -q "${HANDOFF_DATA:?Set HANDOFF_DATA first}/simulations/final_scoring/seed_$run.zip" -d "$work" &&
uv run --frozen --no-dev -m tempest_track score --test --setup "$work/case/setup.toml" --input ../data/final_scoring/run_$run --truth "$work/case_truth.npz" --out "$work/score.json"
```

The score exits with status 1 on every run except 1816, where it exits with 0. `stage_results` in `$work/score_diagnostics.json` holds the scores.

## Score the effective forces

Each input covers one stretch with all 15 particles in view. Its frame numbers start at zero at the first sweep of the stretch.

| Run | Sweeps | Held-out R², mean over the 10 time blocks |
|---|---|---:|
| 2801 | 0 to 195 | 0.8324 |
| 2802 | 933 to 1974 | 0.8581 |
| 2803 | 938 to 1657 | 0.8828 |
| 2804 | 1206 to 1974 | 0.8683 |

The lab's public [force program](https://github.com/wyu54/many-body-force-infer/blob/b067cca3bcd02ae40314b498a0c7c5f397447a4a/ForceInfer.py) reads each of these CSV files under its own file name, because it reads the name to select its processing.
