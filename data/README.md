# Simulated recordings

- [Run 1001](run_1001/case/manifest.json) is the run of the [worked score](../README.md#check-our-tracks).
- Each of `run_1001` through `run_1008` contains the packed frames and settings under `case/`, plus the trajectory, true positions and tracking outputs.
- The folders `ours`, `lab` and `baseline` contain the tracks of Proposed, our automatic run of the original lab pipeline and the reference tracker, respectively.
- [final_scoring](final_scoring/README.md) contains the tracks of Proposed on the 20 unseen runs and its force inputs. [SHA256SUMS](SHA256SUMS) covers these files and the `ours` folders. `shasum -a 256 -c SHA256SUMS` in this folder checks them.
- The [individual values](results/per_run.json) give ten measures for each practice run.
- [File formats and methods](DETAILS.md) covers array definitions, coordinate conventions and what the scores measure.
