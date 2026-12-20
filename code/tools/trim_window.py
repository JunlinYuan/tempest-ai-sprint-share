"""Keep only the rows of a tracks.npz or positions.npz inside a sweep window, in place (metadata unchanged).
Used to score the old baseline and ours on the sweeps the lab pipeline returns (it drops the last sweep), so every
column of the rendered-clip tables covers the same sweeps.
Run with uv run trim_window.py <tracks|positions> <file.npz> <first sweep> <last sweep>
Prints the rows kept and dropped.
"""
import json, sys
from pathlib import Path

import numpy as np

from tempest_track import contracts as C

kind, path, first, last = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
key = {"tracks": "frame", "positions": "sweep"}[kind]   # both are sweep indices
C.validate_format(kind, path)
with np.load(path, allow_pickle=False) as d:
    arr = {k: d[k] for k in d.files}
keep = (arr[key] >= first) & (arr[key] <= last)
out = {k: (v if k == "meta_json" else v[keep]) for k, v in arr.items()}
np.savez(path, **out)
C.validate_format(kind, path)
print(json.dumps({"file": str(path), "window": [first, last], "kept": int(keep.sum()), "dropped": int((~keep).sum())}))
