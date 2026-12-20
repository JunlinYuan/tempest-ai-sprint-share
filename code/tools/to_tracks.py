"""Our adapter, second half: the lab pipeline's CSV (index, frame, particle, x, y, z, mass; x, y px; z slice inside the
lab's volume; frame = volume) -> our tracks.npz, so our kinematics, forces and scorer read
it as they read any tracker's tracks. Every row is kept; nothing is dropped or repaired. Writes <out dir>/tracks.npz and
<out dir>/positions.npz: the same rows without identities (the lab's final positions: located, cleaned, SPIFF-corrected),
n_slices = 0 (the lab's code records no lit-slice count; the scorer only checks the field exists).

  frame (sweep)   = the lab's volume index (volume t starts at raw frame t * fps + begin: the lab's CineToND)
  z_sl            = begin + z - first_forward   (forward slices are contiguous and ascending in these runs: "up" sawtooth)
  t_s             = the camera time of the raw frame begin + z inside the sweep (linear between frames)
  x_px, y_px      = as located (the lab's TrackPy and the camera share the pixel grid)
  brightness      = the lab's mass (sum of raw 8-bit codes; not our linear counts)
  meta            = the meta of a template tracks.npz of the same frames (geometry), method "lab_pipeline"
Run with uv run to_tracks.py <lab.csv> <template tracks.npz> <manifest.json> <out dir>
    [--fps 20 --begin 2 --first-forward 1]
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("template"); ap.add_argument("manifest"); ap.add_argument("out_dir")
ap.add_argument("--fps", type=int, default=20); ap.add_argument("--begin", type=int, default=2)
ap.add_argument("--first-forward", type=int, default=1)
a = ap.parse_args()
d = pd.read_csv(a.csv, index_col=0)
m = json.load(open(a.manifest)); tm = m["timing"]; n = int(m["n_frames"])
if tm.get("frame_times_npy"):
    times = np.load(Path(a.manifest).parent / tm["frame_times_npy"]).astype(float)
else:
    times = float(tm["t0_s"]) + float(tm["dt_s"]) * np.arange(n)
assert len(times) == n
raw_idx = d.frame.to_numpy() * a.fps + a.begin + d.z.to_numpy()
meta = json.loads(str(np.load(a.template)["meta_json"])); meta["method"] = "lab_pipeline"
col = dict(t_s=np.interp(raw_idx, np.arange(n), times), x_px=d.x.to_numpy(float), y_px=d.y.to_numpy(float),
           z_sl=(a.begin + d.z.to_numpy(float) - a.first_forward), brightness=d.mass.to_numpy(float))
mj = np.array(json.dumps(meta)); sw = d.frame.to_numpy(np.int64)
np.savez(f"{a.out_dir}/tracks.npz", meta_json=mj, frame=sw, track_id=d.particle.to_numpy(np.int64), **col)
pm = np.array(json.dumps({k: v for k, v in meta.items() if k != "setup_sha256"}))  # not a positions-meta field
np.savez(f"{a.out_dir}/positions.npz", meta_json=pm, sweep=sw, n_slices=np.zeros(len(d), np.int64), **col)
print(json.dumps({"rows": len(d), "tracks": int(d.particle.nunique()), "sweeps": [int(d.frame.min()), int(d.frame.max())],
                  "z_sl": [float(a.begin + d.z.min() - a.first_forward), float(a.begin + d.z.max() - a.first_forward)]}))
