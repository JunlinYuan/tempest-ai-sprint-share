"""Convert a tracker's tracks.npz to the lab's CSV layout, as a set
of track pieces for join_adapter.py. Every row is kept as the tracker wrote it: nothing dropped, filtered or repaired.
Positions: contracts item 2 with the file's own origin, axis signs, pixel scale and slice spacing, in mm;
frame = the file's sweep index (the clip's, from 0); particle = track_id; mass = brightness.
Run with uv run tracks_to_csv.py <tracks.npz> <out.csv>
"""
import json, sys
import numpy as np
import pandas as pd

t = np.load(sys.argv[1]); m = json.loads(str(t["meta_json"]))
o, sg, px, dz = m["origin_m"], m["axis_signs"], m["pixel_scale_m"], m["slice_spacing_m"]
pxx, pxy = (px, px) if np.isscalar(px) else px
b = pd.DataFrame({"frame": t["frame"], "particle": t["track_id"],
                  "x": 1e3 * (o[0] + sg[0] * (t["x_px"] + 0.5) * pxx), "y": 1e3 * (o[1] + sg[1] * (t["y_px"] + 0.5) * pxy),
                  "z": 1e3 * (o[2] + sg[2] * (t["z_sl"] + 0.5) * dz), "mass": t["brightness"]})
b.to_csv(sys.argv[2])
print(json.dumps({"input": sys.argv[1], "method": m["method"], "rows": len(b), "pieces": int(b.particle.nunique()),
                  "rows_with_track_id_minus1": int((b.particle < 0).sum()), "frames": [int(b.frame.min()), int(b.frame.max())]}))
