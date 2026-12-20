"""The fixed joining rule's joins applied to a tracks.npz, for the scorer: the joins that
join_adapter.py chose on the same pieces (tracks_to_csv.py of this file; particle = track_id),
whether or not the rule calls the set scorable. Every joined chain of pieces takes the id of its first piece; rows,
positions and meta are otherwise unchanged.
Run with uv run join_tracks.py <tracks.npz> <join_report.json> <out dir>
Writes <out dir>/tracks.npz and prints the joins applied, identities and whether the rule called the set scorable.
"""
import json, sys
from pathlib import Path

import numpy as np

src, rep, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
with np.load(src, allow_pickle=False) as z:
    t = {k: z[k] for k in z.files}
prev = {int(j["to_piece"]): int(j["from_piece"]) for j in rep.get("join_list", [])}
root = {}
for p in np.unique(t["track_id"]).tolist():
    r = p
    while r in prev:
        r = prev[r]
    root[p] = r
t["track_id"] = np.array([root[int(p)] for p in t["track_id"]], dtype=t["track_id"].dtype)
o = np.lexsort((t["frame"], t["track_id"]))
dup = int(np.sum((t["track_id"][o][1:] == t["track_id"][o][:-1]) & (t["frame"][o][1:] == t["frame"][o][:-1])))
assert dup == 0, f"{dup} doubled (sweep, identity) rows after joining"
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "tracks.npz", **t)
print(json.dumps({"joins_applied": len(prev), "identities": int(np.unique(t["track_id"]).size),
                  "scorable_by_rule": rep.get("scorable"), "reason": rep.get("reason")}))
