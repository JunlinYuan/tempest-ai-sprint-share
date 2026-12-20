"""Join adapter of the lab force check (part 2A): one fixed rule that turns any tracker's track pieces into the
N-identity set the lab's program needs. Part of the measure, not of any tracker; the same rule for every output.

Rule:
 (a) Refuse ("not scorable", with the reason): a doubled (sweep, piece) row (stops at once); more than N pieces alive in one sweep
     (a piece is alive from its first to its last sweep); after joining, more or fewer than N identities, or an
     identity that starts after the clip's declared first sweep (the lab's code would hold NaN there). A refused set (other than for
     doubles) is still joined, for its report only: the joins the rule would make; no joined CSV is written.
 (b) Join in time order. At each sweep s where pieces start (s after the first sweep), the open ends are the
     identities whose last piece ended at e < s, with gap g = s - e - 1 <= MAX_GAP and distance
     |end position - start position| (3D, mm) <= MAX_DIST. Starts and open ends are matched by minimum total
     distance (Hungarian assignment, the largest number of joins first). A start with no open end within the
     limits begins a new identity (and so makes the set not scorable when it exceeds N or starts late).
     No velocity model; no knob but MAX_GAP and MAX_DIST:
       MAX_GAP = 16 sweeps: the lab's weak-form window spans 16 sweep intervals (0.08 s); a longer gap would leave
                 a whole window resting on positions the lab's code interpolates.
       MAX_DIST = 1.0 mm: the run's typical nearest-neighbour spacing (setups/15p.toml particles.typical_spacing_mm
                 = 1.011 mm); a farther end is as close to a neighbour's place as to its own.
 (c) Invent no position: missing sweeps stay missing; the lab's preprocessing handles them as it stands
     (linear interpolation inside an identity, last position held after an identity that ends early).
 (d) Report: pieces in, joins by gap length, positions missing over the declared sweeps (inside pieces, at joins,
     before late starts, after early ends), and,
     when the lab's tracks of the same sweeps are given, the share of joins that agree with the lab's identities
     (diagnostic only: the lab's tracks never choose a join). A join agrees when the nearest lab particle to the
     end position (at the end sweep) is the nearest lab particle to the start position (at the start sweep).

Input and output: CSV in the lab's layout (index, frame, particle, x, y, z, mass; mm; frame = sweep from 0).
Exit 0 and the joined CSV when scorable; exit 3 and a report with "scorable": false otherwise.
"""
import argparse, json, sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MAX_GAP = 16      # sweeps (reason above)
MAX_DIST = 1.0    # mm (reason above)


def join(df, n, first, last, max_gap=MAX_GAP, max_dist=MAX_DIST):
    """df: frame, particle (piece id), x, y, z[, mass]; first, last: the evaluation clip's declared first and last
    sweep (never inferred from the rows, so sweeps with no observation at the clip's ends are counted and gated).
    Returns (joined df or None, report dict)."""
    rep = {"rule": {"n_identities": n, "max_gap_sweeps": max_gap, "max_dist_mm": max_dist},
           "clip_sweeps": [int(first), int(last)], "rows_in": int(len(df)), "pieces_in": int(df.particle.nunique())}
    f0, f1 = int(first), int(last)
    outside = int(((df.frame < f0) | (df.frame > f1)).sum())
    if outside:
        return None, {**rep, "scorable": False, "reason": f"{outside} rows outside the declared sweeps {f0}..{f1}"}
    dup = int(df.duplicated(["frame", "particle"]).sum())
    if dup:
        return None, {**rep, "scorable": False, "reason": f"{dup} doubled (sweep, piece) rows"}
    df = df.sort_values(["particle", "frame"])
    g = df.groupby("particle")
    span = g.frame.agg(["min", "max", "count"])
    alive = np.zeros(f1 - f0 + 1, int)
    for a, b in zip(span["min"], span["max"]):
        alive[a - f0:b - f0 + 1] += 1
    rep["max_pieces_alive"] = int(alive.max())
    rep["sweeps_by_pieces_alive"] = {str(k): int(v) for k, v in zip(*np.unique(alive, return_counts=True))}
    why = []  # refusal reasons; joining still runs, so a refused set also reports the joins the rule would make
    if alive.max() > n:
        s = int(np.argmax(alive > n)) + f0
        why.append(f"{int((alive > n).sum())} sweeps with more than {n} pieces alive (first: sweep {s}, {int(alive.max())} at most)")
    first = g.head(1).set_index("particle")[["frame", "x", "y", "z"]]
    last = g.tail(1).set_index("particle")[["frame", "x", "y", "z"]]
    ident, chain, joins = {}, [], []          # piece -> identity; identity -> list of pieces
    for p in span.index[span["min"] == f0]:
        ident[p] = len(chain); chain.append([p])
    for s in sorted(set(span["min"]) - {f0}):
        starts = list(span.index[span["min"] == s])
        ends = [k for k, c in enumerate(chain) if span.at[c[-1], "max"] < s]  # open ends: identities ended before s
        cost = np.full((len(starts), len(ends)), np.inf)
        for i, p in enumerate(starts):
            for j, k in enumerate(ends):
                e = span.at[chain[k][-1], "max"]
                d = float(np.linalg.norm(first.loc[p, ["x", "y", "z"]].values - last.loc[chain[k][-1], ["x", "y", "z"]].values))
                if s - e - 1 <= max_gap and d <= max_dist:
                    cost[i, j] = d
        matched = set()
        if ends:
            big = 1e6  # infeasible pairs: assignment maximises the number of feasible joins, then minimises distance
            r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
            for i, j in zip(r, c):
                if np.isfinite(cost[i, j]):
                    k = ends[j]; e = int(span.at[chain[k][-1], "max"])
                    joins.append({"from_piece": int(chain[k][-1]), "to_piece": int(starts[i]), "end_sweep": e,
                                  "start_sweep": int(s), "gap_sweeps": int(s - e - 1), "dist_mm": round(float(cost[i, j]), 4)})
                    chain[k].append(starts[i]); ident[starts[i]] = k; matched.add(i)
        for i, p in enumerate(starts):
            if i not in matched:
                ident[p] = len(chain); chain.append([p])
    starts_late = [k for k, c in enumerate(chain) if span.at[c[0], "min"] > f0]
    ends_early = {k: int(f1 - span.at[c[-1], "max"]) for k, c in enumerate(chain) if span.at[c[-1], "max"] < f1}
    before_late = int(sum(span.at[chain[k][0], "min"] - f0 for k in starts_late))
    rep.update({"identities": len(chain), "joins": len(joins),
                "joins_by_gap_sweeps": {str(k): int(v) for k, v in pd.Series([j["gap_sweeps"] for j in joins], dtype=int).value_counts().sort_index().items()},
                "join_dist_mm": {"median": float(np.median([j["dist_mm"] for j in joins])) if joins else None,
                                 "max": float(max([j["dist_mm"] for j in joins])) if joins else None},
                "missing_inside_pieces": int((span["max"] - span["min"] + 1 - span["count"]).sum()),
                "missing_at_joins": int(sum(j["gap_sweeps"] for j in joins)),
                "missing_before_late_starts": before_late,
                "missing_after_early_ends": int(sum(ends_early.values())),
                "identities_ending_early": len(ends_early), "identities_starting_late": len(starts_late),
                "join_list": joins})
    rep["positions_missing"] = (rep["missing_inside_pieces"] + rep["missing_at_joins"] + rep["missing_before_late_starts"]
                                + rep["missing_after_early_ends"])
    if len(chain) != n:
        why.append(f"{len(chain)} identities after joining, not {n}")
    if starts_late:
        why.append(f"{len(starts_late)} identities start after the first sweep (the lab's code holds NaN there)")
    if why:
        return None, {**rep, "scorable": False, "reason": "; ".join(why)}
    out = df.assign(particle=df.particle.map(ident)).sort_values(["frame", "particle"]).reset_index(drop=True)
    return out, {**rep, "scorable": True, "rows_out": int(len(out))}


def agreement(joins, pieces, lab):
    """Share of joins whose end and start map to the same lab particle (nearest in 3D at that sweep)."""
    P = pieces.set_index(["particle", "frame"])[["x", "y", "z"]]
    L = {f: grp for f, grp in lab.groupby("frame")}
    def nearest(f, xyz):
        grp = L[f]; d = np.linalg.norm(grp[["x", "y", "z"]].values - xyz, axis=1)
        return int(grp.particle.values[np.argmin(d)]), float(d.min())
    ok, worst = [], 0.0
    for j in joins:
        a, da = nearest(j["end_sweep"], P.loc[(j["from_piece"], j["end_sweep"])].values)
        b, db = nearest(j["start_sweep"], P.loc[(j["to_piece"], j["start_sweep"])].values)
        ok.append(a == b); worst = max(worst, da, db)
    return {"joins_checked": len(ok), "joins_agreeing_with_lab": int(sum(ok)),
            "share_agreeing": (sum(ok) / len(ok)) if ok else None, "max_distance_to_nearest_lab_mm": round(worst, 4),
            "label": "diagnostic; lab's tracks = public PNAS version, unconfirmed; not used to choose joins"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pieces"); ap.add_argument("out_csv"); ap.add_argument("out_json")
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--lab")
    ap.add_argument("--first-sweep", type=int, required=True); ap.add_argument("--last-sweep", type=int, required=True)
    a = ap.parse_args()
    pieces = pd.read_csv(a.pieces, index_col=0)
    out, rep = join(pieces, a.n, a.first_sweep, a.last_sweep)
    if a.lab and rep.get("join_list") is not None:
        rep["lab_agreement"] = agreement(rep["join_list"], pieces, pd.read_csv(a.lab, index_col=0))
    rep["input"] = a.pieces
    if out is not None:
        out.to_csv(a.out_csv)
    json.dump(rep, open(a.out_json, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "join_list"}, indent=1))
    sys.exit(0 if rep["scorable"] else 3)
