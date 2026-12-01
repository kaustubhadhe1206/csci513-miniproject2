#!/usr/bin/env python
"""Per-episode margins, same columns as Linxuan's margins_all_runs.csv, so runs can be compared.

usage:
    python tools/margins.py --runs runs/x/run1 runs/x/run2 --out margins.csv

columns (limits from the requirements in brackets):
    min_distance_m                   closest center distance to the lead (>= 4 m)
    min_speed_before_lead_stops_mps  lowest ego speed after 3 s, before the lead first stops
                                     (> 0.1 m/s), inf if the lead is already stopped at 3 s
    far_wait_s                       longest time FOLLOWING while the lead is > 40 m away (< 2 s)
    cruise_wait_s                    longest time CRUISING outside 20 +- 2 m/s (< 6 s)
    mode_changes                     number of mode switches
    lead_left_lane_at                first time the distance becomes inf (lead out of lane), or -
"""

import argparse
import csv
import glob
from pathlib import Path

import numpy as np

DT = 0.1


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best * DT


def episode_margins(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["time_elapsed"]) for r in rows])
    v = np.array([float(r["ego_velocity"]) for r in rows])
    vdes = np.array([float(r["desired_speed"]) for r in rows])
    d = np.array([float(r["distance_to_lead"]) for r in rows])
    vl = np.array([float(r["lead_speed"]) for r in rows])
    mode = np.array([float(r["mode"]) for r in rows])

    finite = d[np.isfinite(d)]
    # from t = 3 s until the lead first stops
    start = int(np.searchsorted(t, 3.0 - 1e-9))
    stops = np.flatnonzero(vl[start:] <= 0.1)
    end = start + stops[0] if len(stops) else len(t)
    min_speed = float(v[start:end].min()) if end > start else float("inf")

    left = [i for i in range(1, len(d)) if np.isinf(d[i]) and np.isfinite(d[i - 1])]
    return {
        "min_distance_m": round(float(finite.min()), 1) if len(finite) else float("inf"),
        "min_speed_before_lead_stops_mps": round(min_speed, 2),
        "far_wait_s": round(longest_run((d > 40) & (mode > 0.5)), 1),
        "cruise_wait_s": round(longest_run((mode < 0.5) & (np.abs(v - vdes) >= 2)), 1),
        "mode_changes": int(np.sum(np.diff(mode) != 0)),
        "lead_left_lane_at": f"{t[left[0]]:.1f}s" if left else "-",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        for log in sorted(glob.glob(str(run / "logs" / "episode-*.csv"))):
            scenario = Path(log).stem.replace("episode-", "")
            rows.append({"run": run.name, "scenario": scenario, **episode_margins(log)})
    if not rows:
        raise SystemExit("no traces found in " + ", ".join(map(str, args.runs)))
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} episodes to {args.out}")


if __name__ == "__main__":
    main()
