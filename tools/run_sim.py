#!/usr/bin/env python
"""Runs the normal simulator (mp2_simulator) but also saves what the models/controller did
at every step, so I can debug runs later.

usage (from the project root):
    python tools/run_sim.py test_data/*.json --out-dir runs/run1

Saves logs/ and vids/ like the normal simulator, plus estimates/ (per step: bbox, lane prob,
distance estimate, tracker output, accel, mode), errors/ and timing.csv.
"""

import argparse
import csv
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test_data", nargs="+", help="scenario json files")
    parser.add_argument("--out-dir", required=True, type=lambda p: Path(p).absolute())
    parser.add_argument("--client-timeout", type=float, default=120.0,
                        help="min CARLA client timeout (s)")
    parser.add_argument("--port", type=int, default=2000, help="CARLA port")
    return parser.parse_args()


def patch_carla_timeout(minimum):
    # simulator uses a 10 s timeout, loading Town06 can take longer than that
    import carla

    original = carla.Client.set_timeout

    def set_timeout(self, seconds):
        return original(self, max(float(seconds), minimum))

    try:
        carla.Client.set_timeout = set_timeout
    except (AttributeError, TypeError):
        print("warning: could not change the CARLA timeout", file=sys.stderr)


def main():
    args = parse_args()
    if not Path("mp2_distance_predictor").is_dir():
        sys.exit("run this from the project root")
    out = args.out_dir
    for sub in ("logs", "vids", "estimates", "errors"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    patch_carla_timeout(args.client_timeout)
    import mp2_simulator.__main__ as sim_main
    import mp2_simulator.simulator as simulator
    simulator.CONFIG["port"] = args.port

    current = {}  # info for the current step
    rows = []  # all steps of the current episode

    # wrap the predictors and controller to record their outputs
    original_lane_predict = sim_main.InLanePredictor.predict

    def lane_predict(self, image):
        in_lane, bbox = original_lane_predict(self, image)
        current.clear()
        current["bbox"] = bbox[0] if bbox is not None else None
        current["p_in_lane"] = (float(self.in_lane_model(np.array(bbox))[0, 0].numpy())
                                if bbox is not None else float("nan"))
        current["in_lane"] = bool(in_lane)
        return in_lane, bbox

    original_distance_predict = sim_main.DistancePredictor.predict

    def distance_predict(self, bbox):
        dist = original_distance_predict(self, bbox)
        current["raw_distance"] = float(dist)
        return dist

    original_run_step = sim_main.Controller.run_step

    def run_step(self, obs):
        acc, mode = original_run_step(self, obs)
        # tracked gap/rate: works with our controller (self.tracker) and Linxuan's (self.lead)
        tracked_distance, tracked_rate = float("nan"), float("nan")
        tracker = getattr(self, "tracker", None)
        lead = getattr(self, "lead", None)
        if tracker is not None and tracker.distance is not None:
            tracked_distance, tracked_rate = tracker.distance, tracker.rate
        elif lead is not None and getattr(lead, "active", False):
            tracked_distance, tracked_rate = lead.gap, lead.speed - obs.ego_velocity
        bbox = current.get("bbox")
        rows.append({
            "step": len(rows),
            "estimate_to_controller": obs.distance_to_lead,
            "raw_distance": current.get("raw_distance", float("nan")),
            "in_lane": int(current.get("in_lane", False)),
            "p_in_lane": current.get("p_in_lane", float("nan")),
            "bbox_xmin": bbox[0] if bbox else "", "bbox_ymin": bbox[1] if bbox else "",
            "bbox_xmax": bbox[2] if bbox else "", "bbox_ymax": bbox[3] if bbox else "",
            "tracked_distance": tracked_distance,
            "tracked_rate": tracked_rate,
            "ego_velocity": obs.ego_velocity,
            "accel_cmd": float(acc),
            "mode": mode.value,
        })
        current.clear()
        return acc, mode

    original_run_episode = sim_main.run_episode

    def run_episode(sim, controller, dist_predictor, car_lane_predictor, *, log_file, video_file):
        rows.clear()
        name = Path(log_file).stem
        start = time.time()
        status = "ok"
        try:
            original_run_episode(sim, controller, dist_predictor, car_lane_predictor,
                                 log_file=log_file, video_file=video_file)
        except Exception:
            # save the error and continue with the next scenario
            # (no trace file -> counted as failing everything, same as the grader)
            status = "crashed"
            sim.camera_buffer = []
            Path(log_file).unlink(missing_ok=True)
            (out / "errors" / f"{name}.txt").write_text(traceback.format_exc())
            print(f"!!! {name} crashed, see {out / 'errors' / (name + '.txt')}", file=sys.stderr)
            traceback.print_exc()
        elapsed = time.time() - start

        if rows:
            with open(out / "estimates" / f"{name}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: ("inf" if isinstance(v, float) and math.isinf(v) else v)
                                     for k, v in row.items()})
        timing = out / "timing.csv"
        new = not timing.exists()
        with open(timing, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["episode", "status", "seconds", "steps"])
            writer.writerow([name, status, f"{elapsed:.1f}", len(rows)])
        print(f"=== {name}: {status} in {elapsed:.1f} s ({len(rows)} steps)", flush=True)

    sim_main.InLanePredictor.predict = lane_predict
    sim_main.DistancePredictor.predict = distance_predict
    sim_main.Controller.run_step = run_step
    sim_main.run_episode = run_episode

    # run the normal simulator main
    sys.argv = ["mp2_simulator", *args.test_data,
                "--log-dir", str(out / "logs"), "--vid-dir", str(out / "vids")]
    sim_main.main()


if __name__ == "__main__":
    main()
