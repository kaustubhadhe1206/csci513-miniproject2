#!/usr/bin/env python
"""Run the official simulation loop, recording what the perception pipeline and controller saw.

    python tools/run_sim.py test_data/*.json --out-dir runs/run1

This calls `mp2_simulator.__main__.main()` itself, so the episode loop, trace CSVs and videos
are exactly what the autograder produces. It only wraps a few functions to add:

* `<out>/estimates/episode-<scenario>.csv`: one row per controller step with the YOLO box,
  the lane model's probability, the raw distance estimate, the value the controller received,
  the tracker's smoothed distance and rate, the acceleration command and the mode. Row k
  lines up with row k of the trace CSV (same camera frame).
* A longer CARLA client timeout (`--client-timeout`). The simulator sets 10 s, which
  `load_world('Town06')` can exceed on a cold Colab disk.
* Keep going after a crashed episode. The traceback goes to `<out>/errors/`; the summary tool
  scores a missing trace as failing all five requirements, as the grader would.
* `<out>/timing.csv`: wall-clock seconds per episode.
* `--port`: connect to CARLA on another port than 2000 (shared HPC nodes).

Run from the project root: the simulator loads the models through relative paths.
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
    parser.add_argument("test_data", nargs="+", help="scenario JSON files")
    parser.add_argument("--out-dir", required=True, type=lambda p: Path(p).absolute())
    parser.add_argument("--client-timeout", type=float, default=120.0,
                        help="minimum CARLA client timeout in seconds")
    parser.add_argument("--port", type=int, default=2000,
                        help="CARLA RPC port (start the server with -carla-rpc-port=<port>); "
                             "useful on shared HPC nodes where 2000 may be taken")
    return parser.parse_args()


def patch_carla_timeout(minimum: float):
    import carla

    original = carla.Client.set_timeout

    def set_timeout(self, seconds):
        return original(self, max(float(seconds), minimum))

    try:
        carla.Client.set_timeout = set_timeout
    except (AttributeError, TypeError):
        print("warning: could not raise the CARLA client timeout", file=sys.stderr)


def main():
    args = parse_args()
    if not Path("mp2_distance_predictor").is_dir():
        sys.exit("run this from the project root (the simulator loads models by relative path)")
    out: Path = args.out_dir
    for sub in ("logs", "vids", "estimates", "errors"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    patch_carla_timeout(args.client_timeout)
    import mp2_simulator.__main__ as sim_main
    import mp2_simulator.simulator as simulator
    simulator.CONFIG["port"] = args.port

    current = {}  # what happened in the current step
    rows = []  # one dict per controller step of the current episode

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
        tracker = getattr(self, "tracker", None)
        bbox = current.get("bbox")
        rows.append({
            "step": len(rows),
            "estimate_to_controller": obs.distance_to_lead,
            "raw_distance": current.get("raw_distance", float("nan")),
            "in_lane": int(current.get("in_lane", False)),
            "p_in_lane": current.get("p_in_lane", float("nan")),
            "bbox_xmin": bbox[0] if bbox else "", "bbox_ymin": bbox[1] if bbox else "",
            "bbox_xmax": bbox[2] if bbox else "", "bbox_ymax": bbox[3] if bbox else "",
            "tracked_distance": (tracker.distance if tracker is not None
                                 and tracker.distance is not None else float("nan")),
            "tracked_rate": getattr(tracker, "rate", float("nan")) if tracker else float("nan"),
            "ego_velocity": obs.ego_velocity,
            "accel_cmd": float(acc),
            "mode": mode.value,
        })
        current.clear()
        return acc, mode

    original_run_episode = sim_main.run_episode

    def run_episode(sim, controller, dist_predictor, car_lane_predictor, *, log_file, video_file):
        rows.clear()
        name = Path(log_file).stem  # episode-<scenario>
        start = time.time()
        status = "ok"
        try:
            original_run_episode(sim, controller, dist_predictor, car_lane_predictor,
                                 log_file=log_file, video_file=video_file)
        except Exception:  # keep the remaining scenarios running, like separate grader runs
            status = "crashed"
            sim.camera_buffer = []
            Path(log_file).unlink(missing_ok=True)  # never leave a partial trace behind
            (out / "errors" / f"{name}.txt").write_text(traceback.format_exc())
            print(f"!!! {name} crashed, traceback in {out / 'errors' / (name + '.txt')}",
                  file=sys.stderr)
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

    sys.argv = ["mp2_simulator", *args.test_data,
                "--log-dir", str(out / "logs"), "--vid-dir", str(out / "vids")]
    sim_main.main()


if __name__ == "__main__":
    main()
