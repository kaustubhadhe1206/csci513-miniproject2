"""Approximate closed-loop sanity check of the controller, without CARLA.

    python tools/offline_sim.py                 # all 15 scenarios, 20 noise seeds each
    python tools/offline_sim.py --seeds 50 -v   # more seeds, print every failure

The ego and lead use rough point-mass longitudinal models driven by the same
throttle/brake mapping as the simulator, and the lead replays the scenario's recorded
throttle/brake. The five requirements are checked with plain-Python versions of the STL
formulas in `mp2_evaluation`.

Perception, two modes:
* data-driven (default when Keras and both trained .h5 models are available): a true
  distance is mapped to the dataset frame with the nearest ground-truth distance, and the
  trained models' actual outputs for that YOLO box are used (lane decision + distance).
  This reproduces the real error size and its staircase-like correlation in time.
  Detection rates by distance come from the dataset (all <60 m, ~65% at 60-80 m, none >85 m).
* geometric (`--geometric`, or fallback): the estimate is quantised like the pixel grid
  (1 px of box height is ~4 m at 40 m), noisy, missing at long range, and the lane model
  randomly drops frames. This is harsher than the real pipeline.

This only checks the controller's logic. The vehicle constants are guesses, so treat the
numbers as a smoke test; CARLA runs (see the Colab notebook) are the real test.
"""

import argparse
import glob
import importlib
import json
import math
import os
import sys
import types
from enum import Enum
from typing import NamedTuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _import_controller():
    """Import the controller, stubbing the simulator module when CARLA isn't installed."""
    try:
        return importlib.import_module("mp2_controller.controller")
    except ImportError:
        pass

    class Mode(Enum):
        CRUISING = 0
        FOLLOWING = 1

    class Observation(NamedTuple):
        ego_velocity: float
        desired_speed: float
        distance_to_lead: float

    pkg = types.ModuleType("mp2_simulator")
    pkg.__path__ = []
    sim = types.ModuleType("mp2_simulator.simulator")
    sim.Mode, sim.Observation = Mode, Observation
    sys.modules["mp2_simulator"] = pkg
    sys.modules["mp2_simulator.simulator"] = sim
    sys.modules.pop("mp2_controller.controller", None)
    return importlib.import_module("mp2_controller.controller")


ctrl = _import_controller()
Mode, Observation = ctrl.Mode, ctrl.Observation

DT = 0.1
STEPS = 200
V_DES = 20.0
TOUCH_DIST = 4.7  # center-to-center distance at which the cars touch
FOCAL_PX = 210.0  # 600 px image, 110 deg FOV
CAM_HEIGHT = 1.7


def ego_accel(v, acc_cmd):
    if acc_cmd > 0:
        throttle = min(acc_cmd / 10.0, 1.0)
        a = throttle * 4.8 * max(1.0 - v / 50.0, 0.0)
    else:
        brake = min(-acc_cmd / 20.0, 1.0)
        a = -7.0 * brake if v > 0 else 0.0
    return a - 0.01 * v - 0.0004 * v * v


def lead_accel(v, throttle, brake):
    a = throttle * 5.0 * max(1.0 - v / 40.0, 0.0) - (8.0 * brake if v > 0 else 0.0)
    return a - 0.01 * v - 0.0004 * v * v


DETECT_RATE = [(60.0, 1.0), (80.0, 0.65), (85.0, 0.25), (float("inf"), 0.0)]


class EmpiricalPerception:
    """Perception replayed from the dataset through the trained models."""

    def __init__(self):
        import ast
        import pandas as pd
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from keras.models import load_model

        df = pd.read_csv(os.path.join(ROOT, "dataset", "annotations.csv")).dropna()
        df = df[np.isfinite(df["distance"]) & (df["distance"] > 1.0)]
        boxes = np.array([ast.literal_eval(b)[0] for b in df["bbox"]], dtype="float32")
        model_dir = os.path.join(ROOT, "mp2_distance_predictor")
        lane = load_model(os.path.join(model_dir, "in_lane_model.h5"), compile=False)
        dist = load_model(os.path.join(model_dir, "distance_model.h5"), compile=False)
        in_lane = lane.predict(boxes, verbose=0)[:, 0] > 0.5
        estimate = dist.predict(boxes, verbose=0)[:, 0]
        order = np.argsort(df["distance"].values)
        self.true = df["distance"].values[order]
        self.estimate = np.where(in_lane, estimate, np.inf)[order]
        err = (estimate - df["distance"].values)[in_lane]
        print(f"empirical perception: {len(self.true)} frames, lane-model misses "
              f"{(~in_lane).mean():.1%}, distance MAE {np.abs(err).mean():.2f} m")

    def __call__(self, d, rng):
        if not math.isfinite(d):
            return float("inf")
        p_detect = next(p for limit, p in DETECT_RATE if d < limit)
        if rng.random() > p_detect:
            return float("inf")
        i = int(np.clip(np.searchsorted(self.true, d), 1, len(self.true) - 1))
        j = i if abs(self.true[i] - d) < abs(self.true[i - 1] - d) else i - 1
        if abs(self.true[j] - d) > 2.0:  # outside the data: fall back to a noisy guess
            return d * (1.0 + rng.normal(0.0, 0.03))
        return float(self.estimate[j] + (d - self.true[j]))


def perceive(d, rng):
    """Geometric emulation of the pipeline's distance estimate (inf = nothing)."""
    if not math.isfinite(d):
        return float("inf")
    p_detect = 1.0 if d < 70 else max(0.0, (95.0 - d) / 25.0)
    if rng.random() > p_detect or rng.random() < 0.01:  # missed box / lane-model flip
        return float("inf")
    depth = max(d - 3.0, 0.3)
    pixels = max(round(FOCAL_PX * CAM_HEIGHT / depth), 1)  # box height below the horizon
    estimate = FOCAL_PX * CAM_HEIGHT / pixels + 3.0
    return estimate * (1.0 + rng.normal(0.0, 0.02)) + rng.normal(0.0, 0.3)


def run_episode(scenario, rng, perception=None):
    perception = perception or perceive
    actions = scenario["ado_actions"]
    gap0 = scenario["ego"]["position"]["x"] - scenario["lead"]["position"]["x"]
    x_ego, v_ego, a_ego = 0.0, 0.0, 0.0
    x_lead, v_lead = gap0, 0.0
    controller = ctrl.Controller(distance_threshold=4)

    rows = [(v_ego, gap0, v_lead, Mode.CRUISING.value)]
    for k in range(STEPS):
        d = x_lead - x_ego
        acc_cmd, mode = controller.run_step(Observation(v_ego, V_DES, perception(d, rng)))
        acc_cmd = float(np.clip(acc_cmd, -10, 10))
        # first-order lag on the ego's response
        a_ego += (ego_accel(v_ego, acc_cmd) - a_ego) * min(DT / 0.3, 1.0)
        v_ego = max(v_ego + a_ego * DT, 0.0)
        x_ego += v_ego * DT
        act = actions[k]
        v_lead = max(v_lead + lead_accel(v_lead, act["throttle"], act["brake"]) * DT, 0.0)
        x_lead += v_lead * DT
        d = x_lead - x_ego
        collided = d < TOUCH_DIST
        rows.append((v_ego, 0.0 if collided else d, v_lead, mode.value))
        if collided:
            break
    return np.array(rows)


def check(trace):
    v, d, vl, mode = trace.T
    n = len(trace)
    res = {"safeFollowing": bool((d >= 4).all()), "forwardProgress": bool((v >= 0).all())}

    ok = True  # G[3,3] not((v_lead > 0.1) U[0,20] (v < 0.1))
    for k in range(30, n):
        if v[k] < 0.1:
            ok = not (vl[30:k] > 0.1).all()
            break
    res["dontStopUnlessLeadStops"] = ok

    res["notFollowWhenFarAway"] = all(
        ((mode[k:k + 21] < 0.5) | (d[k:k + 21] < 40)).any()
        for k in range(min(181, n)) if d[k] > 40)
    res["reachTargetWhenNotFollowing"] = all(
        ((np.abs(v[k:k + 61] - V_DES) < 2) | (mode[k:k + 61] > 0.5)).any()
        for k in range(min(141, n)) if mode[k] < 0.5)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--geometric", action="store_true",
                        help="use the geometric perception model instead of the dataset")
    args = parser.parse_args()

    perception = perceive
    if not args.geometric:
        try:
            perception = EmpiricalPerception()
        except Exception as exc:  # no keras / no trained models yet
            print(f"data-driven perception unavailable ({exc}); using the geometric model")

    files = sorted(glob.glob(os.path.join(ROOT, "test_data", "*.json")))
    reqs = ["safeFollowing", "forwardProgress", "dontStopUnlessLeadStops",
            "notFollowWhenFarAway", "reachTargetWhenNotFollowing"]
    totals = {r: 0 for r in reqs}
    print(f"{'scenario':14s} " + " ".join(f"{r[:14]:>14s}" for r in reqs) + "   min gap")
    for f in files:
        scenario = json.load(open(f))
        name = os.path.splitext(os.path.basename(f))[0]
        passes = {r: 0 for r in reqs}
        min_gap = float("inf")
        for seed in range(args.seeds):
            trace = run_episode(scenario, np.random.default_rng(seed), perception)
            res = check(trace)
            min_gap = min(min_gap, float(trace[1:, 1].min()))
            for r in reqs:
                passes[r] += res[r]
                if args.verbose and not res[r]:
                    print(f"   FAIL {name} seed={seed} {r}")
        for r in reqs:
            totals[r] += passes[r]
        print(f"{name:14s} " + " ".join(f"{passes[r]:>11d}/{args.seeds:<2d}" for r in reqs)
              + f"   {min_gap:6.1f} m")
    n = len(files) * args.seeds
    print("fraction satisfied: " + ", ".join(f"{r}={totals[r] / n:.3f}" for r in reqs))


if __name__ == "__main__":
    main()
