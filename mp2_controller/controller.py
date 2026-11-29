"""This file is the main controller file.

Adaptive cruise control that runs on *estimated* distances from the perception pipeline
(YOLOv3 box -> in-lane classifier -> distance regressor). Builds on the Mini-Project 1
controller, with changes for noisy and intermittent distance measurements:

1. Lead tracker. Raw estimates are noisy and move in pixel-sized steps (one pixel of box
   height is ~0.2 m at 10 m but ~4 m at 40 m), and sometimes they are missing (`inf` when
   YOLO misses the car or the lane model rejects it). The tracker fits a line (least squares
   with one round of outlier rejection) through the last 0.6-1.2 s of estimates. That gives
   a smoothed distance and the range rate (= lead speed - ego speed), and a single bad frame
   cannot move either. A second fit over only the last 4 frames notices a braking lead
   sooner; the safety terms use whichever of the two reports faster closing. Rates are
   shrunk towards zero by their own statistical uncertainty, so a young or far-away track
   does not report wild closing speeds. When the estimate drops to `inf`, the track is held
   and extrapolated briefly before the road is declared empty, because a missed detection of
   a close car looks exactly like an empty road.

2. Control. acceleration = min(cruise PI, gap-keeping law, safe-speed limit, emergency
   brake), plus standstill hold and restart rules:
   - Gap reference `STANDSTILL_GAP + TIME_HEADWAY * v`, capped at `MAX_GAP_REF`, so steady
     following stays well below the 40 m mode boundary of `notFollowWhenFarAway`. The gap
     law fades out between 40 and 50 m, so it never holds the ego back while CRUISING
     (`reachTargetWhenNotFollowing` needs the desired speed within 6 s there). A small
     integral term removes the steady-state offset (the command is not a true acceleration:
     drag and the throttle map eat part of it).
   - The safe-speed limit is the highest ego speed that still stops in time if the lead
     brakes as hard as it can, given that the ego only reaches about 3.5 m/s^2 (the
     simulator maps -10 to half brake). The assumed reaction time grows with distance
     because far-away estimates are coarse and braking is noticed later.
   - The emergency term brakes when the measured closing speed needs more than
     `START_DECEL` to avoid closing within `MIN_GAP`.

3. Mode (only affects how the specs are evaluated, not the acceleration):
   - CRUISING when no lead is tracked.
   - CRUISING when the ego is already within `CRUISE_SPEED_BAND` of the desired speed.
     Then `reachTargetWhenNotFollowing` is met at that instant and `notFollowWhenFarAway`
     can never be violated, even when the gap estimate is noisy around 40 m.
   - Otherwise FOLLOWING when the gap is below `FOLLOW_ENTER`, or below `FOLLOW_EXIT` while
     the lead is what limits the ego's acceleration; CRUISING when it is above `FOLLOW_EXIT`.
     Both thresholds sit below 40 m, so a true gap above 40 m reads as CRUISING.

Every tuning constant lives in `PARAMS`. For experiments (never needed for grading) they can
be overridden without editing this file through the environment variable
`MP2_CONTROLLER_PARAMS`, a JSON object such as '{"TIME_HEADWAY": 1.4}'.
"""

import json
import math
import os
from collections import deque
from typing import Optional, Tuple

import numpy as np

from mp2_simulator.simulator import Observation, Mode


DT = 0.1  # simulator step (s)

PARAMS = {
    # --- mode switching (meters, estimated distance) ---
    "FOLLOW_ENTER": 37.0,  # FOLLOWING when the tracked gap drops below this
    "FOLLOW_EXIT": 39.0,  # CRUISING when the tracked gap rises above this
    "CRUISE_SPEED_BAND": 1.6,  # report CRUISING when |v - v_des| < this (spec margin is 2)

    # --- gap policy (center to center; the cars touch at about 4.7 m) ---
    "STANDSTILL_GAP": 10.0,  # m
    "TIME_HEADWAY": 1.9,  # s
    "MAX_GAP_REF": 33.0,  # m, keeps steady following well below the 40 m mode boundary
    # The gap law fades in between these distances. Further out only the safe-speed limit
    # restrains the ego: in CRUISING it must reach the desired speed within 6 s.
    "FOLLOW_LAW_FULL": 40.0,  # m
    "FOLLOW_LAW_NONE": 50.0,  # m

    # --- safety ---
    "MIN_GAP": 6.0,  # m, gap the safety terms protect
    "EGO_DECEL": 3.5,  # m/s^2 achievable at acc = -10 (only half brake)
    "LEAD_DECEL": 8.0,  # m/s^2, lead on full brake
    "REACTION_TIME": 0.6,  # s, perception + tracker + actuation latency for a close lead
    # Far away, a 1 px change of the box is several meters, so the tracker notices the lead
    # braking later: the assumed reaction time grows by this much per meter beyond 30 m.
    "REACTION_TIME_PER_M": 0.02,
    "EMERGENCY_MAX_DIST": 50.0,  # m, range rates further out are too coarse to brake on
    "START_DECEL": 2.0,  # m/s^2 needed to avoid closing in before emergency braking kicks in

    # --- gains ---
    "KP_SPEED": 4.0,
    "KI_SPEED": 0.5,
    "K_GAP": 0.4,
    "K_REL_SPEED": 1.2,
    "KI_GAP": 0.1,  # integral gain on the gap error while following
    "GAP_INTEGRAL_LIMIT": 2.0,  # max |acceleration| contributed by the gap integral
    "K_SAFE": 5.0,

    # --- standstill ---
    "RESTART_LEAD_SPEED": 0.8,  # m/s, lead speed that counts as "lead drives off"
    "RESTART_ACC": 3.0,
    "HOLD_BRAKE_ACC": -3.0,

    # --- tracker ---
    "WINDOW_NEAR": 6,  # samples used for the fit when the lead is closer than 15 m
    "WINDOW_MID": 8,  # ... closer than 35 m
    "WINDOW_FAR": 12,  # ... further away
    "WINDOW_FAST": 4,  # samples of the fast closing-speed estimate used by the safety terms
    "MIN_SAMPLES_FOR_RATE": 4,  # fewer samples: assume zero range rate
    "OUTLIER_ABS": 1.5,  # m, a frame further than OUTLIER_ABS + OUTLIER_REL * distance
    "OUTLIER_REL": 0.10,  # from the fitted line is ignored
    "NOISE_FLOOR_REL": 0.02,  # estimate noise is at least this fraction of the distance
    "RATE_PRIOR_STD": 4.0,  # m/s, typical |range rate|; sets how much noisy rates shrink
    "HOLD_TIME_NEAR": 1.0,  # s to coast through missing estimates when the lead is < 25 m
    "HOLD_TIME_FAR": 0.5,  # s to coast otherwise
    "MIN_VALID_DIST": 0.5,  # m, floor for (garbage) estimates below this
    "MAX_LEAD_SPEED": 35.0,  # m/s, sanity bound on the inferred lead speed
}

_overrides = os.environ.get("MP2_CONTROLLER_PARAMS")
if _overrides:
    try:
        PARAMS.update({k: float(v) for k, v in json.loads(_overrides).items() if k in PARAMS})
    except (ValueError, TypeError, AttributeError):
        pass  # a malformed override must never break the controller


class LeadTracker:
    """Estimate of the lead's distance and range rate from noisy, gappy measurements."""

    def __init__(self):
        self.history = deque(maxlen=int(max(PARAMS["WINDOW_NEAR"], PARAMS["WINDOW_MID"],
                                            PARAMS["WINDOW_FAR"])))
        self.last_seen_step: Optional[int] = None
        self.distance: Optional[float] = None
        self.rate = 0.0  # d(distance)/dt; negative = closing in
        self.safety_rate = 0.0  # the more pessimistic of the smooth and the fast rate

    def reset(self):
        self.history.clear()
        self.last_seen_step = None
        self.distance = None
        self.rate = 0.0
        self.safety_rate = 0.0

    def _window(self, distance: float) -> int:
        if distance < 15.0:
            return int(PARAMS["WINDOW_NEAR"])
        if distance < 35.0:
            return int(PARAMS["WINDOW_MID"])
        return int(PARAMS["WINDOW_FAR"])

    def update(self, step: int, measurement: float, ego_velocity: float
               ) -> Optional[Tuple[float, float]]:
        """Returns (distance, range_rate) of the tracked lead, or None if there is none."""
        if math.isfinite(measurement):
            self.history.append((step * DT, max(measurement, PARAMS["MIN_VALID_DIST"])))
            self.last_seen_step = step
        elif self.last_seen_step is None:
            return None
        else:
            hold = (PARAMS["HOLD_TIME_NEAR"] if (self.distance or 0.0) < 25.0
                    else PARAMS["HOLD_TIME_FAR"])
            if (step - self.last_seen_step) * DT > hold + 1e-9:
                self.reset()
                return None

        now = step * DT
        pts = list(self.history)
        self.distance, self.rate = self._fit(pts[-self._window(pts[-1][1]):], now, ego_velocity)
        # Fast estimate over the last few frames only: noisier, but notices a braking lead
        # several frames earlier. The safety terms use whichever reports faster closing.
        _, fast_rate = self._fit(pts[-int(PARAMS["WINDOW_FAST"]):], now, ego_velocity)
        self.safety_rate = min(self.rate, fast_rate)
        return self.distance, self.rate

    @staticmethod
    def _fit(pts, now: float, ego_velocity: float) -> Tuple[float, float]:
        """Line fit through (time, distance) samples -> (distance now, shrunk slope)."""
        t = np.array([p[0] for p in pts]) - now  # time relative to now: intercept = distance now
        z = np.array([p[1] for p in pts])
        # A fit across a long detection gap is not a rate.
        if len(pts) >= PARAMS["MIN_SAMPLES_FOR_RATE"] and t[-1] - t[0] < 2.0 * len(pts) * DT:
            # Least squares, not a median-based fit: the estimates move in pixel-sized steps,
            # and inside a flat step most pairwise slopes are 0, so a median slope reads "not
            # closing in" while the gap shrinks. Least squares averages across the steps.
            # Frames far off the first fit are dropped and the line refitted once.
            keep = np.ones(len(z), dtype=bool)
            for _ in range(2):
                slope, intercept = np.polyfit(t[keep], z[keep], 1)
                tolerance = PARAMS["OUTLIER_ABS"] + PARAMS["OUTLIER_REL"] * abs(intercept)
                inliers = np.abs(z - (intercept + slope * t)) <= tolerance
                if inliers.sum() < PARAMS["MIN_SAMPLES_FOR_RATE"] or (inliers == keep).all():
                    break
                keep = inliers

            # Shrink the slope by its standard error (few samples, short span or coarse
            # estimates make it unreliable): slope * prior^2 / (prior^2 + se^2).
            tk, zk = t[keep], z[keep]
            residual = zk - (intercept + slope * tk)
            noise = max(float(np.sqrt(np.sum(residual ** 2) / max(len(zk) - 2, 1))),
                        PARAMS["NOISE_FLOOR_REL"] * abs(intercept))
            spread = float(np.sum((tk - tk.mean()) ** 2))
            std_err_sq = noise ** 2 / max(spread, 1e-6)
            prior_sq = PARAMS["RATE_PRIOR_STD"] ** 2
            slope = slope * prior_sq / (prior_sq + std_err_sq)

            # The lead never drives backwards and has a bounded speed.
            slope = float(np.clip(slope, -ego_velocity,
                                  PARAMS["MAX_LEAD_SPEED"] - ego_velocity))
            intercept = float(np.mean(zk - slope * tk))
        else:
            slope, intercept = 0.0, float(np.median(z))
        return max(intercept, PARAMS["MIN_VALID_DIST"]), slope


# NOTE: Very important that the class name remains the same
class Controller:
    def __init__(self, distance_threshold: float):
        self.distance_threshold = distance_threshold
        self.mode = Mode.CRUISING
        self.speed_integral = 0.0
        self.gap_integral = 0.0
        self.step = 0
        self.tracker = LeadTracker()

    def _safe_speed(self, distance: float, lead_velocity: float) -> float:
        """Highest ego speed that still stops `MIN_GAP` behind a lead braking at full force."""
        a_e, a_l = PARAMS["EGO_DECEL"], PARAMS["LEAD_DECEL"]
        tau = PARAMS["REACTION_TIME"] + PARAMS["REACTION_TIME_PER_M"] * max(distance - 30.0, 0.0)
        budget = distance - PARAMS["MIN_GAP"] + lead_velocity ** 2 / (2.0 * a_l)
        if budget <= 0.0:
            return 0.0
        # Solve v * tau + v^2 / (2 a_e) = budget for v >= 0.
        return a_e * (-tau + math.sqrt(tau ** 2 + 2.0 * budget / a_e))

    def run_step(self, obs: Observation) -> Tuple[float, Mode]:
        """This is the main run step of the controller.

        Here, you will have to read in the observations `obs`, process it, and output an
        acceleration value and the operation mode.

        The acceleration value must be some value between -10.0 and 10.0.

        Note that the acceleration value is really some control input that is used
        internally to compute the throttle an brake values of the car.
        """
        ego_velocity = max(float(obs.ego_velocity), 0.0)
        desired_speed = float(obs.desired_speed)
        dist_to_lead = float(obs.distance_to_lead)
        if math.isnan(dist_to_lead):
            dist_to_lead = float("inf")

        track = self.tracker.update(self.step, dist_to_lead, ego_velocity)
        self.step += 1

        # ---- cruise: PI on speed ----
        speed_error = desired_speed - ego_velocity
        acc_cruise = PARAMS["KP_SPEED"] * speed_error + PARAMS["KI_SPEED"] * self.speed_integral
        acc = acc_cruise
        lead_limits_speed = False

        if track is not None:
            distance, rate = track
            safety_rate = self.tracker.safety_rate
            lead_velocity = max(0.0, ego_velocity + rate)
            lead_velocity_safety = max(0.0, ego_velocity + safety_rate)

            # gap keeping (time headway, capped below the 40 m mode boundary)
            dist_ref = min(PARAMS["STANDSTILL_GAP"] + PARAMS["TIME_HEADWAY"] * ego_velocity,
                           PARAMS["MAX_GAP_REF"])
            gap_error = distance - dist_ref
            acc_follow = (PARAMS["K_GAP"] * gap_error + PARAMS["K_REL_SPEED"] * rate
                          + PARAMS["KI_GAP"] * self.gap_integral)
            fade = float(np.clip((distance - PARAMS["FOLLOW_LAW_FULL"])
                                 / max(PARAMS["FOLLOW_LAW_NONE"] - PARAMS["FOLLOW_LAW_FULL"], 1e-6),
                                 0.0, 1.0))
            acc_follow += fade * (10.0 - acc_follow)  # blend towards "no limit" far away

            # worst case: the lead slams the brakes
            acc_safe = PARAMS["K_SAFE"] * (self._safe_speed(distance, lead_velocity_safety)
                                           - ego_velocity)

            # closing in too fast for the remaining gap
            acc_emergency = float("inf")
            closing_speed = -safety_rate
            if closing_speed > 0.0 and distance < PARAMS["EMERGENCY_MAX_DIST"]:
                gap = max(distance - PARAMS["MIN_GAP"], 0.1)
                required_decel = closing_speed ** 2 / (2.0 * gap)
                if required_decel > PARAMS["START_DECEL"]:
                    acc_emergency = -10.0 * required_decel / PARAMS["EGO_DECEL"]

            acc_lead = min(acc_follow, acc_safe, acc_emergency)
            if acc_lead < acc:
                acc = acc_lead
                lead_limits_speed = True

            # Integrate the gap error only while the gap law is in charge and near its
            # target, so the integral neither winds up on approach nor fights the safety terms.
            if (lead_limits_speed and acc_follow <= min(acc_safe, acc_emergency)
                    and abs(gap_error) < 8.0 and ego_velocity > 1.0):
                limit = PARAMS["GAP_INTEGRAL_LIMIT"] / max(PARAMS["KI_GAP"], 1e-6)
                self.gap_integral = float(np.clip(self.gap_integral + gap_error * DT,
                                                  -limit, limit))

            # standstill: hold the brake behind a stopped lead ...
            if (ego_velocity < 0.5 and lead_velocity < 0.3
                    and distance < PARAMS["STANDSTILL_GAP"] + 3.0):
                acc = min(acc, PARAMS["HOLD_BRAKE_ACC"])
                self.gap_integral = 0.0
            # ... and never sit still while the lead drives off (dontStopUnlessLeadStops)
            elif (ego_velocity < 1.0 and lead_velocity > PARAMS["RESTART_LEAD_SPEED"]
                    and distance > PARAMS["STANDSTILL_GAP"] + 1.5
                    and math.isinf(acc_emergency)):
                acc = max(acc, PARAMS["RESTART_ACC"])

            # ---- mode ----
            if abs(desired_speed - ego_velocity) < PARAMS["CRUISE_SPEED_BAND"]:
                self.mode = Mode.CRUISING
            elif distance < PARAMS["FOLLOW_ENTER"]:
                self.mode = Mode.FOLLOWING
            elif distance > PARAMS["FOLLOW_EXIT"]:
                self.mode = Mode.CRUISING
            elif lead_limits_speed:
                self.mode = Mode.FOLLOWING
            # otherwise keep the previous mode (hysteresis)
        else:
            self.mode = Mode.CRUISING
            self.gap_integral = 0.0

        # anti-windup: integrate only while cruising freely and close to the target speed
        if not lead_limits_speed and abs(speed_error) < 3.0:
            self.speed_integral = float(np.clip(self.speed_integral + speed_error * DT,
                                                -10.0, 10.0))

        return float(np.clip(acc, -10.0, 10.0)), self.mode
