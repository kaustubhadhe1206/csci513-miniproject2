"""ACC controller for MP2.

Same idea as my MP1 controller, but the distance now comes from the camera models, so it
is noisy and sometimes inf (no detection / not in lane). Main changes:
- a small tracker that fits a line through the last few distance estimates to get a
  smoother distance and the closing speed, and keeps the lead for a short time when a
  frame is missed
- following gap capped at 33 m so it stays away from the 40 m mode limit
- safe speed limit in case the lead brakes hard (we only get half brake at -10)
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
    # mode switching (m)
    "FOLLOW_ENTER": 37.0,
    "FOLLOW_EXIT": 39.0,
    "CRUISE_SPEED_BAND": 1.6,  # close to desired speed -> report cruising

    # gap = STANDSTILL_GAP + TIME_HEADWAY * v, capped at MAX_GAP_REF
    "STANDSTILL_GAP": 10.0,
    "TIME_HEADWAY": 1.9,
    "MAX_GAP_REF": 33.0,
    # gap control fades out between these distances (only safety limits further away)
    "FOLLOW_LAW_FULL": 40.0,
    "FOLLOW_LAW_NONE": 50.0,

    # safety
    "MIN_GAP": 6.0,
    "EGO_DECEL": 3.5,  # decel at -10 (half brake)
    "LEAD_DECEL": 8.0,  # lead full brake
    "REACTION_TIME": 0.6,
    "REACTION_TIME_PER_M": 0.02,  # estimates get worse far away, so react later
    "EMERGENCY_MAX_DIST": 50.0,
    "START_DECEL": 2.0,

    # gains
    "KP_SPEED": 4.0,
    "KI_SPEED": 0.5,
    "K_GAP": 0.4,
    "K_REL_SPEED": 1.2,
    "KI_GAP": 0.1,
    "GAP_INTEGRAL_LIMIT": 2.0,
    "K_SAFE": 5.0,

    # standing still
    "RESTART_LEAD_SPEED": 0.8,
    "RESTART_ACC": 3.0,
    "HOLD_BRAKE_ACC": -3.0,

    # tracker
    "WINDOW_NEAR": 6,  # number of estimates used for the fit (< 15 m)
    "WINDOW_MID": 8,  # < 35 m
    "WINDOW_FAR": 12,
    "WINDOW_FAST": 4,  # short fit to notice braking faster
    "MIN_SAMPLES_FOR_RATE": 4,
    "OUTLIER_ABS": 1.5,
    "OUTLIER_REL": 0.10,
    "NOISE_FLOOR_REL": 0.02,
    "RATE_PRIOR_STD": 4.0,
    "HOLD_TIME_NEAR": 1.0,  # how long to keep the lead after it disappears (s)
    "HOLD_TIME_FAR": 0.5,
    "MIN_VALID_DIST": 0.5,
    "MAX_LEAD_SPEED": 35.0,
}

# for testing different values without editing the file, e.g.
# MP2_CONTROLLER_PARAMS='{"EGO_DECEL": 4.5}'
_overrides = os.environ.get("MP2_CONTROLLER_PARAMS")
if _overrides:
    try:
        PARAMS.update({k: float(v) for k, v in json.loads(_overrides).items() if k in PARAMS})
    except (ValueError, TypeError, AttributeError):
        pass


class LeadTracker:
    """Keeps track of the lead car distance and closing speed."""

    def __init__(self):
        self.history = deque(maxlen=int(max(PARAMS["WINDOW_NEAR"], PARAMS["WINDOW_MID"],
                                            PARAMS["WINDOW_FAR"])))
        self.last_seen_step: Optional[int] = None
        self.distance: Optional[float] = None
        self.rate = 0.0  # change in distance per second (negative = getting closer)
        self.safety_rate = 0.0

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
        """Returns (distance, rate) or None if there is no lead."""
        if math.isfinite(measurement):
            self.history.append((step * DT, max(measurement, PARAMS["MIN_VALID_DIST"])))
            self.last_seen_step = step
        elif self.last_seen_step is None:
            return None
        else:
            # missed frame: keep the old track for a bit
            hold = (PARAMS["HOLD_TIME_NEAR"] if (self.distance or 0.0) < 25.0
                    else PARAMS["HOLD_TIME_FAR"])
            if (step - self.last_seen_step) * DT > hold + 1e-9:
                self.reset()
                return None

        now = step * DT
        pts = list(self.history)
        self.distance, self.rate = self._fit(pts[-self._window(pts[-1][1]):], now, ego_velocity)
        # short fit reacts faster when the lead brakes
        _, fast_rate = self._fit(pts[-int(PARAMS["WINDOW_FAST"]):], now, ego_velocity)
        self.safety_rate = min(self.rate, fast_rate)
        return self.distance, self.rate

    @staticmethod
    def _fit(pts, now: float, ego_velocity: float) -> Tuple[float, float]:
        """Fit a line through (time, distance), returns (distance now, slope)."""
        t = np.array([p[0] for p in pts]) - now
        z = np.array([p[1] for p in pts])
        if len(pts) >= PARAMS["MIN_SAMPLES_FOR_RATE"] and t[-1] - t[0] < 2.0 * len(pts) * DT:
            # least squares fit, then drop outliers and fit again
            keep = np.ones(len(z), dtype=bool)
            for _ in range(2):
                slope, intercept = np.polyfit(t[keep], z[keep], 1)
                tolerance = PARAMS["OUTLIER_ABS"] + PARAMS["OUTLIER_REL"] * abs(intercept)
                inliers = np.abs(z - (intercept + slope * t)) <= tolerance
                if inliers.sum() < PARAMS["MIN_SAMPLES_FOR_RATE"] or (inliers == keep).all():
                    break
                keep = inliers

            # make the slope smaller when it is not reliable (few points / noisy)
            tk, zk = t[keep], z[keep]
            residual = zk - (intercept + slope * tk)
            noise = max(float(np.sqrt(np.sum(residual ** 2) / max(len(zk) - 2, 1))),
                        PARAMS["NOISE_FLOOR_REL"] * abs(intercept))
            spread = float(np.sum((tk - tk.mean()) ** 2))
            std_err_sq = noise ** 2 / max(spread, 1e-6)
            prior_sq = PARAMS["RATE_PRIOR_STD"] ** 2
            slope = slope * prior_sq / (prior_sq + std_err_sq)

            # lead can't go backwards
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
        """Max speed where we can still stop if the lead brakes fully."""
        a_e, a_l = PARAMS["EGO_DECEL"], PARAMS["LEAD_DECEL"]
        tau = PARAMS["REACTION_TIME"] + PARAMS["REACTION_TIME_PER_M"] * max(distance - 30.0, 0.0)
        budget = distance - PARAMS["MIN_GAP"] + lead_velocity ** 2 / (2.0 * a_l)
        if budget <= 0.0:
            return 0.0
        # solve v*tau + v^2/(2*a_e) = budget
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

        # cruise: PI on speed
        speed_error = desired_speed - ego_velocity
        acc_cruise = PARAMS["KP_SPEED"] * speed_error + PARAMS["KI_SPEED"] * self.speed_integral
        acc = acc_cruise
        lead_limits_speed = False

        if track is not None:
            distance, rate = track
            safety_rate = self.tracker.safety_rate
            lead_velocity = max(0.0, ego_velocity + rate)
            lead_velocity_safety = max(0.0, ego_velocity + safety_rate)

            # follow: keep time headway gap
            dist_ref = min(PARAMS["STANDSTILL_GAP"] + PARAMS["TIME_HEADWAY"] * ego_velocity,
                           PARAMS["MAX_GAP_REF"])
            gap_error = distance - dist_ref
            acc_follow = (PARAMS["K_GAP"] * gap_error + PARAMS["K_REL_SPEED"] * rate
                          + PARAMS["KI_GAP"] * self.gap_integral)
            fade = float(np.clip((distance - PARAMS["FOLLOW_LAW_FULL"])
                                 / max(PARAMS["FOLLOW_LAW_NONE"] - PARAMS["FOLLOW_LAW_FULL"], 1e-6),
                                 0.0, 1.0))
            acc_follow += fade * (10.0 - acc_follow)

            # worst case: lead slams the brakes
            acc_safe = PARAMS["K_SAFE"] * (self._safe_speed(distance, lead_velocity_safety)
                                           - ego_velocity)

            # brake hard if closing in too fast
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

            # integral on gap error, only when following close to the target gap
            if (lead_limits_speed and acc_follow <= min(acc_safe, acc_emergency)
                    and abs(gap_error) < 8.0 and ego_velocity > 1.0):
                limit = PARAMS["GAP_INTEGRAL_LIMIT"] / max(PARAMS["KI_GAP"], 1e-6)
                self.gap_integral = float(np.clip(self.gap_integral + gap_error * DT,
                                                  -limit, limit))

            # stopped behind a stopped lead: hold brake
            if (ego_velocity < 0.5 and lead_velocity < 0.3
                    and distance < PARAMS["STANDSTILL_GAP"] + 3.0):
                acc = min(acc, PARAMS["HOLD_BRAKE_ACC"])
                self.gap_integral = 0.0
            # don't stay stopped if the lead drives off
            elif (ego_velocity < 1.0 and lead_velocity > PARAMS["RESTART_LEAD_SPEED"]
                    and distance > PARAMS["STANDSTILL_GAP"] + 1.5
                    and math.isinf(acc_emergency)):
                acc = max(acc, PARAMS["RESTART_ACC"])

            # mode
            if abs(desired_speed - ego_velocity) < PARAMS["CRUISE_SPEED_BAND"]:
                self.mode = Mode.CRUISING
            elif distance < PARAMS["FOLLOW_ENTER"]:
                self.mode = Mode.FOLLOWING
            elif distance > PARAMS["FOLLOW_EXIT"]:
                self.mode = Mode.CRUISING
            elif lead_limits_speed:
                self.mode = Mode.FOLLOWING
            # else keep the previous mode
        else:
            self.mode = Mode.CRUISING
            self.gap_integral = 0.0

        # anti-windup
        if not lead_limits_speed and abs(speed_error) < 3.0:
            self.speed_integral = float(np.clip(self.speed_integral + speed_error * DT,
                                                -10.0, 10.0))

        return float(np.clip(acc, -10.0, 10.0)), self.mode
