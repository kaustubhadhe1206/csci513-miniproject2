#!/usr/bin/env python
"""Score and analyse one or more simulation runs.

    python tools/summarize.py --runs runs/run1 runs/run2 runs/run3 --out runs/summary

Each run directory is what `tools/run_sim.py` writes (`logs/`, and optionally `estimates/`).
Writes into `--out`:

* `summary.md`: grade per run (the autograder keeps the best of three), fraction satisfied
  per requirement, scenarios that flip between runs, perception accuracy, and the
  plant measurements below.
* `results.csv`: run, scenario, requirement, robustness, satisfied.
* `calibration.json`: the plant as actually measured in CARLA: ego deceleration at the
  strongest brake command (acc = -10), ego acceleration at full throttle, lead deceleration.
  Use it to set `EGO_DECEL` and `LEAD_DECEL` in the controller.
* `plots/`: a pass/fail heatmap per run, a perception scatter, and one time-series figure per
  episode (true vs estimated vs tracked distance, speeds, acceleration command, mode).

Requirements are evaluated with the official monitors in `mp2_evaluation`, so the robustness
values are the ones the evaluator computes. A missing trace (crashed episode) fails all five,
as it would under the grader.
"""

import argparse
import contextlib
import csv
import glob
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

REQUIREMENTS = ["safeFollowing", "forwardProgress", "dontStopUnlessLeadStops",
                "notFollowWhenFarAway", "reachTargetWhenNotFollowing"]
DT = 0.1

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PASS, FAIL = "#008a17", "#ec4647"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scenarios", default="test_data/*.json",
                        help="glob of the scenarios every run should contain")
    parser.add_argument("--no-episode-plots", action="store_true")
    return parser.parse_args()


# --------------------------------------------------------------------------- loading

def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for key in rows[0]:
        col = []
        for r in rows:
            try:
                col.append(float(r[key]) if r[key] != "" else float("nan"))
            except ValueError:
                col.append(float("nan"))
        out[key] = np.array(col)
    return out


def evaluate_trace(path):
    """Robustness at t=0 of each requirement, via the official monitors."""
    from mp2_evaluation import __main__ as ev

    trace = ev.extract_trace(path)
    checks = [ev.checkSafeFollowing, ev.checkForwardProgress, ev.checkDontStopUnlessLeadStops,
              ev.checkNotFollowWhenFarAway, ev.checkReachTargetWhenNotFollowing]
    result = {}
    for name, check in zip(REQUIREMENTS, checks):
        with contextlib.redirect_stdout(io.StringIO()):
            rob = float(check(trace)[0.0])
        result[name] = rob
    return result


# --------------------------------------------------------------------------- analysis

def plant_calibration(episodes):
    """Measure the real vehicle response from traces + recorded commands."""
    brake, throttle, lead_acc, time_to_18 = [], {b: [] for b in range(0, 20, 5)}, [], []
    for ep in episodes:
        tr, est = ep["trace"], ep["estimates"]
        if not tr or not est:
            continue
        v, vl = tr["ego_velocity"], tr["lead_speed"]
        cmd = est["accel_cmd"]
        n = min(len(cmd), len(v) - 1)
        for k in range(3, n):
            a = (v[k + 1] - v[k]) / DT
            settled = cmd[k - 3:k + 1]
            if (settled <= -9.5).all() and v[k] > 1.0 and v[k + 1] > 0.3:
                brake.append(-a)
            if (settled >= 9.5).all():
                throttle[min(int(v[k] // 5) * 5, 15)].append(a)
        dl = np.diff(vl) / DT
        lead_acc.extend(dl[(vl[:-1] > 1.0) & np.isfinite(dl)].tolist())
        # standstill -> 18 m/s at the start of the episode, if the ego kept full throttle
        reach = np.flatnonzero(v >= 18.0)
        if len(reach) and (cmd[:min(reach[0], n)] >= 9.5).mean() > 0.9:
            time_to_18.append(reach[0] * DT)

    cal = {"samples": {"brake": len(brake)}}
    if brake:
        cal["ego_decel_at_full_brake_cmd"] = {
            "median": float(np.median(brake)), "p25": float(np.percentile(brake, 25)),
            "p75": float(np.percentile(brake, 75))}
        cal["suggested_EGO_DECEL"] = round(0.9 * float(np.median(brake)), 1)
    cal["ego_accel_at_full_throttle_by_speed"] = {
        f"{b}-{b + 5} m/s": float(np.median(x)) for b, x in throttle.items() if x}
    if time_to_18:
        cal["seconds_0_to_18_mps_full_throttle"] = float(np.median(time_to_18))
    if lead_acc:
        lead_acc = np.array(lead_acc)
        cal["lead_max_decel_p1"] = float(-np.percentile(lead_acc, 1))
        cal["lead_max_accel_p99"] = float(np.percentile(lead_acc, 99))
    return cal


def perception_stats(episodes):
    true_all, est_all = [], []
    missed = {(0, 20): [0, 0], (20, 40): [0, 0], (40, 60): [0, 0], (60, 100): [0, 0]}
    false_in_lane = [0, 0]
    for ep in episodes:
        tr, est = ep["trace"], ep["estimates"]
        if not tr or not est:
            continue
        n = min(len(est["raw_distance"]), len(tr["distance_to_lead"]))
        d = tr["distance_to_lead"][:n]
        raw = est["raw_distance"][:n]
        to_ctrl = est["estimate_to_controller"][:n]
        ok = np.isfinite(d) & (d > 0) & np.isfinite(raw)
        true_all.extend(d[ok].tolist())
        est_all.extend(raw[ok].tolist())
        for (lo, hi), counts in missed.items():
            sel = np.isfinite(d) & (d >= lo) & (d < hi)
            counts[0] += int((sel & ~np.isfinite(to_ctrl)).sum())
            counts[1] += int(sel.sum())
        sel = ~np.isfinite(d)
        false_in_lane[0] += int((sel & np.isfinite(to_ctrl)).sum())
        false_in_lane[1] += int(sel.sum())

    true_all, est_all = np.array(true_all), np.array(est_all)
    stats = {"frames_with_estimate": int(len(true_all))}
    if len(true_all):
        err = est_all - true_all
        stats["mae"] = float(np.abs(err).mean())
        stats["bands"] = {}
        for lo, hi in [(0, 15), (15, 30), (30, 45), (45, 100)]:
            sel = (true_all >= lo) & (true_all < hi)
            if sel.any():
                stats["bands"][f"{lo}-{hi} m"] = {"n": int(sel.sum()),
                                                  "mae": float(np.abs(err[sel]).mean()),
                                                  "bias": float(err[sel].mean())}
    stats["in_lane_lead_reported_inf"] = {
        f"{lo}-{hi} m": f"{c[0]}/{c[1]}" for (lo, hi), c in missed.items() if c[1]}
    stats["no_lead_in_lane_but_estimate_given"] = f"{false_in_lane[0]}/{false_in_lane[1]}"
    return stats, true_all, est_all


# --------------------------------------------------------------------------- plots

def _style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_heatmap(run_name, scenarios, rob, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(scenarios) + 1.6))
    for i, sc in enumerate(scenarios):
        for j, req in enumerate(REQUIREMENTS):
            r = rob.get(sc, {}).get(req)
            ok = r is not None and r >= 0
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9,
                                       color=PASS if ok else FAIL, alpha=0.85, lw=0))
            label = "crash" if r is None else ("+inf" if math.isinf(r) else f"{r:+.2f}")
            ax.text(j + 0.5, i + 0.5, ("sat " if ok else "UNSAT ") + label, ha="center",
                    va="center", fontsize=7.5, color="white")
    ax.set_xlim(0, len(REQUIREMENTS))
    ax.set_ylim(len(scenarios), 0)
    ax.set_xticks(np.arange(len(REQUIREMENTS)) + 0.5)
    ax.set_xticklabels(REQUIREMENTS, rotation=12, fontsize=8, color=INK)
    ax.set_yticks(np.arange(len(scenarios)) + 0.5)
    ax.set_yticklabels(scenarios, fontsize=8, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"{run_name}: requirement satisfaction (cell text = robustness at t=0)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_episode(ep, rob, path):
    import matplotlib.pyplot as plt

    tr, est = ep["trace"], ep["estimates"]
    t = tr["time_elapsed"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 1.4, 0.8]})

    ax = axes[0]
    d = np.where(np.isfinite(tr["distance_to_lead"]), tr["distance_to_lead"], np.nan)
    ax.plot(t, d, color=INK, lw=2, label="true distance")
    if est:
        te = np.arange(len(est["step"])) * DT
        raw = np.where(np.isfinite(est["raw_distance"]), est["raw_distance"], np.nan)
        ax.scatter(te, raw, s=9, color=BLUE, alpha=0.7, edgecolors="none",
                   label="estimate (raw)", zorder=3)
        ax.plot(te, est["tracked_distance"], color=ORANGE, lw=2, label="tracked")
        gaps = ~np.isfinite(est["estimate_to_controller"])
        ax.scatter(te[gaps], np.full(gaps.sum(), 1.0), marker="|", s=40, color=MUTED,
                   label="estimate = inf")
    ax.axhline(40, color=MUTED, lw=1, ls=":")
    ax.axhline(4, color=FAIL, lw=1, ls=":")
    ax.text(0.2, 41, "40 m", color=MUTED, fontsize=7)
    ax.set_ylim(0, 105)
    ax.set_ylabel("distance (m)", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper right")

    ax = axes[1]
    ax.plot(t, tr["ego_velocity"], color=BLUE, lw=2, label="ego")
    ax.plot(t, tr["lead_speed"], color=ORANGE, lw=2, label="lead")
    ax.plot(t, tr["desired_speed"], color=MUTED, lw=1, ls="--", label="desired")
    ax.axhspan(18, 22, color=AQUA, alpha=0.12, lw=0)
    ax.set_ylabel("speed (m/s)", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")

    ax = axes[2]
    if est:
        ax.step(np.arange(len(est["accel_cmd"])) * DT, est["accel_cmd"], where="post",
                color=BLUE, lw=1.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylim(-10.5, 10.5)
    ax.set_ylabel("acc command", fontsize=8, color=INK)

    ax = axes[3]
    ax.step(t, tr["mode"], where="post", color=INK, lw=1.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["CRUISING", "FOLLOWING"], fontsize=7)
    ax.set_xlabel("time (s)", fontsize=8, color=INK)

    for ax in axes:
        _style(ax)
    verdict = "  ".join(f"{r[:10]}:{'ok' if rob.get(r, -1) >= 0 else 'FAIL'}"
                        for r in REQUIREMENTS)
    axes[0].set_title(f"{ep['run']} / {ep['scenario']}    {verdict}", loc="left", fontsize=9,
                      color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_perception(true_all, est_all, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    lim = [0, max(90.0, float(np.nanmax(true_all)) + 2 if len(true_all) else 90.0)]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", label="perfect")
    ax.scatter(true_all, est_all, s=6, color=BLUE, alpha=0.35, edgecolors="none",
               label="frame")
    ax.axvline(40, color=MUTED, lw=1, ls=":")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("true distance (m)", fontsize=8)
    ax.set_ylabel("estimated distance (m)", fontsize=8)
    ax.set_title("Perception in closed loop (all runs)", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    args = parse_args()
    import matplotlib
    matplotlib.use("Agg")

    scenarios = sorted(Path(p).stem for p in glob.glob(args.scenarios))
    out = args.out
    (out / "plots" / "episodes").mkdir(parents=True, exist_ok=True)

    all_rob = {}  # run -> scenario -> req -> robustness (None = no trace)
    episodes = []
    for run_dir in args.runs:
        run = run_dir.name
        all_rob[run] = {}
        for sc in scenarios:
            log = run_dir / "logs" / f"episode-{sc}.csv"
            est_path = run_dir / "estimates" / f"episode-{sc}.csv"
            if not log.exists():
                all_rob[run][sc] = {}
                continue
            all_rob[run][sc] = evaluate_trace(log)
            episodes.append({"run": run, "scenario": sc, "trace": read_csv(log),
                             "estimates": read_csv(est_path) if est_path.exists() else {}})
        print(f"evaluated {run}")

    # results.csv
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "scenario", "requirement", "robustness", "satisfied"])
        for run, per in all_rob.items():
            for sc in scenarios:
                for req in REQUIREMENTS:
                    r = per[sc].get(req)
                    writer.writerow([run, sc, req, "" if r is None else r,
                                     int(r is not None and r >= 0)])

    def sat(run, sc, req):
        r = all_rob[run][sc].get(req)
        return r is not None and r >= 0

    scores = {run: 100.0 * np.mean([[sat(run, sc, req) for req in REQUIREMENTS]
                                    for sc in scenarios]) for run in all_rob}
    best = max(scores, key=scores.get)
    flaky = [(sc, req, [int(sat(run, sc, req)) for run in all_rob])
             for sc in scenarios for req in REQUIREMENTS
             if len({sat(run, sc, req) for run in all_rob}) > 1]

    cal = plant_calibration(episodes)
    pstats, true_all, est_all = perception_stats(episodes)
    with open(out / "calibration.json", "w") as f:
        json.dump(cal, f, indent=2)
    with open(out / "perception.json", "w") as f:
        json.dump(pstats, f, indent=2)

    # plots
    for run in all_rob:
        plot_heatmap(run, scenarios, all_rob[run], out / "plots" / f"heatmap_{run}.png")
    if len(true_all):
        plot_perception(true_all, est_all, out / "plots" / "perception_scatter.png")
    if not args.no_episode_plots:
        for ep in episodes:
            plot_episode(ep, all_rob[ep["run"]][ep["scenario"]],
                         out / "plots" / "episodes" / f"{ep['run']}_{ep['scenario']}.png")

    # summary.md
    lines = ["# Mini-Project 2 simulation summary", ""]
    lines += ["## Grade per run", "",
              "Each requirement is worth 20% (fraction of scenarios satisfied). The autograder "
              "runs three times and keeps the best run.", "",
              "| run | grade | " + " | ".join(REQUIREMENTS) + " |",
              "|---|---|" + "---|" * len(REQUIREMENTS)]
    for run in all_rob:
        fr = [np.mean([sat(run, sc, req) for sc in scenarios]) for req in REQUIREMENTS]
        lines.append(f"| {run}{' (best)' if run == best else ''} | {scores[run]:.1f} | "
                     + " | ".join(f"{x:.3f}" for x in fr) + " |")
    lines += ["", f"Mean grade over runs: **{np.mean(list(scores.values())):.1f}**, "
                  f"best: **{scores[best]:.1f}** ({best}).", ""]

    lines += ["## Failures in the best run", ""]
    fails = [(sc, req, all_rob[best][sc].get(req)) for sc in scenarios for req in REQUIREMENTS
             if not sat(best, sc, req)]
    lines += [f"- {sc}: `{req}` (robustness {'crash' if r is None else f'{r:.3f}'})"
              for sc, req, r in fails] or ["- none"]
    lines += ["", "## Results that change between runs (add margin here)", ""]
    lines += [f"- {sc}: `{req}` passes in {sum(v)}/{len(v)} runs" for sc, req, v in flaky] \
        or ["- none"]

    lines += ["", "## Smallest robustness margins (closest to failing, best run)", "",
              "(`forwardProgress` is left out: speed is a magnitude, so its margin is 0 "
              "whenever the car stands still and it cannot fail.)", ""]
    margins = sorted(((r, sc, req) for sc in scenarios for req, r in all_rob[best][sc].items()
                      if r is not None and r >= 0 and math.isfinite(r)
                      and req != "forwardProgress"))[:8]
    lines += [f"- {sc}: `{req}` margin {r:.3f}" for r, sc, req in margins] or ["- n/a"]

    lines += ["", "## Plant measured in CARLA", "", "```json", json.dumps(cal, indent=2), "```",
              "", "Compare `ego_decel_at_full_brake_cmd` with `EGO_DECEL` and "
              "`lead_max_decel_p1` with `LEAD_DECEL` in `mp2_controller/controller.py`.", ""]
    lines += ["## Perception in closed loop", "", "```json", json.dumps(pstats, indent=2),
              "```", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
