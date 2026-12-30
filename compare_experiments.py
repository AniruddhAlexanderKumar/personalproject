"""Report only recorded evaluation results; no conclusions from shaped score alone."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def diagnostics(evaluation_dir, angle_limit, speed_limit):
    """Count existing upright/slow frames while neither leg contacts the ground."""
    counts = {}
    streaks = {}
    current = {}
    with (evaluation_dir / "steps.csv").open() as stream:
        for row in csv.DictReader(stream):
            ep = int(row["episode"])
            qualifies = (abs(float(row["angle"])) < angle_limit and
                         math.hypot(float(row["vx"]), float(row["vy"])) < speed_limit and
                         float(row["left_leg"]) == 0 and float(row["right_leg"]) == 0)
            counts[ep] = counts.get(ep, 0) + int(qualifies)
            current[ep] = current.get(ep, 0) + 1 if qualifies else 0
            streaks[ep] = max(streaks.get(ep, 0), current[ep])
    return {"mean_upright_slow_airborne_frames": mean(counts.values()),
            "longest_upright_slow_airborne_streak_frames": max(streaks.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--settings", type=Path, default=Path("approved-settings.json"))
    args = p.parse_args()
    settings = json.loads(args.settings.read_text())
    records = []
    for directory in [args.results / "random", *sorted(args.results.glob("*-*"))]:
        raw_dir = directory if directory.name == "random" else directory / "raw-eval"
        raw_file = raw_dir / "evaluation.json"
        if not raw_file.is_file():
            continue
        raw = json.loads(raw_file.read_text())
        episodes = raw["episodes"]
        raw_mean = raw.get("mean_raw_score", raw["mean_score"])
        wrapped_file = directory / "shaped-eval" / "evaluation.json"
        shaped_mean = None if not wrapped_file.exists() else json.loads(wrapped_file.read_text())["mean_score"]
        record = {"run": directory.name, "attempts": len(episodes), "mean_raw_score": raw_mean,
                  "mean_shaped_score": shaped_mean, "mean_frames": raw["mean_frames"],
                  "raw_score_solved": len(episodes) >= 10 and raw_mean >= 200,
                  "safe_rest_terminal_count": sum(r["terminated"] and r["terminal_reward"] == 100 for r in episodes),
                  "failure_terminal_count": sum(r["terminated"] and r["terminal_reward"] == -100 for r in episodes),
                  "time_limit_count": sum(r["truncated"] for r in episodes)}
        record.update(diagnostics(raw_dir, settings["upright_threshold"], settings["speed_threshold"]))
        records.append(record)
    output = args.results / "experimental-comparison.csv"
    if records:
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader(); writer.writerows(records)
    for rec in records:
        print(json.dumps(rec))
    print("Airborne upright/slow statistics are diagnostic observations, not an additional reward or proof of hovering.")


if __name__ == "__main__":
    main()
