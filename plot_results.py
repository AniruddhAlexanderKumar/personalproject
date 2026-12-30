"""Plot actual SB3 ep_rew_mean values and compare unwrapped evaluation results."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    root = args.results
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for log in sorted(root.glob("*/progress.csv")):
        with log.open() as handle:
            points = [(int(float(r["time/total_timesteps"])), float(r["rollout/ep_rew_mean"]))
                      for r in csv.DictReader(handle) if r.get("rollout/ep_rew_mean") and r.get("time/total_timesteps")]
        if points:
            ax.plot(*zip(*points), label=log.parent.name)
    ax.set(xlabel="Environment steps", ylabel="ep_rew_mean (training reward)", title="PPO training reward by experiment")
    if ax.lines:
        ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(root / "training-curves.png", dpi=160)
    plt.close(fig)
    rows = []
    for f in sorted(root.glob("*/evaluation.json")) + sorted(root.glob("*/raw-eval/evaluation.json")):
        result = json.loads(f.read_text())
        rows.append({"run": str(f.parent.relative_to(root)), "attempts": len(result["episodes"]),
                     "mean_raw_score": result.get("mean_raw_score", result["mean_score"]),
                     "std_score": result["std_score"], "mean_frames": result["mean_frames"],
                     "solved": result["solved"]})
    if rows:
        with (root / "comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar([r["run"] for r in rows], [r["mean_raw_score"] for r in rows])
        ax.axhline(200, color="black", linestyle="--", label="Solved criterion (200)")
        ax.set(ylabel="Mean raw score", title="Evaluation without reward wrapper")
        ax.tick_params(axis="x", labelrotation=35); ax.legend(); fig.tight_layout()
        fig.savefig(root / "raw-evaluation.png", dpi=160)


if __name__ == "__main__":
    main()
