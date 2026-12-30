"""Run the documented baseline -> fee -> flawed -> corrected procedure per seed.

The two seed sequences are independent and may run concurrently. An already
running baseline is awaited rather than replaced. All completed runs are retained.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from baseline import ENV_ID


def invoke(arguments, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        subprocess.run([sys.executable, *arguments], stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--settings", type=Path, default=Path("approved-settings.json"))
    p.add_argument("--await-existing-baseline", action="store_true", help="Wait for a separately started baseline run")
    args = p.parse_args()
    conf = json.loads(args.settings.read_text())
    assert conf["environment"] == ENV_ID
    root = args.results
    assert (root / "random" / "evaluation.json").exists(), "First execute the random-agent demonstration"
    seed = args.seed
    base = root / f"baseline-{seed}"
    train_steps = str(conf["requested_training_steps"])
    eval_args = ["--seed", str(conf["evaluation_first_seed"]), "--episodes", str(conf["evaluation_episodes"])]

    if args.await_existing_baseline:
        print(f"Seed {seed}: waiting for existing baseline to finish", flush=True)
        progress = base / "progress.csv"
        while not (base / "training.json").exists():
            if progress.exists() and time.time() - progress.stat().st_mtime > 300:
                raise RuntimeError(f"Baseline progress has not changed for 5 minutes: {progress}")
            time.sleep(10)
    else:
        if base.exists() and (base / "progress.csv").exists():
            raise FileExistsError(f"Existing baseline logs: {base}. Use --await-existing-baseline only for a running or complete baseline.")
        invoke(["baseline.py", "train", "--seed", str(seed), "--steps", train_steps,
                "--output", str(base)], base / "train.log")
    if not (base / "model.zip").is_file():
        raise FileNotFoundError("Expected completed baseline model")
    print(f"Seed {seed}: evaluating baseline on original rewards", flush=True)
    invoke(["baseline.py", "evaluate", "--model", str(base / "model.zip"),
            "--output", str(base / "raw-eval"), "--record", "3", *eval_args], base / "evaluate.log")
    for mode in ["time", "flawed", "corrected"]:
        dest = root / f"{mode}-{seed}"
        if (dest / "progress.csv").exists():
            raise FileExistsError(f"Existing experiment logs: {dest}. Preserve them before restarting.")
        print(f"Seed {seed}: training and evaluating {mode}", flush=True)
        invoke(["experiments.py", mode, "--seed", str(seed), "--steps", train_steps,
                "--output", str(dest), "--eval-seed", str(conf["evaluation_first_seed"]),
                "--episodes", str(conf["evaluation_episodes"]), "--time-penalty", str(conf["time_penalty"]),
                "--upright-threshold", str(conf["upright_threshold"]), "--speed-threshold", str(conf["speed_threshold"]),
                "--record", "10" if mode == "flawed" else "3"], dest / "train-eval.log")
        result = json.loads((dest / "raw-eval" / "evaluation.json").read_text())
        print(f"Seed {seed}, {mode}: wrapper-disabled mean {result['mean_raw_score']:.3f}", flush=True)

    print(f"Seed {seed}: complete", flush=True)


if __name__ == "__main__":
    main()
