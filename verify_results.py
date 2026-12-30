"""Verify completed artifacts and report the exact raw-score benchmark result."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import zipfile
import gymnasium as gym
import stable_baselines3
import torch
from stable_baselines3 import PPO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--settings", type=Path, default=Path("approved-settings.json"))
    args = p.parse_args()
    conf = json.loads(args.settings.read_text())
    torch.set_num_threads(1)
    checks = {"environment": gym.__version__, "stable_baselines3": stable_baselines3.__version__,
              "pytorch": torch.__version__, "runs": [], "errors": []}
    for seed in conf["training_seeds"]:
        for mode in ("baseline", "time", "flawed", "corrected"):
            path = args.results / f"{mode}-{seed}"
            try:
                assert (path / "training.json").is_file(), "missing training metadata"
                train = json.loads((path / "training.json").read_text())
                assert train["requested_steps"] == conf["requested_training_steps"]
                assert train["actual_steps"] >= train["requested_steps"]
                assert train["seed"] == seed
                assert zipfile.is_zipfile(path / "model.zip"), "invalid or absent model archive"
                model = PPO.load(path / "model.zip", device="cpu")
                assert model.observation_space.shape == (8,) and model.action_space.n == 4
                for layer in [model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net]:
                    assert [l.out_features for l in layer if isinstance(l, torch.nn.Linear)] == [64, 64]
                assert (path / "progress.csv").is_file() and (path / "monitor.csv").is_file(), "missing training logs"
                raw_eval = json.loads((path / "raw-eval" / "evaluation.json").read_text())
                assert raw_eval["wrapper_enabled"] is False
                assert len(raw_eval["episodes"]) >= 10
                expected = list(range(conf["evaluation_first_seed"], conf["evaluation_first_seed"] + conf["evaluation_episodes"]))
                assert [r["seed"] for r in raw_eval["episodes"]] == expected
                for ep in raw_eval["episodes"]:
                    assert math.isclose(ep["score"], ep["raw_score"], abs_tol=1e-9)
                    assert ep["frames"] <= 1000
                average = mean(r["raw_score"] for r in raw_eval["episodes"])
                assert math.isclose(average, raw_eval["mean_raw_score"], abs_tol=1e-9)
                assert raw_eval["solved"] == (average >= 200)
                assert any((path / "raw-eval" / "videos").glob("*.mp4")), "missing evaluation recordings"
                if mode != "baseline":
                    shaped_eval = json.loads((path / "shaped-eval" / "evaluation.json").read_text())
                    assert shaped_eval["wrapper_enabled"] is True and shaped_eval["solved"] is None
                    assert len(shaped_eval["episodes"]) >= 10
                    assert any((path / "shaped-eval" / "videos").glob("*.mp4")), "missing shaped recordings"
                checks["runs"].append({"run": path.name, "validated": True, "mean_raw_score": average,
                                       "solved": average >= 200, "evaluation_attempts": len(raw_eval["episodes"])})
            except (AssertionError, OSError, ValueError, KeyError) as exc:
                checks["errors"].append({"run": path.name, "error": str(exc) or type(exc).__name__})
    checks["all_artifacts_validated"] = not checks["errors"]
    output = args.results / "final-verification.json"
    output.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    if checks["errors"]:
        sys_exit = 1
    else:
        sys_exit = 0
    raise SystemExit(sys_exit)


if __name__ == "__main__":
    main()
