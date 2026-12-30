"""Train one specified reward experiment and evaluate raw and shaped scores."""
import argparse
from pathlib import Path
import torch
from stable_baselines3 import PPO
from baseline import train, evaluate
from reward_wrapper import RewardShaping, RewardMode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=[m.value for m in RewardMode])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--eval-seed", type=int, default=10000)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--time-penalty", type=float, required=True)
    p.add_argument("--upright-threshold", type=float)
    p.add_argument("--speed-threshold", type=float)
    p.add_argument("--record", type=int, default=3)
    args = p.parse_args()
    settings = {"mode": args.mode, "time_penalty": args.time_penalty,
                "upright_threshold": args.upright_threshold, "speed_threshold": args.speed_threshold}
    if args.episodes < 10:
        p.error("Evaluation requires at least ten episodes")
    def wrap(env):
        return RewardShaping(env, **settings)
    train(args.output, args.seed, args.steps, wrap, settings)
    torch.set_num_threads(1)
    model = PPO.load(args.output / "model.zip", device="cpu")
    # Same held-out seeds, first with the experiment's rewards, then without them.
    evaluate(args.output / "shaped-eval", args.eval_seed, args.episodes, model,
             args.mode + "-shaped", args.record, wrap=wrap)
    evaluate(args.output / "raw-eval", args.eval_seed, args.episodes, model,
             args.mode + "-raw", args.record)


if __name__ == "__main__":
    main()
