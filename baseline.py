"""Unmodified LunarLander-v3 baseline from the project specification."""
import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

ENV_ID = "LunarLander-v3"
OBSERVATIONS = ("x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg")


def evaluate(output: Path, seed: int, episodes: int, model=None, mode="baseline", record=3, human=False, wrap=None):
    output.mkdir(parents=True, exist_ok=True)
    env = gym.make(ENV_ID, render_mode="human" if human else "rgb_array")
    if wrap is not None:
        env = wrap(env)
    if record and not human:
        env = gym.wrappers.RecordVideo(env, video_folder=str(output / "videos"),
                                       episode_trigger=lambda episode: episode < record,
                                       name_prefix=mode, disable_logger=True)
    rows = []
    try:
        with (output / "steps.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["episode", "seed", "frame", "action", *OBSERVATIONS, "reward", "raw_reward", "bonus", "terminated", "truncated"])
            for episode in range(episodes):
                episode_seed = seed + episode
                obs, _ = env.reset(seed=episode_seed)
                env.action_space.seed(episode_seed)
                assert obs.shape == (8,) and env.action_space.n == 4
                total = 0.0
                raw_total = 0.0
                bonus_total = 0.0
                frame = 0
                if mode == "random":
                    print("Initial observation:", dict(zip(OBSERVATIONS, map(float, obs))), flush=True)
                while True:
                    action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0])
                    obs, reward, terminated, truncated, info = env.step(action)
                    frame += 1
                    total += float(reward)
                    original = float(info.get("original_reward", reward))
                    bonus = float(info.get("reward_bonus", 0.0))
                    raw_total += original
                    bonus_total += bonus
                    writer.writerow([episode + 1, episode_seed, frame, int(action), *map(float, obs), reward, original, bonus, terminated, truncated])
                    if mode == "random" and frame == 1:
                        print("First step:", dict(zip(OBSERVATIONS, map(float, obs))), flush=True)
                    if terminated or truncated:
                        break
                row = {"episode": episode + 1, "seed": episode_seed, "score": total, "frames": frame,
                       "terminated": bool(terminated), "truncated": bool(truncated),
                       "terminal_reward": original, "raw_score": raw_total, "bonus_total": bonus_total, "final_x": float(obs[0]),
                       "both_legs_contact": bool(obs[6] and obs[7])}
                rows.append(row)
                print(row, flush=True)
    finally:
        env.close()
    scores = np.asarray([r["score"] for r in rows])
    raw_scores = np.asarray([r["raw_score"] for r in rows])
    summary = {"environment": ENV_ID, "mode": mode, "episodes": rows,
               "mean_score": float(scores.mean()), "std_score": float(scores.std()),
               "mean_frames": float(np.mean([r["frames"] for r in rows])),
               "mean_raw_score": float(raw_scores.mean()), "wrapper_enabled": wrap is not None,
               "solved": (bool(raw_scores.mean() >= 200) if wrap is None else None)}
    (output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Mean raw score:", summary["mean_raw_score"], flush=True)
    return summary


def train(output: Path, seed: int, steps: int, wrap=None, reward_settings=None):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = gym.make(ENV_ID)
    if wrap is not None:
        env = wrap(env)
    env = Monitor(env, filename=str(output / "monitor.csv"))
    try:
        model = PPO("MlpPolicy", env, policy_kwargs={"net_arch": [64, 64]}, seed=seed,
                    device="cpu", verbose=1)
        model.set_logger(configure(str(output), ["stdout", "csv"]))
        start = time.monotonic()
        checkpoint = CheckpointCallback(save_freq=100_000, save_path=str(output / "checkpoints"),
                                        name_prefix="ppo")
        model.learn(total_timesteps=steps, callback=checkpoint)
        elapsed = time.monotonic() - start
        model.save(output / "model")
        (output / "training.json").write_text(json.dumps({"seed": seed, "requested_steps": steps,
             "actual_steps": model.num_timesteps, "elapsed_seconds": elapsed,
             "policy": "MlpPolicy", "net_arch": [64, 64], "reward_settings": reward_settings}, indent=2) + "\n")
    finally:
        env.close()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["random", "train", "evaluate"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--record", type=int, default=3)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--human", action="store_true")
    args = parser.parse_args()
    if args.mode == "train":
        train(args.output, args.seed, args.steps)
    else:
        if args.mode == "evaluate" and args.model is None:
            parser.error("--model is required in evaluate mode")
        torch.set_num_threads(1)
        model = PPO.load(args.model, device="cpu") if args.model else None
        evaluate(args.output, args.seed, args.episodes, model, args.mode, args.record, args.human)


if __name__ == "__main__":
    main()
