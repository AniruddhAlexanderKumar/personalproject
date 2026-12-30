"""Exactly the three reward experiments specified in the Google Doc.

Numeric thresholds and the small time charge are required caller inputs because
no numerical values for them are supplied in the document.
"""
import math
from enum import Enum

import gymnasium as gym


class RewardMode(str, Enum):
    TIME = "time"
    FLAWED = "flawed"
    CORRECTED = "corrected"


class RewardShaping(gym.Wrapper):
    """Only adjust the reward; leave observations, actions and physics unchanged."""

    def __init__(self, env, mode, time_penalty, upright_threshold=None, speed_threshold=None):
        super().__init__(env)
        self.mode = RewardMode(mode)
        self.time_penalty = float(time_penalty)
        if not math.isfinite(self.time_penalty) or self.time_penalty <= 0:
            raise ValueError("time_penalty must be a finite positive fee")
        self.upright_threshold = upright_threshold
        self.speed_threshold = speed_threshold
        if self.mode != RewardMode.TIME:
            for value in (upright_threshold, speed_threshold):
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError("Provide positive finite upright and speed thresholds")
        self.previous_upright_slow = None

    def upright_slow(self, obs):
        """An upright angle and low translational speed, using original observations."""
        return float(abs(float(obs[4])) < self.upright_threshold and
                     math.hypot(float(obs[2]), float(obs[3])) < self.speed_threshold)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_upright_slow = (self.upright_slow(obs) if self.mode == RewardMode.CORRECTED else None)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        bonus = 0.0
        if self.mode == RewardMode.FLAWED:
            bonus = self.upright_slow(obs)
        elif self.mode == RewardMode.CORRECTED:
            current = self.upright_slow(obs)
            bonus = current - self.previous_upright_slow
            self.previous_upright_slow = current
        # The same fee applies in all three variants. No other reward terms.
        shaped = float(reward) - self.time_penalty + bonus
        info = dict(info, original_reward=float(reward), reward_bonus=bonus,
                    reward_time_penalty=-self.time_penalty)
        return obs, shaped, terminated, truncated, info
