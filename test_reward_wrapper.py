"""Verify reward adjustment and Gymnasium API without changing the simulator."""
import unittest
import gymnasium as gym
import numpy as np
from reward_wrapper import RewardShaping


class ScriptedEnv(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, (8,), dtype=np.float32)
    action_space = gym.spaces.Discrete(4)

    @staticmethod
    def state(good):
        return np.array([0, 1, 0, 0 if good else 1, 0, 0, 0, 0], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.index = 0
        return self.state(False), {"example": True}

    def step(self, action):
        self.index += 1
        return self.state(self.index in (1, 2)), 2.0, self.index == 3, False, {"action": action}


class RewardTests(unittest.TestCase):
    def test_modes(self):
        # Values are arbitrary unit-test fixtures, NOT experiment settings.
        for mode, expected in [("time", [1.9, 1.9, 1.9]), ("flawed", [2.9, 2.9, 1.9]),
                               ("corrected", [2.9, 1.9, 0.9])]:
            with self.subTest(mode=mode):
                env = RewardShaping(ScriptedEnv(), mode, 0.1, 0.2, 0.2)
                obs, info = env.reset(seed=1)
                self.assertTrue(info["example"])
                for i, target in enumerate(expected):
                    obs, reward, terminated, truncated, info = env.step(2)
                    np.testing.assert_array_equal(obs, ScriptedEnv.state(i < 2))
                    self.assertAlmostEqual(reward, target)
                    self.assertEqual(terminated, i == 2)
                    self.assertFalse(truncated)
                    self.assertEqual(info["original_reward"], 2.0)
                    self.assertEqual(info["action"], 2)
                env.reset()
                self.assertAlmostEqual(env.step(2)[1], expected[0])

    def test_real_environment_unchanged(self):
        # Real approved settings; identical seeded actions must produce precisely
        # the same simulator trajectory and episode boundaries for every mode.
        for mode in ("time", "flawed", "corrected"):
            with self.subTest(mode=mode):
                base = gym.make("LunarLander-v3")
                wrapped = RewardShaping(gym.make("LunarLander-v3"), mode, 0.05, 0.10, 0.20)
                try:
                    a, _ = base.reset(seed=10)
                    b, _ = wrapped.reset(seed=10)
                    np.testing.assert_array_equal(a, b)
                    self.assertEqual(base.spec.max_episode_steps, 1000)
                    self.assertEqual(wrapped.action_space.n, 4)
                    self.assertEqual(wrapped.observation_space.shape, (8,))
                    rng = np.random.default_rng(10)
                    for _ in range(1000):
                        action = int(rng.integers(4))
                        a, raw, end, cut, _ = base.step(action)
                        b, shaped, end2, cut2, info = wrapped.step(action)
                        np.testing.assert_array_equal(a, b)
                        self.assertAlmostEqual(raw, info["original_reward"])
                        self.assertAlmostEqual(raw - 0.05 + info["reward_bonus"], shaped)
                        self.assertEqual((end, cut), (end2, cut2))
                        if end or cut:
                            break
                    self.assertTrue(end or cut)
                finally:
                    base.close()
                    wrapped.close()



if __name__ == "__main__":
    unittest.main()
