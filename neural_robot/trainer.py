"""Train a robot policy with a given reward, and score it with the TRUE metric.

``TrainingRun`` is the interface the search code uses:
    run.train(steps)      -> keep training (continues, never restarts)
    run.evaluate()        -> Score(fitness, survival) on the true task metric
    run.steps_trained     -> compute spent so far
    run.failed / error    -> the reward crashed during training
    run.reward_stats()    -> average reward parts per training stage (LLM feedback)

Phase 1 implements it with Stable-Baselines3 PPO on a CPU simulator.
Phase 3 will add an Isaac Lab implementation of the same interface.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

import gymnasium as gym
import numpy as np

from .reward_code import RewardFunction
from .tasks import Task


@dataclass(frozen=True, order=True)
class Score:
    fitness: float  # true task metric, 0..1
    survival: float  # fraction of max episode length survived; tie-breaker early on


class TrainingRun(Protocol):
    steps_trained: int
    failed: bool
    error: str | None

    def train(self, steps: int) -> None: ...
    def evaluate(self) -> Score: ...
    def reward_stats(self) -> list[dict[str, float]]: ...


class LLMRewardWrapper(gym.Wrapper):
    """Replace the environment's reward with the LLM-written one and log its parts."""

    def __init__(self, env: gym.Env, task: Task, reward_fn: RewardFunction):
        super().__init__(env)
        self.task = task
        self.reward_fn = reward_fn
        self._prev_obs = None
        self.sums: dict[str, float] = defaultdict(float)
        self.count = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_obs = obs
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        total, parts = self.reward_fn(
            self.task.state_dict(self._prev_obs), int(action), self.task.state_dict(obs), bool(terminated)
        )
        self._prev_obs = obs
        self.sums["total"] += total
        for k, v in parts.items():
            self.sums[k] += v
        self.count += 1
        return obs, total, terminated, truncated, info

    def pop_stats(self) -> tuple[dict[str, float], int]:
        sums, count = dict(self.sums), self.count
        self.sums, self.count = defaultdict(float), 0
        return sums, count


def evaluate_policy(policy, task: Task, episodes: int = 10, seed: int = 10_000) -> Score:
    """Run the policy on the plain environment and measure the true task metric."""
    env = task.make_env()
    fitness, survival = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        score, steps, done = 0.0, 0, False
        while not done:
            action = policy(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            score += task.step_score(obs, bool(terminated))
            steps += 1
            done = terminated or truncated
        fitness.append(score / task.max_episode_steps)
        survival.append(steps / task.max_episode_steps)
    env.close()
    return Score(round(float(np.mean(fitness)), 4), round(float(np.mean(survival)), 4))


def _get_rng_state():
    import random

    import torch

    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _set_rng_state(state) -> None:
    import random

    import torch

    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


class SB3Run:
    """PPO training on CPU with Stable-Baselines3 (Phase 1 stand-in for Isaac Lab)."""

    def __init__(self, task: Task, reward_fn: RewardFunction, seed: int = 0, n_envs: int = 4, eval_episodes: int = 10):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv

        torch.set_num_threads(1)  # small networks: one thread is fastest
        self.task = task
        self.eval_episodes = eval_episodes
        self.steps_trained = 0
        self.failed = False
        self.error: str | None = None
        self._stats: list[dict[str, float]] = []

        def make(i):
            def _init():
                env = LLMRewardWrapper(task.make_env(), task, reward_fn)
                env.reset(seed=seed * 1000 + i)
                return env

            return _init

        self.vec_env = DummyVecEnv([make(i) for i in range(n_envs)])
        self.model = PPO(
            "MlpPolicy", self.vec_env, n_steps=256, batch_size=256, seed=seed, device="cpu", verbose=0
        )
        # PPO uses the global random generators. Keep a private copy per run so that
        # training several runs in turns (halving) gives exactly the same result as
        # training each one in a single go (full). Without this the comparison is unfair.
        self._rng_state = _get_rng_state()

    def train(self, steps: int) -> None:
        if self.failed or steps <= 0:
            return
        outside = _get_rng_state()
        _set_rng_state(self._rng_state)
        try:
            self.model.learn(steps, reset_num_timesteps=False)
        except Exception as e:  # the reward crashed on a state validation did not hit
            self.failed = True
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self._rng_state = _get_rng_state()
            _set_rng_state(outside)
        self.steps_trained = int(self.model.num_timesteps)
        self._snapshot()

    def _snapshot(self) -> None:
        sums: dict[str, float] = defaultdict(float)
        count = 0
        for env in self.vec_env.envs:
            s, c = env.pop_stats()
            count += c
            for k, v in s.items():
                sums[k] += v
        if count:
            entry = {k: round(v / count, 4) for k, v in sums.items()}
            entry["steps"] = self.steps_trained
            self._stats.append(entry)

    def evaluate(self) -> Score:
        if self.failed:
            return Score(0.0, 0.0)

        def policy(obs):
            action, _ = self.model.predict(obs, deterministic=True)
            return int(action)

        return evaluate_policy(policy, self.task, episodes=self.eval_episodes)

    def reward_stats(self) -> list[dict[str, float]]:
        return list(self._stats)
