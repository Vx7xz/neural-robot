"""Robot tasks the teacher writes rewards for.

A task says three things:
  * what the robot sees (named state values) and what it can do (actions),
  * the goal, in plain words, for the LLM prompt,
  * the TRUE success metric ("fitness"). The fitness never uses the
    LLM-written reward, so a reward that "cheats" cannot score well.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class Task:
    name: str
    env_id: str
    goal: str
    state_names: tuple[str, ...]
    action_description: str
    fitness_description: str
    max_episode_steps: int
    # Score of one step for the true metric: (next_obs, terminated) -> 0..1
    step_score: Callable[[np.ndarray, bool], float]
    success_threshold: float

    def make_env(self) -> gym.Env:
        return gym.make(self.env_id, max_episode_steps=self.max_episode_steps)

    def state_dict(self, obs: np.ndarray) -> dict[str, float]:
        return {name: float(v) for name, v in zip(self.state_names, obs)}


_CARTPOLE_STATE = ("cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity")
_CARTPOLE_ACTIONS = "action is an int: 0 = push cart left, 1 = push cart right."
_CARTPOLE_LIMITS = (
    "The episode ends (terminated=True) if |pole_angle| > 0.2095 rad or "
    "|cart_position| > 2.4. Episodes last at most 500 steps."
)

TARGET_POSITION = 1.0
TARGET_TOLERANCE = 0.3


def _balance_score(obs: np.ndarray, terminated: bool) -> float:
    return 0.0 if terminated else 1.0


def _target_score(obs: np.ndarray, terminated: bool) -> float:
    if terminated:
        return 0.0
    return 1.0 if abs(float(obs[0]) - TARGET_POSITION) < TARGET_TOLERANCE else 0.0


TASKS: dict[str, Task] = {
    "cartpole_balance": Task(
        name="cartpole_balance",
        env_id="CartPole-v1",
        goal="Keep the pole balanced upright on the cart for as long as possible. " + _CARTPOLE_LIMITS,
        state_names=_CARTPOLE_STATE,
        action_description=_CARTPOLE_ACTIONS,
        fitness_description="fraction of the 500 steps the pole stays up",
        max_episode_steps=500,
        step_score=_balance_score,
        success_threshold=0.95,
    ),
    "cartpole_target": Task(
        name="cartpole_target",
        env_id="CartPole-v1",
        goal=(
            f"Move the cart to cart_position = {TARGET_POSITION} and keep it there "
            f"(within ±{TARGET_TOLERANCE}) while keeping the pole balanced upright. "
            "The cart starts near position 0. " + _CARTPOLE_LIMITS
        ),
        state_names=_CARTPOLE_STATE,
        action_description=_CARTPOLE_ACTIONS,
        fitness_description=(
            f"fraction of the 500 steps the pole is up AND the cart is within "
            f"±{TARGET_TOLERANCE} of {TARGET_POSITION}"
        ),
        max_episode_steps=500,
        step_score=_target_score,
        success_threshold=0.8,
    ),
}


def get_task(name: str) -> Task:
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"unknown task {name!r}; choose from {sorted(TASKS)}") from None
