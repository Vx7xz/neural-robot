"""Example LLM replies for ``MockLLM`` (pipeline testing only).

The pool deliberately mixes good, weak, "cheating" and broken rewards, the
same mix a small local model tends to produce.
"""

from __future__ import annotations

FIX_REQUEST_MARKER = "Your reward function could not be used."

_TARGET_POOL = {
    "gaussian_target": '''
import math

def compute_reward(state, action, next_state, terminated):
    distance = next_state["cart_position"] - 1.0
    near_target = math.exp(-4.0 * distance ** 2)
    alive = 0.1
    fall = -1.0 if terminated else 0.0
    return near_target + alive + fall, {"near_target": near_target, "alive": alive, "fall": fall}
''',
    "gaussian_target_calm": '''
import math

def compute_reward(state, action, next_state, terminated):
    distance = next_state["cart_position"] - 1.0
    near_target = math.exp(-4.0 * distance ** 2)
    calm = -0.05 * abs(next_state["pole_angular_velocity"])
    fall = -2.0 if terminated else 0.0
    total = near_target + 0.1 + calm + fall
    return total, {"near_target": near_target, "calm": calm, "fall": fall}
''',
    "linear_distance": '''
def compute_reward(state, action, next_state, terminated):
    distance = abs(next_state["cart_position"] - 1.0)
    fall = -5.0 if terminated else 0.0
    return 1.0 - distance + fall, {"distance": -distance, "fall": fall}
''',
    "alive_only": '''
def compute_reward(state, action, next_state, terminated):
    return 1.0, {"alive": 1.0}
''',
    "negative_only": '''
def compute_reward(state, action, next_state, terminated):
    # always negative: the policy learns that ending the episode early is best
    distance = abs(next_state["cart_position"] - 1.0)
    return -distance, {"distance": -distance}
''',
    "syntax_error": '''
def compute_reward(state, action, next_state, terminated)
    return 1.0
''',
    "wrong_key": '''
def compute_reward(state, action, next_state, terminated):
    return -abs(next_state["position"] - 1.0)
''',
    "progress_shaping": '''
import math

def compute_reward(state, action, next_state, terminated):
    before = abs(state["cart_position"] - 1.0)
    after = abs(next_state["cart_position"] - 1.0)
    progress = 5.0 * (before - after)
    upright = 0.2 * math.cos(next_state["pole_angle"] * 5)
    fall = -1.0 if terminated else 0.0
    return progress + upright + fall, {"progress": progress, "upright": upright, "fall": fall}
''',
}

_BALANCE_POOL = {
    "alive": '''
def compute_reward(state, action, next_state, terminated):
    return (0.0 if terminated else 1.0), {"alive": 0.0 if terminated else 1.0}
''',
    "upright": '''
import math

def compute_reward(state, action, next_state, terminated):
    upright = math.cos(next_state["pole_angle"])
    return upright - (1.0 if terminated else 0.0), {"upright": upright}
''',
    "negative_only": '''
def compute_reward(state, action, next_state, terminated):
    return -abs(next_state["pole_angle"]), {"angle": -abs(next_state["pole_angle"])}
''',
    "runtime_error": '''
def compute_reward(state, action, next_state, terminated):
    return 1.0 / (next_state["cart_velocity"] - next_state["cart_velocity"])
''',
}

_POOLS = {"cartpole_target": _TARGET_POOL, "cartpole_balance": _BALANCE_POOL}

FIXED_REPLY = {
    "cartpole_target": _TARGET_POOL["gaussian_target"],
    "cartpole_balance": _BALANCE_POOL["alive"],
}


def pool_for(task_name: str) -> list[str]:
    if task_name not in _POOLS:
        raise ValueError(f"MockLLM has no examples for task {task_name!r}")
    return list(_POOLS[task_name].values())


def wrap(code: str) -> str:
    return f"Here is my reward function.\n\n```python{code}```\n"
