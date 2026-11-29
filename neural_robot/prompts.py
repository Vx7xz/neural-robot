"""Prompts for the teacher LLM. Kept short and explicit for small local models."""

from __future__ import annotations

import json

from .mock_rewards import FIX_REQUEST_MARKER
from .reward_code import FUNCTION_NAME
from .search import CandidateResult
from .tasks import Task

SYSTEM = """You are a reward engineer for robot reinforcement learning.
You write Python reward functions that make a robot learn a task quickly and reliably.
Reply with ONE Python code block and nothing else."""


def _task_block(task: Task) -> str:
    names = ", ".join(f'"{n}"' for n in task.state_names)
    return f"""TASK
{task.goal}

The robot is trained with PPO. Your function is called once per simulation step:

def {FUNCTION_NAME}(state, action, next_state, terminated):
    # state, next_state: dict with keys {names} (floats)
    # {task.action_description}
    # terminated: True if this step ended the episode by failure
    # return (total_reward, components) where components is a dict of the named parts
    ...

Success is measured by: {task.fitness_description}.

RULES
- Only `math` and `numpy` (as np) may be imported.
- Return a float total and a dict of float components; no NaN or inf.
- Keep the reward per step roughly between -10 and 10.
- Prefer smooth, dense rewards (for example math.exp(-k * error**2)) over all-or-nothing rewards.
- A reward that is always negative can teach the robot to end episodes early. Avoid it."""


def initial_messages(task: Task) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _task_block(task) + "\n\nWrite the reward function."},
    ]


def _describe(result: CandidateResult) -> str:
    lines = [
        f"- true success score: {result.score.fitness:.3f} (0 = never, 1 = always)",
        f"- fraction of the episode survived: {result.score.survival:.3f}",
        f"- training steps: {result.steps}",
    ]
    if result.reward_stats:
        lines.append("- average reward components per step at each training stage:")
        for entry in result.reward_stats[-4:]:
            parts = {k: v for k, v in entry.items() if k != "steps"}
            lines.append(f"    at {entry['steps']} steps: {json.dumps(parts)}")
    return "\n".join(lines)


def feedback_messages(task: Task, best_source: str, best: CandidateResult, round_summary: list[str]) -> list[dict[str, str]]:
    """Eureka-style reflection: show the best reward so far and how training went."""
    tips = """HOW TO IMPROVE
- If the success score is near 0, the reward does not lead to the goal: rewrite it.
- If a component barely changes during training, rescale it or remove it.
- If one component is much bigger than the others, it dominates: rescale it.
- If the episode is survived but success is low, reward the goal more strongly."""
    content = (
        _task_block(task)
        + "\n\nBEST REWARD SO FAR\n```python\n"
        + best_source.strip()
        + "\n```\n\nRESULTS OF TRAINING WITH IT\n"
        + _describe(best)
        + "\n\nOTHER CANDIDATES THIS ROUND\n"
        + ("\n".join(round_summary) or "(none)")
        + "\n\n"
        + tips
        + "\n\nWrite an improved reward function."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def fix_messages(previous: list[dict[str, str]], reply: str, error: str) -> list[dict[str, str]]:
    return previous + [
        {"role": "assistant", "content": reply},
        {
            "role": "user",
            "content": f"{FIX_REQUEST_MARKER}\nError: {error}\n"
            f"Fix the problem and reply with the complete corrected `{FUNCTION_NAME}` in one Python code block.",
        },
    ]
