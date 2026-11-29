"""Turn LLM text into a checked, callable reward function.

Small local models often write broken code, so every reward goes through:
  1. extract   - pull the ``compute_reward`` function out of the reply
  2. compile   - run it in a namespace that only offers math and numpy
  3. validate  - call it on real states from random play; it must return a
                 finite number (plus optional named parts) and be fast
If any step fails, the error text is sent back to the LLM to fix.

Note: the restricted namespace stops accidents (stray imports, file access
through builtins), it is NOT a security sandbox. Only run models you trust.
"""

from __future__ import annotations

import builtins
import math
import re
import signal
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .tasks import Task

FUNCTION_NAME = "compute_reward"
ALLOWED_MODULES = {"math": math, "numpy": np}

_SAFE_BUILTIN_NAMES = (
    "abs all any bool dict enumerate float int isinstance len list max min pow "
    "range round sorted sum tuple zip ValueError ZeroDivisionError True False None"
).split()


class RewardCodeError(Exception):
    """The reward code is unusable. The message is written for the LLM."""


@dataclass
class RewardFunction:
    source: str
    fn: Callable[..., Any] = field(repr=False)

    def __call__(
        self,
        state: dict[str, float],
        action: int,
        next_state: dict[str, float],
        terminated: bool,
    ) -> tuple[float, dict[str, float]]:
        out = self.fn(state, action, next_state, terminated)
        return _normalize_output(out)


def _normalize_output(out: Any) -> tuple[float, dict[str, float]]:
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
        total, parts = out
    else:
        total, parts = out, {}
    try:
        total = float(total)
    except (TypeError, ValueError):
        raise RewardCodeError(
            f"compute_reward must return a number or (number, dict); got {type(out).__name__}"
        ) from None
    if not math.isfinite(total):
        raise RewardCodeError(f"compute_reward returned a non-finite reward: {total}")
    clean: dict[str, float] = {}
    for k, v in parts.items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise RewardCodeError(f"reward component {k!r} is not a number: {v!r}") from None
        if not math.isfinite(fv):
            raise RewardCodeError(f"reward component {k!r} is not finite: {fv}")
        clean[str(k)] = fv
    return total, clean


def extract_code(text: str) -> str:
    """Return the Python code that defines ``compute_reward`` in an LLM reply."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL)
    for block in blocks:
        if f"def {FUNCTION_NAME}" in block:
            return block.strip() + "\n"
    idx = text.find(f"def {FUNCTION_NAME}")
    if idx == -1:
        raise RewardCodeError(f"No function named `{FUNCTION_NAME}` was found in the reply.")
    # no code fence: take the paragraph holding the function (keeps imports just above it)
    start = text.rfind("\n\n", 0, idx)
    return text[start + 1 if start != -1 else 0 :].strip() + "\n"


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"import of {name!r} is not allowed; only math and numpy may be used")
    return builtins.__import__(name, globals, locals, fromlist, level)


def compile_reward(source: str) -> RewardFunction:
    safe_builtins = {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _restricted_import
    namespace: dict[str, Any] = {"__builtins__": safe_builtins, "math": math, "np": np, "numpy": np}
    try:
        code = compile(source, "<reward>", "exec")
        exec(code, namespace)  # noqa: S102 - restricted namespace, see module docstring
    except SyntaxError as e:
        raise RewardCodeError(f"SyntaxError on line {e.lineno}: {e.msg}") from None
    except Exception as e:  # anything raised at definition time
        raise RewardCodeError(f"{type(e).__name__} while loading the code: {e}") from None
    fn = namespace.get(FUNCTION_NAME)
    if not callable(fn):
        raise RewardCodeError(f"The code does not define a function `{FUNCTION_NAME}`.")
    return RewardFunction(source=source, fn=fn)


class _Timeout(Exception):
    pass


def _short_traceback(e: BaseException) -> str:
    frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "<reward>"]
    where = f" (line {frames[-1].lineno})" if frames else ""
    return f"{type(e).__name__}{where}: {e}"


def validate(rf: RewardFunction, task: Task, steps: int = 300, seed: int = 0, time_limit_s: float = 5.0) -> None:
    """Call the reward on real states from random play. Raise RewardCodeError on any problem."""
    env = task.make_env()
    rng = np.random.default_rng(seed)
    use_alarm = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()

    def on_alarm(signum, frame):
        raise _Timeout()

    old_handler = signal.signal(signal.SIGALRM, on_alarm) if use_alarm else None
    if use_alarm:
        signal.setitimer(signal.ITIMER_REAL, time_limit_s)
    deadline = time.perf_counter() + time_limit_s
    try:
        obs, _ = env.reset(seed=seed)
        for _ in range(steps):
            # Windows has no SIGALRM: check the clock between calls instead
            # (catches slow rewards; only a never-ending loop can still hang)
            if time.perf_counter() > deadline:
                raise _Timeout()
            action = int(rng.integers(env.action_space.n))
            next_obs, _, terminated, truncated, _ = env.step(action)
            try:
                rf(task.state_dict(obs), action, task.state_dict(next_obs), bool(terminated))
            except RewardCodeError:
                raise
            except _Timeout:
                raise
            except Exception as e:
                raise RewardCodeError(f"compute_reward crashed: {_short_traceback(e)}") from None
            obs = next_obs
            if terminated or truncated:
                obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
    except _Timeout:
        raise RewardCodeError(
            f"compute_reward is too slow: {steps} calls took more than {time_limit_s}s "
            "(avoid loops; it is called once per simulation step)"
        ) from None
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        env.close()


def load_reward(source: str, task: Task) -> RewardFunction:
    """compile + validate in one call."""
    rf = compile_reward(source)
    validate(rf, task)
    return rf
