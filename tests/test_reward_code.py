import pytest

from neural_robot.reward_code import RewardCodeError, compile_reward, extract_code, load_reward
from neural_robot.tasks import get_task

TASK = get_task("cartpole_target")
GOOD = '''
import math
def compute_reward(state, action, next_state, terminated):
    d = next_state["cart_position"] - 1.0
    return math.exp(-d * d), {"near": math.exp(-d * d)}
'''


def test_extract_from_code_fence():
    text = "Sure!\n```python\n" + GOOD + "```\nHope it helps."
    assert "def compute_reward" in extract_code(text)
    assert "Hope" not in extract_code(text)


def test_extract_without_fence():
    assert "import math" in extract_code("Here it is:\n" + GOOD)


def test_extract_missing_function():
    with pytest.raises(RewardCodeError, match="No function"):
        extract_code("I cannot help with that.")


def test_good_reward_loads_and_returns_parts():
    rf = load_reward(GOOD, TASK)
    s = {n: 0.0 for n in TASK.state_names}
    total, parts = rf(s, 0, {**s, "cart_position": 1.0}, False)
    assert total == pytest.approx(1.0) and parts == {"near": pytest.approx(1.0)}


def test_plain_number_return_is_accepted():
    rf = compile_reward("def compute_reward(s, a, n, t):\n    return 2\n")
    assert rf({}, 0, {}, False) == (2.0, {})


@pytest.mark.parametrize("source, message", [
    ("def compute_reward(s, a, n, t)\n    return 1\n", "SyntaxError"),
    ("import os\ndef compute_reward(s, a, n, t):\n    return 1\n", "not allowed"),
    ("def other(s, a, n, t):\n    return 1\n", "does not define"),
    ("def compute_reward(s, a, n, t):\n    return open('x')\n", "NameError"),
    ("def compute_reward(s, a, n, t):\n    return n['position']\n", "KeyError"),
    ("def compute_reward(s, a, n, t):\n    return float('nan')\n", "non-finite"),
    ("def compute_reward(s, a, n, t):\n    return 1.0, {'x': float('inf')}\n", "not finite"),
    ("def compute_reward(s, a, n, t):\n    return 'high'\n", "must return a number"),
])
def test_bad_rewards_are_rejected_with_a_clear_message(source, message):
    with pytest.raises(RewardCodeError, match=message):
        load_reward(source, TASK)


def test_slow_reward_is_rejected():
    # slow but finite, so it is caught on Windows (clock check) as well as Linux (alarm)
    slow = "def compute_reward(s, a, n, t):\n    x = 0\n    for i in range(10**5):\n        x += i\n    return 0.0\n"
    from neural_robot.reward_code import validate
    with pytest.raises(RewardCodeError, match="too slow"):
        validate(compile_reward(slow), TASK, time_limit_s=0.2)
