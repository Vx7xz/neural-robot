from neural_robot.search import halving_schedule, run_full, run_halving
from neural_robot.trainer import Score


class FakeRun:
    """Fitness grows with training; `quality` sets how high it can go."""

    def __init__(self, quality, crash_after=None):
        self.quality, self.crash_after = quality, crash_after
        self.steps_trained, self.failed, self.error = 0, False, None

    def train(self, steps):
        if steps > 0:
            self.steps_trained += steps
        if self.crash_after is not None and self.steps_trained > self.crash_after:
            self.failed, self.error = True, "boom"

    def evaluate(self):
        if self.failed:
            return Score(0.0, 0.0)
        return Score(round(self.quality * min(1.0, self.steps_trained / 1000), 4), 1.0)

    def reward_stats(self):
        return []


QUALITIES = [0.1, 0.9, 0.3, 0.0, 0.7, 0.2, 0.5, 0.4]


def test_schedule_ends_with_one_candidate_at_full_budget():
    assert halving_schedule(8, 800, 2) == [(8, 100), (4, 200), (2, 400), (1, 800)]
    assert halving_schedule(1, 800, 2) == [(1, 800)]
    assert halving_schedule(6, 900, 3)[-1] == (1, 900)


def test_halving_finds_same_best_as_full_with_less_compute():
    full = run_full(8, lambda i: FakeRun(QUALITIES[i]), 1000, log=lambda *_: None)
    halv = run_halving(8, lambda i: FakeRun(QUALITIES[i]), 1000, log=lambda *_: None)
    assert full.best_index == halv.best_index == 1
    assert full.total_steps == 8000
    assert halv.total_steps == 125 * 8 + 125 * 4 + 250 * 2 + 500  # = 2500
    assert halv.best.steps == 1000  # the winner still gets the full budget
    assert sum(c.stopped_early for c in halv.candidates) == 7


def test_crashed_candidates_are_dropped():
    runs = lambda i: FakeRun(QUALITIES[i], crash_after=100 if i == 1 else None)  # noqa: E731
    halv = run_halving(8, runs, 1000, log=lambda *_: None)
    assert halv.best_index == 4  # next best after the crashed one
    assert halv.candidates[1].failed
