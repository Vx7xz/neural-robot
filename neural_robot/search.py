"""How the GPU (or CPU) budget is spent on reward candidates.

``full``     - Eureka-style baseline: every candidate is trained for the full
               budget, then the best one is picked.
``halving``  - our method (successive halving): every candidate gets a short
               trial, only the best 1/eta continue, and their training budget
               grows by eta each stage. Training continues from where it
               stopped, so nothing is wasted. The winner still ends with the
               full budget.

With 8 candidates and eta=2 halving costs 2.5 full trainings instead of 8.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from .trainer import Score, TrainingRun

MakeRun = Callable[[int], TrainingRun]  # candidate index -> fresh training run


@dataclass
class CandidateResult:
    index: int
    score: Score = Score(0.0, 0.0)
    steps: int = 0
    history: list[dict] = field(default_factory=list)  # [{steps, fitness, survival}]
    failed: bool = False
    error: str | None = None
    stopped_early: bool = False
    reward_stats: list[dict[str, float]] = field(default_factory=list)


@dataclass
class SearchResult:
    strategy: str
    budget: int
    candidates: list[CandidateResult]
    best_index: int | None
    total_steps: int
    wall_time_s: float

    @property
    def best(self) -> CandidateResult | None:
        return None if self.best_index is None else self.candidates[self.best_index]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["best_score"] = asdict(self.best.score) if self.best else None
        return d


def _train_to(run: TrainingRun, result: CandidateResult, target_steps: int) -> None:
    run.train(target_steps - run.steps_trained)
    result.score = run.evaluate()
    result.steps = run.steps_trained
    result.failed, result.error = run.failed, run.error
    result.history.append({"steps": run.steps_trained, **asdict(result.score)})
    result.reward_stats = run.reward_stats()


def _rank_key(r: CandidateResult):
    # higher score first; failed runs last; lower index wins ties (stable, deterministic)
    return (not r.failed, r.score, -r.index)


def _finish(strategy: str, budget: int, results: list[CandidateResult], t0: float) -> SearchResult:
    alive = [r for r in results if not r.failed]
    best = max(alive or results, key=_rank_key).index if results else None
    return SearchResult(
        strategy=strategy,
        budget=budget,
        candidates=results,
        best_index=best,
        total_steps=sum(r.steps for r in results),
        wall_time_s=round(time.time() - t0, 2),
    )


def run_full(n_candidates: int, make_run: MakeRun, budget: int, log=print) -> SearchResult:
    t0 = time.time()
    results = []
    for i in range(n_candidates):
        res = CandidateResult(index=i)
        _train_to(make_run(i), res, budget)
        log(f"  [full] candidate {i}: fitness={res.score.fitness:.3f} steps={res.steps}")
        results.append(res)
    return _finish("full", budget, results, t0)


def halving_schedule(n_candidates: int, budget: int, eta: int = 2) -> list[tuple[int, int]]:
    """[(survivors, train-to steps)] per stage. The last stage trains 1 survivor to ``budget``."""
    if n_candidates < 1:
        return []
    stages = max(0, math.ceil(math.log(n_candidates, eta) - 1e-9))
    schedule = []
    for s in range(stages + 1):
        survivors = max(1, math.ceil(n_candidates / eta**s))
        steps = max(1, int(budget / eta ** (stages - s)))
        schedule.append((survivors, steps))
    return schedule


def run_halving(n_candidates: int, make_run: MakeRun, budget: int, eta: int = 2, log=print) -> SearchResult:
    t0 = time.time()
    results = [CandidateResult(index=i) for i in range(n_candidates)]
    runs: dict[int, TrainingRun] = {}
    active = list(range(n_candidates))
    for stage, (survivors, target) in enumerate(halving_schedule(n_candidates, budget, eta)):
        ranked = sorted((results[i] for i in active), key=_rank_key, reverse=True)
        keep = [r.index for r in ranked[:survivors] if not (stage > 0 and r.failed)] or [ranked[0].index]
        for r in ranked:
            if r.index not in keep:
                r.stopped_early = True
        active = keep
        for i in active:
            if i not in runs:
                runs[i] = make_run(i)
            _train_to(runs[i], results[i], target)
        scores = ", ".join(f"{i}:{results[i].score.fitness:.3f}" for i in active)
        log(f"  [halving] stage {stage}: {len(active)} candidate(s) trained to {target} steps -> {scores}")
    return _finish("halving", budget, results, t0)


STRATEGIES = {"full": run_full, "halving": run_halving}
