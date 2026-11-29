"""The teacher loop: write rewards -> check -> train -> feed results back -> repeat."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import prompts
from .llm import LLM
from .reward_code import RewardCodeError, RewardFunction, extract_code, load_reward
from .search import STRATEGIES, SearchResult
from .tasks import Task
from .trainer import SB3Run


@dataclass
class Candidate:
    """One LLM attempt. ``reward`` is None when it never became usable code."""

    source: str
    reward: RewardFunction | None
    error: str | None
    fix_attempts: int


def generate_candidates(
    llm: LLM, task: Task, messages: list[dict[str, str]], n: int, max_fix_attempts: int = 2,
    temperature: float = 0.8, log=print,
) -> list[Candidate]:
    out = []
    for i in range(n):
        convo = messages
        reply = llm.generate(convo, temperature=temperature)
        attempt = 0
        while True:
            source = ""
            try:
                source = extract_code(reply)
                rf = load_reward(source, task)
                out.append(Candidate(source, rf, None, attempt))
                log(f"  candidate {i}: ok" + (f" (fixed after {attempt} attempt(s))" if attempt else ""))
                break
            except RewardCodeError as e:
                if attempt >= max_fix_attempts:
                    out.append(Candidate(source or reply, None, str(e), attempt))
                    log(f"  candidate {i}: rejected ({e})")
                    break
                attempt += 1
                convo = prompts.fix_messages(convo, reply, str(e))
                reply = llm.generate(convo, temperature=temperature)
    llm.release()
    return out


def search_candidates(
    candidates: list[Candidate], task: Task, strategy: str, budget: int, seed: int = 0, eta: int = 2, log=print,
) -> tuple[SearchResult, list[int]]:
    """Train the usable candidates with the chosen strategy.

    Returns the search result and, for each searched slot, the index into ``candidates``.
    Rejected candidates are never trained (they cost zero compute).
    """
    usable = [i for i, c in enumerate(candidates) if c.reward is not None]

    def make_run(slot: int) -> SB3Run:
        return SB3Run(task, candidates[usable[slot]].reward, seed=seed)

    kwargs = {"eta": eta} if strategy == "halving" else {}
    result = STRATEGIES[strategy](len(usable), make_run, budget, log=log, **kwargs)
    return result, usable


def save_candidates(candidates: list[Candidate], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(candidates):
        suffix = "" if c.reward is not None else "_rejected"
        (folder / f"candidate_{i}{suffix}.py").write_text(c.source)


def load_candidates(folder: Path, task: Task) -> list[Candidate]:
    """Reuse saved rewards (for example real LLM outputs) so experiments are repeatable."""
    out = []
    for path in sorted(folder.glob("candidate_*.py"), key=lambda p: int(p.stem.split("_")[1])):
        source = path.read_text()
        try:
            out.append(Candidate(source, load_reward(source, task), None, 0))
        except RewardCodeError as e:
            out.append(Candidate(source, None, str(e), 0))
    return out


def evolve(
    llm: LLM, task: Task, out_dir: Path, rounds: int = 3, n_candidates: int = 8, budget: int = 80_000,
    strategy: str = "halving", seed: int = 0, eta: int = 2, max_fix_attempts: int = 2, log=print,
) -> dict:
    """Eureka-style evolution: each round starts from the best reward found so far."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    messages = prompts.initial_messages(task)
    best_overall = None  # (score, source, round)
    summary = {"task": task.name, "llm": llm.name, "strategy": strategy, "budget": budget,
               "candidates_per_round": n_candidates, "rounds": []}

    for r in range(rounds):
        log(f"Round {r + 1}/{rounds}: asking the LLM for {n_candidates} reward functions")
        candidates = generate_candidates(llm, task, messages, n_candidates, max_fix_attempts, log=log)
        round_dir = out_dir / f"round_{r + 1}"
        save_candidates(candidates, round_dir)
        usable = sum(c.reward is not None for c in candidates)
        if usable == 0:
            log("  no usable candidates this round; asking again from the same prompt")
            summary["rounds"].append({"round": r + 1, "usable": 0})
            continue

        log(f"  training {usable} usable candidate(s) with strategy '{strategy}'")
        result, slots = search_candidates(candidates, task, strategy, budget, seed=seed, eta=eta, log=log)
        (round_dir / "search.json").write_text(json.dumps(result.to_dict(), indent=2))

        best = result.best
        best_source = candidates[slots[result.best_index]].source
        log(f"  round best: candidate {slots[result.best_index]} fitness={best.score.fitness:.3f} "
            f"(compute used: {result.total_steps} steps)")
        summary["rounds"].append({
            "round": r + 1, "usable": usable, "rejected": n_candidates - usable,
            "best_candidate": slots[result.best_index], "best_score": asdict(best.score),
            "total_steps": result.total_steps, "wall_time_s": result.wall_time_s,
        })
        if best_overall is None or best.score > best_overall[0]:
            best_overall = (best.score, best_source, r + 1)
            (out_dir / "best_reward.py").write_text(best_source)

        others = [
            f"- candidate {slots[c.index]}: success {c.score.fitness:.3f}"
            + (" (stopped early)" if c.stopped_early else "") + (" (crashed)" if c.failed else "")
            for c in result.candidates if c.index != result.best_index
        ]
        messages = prompts.feedback_messages(task, best_source, best, others)

    summary["total_steps"] = sum(x.get("total_steps", 0) for x in summary["rounds"])
    summary["wall_time_s"] = round(time.time() - t0, 1)
    if best_overall:
        summary["best"] = {"score": asdict(best_overall[0]), "round": best_overall[2],
                           "success": best_overall[0].fitness >= task.success_threshold}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def compare(
    candidates: list[Candidate], task: Task, out_dir: Path, budget: int = 80_000, seed: int = 0, eta: int = 2, log=print,
) -> dict:
    """Same candidates, both strategies: is halving cheaper for the same result?"""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"task": task.name, "budget": budget, "n_candidates": len(candidates),
              "usable": sum(c.reward is not None for c in candidates), "strategies": {}}
    for strategy in ("full", "halving"):
        log(f"Strategy '{strategy}':")
        result, slots = search_candidates(candidates, task, strategy, budget, seed=seed, eta=eta, log=log)
        (out_dir / f"{strategy}.json").write_text(json.dumps(result.to_dict(), indent=2))
        report["strategies"][strategy] = {
            "best_candidate": slots[result.best_index] if result.best_index is not None else None,
            "best_score": asdict(result.best.score) if result.best else None,
            "total_steps": result.total_steps,
            "wall_time_s": result.wall_time_s,
        }
    full, halv = report["strategies"]["full"], report["strategies"]["halving"]
    if full["total_steps"]:
        report["compute_saved"] = round(1 - halv["total_steps"] / full["total_steps"], 3)
    if full["best_score"] and halv["best_score"]:
        report["fitness_gap"] = round(full["best_score"]["fitness"] - halv["best_score"]["fitness"], 4)
    (out_dir / "compare.json").write_text(json.dumps(report, indent=2))
    return report
