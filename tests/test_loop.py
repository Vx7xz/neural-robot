"""End-to-end smoke test with the mock LLM and a tiny budget (about 15 s)."""
import json

from neural_robot.llm import MockLLM
from neural_robot.loop import compare, evolve, generate_candidates, load_candidates, save_candidates
from neural_robot.prompts import initial_messages
from neural_robot.tasks import get_task

TASK = get_task("cartpole_target")


def test_broken_candidates_are_fixed_or_rejected(tmp_path):
    llm = MockLLM(TASK.name, seed=0)
    cands = generate_candidates(llm, TASK, initial_messages(TASK), n=8, log=lambda *_: None)
    assert len(cands) == 8
    # the pool has 2 broken rewards; the mock repairs them when shown the error
    assert all(c.reward is not None for c in cands)
    assert sum(c.fix_attempts > 0 for c in cands) == 2
    save_candidates(cands, tmp_path)
    assert len(load_candidates(tmp_path, TASK)) == 8


def test_evolve_and_compare_run(tmp_path):
    summary = evolve(MockLLM(TASK.name), TASK, tmp_path / "evo", rounds=2, n_candidates=2,
                     budget=4096, log=lambda *_: None)
    assert len(summary["rounds"]) == 2
    assert (tmp_path / "evo" / "best_reward.py").exists()
    assert json.loads((tmp_path / "evo" / "summary.json").read_text())["task"] == TASK.name

    cands = generate_candidates(MockLLM(TASK.name), TASK, initial_messages(TASK), n=4, log=lambda *_: None)
    report = compare(cands, TASK, tmp_path / "cmp", budget=4096, log=lambda *_: None)
    assert report["strategies"]["halving"]["total_steps"] < report["strategies"]["full"]["total_steps"]


def test_training_in_stages_matches_training_in_one_go():
    """Halving trains runs in turns; that must not change the result of a run."""
    from neural_robot.trainer import SB3Run

    rf = generate_candidates(MockLLM(TASK.name), TASK, initial_messages(TASK), n=1, log=lambda *_: None)[0].reward
    one_go = SB3Run(TASK, rf, seed=3)
    one_go.train(4096)

    staged, other = SB3Run(TASK, rf, seed=3), SB3Run(TASK, rf, seed=7)
    staged.train(1024)
    other.train(2048)  # interleave another run, like halving does
    staged.train(4096 - staged.steps_trained)

    for a, b in zip(one_go.model.policy.parameters(), staged.model.policy.parameters()):
        assert (a == b).all()
