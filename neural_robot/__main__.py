"""Command line.

Examples
  # test the whole pipeline without any model
  python -m neural_robot evolve --llm mock --rounds 2 --candidates 4 --budget 40000

  # real local model with Ollama (unload it from the GPU before each training)
  python -m neural_robot evolve --llm openai --model qwen2.5-coder:7b --ollama-unload

  # full vs halving on the SAME candidates (saved from an earlier run)
  python -m neural_robot compare --from runs/demo/round_1

  # check that the LLM server answers
  python -m neural_robot check-llm --model qwen2.5-coder:7b
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import prompts
from .llm import MockLLM, OpenAICompatibleLLM
from .loop import compare, evolve, generate_candidates, load_candidates, save_candidates
from .tasks import TASKS, get_task


def _add_llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--llm", choices=["mock", "openai"], default="openai",
                   help="'openai' = any OpenAI-compatible server (Ollama, vLLM, Kaggle tunnel); 'mock' = no model")
    p.add_argument("--base-url", default="http://localhost:11434/v1", help="LLM server (default: local Ollama)")
    p.add_argument("--model", default="qwen2.5-coder:7b")
    p.add_argument("--api-key", default=None, help="only if your server needs one")
    p.add_argument("--ollama-unload", action="store_true", help="free GPU memory before training (8 GB cards)")


def _make_llm(args):
    if args.llm == "mock":
        return MockLLM(args.task, seed=args.seed)
    return OpenAICompatibleLLM(args.base_url, args.model, args.api_key, unload_ollama=args.ollama_unload)


def _out_dir(args, kind: str) -> Path:
    if args.out:
        return Path(args.out)
    return Path("runs") / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{args.task}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="neural_robot", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task", choices=sorted(TASKS), default="cartpole_target")
    common.add_argument("--budget", type=int, default=80_000, help="training steps for a fully trained candidate")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--eta", type=int, default=2, help="halving: keep 1/eta candidates per stage")
    common.add_argument("--out", default=None, help="output folder (default: runs/<time>-...)")

    p = sub.add_parser("evolve", parents=[common], help="run the teacher loop")
    _add_llm_args(p)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--strategy", choices=["halving", "full"], default="halving")

    p = sub.add_parser("compare", parents=[common], help="full vs halving on the same candidates")
    _add_llm_args(p)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--from", dest="from_dir", default=None, help="reuse saved candidate_*.py files")

    p = sub.add_parser("check-llm", help="send one test prompt to the LLM server")
    _add_llm_args(p)
    p.add_argument("--task", choices=sorted(TASKS), default="cartpole_target")
    p.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    task = get_task(args.task)

    if args.cmd == "check-llm":
        llm = _make_llm(args)
        reply = llm.generate(prompts.initial_messages(task), temperature=0.2)
        print(reply)
        return 0

    out = _out_dir(args, args.cmd)
    if args.cmd == "evolve":
        summary = evolve(_make_llm(args), task, out, rounds=args.rounds, n_candidates=args.candidates,
                         budget=args.budget, strategy=args.strategy, seed=args.seed, eta=args.eta)
        print(json.dumps(summary, indent=2))
    else:
        if args.from_dir:
            candidates = load_candidates(Path(args.from_dir), task)
        else:
            candidates = generate_candidates(_make_llm(args), task, prompts.initial_messages(task), args.candidates)
            save_candidates(candidates, out / "candidates")
        report = compare(candidates, task, out, budget=args.budget, seed=args.seed, eta=args.eta)
        print(json.dumps(report, indent=2))
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
