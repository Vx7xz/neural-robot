# neural-robot

**AI that designs better AI for robots — on a gaming GPU.**

A "teacher" AI (a local large language model, run with Ollama) writes reward functions for robots.
A "student" AI (the robot's control policy) learns from those rewards in
NVIDIA Isaac Sim / Isaac Lab. The teacher reads the training results and
writes better rewards, round after round.

Our innovation: **budget-aware reward search.** Earlier work (Eureka, 2023)
trains every reward candidate to the end, which needs a lot of GPU time.
We stop bad candidates early and spend the GPU only on promising ones, so
the whole loop — teacher LLM included — fits on a single consumer GPU
(RTX 3070, 8 GB). No cloud, no API costs.

- Plan and phases: [docs/ROADMAP.md](docs/ROADMAP.md)
- Background research and the gap we target: [docs/RESEARCH.md](docs/RESEARCH.md)
- Windows install guide (Arabic): [docs/INSTALL_WINDOWS.md](docs/INSTALL_WINDOWS.md)
- **Continuing in a new session? Start with [docs/HANDOFF.md](docs/HANDOFF.md)**

## Status

**Phase 1 done:** the teacher loop works end to end on a small CPU
simulator (CartPole "move to position 1.0 and balance"). Isaac Lab comes in
Phase 3.

First comparison (8 reward candidates, 80k training steps each, one seed):

| Strategy | Compute (training steps) | Best success score |
|---|---|---|
| Full training (Eureka-style) | 647,168 | 0.752 |
| **Halving (ours)** | **203,776 (−68.5%)** | 0.729 |

Caveats: the candidates came from the mock LLM (hand-written examples), and
it is a single seed. Halving cut the best candidate after a short trial, so
the early-ranking signal is the main thing to improve in Phase 4.

## Quick start (Phase 1, CPU only)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # about 20 s

# whole loop without a model (mock LLM)
python -m neural_robot evolve --llm mock --rounds 2 --candidates 4 --budget 40000

# with a local model through Ollama (ollama pull qwen2.5-coder:7b first)
python -m neural_robot check-llm --model qwen2.5-coder:7b
python -m neural_robot evolve --model qwen2.5-coder:7b --ollama-unload

# full training vs halving on the same candidates
python -m neural_robot compare --llm mock --candidates 8 --budget 80000
```

`--base-url` points at any OpenAI-compatible server, so a model on Kaggle
(through a tunnel) or elsewhere works the same way. Results go to `runs/`.

## Code map

| File | Job |
|---|---|
| `neural_robot/tasks.py` | Tasks and the TRUE success metric (never uses the LLM reward) |
| `neural_robot/reward_code.py` | Extract, compile and test LLM reward code |
| `neural_robot/llm.py` | Ollama / OpenAI-compatible client, mock LLM |
| `neural_robot/prompts.py` | Prompts: first request, feedback, fix-the-error |
| `neural_robot/trainer.py` | PPO training + evaluation (Isaac Lab later, same interface) |
| `neural_robot/search.py` | Full (baseline) vs successive halving (ours) |
| `neural_robot/loop.py` | The teacher loop and the comparison experiment |
