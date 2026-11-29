# Handoff: where the project stands

Read this first when continuing in a new session (cloud or on the PC).
Last update: 2026-11-29.

## The project in one paragraph
An LLM "teacher" writes reward functions for robot reinforcement learning,
like NVIDIA's Eureka (2023). Our innovation: **successive halving** instead of
training every reward candidate to the end, so the whole loop fits on one
gaming GPU (RTX 3070, 8 GB). Goal: an **innovation competition**. Pitch:
"robot-reward AI used to need data-center GPUs; ours runs on a gaming PC."

## Decisions already made
| Topic | Decision |
|---|---|
| Teacher LLM | Local model through Ollama (qwen2.5-coder:7b to start); any OpenAI-compatible server works via `--base-url` |
| GPU limits | LLM and Isaac Sim take turns on the 8 GB card (`--ollama-unload`) |
| Kaggle | Use for experiments that need CUDA or a real LLM, all inside one notebook (no tunnel) |
| Optimizer | Try the owner's own tiny-lr-helper in place of Adam (Phase 1b) |
| Simulator | Isaac Sim 6.2 + Isaac Lab on the user's PC (Windows 11 required, Python 3.12) |
| Robots | CartPole -> Ant -> robot dog (ANYmal or Unitree Go2) for the demo |
| Language | The user prefers Arabic, simple words; they are new to robotics |

## User's machine
Windows, RTX 3070 (8 GB), 32 GB RAM. Check that it is Windows 11.

## Done
- Phase 0: research, gap, plan ([RESEARCH.md](RESEARCH.md), [ROADMAP.md](ROADMAP.md))
- Phase 1: teacher loop on a CPU simulator (`neural_robot/`), 20 tests pass
- First result (mock LLM, one seed): halving used 68.5% less compute,
  best success 0.729 vs 0.752 for full training
- Windows install guide in Arabic ([INSTALL_WINDOWS.md](INSTALL_WINDOWS.md))

## Open problems
1. Halving cut the best candidate after its first short trial (scores at
   10k steps are tiny and noisy). Fixing early ranking is the core of the
   innovation.
2. Results so far are from hand-written mock rewards and a single seed.
3. Nothing has been run on a GPU yet (no Isaac Sim, no real LLM, no helper).

## Next steps
1. User: Part A of the install guide (Ollama + this repo), send the output of
   `python -m neural_robot evolve --model qwen2.5-coder:7b --rounds 2 --candidates 4 --budget 40000`
2. Port tiny-lr-helper to a PyTorch optimizer and test it with PPO (Phase 1b)
3. Kaggle notebook for real-LLM and helper experiments (Phase 1c)
4. User: Part B of the install guide (Isaac Sim + Isaac Lab)
5. Phase 3: Isaac Lab training backend behind the `TrainingRun` interface in
   `neural_robot/trainer.py`

## Tip
Running Claude Code directly on the user's PC (Claude desktop app -> Claude
Code, pick a local folder) gives access to the GPU, Ollama and Isaac Sim,
which a cloud session does not have.
