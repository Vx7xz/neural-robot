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

## Status

Phase 0: planning. No code yet.
