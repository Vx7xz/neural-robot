# Background research

Collected 2026-11-29. Some sources are preprints and were only read from
search summaries; verify before citing in the competition.

## What already exists

| Work | What it does | Limits |
|---|---|---|
| Eureka (NVIDIA/UPenn, 2023) | GPT-4 writes reward code, trains in simulation, reads results, rewrites. Beat human-written rewards on about 83% of 29 tasks. | Trains every candidate fully (about 16 candidates × 5 rounds): very expensive. Human still writes the success metric. Only designs the reward. |
| DrEureka (2024) | Adds sim-to-real (domain randomization) and runs on a real robot dog. | Same compute cost. |
| Eurekaverse (2024) | LLM also designs training terrains (curriculum). | Same compute cost. |
| LEARN-Opt (Nov 2025) | Shows cheap LLMs can find rewards as good as big LLMs. | Cuts LLM cost, not training cost. |
| Vision-language judges vs. reward hacking (NeurIPS 2026) | A VLM watches rollouts and penalizes cheating. | **Already done — not our gap.** |

## The gap we target

We found no work that applies **early stopping / successive halving** to
Eureka-style reward search for robots. Every candidate is still trained to
the end. This is also the exact thing that blocks people with a consumer
GPU, which gives a clear competition story:

> "Robot-reward AI used to need data-center GPUs. Ours runs on a gaming PC."

## Sources

- Eureka paper: https://arxiv.org/abs/2310.12931
- LEARN-Opt: https://arxiv.org/abs/2511.19355
- VLM judges prevent reward hacking: https://neurips.cc/virtual/2026/162911
- Survey of verifiers for robot policies: https://huggingface.co/papers/2609.09250
- Isaac Sim requirements (RTX 3070 listed as minimum in 4.2): https://docs.isaacsim.omniverse.nvidia.com/4.2.0/installation/requirements.html
