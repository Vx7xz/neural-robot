# Roadmap

Goal: an innovation-competition project with a working demo and a measured
result.

**Main claim to prove:** our loop reaches the same robot success as
Eureka-style full training while using at least 50% less GPU time.

## Hardware

- RTX 3070 (8 GB): Isaac Sim's listed minimum. Train **headless** (no
  window), use fewer parallel robots (about 512–2048), and start with light
  tasks.
- Your PC: Windows + 32 GB RAM. Isaac Sim 6.x needs **Windows 11** and Python 3.12;
  about 100 GB free disk. Guide: [INSTALL_WINDOWS.md](INSTALL_WINDOWS.md)

## Teacher AI: a local LLM

The teacher runs on the same PC through **Ollama**, so the whole project is
free, private and works offline.

- Model: a 7–8B coding model in 4-bit (about 5 GB of VRAM), for example
  Qwen2.5-Coder 7B. Pick the newest good small coding model at install time.
- The 3070 cannot hold the LLM and Isaac Sim at the same time, so they
  **take turns**: the LLM writes rewards, is unloaded from the GPU, then
  training runs. (Fallback: run the LLM on the CPU; slower, but it is
  called only a few times per round.)
- Small models write more broken code, so every reward is checked before
  training and errors are sent back to the LLM to fix.
- The code talks to the LLM through a standard API, so a bigger or cloud
  model can be swapped in without changing the rest.

## Phases

### Phase 0: Plan (done here)
- [x] Research what exists and pick a gap
- [x] Write README, RESEARCH, ROADMAP

### Phase 1: Teacher loop without a GPU (Claude builds) — done
- [x] LLM writes a reward function as Python code
- [x] Safety check: code runs without crashing; errors go back to the LLM
- [x] Train on a tiny CPU simulator (CartPole "move to target") as a stand-in
- [x] Feed results back to the LLM and repeat
- [x] Full vs halving comparison: −68.5% compute, success 0.729 vs 0.752
      (mock candidates, one seed)
- [ ] Try it with a real local model (needs Ollama on your PC)

### Phase 2: Isaac Sim setup (you, on the RTX 3070)
- [ ] Install Isaac Sim + Isaac Lab (beginner guide will be in docs/)
- [ ] Run a built-in Cartpole training headless
- [ ] Run a built-in Ant (four-legged walking) training

### Phase 3: Connect the loop to Isaac Lab
- [ ] Replace the CPU simulator with Isaac Lab
- [ ] Baseline: Eureka-style (every candidate fully trained); record GPU time

### Phase 4: Our innovation — budget-aware search
- [ ] Short trial training for every candidate
- [ ] Keep only the top half, train longer; repeat (successive halving)
- [ ] Compare against the baseline: success rate vs. GPU-hours
- [ ] Better early ranking: in Phase 1 halving cut the best candidate after
      its first short trial (scores at 10k steps are tiny and noisy).
      Ideas: rank by the learning trend, use more evaluation episodes
- [ ] Repeat every comparison over several seeds (RL results vary a lot)

### Phase 5: Competition package
- [ ] Charts: "same result, X% less GPU time"
- [ ] Demo video of the robot learning
- [ ] Slides and a 3-minute pitch

## How we measure success

| Metric | Meaning |
|---|---|
| Task success | Does the robot do the task (for example, distance walked) |
| GPU-hours | Total training time used by the whole search |
| Efficiency | Success per GPU-hour, ours vs. baseline |
