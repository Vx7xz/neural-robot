# Roadmap

Goal: an innovation-competition project with a working demo and a measured
result.

**Main claim to prove:** our loop reaches the same robot success as
Eureka-style full training while using at least 50% less GPU time.

## Hardware

- RTX 3070 (8 GB): Isaac Sim's listed minimum. Train **headless** (no
  window), use fewer parallel robots (about 512–2048), and start with light
  tasks.
- Recommended: Ubuntu 22.04, 32 GB RAM, about 100 GB free disk.

## Phases

### Phase 0: Plan (done here)
- [x] Research what exists and pick a gap
- [x] Write README, RESEARCH, ROADMAP

### Phase 1: Teacher loop without a GPU (Claude builds)
- [ ] LLM writes a reward function as Python code
- [ ] Safety check: code runs without crashing
- [ ] Train on a tiny CPU simulator (CartPole) as a stand-in
- [ ] Feed results back to the LLM and repeat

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
