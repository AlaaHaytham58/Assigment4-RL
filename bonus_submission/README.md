# Bonus: LunarLander-v3 DQN

**Files:** `lunar_dqn.py` (training, evaluation, graph and recordings), `wandb/run-ergguzkj.wandb` (offline W&B run), `training-return.png`, `early.mp4`, `late.mp4`, and `early.pt` / `late.pt` (checkpoint weights).

**Run** (Python 3.12 or 3.13, separate from the main lab):

```
uv run --python 3.13 --with "gymnasium[box2d]" --with torch --with wandb --with matplotlib --with moviepy python lunar_dqn.py
```

**Settings:** the handout's starting configuration.
- 2×128 ReLU layers, Adam 5e-4, Huber loss, γ = 0.99
- Replay buffer 50,000, batch 64, update every 4 steps once the buffer holds 128 transitions
- Soft target update with τ = 0.02
- ε decays from 1.0 toward 0.05 (decay constant 12,000)
- 60,000 steps, 450-step episode cap, training seed 42

**Results** (20 held-out seeds, 1000–1019, never used in training):

| Policy | Mean return |
|---|---:|
| Late (greedy, 60,000 steps) | **+57.6** |
| Early checkpoint (10,000 steps) | −0.7 |
| Uniform random | −204.4 |

**Clips** (both on seed 1000, greedy):
- `early.mp4` scored +10.9. The lander hovers high the whole episode.
- `late.mp4` scored +79.2. It comes down over the pad and hovers just above it until the 450-step cap.
