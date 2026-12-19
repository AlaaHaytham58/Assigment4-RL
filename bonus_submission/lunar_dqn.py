"""Bonus: DQN for LunarLander-v3 (PyTorch + Gymnasium + W&B offline).

Run:  python lunar_dqn.py
Output (same folder): run .wandb file under wandb/, training-return.png, early.mp4, late.mp4
"""

import math
import os
import random
import shutil

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import wandb

# ---------------- settings (from the handout) ----------------
TRAIN_SEED = 42
TOTAL_STEPS = 60_000
EPISODE_CAP = 450
GAMMA = 0.99
LR = 5e-4
HIDDEN = 128
BUFFER_SIZE = 50_000
BATCH_SIZE = 64
LEARN_START = 128          # mat3lmsh 8er lama el replay ykon feh 128 transition
UPDATE_EVERY = 4           # update kol 4 env steps
TAU = 0.02                 # soft update lel target network
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 12_000         # exponential decay constant (steps)
EARLY_CHECKPOINT = 10_000  # early policy (lessa bey3lm)
HELD_OUT_SEEDS = list(range(1000, 1020))   # 20 seeds mesh used fel training
VIDEO_SEED = 1000          # nafs el seed lel early w late clips

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(2)


# ---------------- network ----------------
class QNetwork(nn.Module):
    """state (8 numbers) -> Q value lekol action (4 actions)."""

    def __init__(self, n_states, n_actions):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_states, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, n_actions),
        )

    def forward(self, x):
        return self.layers(x)


# ---------------- experience replay ----------------
class ReplayBuffer:
    """Circular buffer: lama yetmla el adeem byt-overwrite."""

    def __init__(self, capacity, n_states):
        self.capacity = capacity
        self.states = np.zeros((capacity, n_states), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, n_states), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)   # 1 bas law TERMINATED (msh truncated)
        self.index = 0
        self.size = 0

    def add(self, s, a, r, s2, terminated):
        i = self.index
        self.states[i] = s
        self.actions[i] = a
        self.rewards[i] = r
        self.next_states[i] = s2
        if terminated:
            self.dones[i] = 1.0
        else:
            self.dones[i] = 0.0
        self.index = (self.index + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size, rng):
        # random batch 3shan nkser el correlation ben el steps el wara ba3d
        ids = rng.integers(0, self.size, size=batch_size)
        return (torch.from_numpy(self.states[ids]),
                torch.from_numpy(self.actions[ids]),
                torch.from_numpy(self.rewards[ids]),
                torch.from_numpy(self.next_states[ids]),
                torch.from_numpy(self.dones[ids]))


# ---------------- helpers ----------------
def get_epsilon(step):
    # exponential decay men 1.0 le 0.05
    return EPS_END + (EPS_START - EPS_END) * math.exp(-step / EPS_DECAY)


def choose_action(net, state, epsilon, rng, n_actions):
    # Explore
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    # Exploit -> action with highest Q
    with torch.no_grad():
        q = net(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
    return int(q.argmax(dim=1).item())


def learn(online, target, optimizer, buffer, rng):
    s, a, r, s2, done = buffer.sample(BATCH_SIZE, rng)

    # Q(s,a) men el online network lel action elly et3mlt fe3lan
    q_sa = online(s).gather(1, a.unsqueeze(1)).squeeze(1)

    # target = r + gamma * max Q_target(s')   ... law terminated mafeesh future: target = r
    with torch.no_grad():
        best_next = target(s2).max(dim=1).values
        y = r + GAMMA * best_next * (1.0 - done)

    loss = nn.functional.smooth_l1_loss(q_sa, y)   # Huber loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # soft update: target = tau*online + (1-tau)*target
    with torch.no_grad():
        for p_t, p_o in zip(target.parameters(), online.parameters()):
            p_t.mul_(1.0 - TAU)
            p_t.add_(TAU * p_o)
    return float(loss.item())


def evaluate(net, seeds, n_actions, random_policy=False):
    """Greedy (epsilon=0) aw random 3la nafs el seeds, return list of returns."""
    env = gym.make("LunarLander-v3", max_episode_steps=EPISODE_CAP)
    rng = np.random.default_rng(0)
    returns = []
    for seed in seeds:
        state, _ = env.reset(seed=seed)
        total = 0.0
        while True:
            if random_policy:
                action = int(rng.integers(n_actions))
            else:
                action = choose_action(net, state, 0.0, rng, n_actions)
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        returns.append(total)
    env.close()
    return returns


def record_clip(net, seed, name, n_actions):
    """Greedy attempt wa7da 3la seed mo3ayan, saved as <name>.mp4."""
    tmp = os.path.join(HERE, "_video_" + name)
    env = gym.make("LunarLander-v3", render_mode="rgb_array", max_episode_steps=EPISODE_CAP)
    env = gym.wrappers.RecordVideo(env, tmp, episode_trigger=lambda e: True, name_prefix=name,
                                   disable_logger=True)
    rng = np.random.default_rng(0)
    state, _ = env.reset(seed=seed)
    total = 0.0
    while True:
        action = choose_action(net, state, 0.0, rng, n_actions)
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if terminated or truncated:
            break
    env.close()
    for f in os.listdir(tmp):
        if f.endswith(".mp4"):
            shutil.move(os.path.join(tmp, f), os.path.join(HERE, name + ".mp4"))
    shutil.rmtree(tmp, ignore_errors=True)
    return total


def plot_returns(returns, end_steps, window):
    """Episode returns + rolling mean, w 3alamat lel early/late checkpoints."""
    episodes = list(range(1, len(returns) + 1))
    smooth = []
    for i in range(len(returns)):
        start = max(0, i - window + 1)
        smooth.append(sum(returns[start:i + 1]) / (i + 1 - start))

    # awel episode 5elset ba3d el checkpoint step
    early_ep = len(end_steps)
    for i in range(len(end_steps)):
        if end_steps[i] >= EARLY_CHECKPOINT:
            early_ep = i + 1
            break
    late_ep = len(returns)

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, returns, color="#b0b0b0", linewidth=0.8, label="Episode return")
    plt.plot(episodes, smooth, color="#1f3a68", linewidth=2, label=f"Rolling mean ({window} episodes)")
    plt.axvline(early_ep, color="#c0392b", linestyle="--",
                label=f"Early checkpoint ({EARLY_CHECKPOINT:,} steps, ep {early_ep})")
    plt.axvline(late_ep, color="#27ae60", linestyle="--",
                label=f"Late checkpoint ({TOTAL_STEPS:,} steps, ep {late_ep})")
    plt.axhline(200, color="black", linewidth=0.6, linestyle=":", label="200 = solved")
    plt.xlabel("Training episode")
    plt.ylabel("Episode return")
    plt.title("LunarLander-v3 DQN: training return")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "training-return.png"), dpi=150)
    plt.close()


# ---------------- main ----------------
def main():
    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)

    env = gym.make("LunarLander-v3", max_episode_steps=EPISODE_CAP)
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    online = QNetwork(n_states, n_actions)
    target = QNetwork(n_states, n_actions)
    target.load_state_dict(online.state_dict())   # el etnen yebd2o nafs el weights
    optimizer = torch.optim.Adam(online.parameters(), lr=LR)
    buffer = ReplayBuffer(BUFFER_SIZE, n_states)

    config = {"env": "LunarLander-v3", "train_seed": TRAIN_SEED, "total_steps": TOTAL_STEPS,
              "episode_cap": EPISODE_CAP, "gamma": GAMMA, "lr": LR, "hidden": [HIDDEN, HIDDEN],
              "loss": "huber", "buffer_size": BUFFER_SIZE, "batch_size": BATCH_SIZE,
              "learn_start": LEARN_START, "update_every": UPDATE_EVERY, "tau": TAU,
              "eps_start": EPS_START, "eps_end": EPS_END, "eps_decay": EPS_DECAY,
              "early_checkpoint": EARLY_CHECKPOINT, "held_out_seeds": HELD_OUT_SEEDS,
              "video_seed": VIDEO_SEED}
    run = wandb.init(project="cmps402-lunarlander-dqn", mode="offline", config=config,
                     dir=HERE, name="dqn-decay12000")

    returns = []
    end_steps = []
    early_weights = None
    state, _ = env.reset(seed=TRAIN_SEED)   # seed awel reset bas, ba3d keda el env RNG kamel
    episode_return = 0.0
    episode_len = 0
    episode = 0
    last_loss = 0.0

    for step in range(1, TOTAL_STEPS + 1):
        epsilon = get_epsilon(step)
        action = choose_action(online, state, epsilon, rng, n_actions)
        next_state, reward, terminated, truncated, _ = env.step(action)

        # n5azen terminated bas: law truncated (450 step) lessa feh future fa nbootstrap
        buffer.add(state, action, reward, next_state, terminated)
        state = next_state
        episode_return += reward
        episode_len += 1

        # learn kol 4 steps lama el buffer ykon feh 128 3al a2al
        if step % UPDATE_EVERY == 0 and buffer.size >= LEARN_START:
            last_loss = learn(online, target, optimizer, buffer, rng)

        # save el early checkpoint
        if step == EARLY_CHECKPOINT:
            early_weights = {k: v.clone() for k, v in online.state_dict().items()}

        if terminated or truncated:
            episode += 1
            returns.append(episode_return)
            end_steps.append(step)
            run.log({"episode": episode, "episode_return": episode_return,
                     "episode_length": episode_len, "epsilon": epsilon,
                     "env_step": step, "loss": last_loss})
            if episode % 20 == 0:
                print(f"step {step:6d}  ep {episode:4d}  return {episode_return:8.1f}  eps {epsilon:.3f}")
            state, _ = env.reset()
            episode_return = 0.0
            episode_len = 0
    env.close()

    torch.save(early_weights, os.path.join(HERE, "early.pt"))
    torch.save(online.state_dict(), os.path.join(HERE, "late.pt"))

    # ---------- evaluation 3la nafs el held-out seeds ----------
    early_net = QNetwork(n_states, n_actions)
    early_net.load_state_dict(early_weights)
    late_returns = evaluate(online, HELD_OUT_SEEDS, n_actions)
    early_returns = evaluate(early_net, HELD_OUT_SEEDS, n_actions)
    random_returns = evaluate(None, HELD_OUT_SEEDS, n_actions, random_policy=True)

    late_mean = float(np.mean(late_returns))
    early_mean = float(np.mean(early_returns))
    random_mean = float(np.mean(random_returns))
    landed = 0
    for r in late_returns:
        if r >= 200:
            landed += 1

    table = wandb.Table(columns=["seed", "greedy_return", "random_return", "early_return"])
    for i in range(len(HELD_OUT_SEEDS)):
        table.add_data(HELD_OUT_SEEDS[i], late_returns[i], random_returns[i], early_returns[i])
    run.log({"evaluation": table})
    run.summary["eval_seeds"] = HELD_OUT_SEEDS
    run.summary["eval_greedy_mean_return"] = late_mean
    run.summary["eval_random_mean_return"] = random_mean
    run.summary["eval_early_mean_return"] = early_mean
    run.summary["eval_greedy_solved_rate"] = landed / len(HELD_OUT_SEEDS)

    # ---------- graph + clips ----------
    plot_returns(returns, end_steps, window=20)
    early_clip = record_clip(early_net, VIDEO_SEED, "early", n_actions)
    late_clip = record_clip(online, VIDEO_SEED, "late", n_actions)
    run.summary["early_clip_return"] = early_clip
    run.summary["late_clip_return"] = late_clip
    run.finish()

    print("\n===== RESULTS =====")
    print("held-out seeds:", HELD_OUT_SEEDS)
    print(f"greedy (late) mean return : {late_mean:.1f}   solved(>=200): {landed}/{len(HELD_OUT_SEEDS)}")
    print(f"early checkpoint mean     : {early_mean:.1f}")
    print(f"random policy mean return : {random_mean:.1f}")
    print(f"clips on seed {VIDEO_SEED}: early {early_clip:.1f}, late {late_clip:.1f}")


if __name__ == "__main__":
    main()
