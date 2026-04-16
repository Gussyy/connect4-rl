#!/usr/bin/env python3
"""
Co-Training: PPO vs GRPO compete AND learn simultaneously.

Both models start from their pre-trained checkpoints.
Each episode: PPO plays GRPO, both collect trajectories, both update.
Track win rate between them over 10K episodes.

This answers: when two different RL algorithms train against each other,
who adapts faster?
"""
import os
import sys
import json
import time
import copy
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src import config
from src.env.game import Connect4, random_action, play_game
from src.model.transformer import SmallTransformer, make_policy_fn, tokenize

# ── Co-Training Config ─────────────────────────────────────────
CO_TRAIN_EPISODES = 20_000
BATCH_SIZE = 64            # Episodes per update
LOG_INTERVAL = 64          # Log every batch
PLOT_INTERVAL = 200        # Plot every N episodes
GRPO_STEP_SAMPLES = 4
GRPO_TEMPERATURE = config.TRAIN_TEMPERATURE  # Use global temperature setting
GRPO_ENTROPY_COEF = 0.02
GRPO_KL_COEF = 0.01


def load_pretrained(path, device):
    model = SmallTransformer().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


class PPOBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.masks = []

    def add(self, state, action, log_prob, reward, value, done, mask):
        self.states.append(tokenize(state))
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.masks.append(mask)

    def compute_gae(self):
        advantages = []
        gae = 0
        values = self.values + [0]
        for t in reversed(range(len(self.rewards))):
            if self.dones[t]:
                delta = self.rewards[t] - values[t]
                gae = delta
            else:
                delta = self.rewards[t] + config.GAMMA * values[t+1] - values[t]
                gae = delta + config.GAMMA * config.PPO_GAE_LAMBDA * gae
            advantages.insert(0, gae)
        advantages = np.array(advantages, dtype=np.float32)
        returns = advantages + np.array(self.values, dtype=np.float32)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns

    def get_tensors(self, device):
        advantages, returns = self.compute_gae()
        return {
            'states': torch.LongTensor(np.array(self.states)).to(device),
            'actions': torch.LongTensor(self.actions).to(device),
            'old_log_probs': torch.FloatTensor(self.log_probs).to(device),
            'advantages': torch.FloatTensor(advantages).to(device),
            'returns': torch.FloatTensor(returns).to(device),
            'masks': torch.FloatTensor(np.array(self.masks)).to(device),
        }

    def __len__(self):
        return len(self.states)


def ppo_update(model, optimizer, buffer, device):
    data = buffer.get_tensors(device)
    n = len(buffer)
    indices = np.arange(n)
    total_loss = 0
    num_updates = 0

    for _ in range(config.PPO_EPOCHS):
        np.random.shuffle(indices)
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            idx = indices[start:end]

            logits, values = model(data['states'][idx], data['masks'][idx])
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(data['actions'][idx])
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - data['old_log_probs'][idx])
            adv = data['advantages'][idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - config.PPO_CLIP_EPS, 1 + config.PPO_CLIP_EPS) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values.squeeze(-1), data['returns'][idx])
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total_loss += loss.item()
            num_updates += 1

    return total_loss / max(num_updates, 1)


def grpo_perstep_collect(model, ref_model, game, device):
    """Collect per-step GRPO data for one side of a game."""
    data = {'states': [], 'actions': [], 'log_probs': [],
            'ref_log_probs': [], 'advantages': [], 'masks': []}

    obs = game._get_obs()
    mask = game.valid_mask()

    tokens = tokenize(obs)
    tokens_t = torch.LongTensor(tokens).unsqueeze(0).to(device)
    mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, _ = model(tokens_t, mask_t)
        probs = F.softmax(logits / GRPO_TEMPERATURE, dim=-1)
        dist = torch.distributions.Categorical(probs)

        sampled_actions = []
        sampled_lps = []
        for _ in range(GRPO_STEP_SAMPLES):
            a = dist.sample()
            sampled_actions.append(a.item())
            sampled_lps.append(dist.log_prob(a).item())

        ref_logits, _ = ref_model(tokens_t, mask_t)
        ref_probs = F.softmax(ref_logits, dim=-1)
        ref_dist = torch.distributions.Categorical(ref_probs)

    # Rollout each action
    rollout_rewards = []
    for a in sampled_actions:
        g = game.clone()
        g.step(a)
        steps = 0
        while not g.done and steps < 20:
            o = g._get_obs()
            m = g.valid_mask()
            act, _, _ = model.get_action(o, m)
            g.step(act)
            steps += 1
        if not g.done:
            g.winner = 0
        rollout_rewards.append(1.0 if g.winner == game.current_player else
                               -1.0 if g.winner == -game.current_player else 0.0)

    mean_r = np.mean(rollout_rewards)
    std_r = np.std(rollout_rewards) + 1e-8

    for idx in range(GRPO_STEP_SAMPLES):
        adv = (rollout_rewards[idx] - mean_r) / std_r
        ref_lp = ref_dist.log_prob(torch.tensor([sampled_actions[idx]]).to(device)).item()
        data['states'].append(tokenize(obs))
        data['actions'].append(sampled_actions[idx])
        data['log_probs'].append(sampled_lps[idx])
        data['ref_log_probs'].append(ref_lp)
        data['advantages'].append(adv)
        data['masks'].append(mask)

    best_action = sampled_actions[np.argmax(rollout_rewards)]
    return data, best_action


def grpo_update(model, optimizer, all_data, device):
    n = len(all_data['states'])
    if n == 0:
        return 0.0

    states = torch.LongTensor(np.array(all_data['states'])).to(device)
    actions = torch.LongTensor(all_data['actions']).to(device)
    ref_lps = torch.FloatTensor(all_data['ref_log_probs']).to(device)
    advantages = torch.FloatTensor(all_data['advantages']).to(device)
    masks = torch.FloatTensor(np.array(all_data['masks'])).to(device)

    logits, _ = model(states, masks)
    probs = F.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    new_lps = dist.log_prob(actions)
    entropy = dist.entropy().mean()

    policy_loss = -(advantages * new_lps).mean()
    kl = (new_lps - ref_lps).mean()
    loss = policy_loss + GRPO_KL_COEF * kl - GRPO_ENTROPY_COEF * entropy

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    optimizer.step()

    return loss.item()


def plot_cotrain(csv_path, png_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    steps, ppo_wr, grpo_wr, draws = [], [], [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row['episode']))
            ppo_wr.append(float(row['ppo_win_rate']))
            grpo_wr.append(float(row['grpo_win_rate']))
            draws.append(float(row['draw_rate']))

    fig, ax = plt.subplots(1, 1, figsize=(12, 6), facecolor='#0d1117')
    ax.set_facecolor('#161b22')

    ax.plot(steps, ppo_wr, 'b-', linewidth=2, label='PPO Win Rate', alpha=0.8)
    ax.plot(steps, grpo_wr, 'r-', linewidth=2, label='GRPO Win Rate', alpha=0.8)
    ax.plot(steps, draws, 'gray', linewidth=1, label='Draw Rate', alpha=0.5)
    ax.axhline(y=0.5, color='white', linestyle='--', alpha=0.3)

    ax.set_xlabel('Episode', color='white', fontsize=12)
    ax.set_ylabel('Win Rate', color='white', fontsize=12)
    ax.set_title('Co-Training: PPO vs GRPO (both learning)', color='white', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, facecolor='#21262d', edgecolor='#30363d', labelcolor='white')
    ax.set_ylim(0, 1)
    ax.tick_params(colors='white')
    ax.grid(True, alpha=0.2)
    for spine in ax.spines.values():
        spine.set_color('#30363d')

    plt.tight_layout()
    plt.savefig(png_path, dpi=100, facecolor='#0d1117')
    plt.close()


def record_cotrain_replay(ppo_model, grpo_model, episode, out_dir):
    """Record a PPO vs GRPO game for replay."""
    ppo_policy = make_policy_fn(ppo_model, deterministic=False)
    grpo_policy = make_policy_fn(grpo_model, deterministic=False)
    _, log = play_game(ppo_policy, grpo_policy, record=True)
    path = os.path.join(out_dir, f"cotrain_ep{episode}.json")
    with open(path, 'w') as f:
        json.dump({'episode': episode, 'log': log}, f, default=str)


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # Load pre-trained models as starting points
    ppo_path = os.path.join(config.OUTPUT_DIR, "ppo", "final.pt")
    grpo_path = os.path.join(config.OUTPUT_DIR, "grpo", "final.pt")

    ppo_model = load_pretrained(ppo_path, device)
    grpo_model = load_pretrained(grpo_path, device)
    grpo_ref = copy.deepcopy(grpo_model)
    grpo_ref.eval()
    for p in grpo_ref.parameters():
        p.requires_grad = False

    ppo_optimizer = torch.optim.Adam(ppo_model.parameters(), lr=config.LEARNING_RATE)
    grpo_optimizer = torch.optim.Adam(grpo_model.parameters(), lr=config.LEARNING_RATE)

    print(f"Loaded pre-trained PPO from: {ppo_path}", flush=True)
    print(f"Loaded pre-trained GRPO from: {grpo_path}", flush=True)

    out_dir = os.path.join(config.OUTPUT_DIR, "cotrain")
    os.makedirs(out_dir, exist_ok=True)

    replay_dir = os.path.join(out_dir, "replays")
    os.makedirs(replay_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "cotrain_log.csv")
    png_path = os.path.join(out_dir, "cotrain_curve.png")

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'ppo_wins', 'grpo_wins', 'draws',
                         'ppo_win_rate', 'grpo_win_rate', 'draw_rate',
                         'ppo_loss', 'grpo_loss', 'elapsed_sec'])

    print(f"\n{'='*60}", flush=True)
    print(f"CO-TRAINING: PPO vs GRPO — {CO_TRAIN_EPISODES} episodes", flush=True)
    print(f"Both models learn from every game against each other", flush=True)
    print(f"Live log: {csv_path}", flush=True)
    print(f"{'='*60}\n", flush=True)

    total_ppo_wins = 0
    total_grpo_wins = 0
    total_draws = 0
    start_time = time.time()

    for ep_start in range(0, CO_TRAIN_EPISODES, BATCH_SIZE):
        batch_ppo_wins = 0
        batch_grpo_wins = 0
        batch_draws = 0

        ppo_buffer = PPOBuffer()
        grpo_all_data = {'states': [], 'actions': [], 'log_probs': [],
                         'ref_log_probs': [], 'advantages': [], 'masks': []}

        for game_i in range(BATCH_SIZE):
            game = Connect4()

            # Alternate who goes first
            if game_i % 2 == 0:
                p1_model, p2_model = ppo_model, grpo_model
                p1_is_ppo = True
            else:
                p1_model, p2_model = grpo_model, ppo_model
                p1_is_ppo = False

            ppo_trajectory = []
            steps = 0

            while not game.done and steps < config.MAX_STEPS_PER_EPISODE:
                obs = game._get_obs()
                mask = game.valid_mask()

                if game.current_player == 1:
                    current_model = p1_model
                    is_ppo_turn = p1_is_ppo
                else:
                    current_model = p2_model
                    is_ppo_turn = not p1_is_ppo

                if is_ppo_turn:
                    # PPO collects trajectory normally
                    action, log_prob, value = ppo_model.get_action(obs, mask)
                    ppo_trajectory.append((obs, action, log_prob, value, mask))
                    game.step(action)
                else:
                    # GRPO does per-step sampling
                    if game.valid_actions():
                        step_data, action = grpo_perstep_collect(
                            grpo_model, grpo_ref, game, device
                        )
                        for k in grpo_all_data:
                            grpo_all_data[k].extend(step_data[k])
                        game.step(action)
                    else:
                        break

                steps += 1

            if not game.done:
                game.done = True
                game.winner = 0

            # Determine winner
            if game.winner == 0:
                batch_draws += 1
                ppo_reward = 0.0
            elif (game.winner == 1 and p1_is_ppo) or (game.winner == -1 and not p1_is_ppo):
                batch_ppo_wins += 1
                ppo_reward = 1.0
            else:
                batch_grpo_wins += 1
                ppo_reward = -1.0

            # Add PPO trajectory to buffer with sparse reward
            for i, (obs, action, log_prob, value, mask) in enumerate(ppo_trajectory):
                is_last = (i == len(ppo_trajectory) - 1)
                r = ppo_reward if is_last else 0.0
                ppo_buffer.add(obs, action, log_prob, r, value, is_last, mask)

        # Update both models
        ppo_loss = ppo_update(ppo_model, ppo_optimizer, ppo_buffer, device) if len(ppo_buffer) > 0 else 0
        grpo_loss = grpo_update(grpo_model, grpo_optimizer, grpo_all_data, device) if len(grpo_all_data['states']) > 0 else 0
        ppo_buffer.clear()

        # Update GRPO reference periodically
        if ep_start > 0 and ep_start % 1000 == 0:
            grpo_ref.load_state_dict(grpo_model.state_dict())

        total_ppo_wins += batch_ppo_wins
        total_grpo_wins += batch_grpo_wins
        total_draws += batch_draws
        total = total_ppo_wins + total_grpo_wins + total_draws

        ppo_wr = total_ppo_wins / max(total, 1)
        grpo_wr = total_grpo_wins / max(total, 1)
        draw_r = total_draws / max(total, 1)
        elapsed = time.time() - start_time

        # Log
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([ep_start + BATCH_SIZE, total_ppo_wins, total_grpo_wins,
                           total_draws, f"{ppo_wr:.4f}", f"{grpo_wr:.4f}",
                           f"{draw_r:.4f}", f"{ppo_loss:.4f}", f"{grpo_loss:.4f}",
                           f"{elapsed:.1f}"])

        ep_num = ep_start + BATCH_SIZE
        batch_total = batch_ppo_wins + batch_grpo_wins + batch_draws
        print(f"[EP {ep_num:>5}/{CO_TRAIN_EPISODES}] "
              f"Batch: PPO {batch_ppo_wins}/{batch_total} GRPO {batch_grpo_wins}/{batch_total} "
              f"Draw {batch_draws} | "
              f"Cumul: PPO {ppo_wr:.1%} GRPO {grpo_wr:.1%} Draw {draw_r:.1%} | "
              f"{elapsed:.0f}s", flush=True)

        # Plot
        if ep_num % PLOT_INTERVAL == 0:
            plot_cotrain(csv_path, png_path)

        # Save replay every 500 episodes
        if ep_num % 500 == 0:
            record_cotrain_replay(ppo_model, grpo_model, ep_num, replay_dir)

    # Final
    elapsed = time.time() - start_time
    plot_cotrain(csv_path, png_path)

    # Save co-trained models and final replay
    torch.save(ppo_model.state_dict(), os.path.join(out_dir, "ppo_cotrained.pt"))
    torch.save(grpo_model.state_dict(), os.path.join(out_dir, "grpo_cotrained.pt"))
    record_cotrain_replay(ppo_model, grpo_model, CO_TRAIN_EPISODES, replay_dir)

    print(f"\n{'='*60}", flush=True)
    print(f"CO-TRAINING COMPLETE — {CO_TRAIN_EPISODES} episodes", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"PPO wins:  {total_ppo_wins} ({ppo_wr:.1%})", flush=True)
    print(f"GRPO wins: {total_grpo_wins} ({grpo_wr:.1%})", flush=True)
    print(f"Draws:     {total_draws} ({draw_r:.1%})", flush=True)
    print(f"Time: {elapsed:.1f}s ({elapsed/60:.1f} min)", flush=True)
    print(f"Chart: {png_path}", flush=True)
    print(f"Models: {out_dir}/ppo_cotrained.pt, grpo_cotrained.pt", flush=True)


if __name__ == "__main__":
    main()
