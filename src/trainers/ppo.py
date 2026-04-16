#!/usr/bin/env python3
"""
PPO trainer for Connect 4.
Standard Proximal Policy Optimization with GAE and clipped objective.

PPO uses an actor-critic architecture:
- Actor (policy): selects moves
- Critic (value): estimates how good a board state is
- GAE (Generalized Advantage Estimation): computes advantages from trajectories
"""
import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

from src import config
from src.env.game import Connect4, random_action, random_midgame_state, play_game
from src.model.transformer import SmallTransformer, make_policy_fn, tokenize, tokenize_batch
from src.utils import LiveLogger, ComputeTracker, plot_rewards


class PPOBuffer:
    """Stores game trajectories for PPO updates."""

    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.masks = []  # valid action masks

    def add(self, state, action, log_prob, reward, value, done, mask):
        # Store tokenized state (int64) instead of raw obs (float)
        self.states.append(tokenize(state))
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.masks.append(mask)

    def compute_gae(self, gamma=config.GAMMA, lam=config.PPO_GAE_LAMBDA):
        """Compute Generalized Advantage Estimation."""
        advantages = []
        gae = 0
        values = self.values + [0]  # Bootstrap with 0 for terminal

        for t in reversed(range(len(self.rewards))):
            if self.dones[t]:
                delta = self.rewards[t] - values[t]
                gae = delta
            else:
                delta = self.rewards[t] + gamma * values[t + 1] - values[t]
                gae = delta + gamma * lam * gae
            advantages.insert(0, gae)

        advantages = np.array(advantages, dtype=np.float32)
        returns = advantages + np.array(self.values, dtype=np.float32)

        # Normalize advantages
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def get_tensors(self, device):
        """Convert buffer to tensors for training."""
        advantages, returns = self.compute_gae()

        return {
            'states': torch.LongTensor(np.array(self.states)).to(device),
            'actions': torch.LongTensor(self.actions).to(device),
            'old_log_probs': torch.FloatTensor(self.log_probs).to(device),
            'advantages': torch.FloatTensor(advantages).to(device),
            'returns': torch.FloatTensor(returns).to(device),
            'masks': torch.FloatTensor(np.array(self.masks)).to(device),
        }

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.states)


def get_epsilon(step):
    """Linear epsilon decay: EPSILON_START -> EPSILON_END over EPSILON_DECAY_STEPS."""
    progress = min(step / max(config.EPSILON_DECAY_STEPS, 1), 1.0)
    return config.EPSILON_START + (config.EPSILON_END - config.EPSILON_START) * progress


def _pick_opponent(model, game, total_episodes):
    """
    Warmup phase (first 100 episodes): 100% random opponent.
    After warmup: 95% self-play / 5% random with training temperature.
    """
    if total_episodes < config.WARMUP_EPISODES:
        # Pure random opponent during warmup
        return random_action(game)
    if np.random.random() < config.SELF_PLAY_RATIO:
        obs = game._get_obs()
        mask = game.valid_mask()
        action, _, _ = model.get_action(obs, mask, temperature=config.TRAIN_TEMPERATURE)
        return action
    else:
        return random_action(game)


def collect_games(model, num_games, total_episodes, device, step=0):
    """
    Play games with curriculum + epsilon-greedy exploration.
    Phase 1 (warmup, first 100 eps): empty board, 100% random opponent
    Phase 2 (self-play): self-play with 95/5 split, epsilon-greedy decay,
             gradually introduce mid-game starting positions
    """
    buffer = PPOBuffer()
    wins, losses, draws = 0, 0, 0
    epsilon = get_epsilon(step)

    for game_i in range(num_games):
        ep_count = total_episodes + game_i

        # Curriculum: gradually introduce mid-game starts after warmup
        if ep_count < config.WARMUP_EPISODES:
            game = Connect4()
        else:
            progress = (ep_count - config.WARMUP_EPISODES) / 10000.0
            random_start_prob = min(progress, 0.8)
            if np.random.random() < random_start_prob:
                game = random_midgame_state()
            else:
                game = Connect4()

        trajectory = []
        steps_this_ep = 0

        while not game.done and steps_this_ep < config.MAX_STEPS_PER_EPISODE:
            obs = game._get_obs()
            mask = game.valid_mask()

            if game.current_player == 1:
                # Epsilon-greedy: with probability epsilon, take random action
                if np.random.random() < epsilon:
                    action = random_action(game)
                    # Still need log_prob and value for the buffer
                    _, log_prob, value = model.get_action(obs, mask,
                                                          temperature=config.TRAIN_TEMPERATURE)
                    # Recompute log_prob for the random action we actually took
                    tokens = tokenize(obs)
                    tokens_t = torch.LongTensor(tokens).unsqueeze(0).to(device)
                    mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits, val = model(tokens_t, mask_t)
                        probs = F.softmax(logits, dim=-1)
                        dist = torch.distributions.Categorical(probs)
                        log_prob = dist.log_prob(torch.tensor([action]).to(device)).item()
                        value = val.item()
                else:
                    # Sample from policy with high temperature
                    action, log_prob, value = model.get_action(
                        obs, mask, temperature=config.TRAIN_TEMPERATURE
                    )
                trajectory.append((obs, action, log_prob, value, mask))
                steps_this_ep += 1
            else:
                action = _pick_opponent(model, game, ep_count)

            game.step(action)

        if not game.done:
            game.done = True
            game.winner = 0

        if game.winner == 1:
            final_reward = 1.0
            wins += 1
        elif game.winner == -1:
            final_reward = -1.0
            losses += 1
        else:
            final_reward = 0.0
            draws += 1

        # SPARSE REWARD: only the final move gets reward
        for i, (obs, action, log_prob, value, mask) in enumerate(trajectory):
            is_last = (i == len(trajectory) - 1)
            reward = final_reward if is_last else 0.0
            buffer.add(obs, action, log_prob, reward, value, is_last, mask)

    return buffer, wins, losses, draws


def ppo_update(model, optimizer, buffer, device):
    """Perform PPO update on collected trajectories."""
    data = buffer.get_tensors(device)
    total_loss = 0
    total_policy_loss = 0
    total_value_loss = 0
    total_entropy = 0
    num_updates = 0

    n = len(buffer)
    indices = np.arange(n)

    for _ in range(config.PPO_EPOCHS):
        np.random.shuffle(indices)

        for start in range(0, n, config.PPO_BATCH_SIZE):
            end = min(start + config.PPO_BATCH_SIZE, n)
            batch_idx = indices[start:end]

            states = data['states'][batch_idx]
            actions = data['actions'][batch_idx]
            old_log_probs = data['old_log_probs'][batch_idx]
            advantages = data['advantages'][batch_idx]
            returns = data['returns'][batch_idx]
            masks = data['masks'][batch_idx]

            # Forward pass
            logits, values = model(states, masks)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)

            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            # PPO clipped objective
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - config.PPO_CLIP_EPS, 1 + config.PPO_CLIP_EPS) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = F.mse_loss(values.squeeze(-1), returns)

            # Total loss
            loss = policy_loss + config.PPO_VALUE_COEF * value_loss - config.PPO_ENTROPY_COEF * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()
            num_updates += 1

    return {
        'loss': total_loss / max(num_updates, 1),
        'policy_loss': total_policy_loss / max(num_updates, 1),
        'value_loss': total_value_loss / max(num_updates, 1),
        'entropy': total_entropy / max(num_updates, 1),
    }


def evaluate_vs_random(model, num_games=100):
    """Evaluate model win rate against random opponent."""
    policy = make_policy_fn(model, deterministic=True)
    wins = 0
    for _ in range(num_games):
        winner, _ = play_game(policy, lambda obs, mask: random_action(Connect4()))
        if winner == 1:
            wins += 1
    return wins / num_games


def record_self_play(model, step, out_dir):
    """Record a self-play game for replay."""
    policy = make_policy_fn(model, deterministic=False)
    _, log = play_game(policy, policy, record=True)
    with open(os.path.join(out_dir, f"selfplay_step{step}.json"), 'w') as f:
        json.dump({'step': step, 'log': log}, f, default=str)


def train_ppo():
    """Main PPO training loop."""
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = SmallTransformer().to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    logger = LiveLogger("ppo")
    tracker = ComputeTracker()
    total_games = 0

    selfplay_dir = os.path.join(config.OUTPUT_DIR, "ppo", "selfplay")
    os.makedirs(selfplay_dir, exist_ok=True)

    print(f"\n=== PPO Training: {config.TOTAL_STEPS} steps ===", flush=True)
    print(f"Warmup: {config.WARMUP_EPISODES} episodes from empty board", flush=True)
    print(f"Then: curriculum (gradual random mid-game starts)", flush=True)
    print(f"Opponent: {config.SELF_PLAY_RATIO:.0%} self-play / {1-config.SELF_PLAY_RATIO:.0%} random", flush=True)
    print(f"Max steps/episode: {config.MAX_STEPS_PER_EPISODE}", flush=True)
    print(f"Temperature: {config.TRAIN_TEMPERATURE}", flush=True)
    print(f"Epsilon: {config.EPSILON_START} -> {config.EPSILON_END} over {config.EPSILON_DECAY_STEPS} steps", flush=True)
    print(f"Live log: {logger.csv_path}\n", flush=True)

    for step in range(0, config.TOTAL_STEPS, config.PPO_BATCH_SIZE):
        tracker.step_start()

        # Collect games with epsilon-greedy + temperature exploration
        buffer, wins, losses, draws = collect_games(
            model, config.PPO_BATCH_SIZE, total_games, device, step=step
        )
        total_games += config.PPO_BATCH_SIZE

        # PPO update
        losses_dict = ppo_update(model, optimizer, buffer, device)
        buffer.clear()
        tracker.step_end()

        # Log EVERY step to CSV
        win_rate = evaluate_vs_random(model, config.EVAL_GAMES)
        phase = "warmup" if total_games < config.WARMUP_EPISODES else "curriculum"

        epsilon = get_epsilon(step)
        metrics = {
            'step': step,
            'win_rate': win_rate,
            'loss': losses_dict['loss'],
            'policy_loss': losses_dict['policy_loss'],
            'value_loss': losses_dict['value_loss'],
            'entropy': losses_dict['entropy'],
            'epsilon': epsilon,
            'wins': wins, 'losses': losses, 'draws': draws,
            'phase': phase,
            'elapsed_sec': tracker.elapsed(),
            'step_time_sec': tracker.avg_step_time(),
            'gpu_mem_mb': tracker.peak_gpu_mb(),
            'total_games': total_games,
        }
        logger.log(metrics)

        # Print to console
        print(f"[PPO] Step {step:>5}/{config.TOTAL_STEPS} | "
              f"Win%: {win_rate:.1%} | Loss: {losses_dict['loss']:.4f} | "
              f"Eps: {epsilon:.2f} | Phase: {phase} | "
              f"{tracker.avg_step_time():.2f}s/step", flush=True)

        # Plot reward graph every 50 steps
        if step > 0 and step % 50 == 0:
            plot_rewards(logger)

        # Save checkpoint
        if step > 0 and step % config.SAVE_INTERVAL == 0:
            path = os.path.join(config.OUTPUT_DIR, "ppo", f"checkpoint_{step}.pt")
            torch.save(model.state_dict(), path)

        # Record self-play replays every 500 games
        prev_games = total_games - config.PPO_BATCH_SIZE
        if total_games // 500 > prev_games // 500:
            record_self_play(model, step, selfplay_dir)

    # Final save
    final_win_rate = evaluate_vs_random(model, 200)
    torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, "ppo", "final.pt"))
    plot_rewards(logger)
    record_self_play(model, config.TOTAL_STEPS, selfplay_dir)

    summary = tracker.summary()
    print(f"\n=== PPO Training Complete ===", flush=True)
    print(f"Final win rate vs random: {final_win_rate:.1%}", flush=True)
    print(f"Total time: {summary['total_time_sec']:.1f}s ({summary['total_time_sec']/60:.1f} min)", flush=True)
    print(f"Avg time/step: {summary['avg_step_time_sec']:.3f}s", flush=True)
    print(f"Peak GPU: {summary['peak_gpu_mb']:.0f}MB", flush=True)
    print(f"Total games: {total_games}", flush=True)
    print(f"Log: {logger.csv_path}", flush=True)
    print(f"Chart: {os.path.join(logger.dir, 'reward_curve.png')}", flush=True)

    return {
        'method': 'PPO',
        'final_win_rate': final_win_rate,
        'total_time_sec': summary['total_time_sec'],
        'avg_step_time_sec': summary['avg_step_time_sec'],
        'peak_gpu_mb': summary['peak_gpu_mb'],
        'total_games': total_games,
        'params': model.count_parameters(),
    }


if __name__ == "__main__":
    results = train_ppo()
    print(f"\nResults: {json.dumps(results, indent=2)}")
