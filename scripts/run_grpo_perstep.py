#!/usr/bin/env python3
"""
Run per-step GRPO in a separate output directory (output/grpo_perstep/)
for parallel comparison with episode-level GRPO.
"""
import os
import sys
import json
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.env.game import Connect4, random_action, random_midgame_state, play_game
from src.model.transformer import SmallTransformer, make_policy_fn, tokenize
from src.utils import LiveLogger, ComputeTracker, plot_rewards

# Override output dir for per-step results
PERSTEP_OUTPUT_DIR = "./output/grpo_perstep"
PERSTEP_STEPS      = 3000   # 3K steps at ~30s/step ≈ 25h; adjust if needed
GRPO_ENTROPY_COEF  = 0.02
GRPO_STEP_SAMPLES  = 4
GRPO_ROLLOUT_DEPTH = 20


def get_epsilon(step):
    progress = min(step / max(config.EPSILON_DECAY_STEPS, 1), 1.0)
    return config.EPSILON_START + (config.EPSILON_END - config.EPSILON_START) * progress


def _pick_opponent(model, game, total_episodes):
    if total_episodes < config.WARMUP_EPISODES:
        return random_action(game)
    if np.random.random() < config.SELF_PLAY_RATIO:
        obs  = game._get_obs()
        mask = game.valid_mask()
        action, _, _ = model.get_action(obs, mask, temperature=config.TRAIN_TEMPERATURE)
        return action
    return random_action(game)


def _rollout(model, game, first_action, device, total_episodes=0):
    g = game.clone()
    g.step(first_action)
    steps = 0
    while not g.done and steps < GRPO_ROLLOUT_DEPTH:
        obs  = g._get_obs()
        mask = g.valid_mask()
        if g.current_player == 1:
            action, _, _ = model.get_action(obs, mask)
        else:
            action = _pick_opponent(model, g, total_episodes)
        g.step(action)
        steps += 1
    if not g.done:
        g.done   = True
        g.winner = 0
    return 1.0 if g.winner == 1 else (-1.0 if g.winner == -1 else 0.0)


def collect_perstep_data(model, ref_model, num_games, total_episodes, device, step=0):
    all_states = []; all_actions = []; all_log_probs = []
    all_ref_log_probs = []; all_advantages = []; all_masks = []
    wins = losses = draws = 0
    epsilon = get_epsilon(step)

    for game_i in range(num_games):
        ep_count = total_episodes + game_i
        if ep_count < config.WARMUP_EPISODES:
            game = Connect4()
        else:
            progress = (ep_count - config.WARMUP_EPISODES) / 10000.0
            if np.random.random() < min(progress, 0.8):
                game = random_midgame_state()
            else:
                game = Connect4()

        steps_this_ep = 0
        while not game.done and steps_this_ep < config.MAX_STEPS_PER_EPISODE:
            obs  = game._get_obs()
            mask = game.valid_mask()

            if game.current_player == 1:
                tokens_t = torch.LongTensor(tokenize(obs)).unsqueeze(0).to(device)
                mask_t   = torch.FloatTensor(mask).unsqueeze(0).to(device)

                with torch.no_grad():
                    logits, _ = model(tokens_t, mask_t)
                    probs = F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)
                    dist  = torch.distributions.Categorical(probs)

                    sampled_actions = []; sampled_log_probs = []
                    for _ in range(GRPO_STEP_SAMPLES):
                        if np.random.random() < epsilon:
                            valid_cols = np.where(mask > 0)[0]
                            a = int(np.random.choice(valid_cols))
                            a_t = torch.tensor([a]).to(device)
                        else:
                            a_t = dist.sample()
                            a   = a_t.item()
                        sampled_actions.append(a)
                        sampled_log_probs.append(dist.log_prob(torch.tensor([a]).to(device)).item())

                    ref_logits, _ = ref_model(tokens_t, mask_t)
                    ref_dist = torch.distributions.Categorical(F.softmax(ref_logits, dim=-1))

                rollout_rewards = [_rollout(model, game, a, device, ep_count) for a in sampled_actions]
                mean_r = np.mean(rollout_rewards); std_r = np.std(rollout_rewards) + 1e-8

                for idx in range(GRPO_STEP_SAMPLES):
                    all_states.append(tokenize(obs))
                    all_actions.append(sampled_actions[idx])
                    all_log_probs.append(sampled_log_probs[idx])
                    all_ref_log_probs.append(ref_dist.log_prob(torch.tensor([sampled_actions[idx]]).to(device)).item())
                    all_advantages.append((rollout_rewards[idx] - mean_r) / std_r)
                    all_masks.append(mask)

                action = sampled_actions[int(np.argmax(rollout_rewards))]
                steps_this_ep += 1
            else:
                action = _pick_opponent(model, game, ep_count)

            game.step(action)

        if not game.done:
            game.done = True; game.winner = 0
        if game.winner == 1:   wins   += 1
        elif game.winner == -1: losses += 1
        else:                   draws  += 1

    return dict(states=all_states, actions=all_actions, log_probs=all_log_probs,
                ref_log_probs=all_ref_log_probs, advantages=all_advantages, masks=all_masks,
                wins=wins, losses=losses, draws=draws)


def grpo_update(model, optimizer, data, device):
    n = len(data['states'])
    if n == 0:
        return {'loss': 0, 'kl': 0, 'entropy': 0}
    states    = torch.LongTensor(np.array(data['states'])).to(device)
    actions   = torch.LongTensor(data['actions']).to(device)
    ref_lps   = torch.FloatTensor(data['ref_log_probs']).to(device)
    advantages = torch.FloatTensor(data['advantages']).to(device)
    masks     = torch.FloatTensor(np.array(data['masks'])).to(device)
    total_loss = total_kl = total_entropy = 0; num_updates = 0
    for start in range(0, n, config.GRPO_BATCH_SIZE):
        end = min(start + config.GRPO_BATCH_SIZE, n)
        idx = slice(start, end)
        logits, _ = model(states[idx], masks[idx])
        dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
        new_lps = dist.log_prob(actions[idx])
        entropy = dist.entropy().mean()
        kl   = (new_lps - ref_lps[idx]).mean()
        loss = -(advantages[idx] * new_lps).mean() + config.GRPO_KL_COEF * kl - GRPO_ENTROPY_COEF * entropy
        optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        total_loss += loss.item(); total_kl += kl.item(); total_entropy += entropy.item(); num_updates += 1
    return dict(loss=total_loss/max(num_updates,1), kl=total_kl/max(num_updates,1), entropy=total_entropy/max(num_updates,1))


def evaluate_vs_random(model, num_games=100):
    policy = make_policy_fn(model, deterministic=True)
    wins = sum(1 for _ in range(num_games) if play_game(policy, lambda o, m: random_action(Connect4()))[0] == 1)
    return wins / num_games


def record_self_play(model, step, out_dir):
    policy = make_policy_fn(model, deterministic=False)
    _, log = play_game(policy, policy, record=True)
    with open(os.path.join(out_dir, f"selfplay_step{step}.json"), 'w') as f:
        json.dump({'step': step, 'log': log}, f, default=str)


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    os.makedirs(PERSTEP_OUTPUT_DIR, exist_ok=True)
    selfplay_dir = os.path.join(PERSTEP_OUTPUT_DIR, "selfplay")
    os.makedirs(selfplay_dir, exist_ok=True)

    model     = SmallTransformer().to(device)
    ref_model = copy.deepcopy(model); ref_model.eval()
    for p in ref_model.parameters(): p.requires_grad = False

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # LiveLogger writes to config.OUTPUT_DIR/method — "grpo_perstep" → output/grpo_perstep/
    logger  = LiveLogger("grpo_perstep")
    tracker = ComputeTracker()
    total_games = 0

    print(f"=== GRPO Per-Step Training: {PERSTEP_STEPS} steps ===", flush=True)
    print(f"Device: {device} | Output: {PERSTEP_OUTPUT_DIR}", flush=True)
    print(f"Per-step sampling: {GRPO_STEP_SAMPLES} actions/state -> rollout each", flush=True)

    for step in range(0, PERSTEP_STEPS, config.GRPO_BATCH_SIZE):
        tracker.step_start()
        data = collect_perstep_data(model, ref_model, config.GRPO_BATCH_SIZE, total_games, device, step)
        total_games += config.GRPO_BATCH_SIZE
        losses_dict  = grpo_update(model, optimizer, data, device)
        tracker.step_end()

        if step > 0 and step % 1000 == 0:
            ref_model.load_state_dict(model.state_dict())

        win_rate = evaluate_vs_random(model, config.EVAL_GAMES)
        phase    = "warmup" if total_games < config.WARMUP_EPISODES else "curriculum"
        epsilon  = get_epsilon(step)

        logger.log(dict(step=step, win_rate=win_rate, loss=losses_dict['loss'],
                        kl=losses_dict['kl'], entropy=losses_dict['entropy'],
                        epsilon=epsilon, phase=phase, elapsed_sec=tracker.elapsed(),
                        step_time_sec=tracker.avg_step_time(), gpu_mem_mb=tracker.peak_gpu_mb(),
                        total_games=total_games))

        print(f"[GRPO-PS] Step {step:>4}/{PERSTEP_STEPS} | Win%: {win_rate:.1%} | "
              f"Loss: {losses_dict['loss']:.4f} | Eps: {epsilon:.2f} | "
              f"Phase: {phase} | {tracker.avg_step_time():.2f}s/step", flush=True)

        if step > 0 and step % 50 == 0:
            plot_rewards(logger)

        prev_games = total_games - config.GRPO_BATCH_SIZE
        if total_games // 500 > prev_games // 500:
            record_self_play(model, step, selfplay_dir)

    final_win_rate = evaluate_vs_random(model, 200)
    torch.save(model.state_dict(), os.path.join(PERSTEP_OUTPUT_DIR, "final.pt"))
    plot_rewards(logger)
    record_self_play(model, PERSTEP_STEPS, selfplay_dir)

    summary = tracker.summary()
    print(f"\n=== GRPO Per-Step Complete ===", flush=True)
    print(f"Win rate: {final_win_rate:.1%} | Time: {summary['total_time_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
