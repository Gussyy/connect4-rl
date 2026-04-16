#!/usr/bin/env python3
"""
GRPO trainer for Connect 4 — Vectorized parallel environments.

Key design: instead of playing games one-at-a-time (batch_size=1 GPU calls),
we run N_ENVS games simultaneously and batch ALL model forward passes.

GPU utilization: batch_size=1 → batch_size=256+ per forward pass.

Two modes selectable via GRPO_MODE:
  'episode' — standard episode-level GRPO (group of G games from same start)
  'perstep' — per-step GRPO (sample G actions per board state, rollout each)
              but crucially: ALL rollouts are batched together

For perstep mode, parallel_rollouts() runs every active rollout simultaneously,
doing one batched forward pass per timestep rather than one per rollout.
"""
import os
import json
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src import config
from src.env.game import Connect4, random_action, random_midgame_state, play_game
from src.model.transformer import SmallTransformer, make_policy_fn, tokenize
from src.utils import LiveLogger, ComputeTracker, plot_rewards

# ── Hyperparams ────────────────────────────────────────────────────────
GRPO_MODE         = 'perstep'   # 'episode' or 'perstep'
GRPO_GROUP_SIZE   = 4           # Games per group (episode) or actions per state (perstep)
GRPO_ENTROPY_COEF = 0.02
GRPO_ROLLOUT_DEPTH = 20         # Max extra moves per rollout
N_ENVS            = 64          # Parallel environments for main game collection


def get_epsilon(step):
    progress = min(step / max(config.EPSILON_DECAY_STEPS, 1), 1.0)
    return config.EPSILON_START + (config.EPSILON_END - config.EPSILON_START) * progress


def make_start_game(ep_count):
    """Curriculum starting position."""
    if ep_count < config.WARMUP_EPISODES:
        return Connect4()
    progress = (ep_count - config.WARMUP_EPISODES) / 10000.0
    if np.random.random() < min(progress, 0.8):
        return random_midgame_state()
    return Connect4()


# ══════════════════════════════════════════════════════════════════════
# CORE: Batched parallel rollout runner
# ══════════════════════════════════════════════════════════════════════

def parallel_rollouts(model, start_games, first_actions, device, ep_count):
    """
    Run len(start_games) rollouts simultaneously.
    At each timestep, ALL active games do ONE batched forward pass.

    start_games  : list of N Connect4 states (before the first action)
    first_actions: list of N actions to apply immediately
    Returns      : list of N float rewards (+1/-1/0)
    """
    N = len(start_games)
    if N == 0:
        return []

    # Clone and apply first actions
    envs   = []
    active = []
    for i, (game, action) in enumerate(zip(start_games, first_actions)):
        g = game.clone()
        g.step(action)
        envs.append(g)
        if not g.done:
            active.append(i)

    rewards    = [None] * N
    step_count = [0]   * N

    # Finalise already-done games
    for i in range(N):
        if envs[i].done:
            rewards[i] = _outcome(envs[i])

    while active:
        p1_ids = [i for i in active if envs[i].current_player == 1]
        p2_ids = [i for i in active if envs[i].current_player == -1]

        # ── Batched player-1 moves ─────────────────────────────────
        if p1_ids:
            obs_t  = torch.LongTensor(
                [tokenize(envs[i]._get_obs()) for i in p1_ids]
            ).to(device)
            mask_t = torch.FloatTensor(
                [envs[i].valid_mask() for i in p1_ids]
            ).to(device)
            with torch.no_grad():
                logits, _ = model(obs_t, mask_t)
                acts = torch.distributions.Categorical(
                    F.softmax(logits, dim=-1)
                ).sample().cpu().tolist()
            for env_id, act in zip(p1_ids, acts):
                envs[env_id].step(act)

        # ── Batched player-2 (opponent) moves ──────────────────────
        if p2_ids:
            use_self = (ep_count >= config.WARMUP_EPISODES)
            sp_ids  = [i for i in p2_ids if use_self and np.random.random() < config.SELF_PLAY_RATIO]
            rnd_ids = [i for i in p2_ids if i not in sp_ids]

            if sp_ids:
                obs_t  = torch.LongTensor(
                    [tokenize(envs[i]._get_obs()) for i in sp_ids]
                ).to(device)
                mask_t = torch.FloatTensor(
                    [envs[i].valid_mask() for i in sp_ids]
                ).to(device)
                with torch.no_grad():
                    logits, _ = model(obs_t, mask_t)
                    acts = torch.distributions.Categorical(
                        F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)
                    ).sample().cpu().tolist()
                for env_id, act in zip(sp_ids, acts):
                    envs[env_id].step(act)

            for i in rnd_ids:
                envs[i].step(random_action(envs[i]))

        # ── Retire finished games ──────────────────────────────────
        still_active = []
        for i in active:
            step_count[i] += 1
            if envs[i].done or step_count[i] >= GRPO_ROLLOUT_DEPTH:
                if not envs[i].done:
                    envs[i].winner = 0
                rewards[i] = _outcome(envs[i])
            else:
                still_active.append(i)
        active = still_active

    return rewards


def _outcome(game):
    if game.winner == 1:  return  1.0
    if game.winner == -1: return -1.0
    return 0.0


# ══════════════════════════════════════════════════════════════════════
# EPISODE-LEVEL GRPO  (vectorized)
# ══════════════════════════════════════════════════════════════════════

def collect_episode_grpo(model, ref_model, num_games, total_episodes, device, step):
    """
    Episode-level GRPO with vectorized game collection.

    Groups num_games into groups of GRPO_GROUP_SIZE. Each group shares the
    same starting board. We run all groups' games in parallel, doing ONE
    batched forward pass per timestep across all active games.
    """
    all_states = []; all_actions = []; all_log_probs = []
    all_ref_log_probs = []; all_advantages = []; all_masks = []
    wins = losses = draws = 0
    epsilon = get_epsilon(step)

    num_groups = max(num_games // GRPO_GROUP_SIZE, 1)

    for group_i in range(num_groups):
        ep_count   = total_episodes + group_i * GRPO_GROUP_SIZE
        start_board = make_start_game(ep_count)

        # Play GRPO_GROUP_SIZE games from same start in parallel
        group_trajectories = []
        group_rewards      = []

        # Run all games in the group together
        envs    = [start_board.clone() for _ in range(GRPO_GROUP_SIZE)]
        active  = list(range(GRPO_GROUP_SIZE))
        traj    = [[] for _ in range(GRPO_GROUP_SIZE)]
        steps_g = [0] * GRPO_GROUP_SIZE
        done_g  = [False] * GRPO_GROUP_SIZE
        rew_g   = [0.0]   * GRPO_GROUP_SIZE

        while active:
            p1_ids  = [i for i in active if envs[i].current_player == 1]
            p2_ids  = [i for i in active if envs[i].current_player == -1]

            if p1_ids:
                obs_t  = torch.LongTensor(
                    [tokenize(envs[i]._get_obs()) for i in p1_ids]
                ).to(device)
                mask_t = torch.FloatTensor(
                    [envs[i].valid_mask() for i in p1_ids]
                ).to(device)
                with torch.no_grad():
                    logits, _ = model(obs_t, mask_t)
                    ref_logits, _ = ref_model(obs_t, mask_t)
                    probs     = F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)
                    ref_probs = F.softmax(ref_logits, dim=-1)
                    dist      = torch.distributions.Categorical(probs)
                    ref_dist  = torch.distributions.Categorical(ref_probs)

                    if np.random.random() < epsilon:
                        acts = [int(np.random.choice(np.where(envs[i].valid_mask() > 0)[0])) for i in p1_ids]
                        acts_t = torch.tensor(acts).to(device)
                    else:
                        acts_t = dist.sample()
                        acts   = acts_t.cpu().tolist()

                    lps     = dist.log_prob(acts_t).cpu().tolist()
                    ref_lps = ref_dist.log_prob(acts_t).cpu().tolist()

                for j, (env_id, act, lp, ref_lp) in enumerate(zip(p1_ids, acts, lps, ref_lps)):
                    obs  = envs[env_id]._get_obs()
                    mask = envs[env_id].valid_mask()
                    traj[env_id].append((tokenize(obs), mask, act, lp, ref_lp))
                    envs[env_id].step(act)

            if p2_ids:
                use_self = (ep_count >= config.WARMUP_EPISODES)
                sp_ids  = [i for i in p2_ids if use_self and np.random.random() < config.SELF_PLAY_RATIO]
                rnd_ids = [i for i in p2_ids if i not in sp_ids]
                if sp_ids:
                    obs_t  = torch.LongTensor([tokenize(envs[i]._get_obs()) for i in sp_ids]).to(device)
                    mask_t = torch.FloatTensor([envs[i].valid_mask() for i in sp_ids]).to(device)
                    with torch.no_grad():
                        logits, _ = model(obs_t, mask_t)
                        sp_acts = torch.distributions.Categorical(F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)).sample().cpu().tolist()
                    for env_id, act in zip(sp_ids, sp_acts):
                        envs[env_id].step(act)
                for i in rnd_ids:
                    envs[i].step(random_action(envs[i]))

            still = []
            for i in active:
                steps_g[i] += 1
                if envs[i].done or steps_g[i] >= config.MAX_STEPS_PER_EPISODE * 2:
                    if not envs[i].done:
                        envs[i].winner = 0
                    rew_g[i]  = _outcome(envs[i])
                    done_g[i] = True
                    if envs[i].winner == 1:   wins   += 1
                    elif envs[i].winner == -1: losses += 1
                    else:                      draws  += 1
                else:
                    still.append(i)
            active = still

        # Group-relative advantages
        mean_r = np.mean(rew_g)
        std_r  = np.std(rew_g) + 1e-8
        for game_idx in range(GRPO_GROUP_SIZE):
            adv = (rew_g[game_idx] - mean_r) / std_r
            for (state_tok, mask, act, lp, ref_lp) in traj[game_idx]:
                all_states.append(state_tok);  all_actions.append(act)
                all_log_probs.append(lp);      all_ref_log_probs.append(ref_lp)
                all_advantages.append(adv);    all_masks.append(mask)

    return dict(states=all_states, actions=all_actions, log_probs=all_log_probs,
                ref_log_probs=all_ref_log_probs, advantages=all_advantages, masks=all_masks,
                wins=wins, losses=losses, draws=draws)


# ══════════════════════════════════════════════════════════════════════
# PER-STEP GRPO  (vectorized rollouts)
# ══════════════════════════════════════════════════════════════════════

def collect_perstep_grpo(model, ref_model, num_games, total_episodes, device, step):
    """
    Per-step GRPO with BATCHED rollouts.

    For each game state where player-1 needs to move, we sample GRPO_GROUP_SIZE
    actions and rollout each. Crucially, ALL rollouts across ALL games are batched
    together in parallel_rollouts() — one forward pass per timestep instead of
    N_rollouts separate passes.
    """
    all_states = []; all_actions = []; all_log_probs = []
    all_ref_log_probs = []; all_advantages = []; all_masks = []
    wins = losses = draws = 0
    epsilon = get_epsilon(step)

    # ── Phase 1: Run N_ENVS main games, collect all p1-move states ──
    # We run num_games across N_ENVS parallel envs (recycling envs as they finish)
    n_envs    = min(N_ENVS, num_games)
    ep_offset = [0] * n_envs
    envs      = [make_start_game(total_episodes + i) for i in range(n_envs)]
    ep_offset = list(range(n_envs))
    completed = 0
    step_cnt  = [0] * n_envs

    # Per-env pending rollout data: list of (game_snapshot, actions, ref_lps, obs, mask)
    pending_rollouts    = []   # (game_clone, sampled_actions, ref_lps_list, obs_tok, mask)
    pending_env_ids     = []   # which env this came from
    pending_game_counts = []   # how many games had been completed when this was added

    # Game-level win tracking per env
    env_outcomes = [None] * n_envs

    while completed < num_games or any(e is not None and not e.done for e in envs):
        # Find envs still active
        active = [i for i in range(n_envs) if envs[i] is not None and not envs[i].done]
        if not active:
            break

        p1_ids = [i for i in active if envs[i].current_player == 1]
        p2_ids = [i for i in active if envs[i].current_player == -1]

        # Batch forward pass for player 1
        if p1_ids:
            obs_list  = [tokenize(envs[i]._get_obs()) for i in p1_ids]
            mask_list = [envs[i].valid_mask() for i in p1_ids]
            obs_t     = torch.LongTensor(np.array(obs_list)).to(device)
            mask_t    = torch.FloatTensor(np.array(mask_list)).to(device)

            with torch.no_grad():
                logits,     _ = model(obs_t, mask_t)
                ref_logits, _ = ref_model(obs_t, mask_t)
                probs     = F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)
                ref_probs = F.softmax(ref_logits, dim=-1)
                dist      = torch.distributions.Categorical(probs)
                ref_dist  = torch.distributions.Categorical(ref_probs)

                # Sample GRPO_GROUP_SIZE actions per state
                # Shape: [n_p1, GROUP_SIZE]
                all_acts_t   = torch.stack([dist.sample()     for _ in range(GRPO_GROUP_SIZE)], dim=1)
                all_ref_lps  = torch.stack([ref_dist.log_prob(all_acts_t[:, g]) for g in range(GRPO_GROUP_SIZE)], dim=1)

                # Epsilon-greedy override
                for j_env in range(len(p1_ids)):
                    for g in range(GRPO_GROUP_SIZE):
                        if np.random.random() < epsilon:
                            valid = np.where(mask_list[j_env] > 0)[0]
                            all_acts_t[j_env, g] = int(np.random.choice(valid))

            # Queue rollouts for each p1 state (will be batched together after)
            for j_env, env_id in enumerate(p1_ids):
                obs_tok  = obs_list[j_env]
                mask_arr = mask_list[j_env]
                sampled  = all_acts_t[j_env].cpu().tolist()
                ref_lps  = all_ref_lps[j_env].cpu().tolist()
                game_snap = envs[env_id].clone()

                # Store for batched rollout
                pending_rollouts.append((game_snap, sampled, ref_lps, obs_tok, mask_arr))

                # Play the action with highest prob among the sampled group
                group_probs = probs[j_env][all_acts_t[j_env]]  # shape [GROUP_SIZE]
                best_act = all_acts_t[j_env, group_probs.argmax().item()].item()
                envs[env_id].step(best_act)
                step_cnt[env_id] += 1

        # Batch opponent moves
        if p2_ids:
            ep_cnts = [total_episodes + ep_offset[i] for i in p2_ids]
            use_sp  = [e >= config.WARMUP_EPISODES and np.random.random() < config.SELF_PLAY_RATIO for e in ep_cnts]
            sp_ids  = [p2_ids[k] for k, u in enumerate(use_sp) if u]
            rnd_ids = [p2_ids[k] for k, u in enumerate(use_sp) if not u]
            if sp_ids:
                obs_t  = torch.LongTensor([tokenize(envs[i]._get_obs()) for i in sp_ids]).to(device)
                mask_t = torch.FloatTensor([envs[i].valid_mask() for i in sp_ids]).to(device)
                with torch.no_grad():
                    logits, _ = model(obs_t, mask_t)
                    sp_acts = torch.distributions.Categorical(F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)).sample().cpu().tolist()
                for env_id, act in zip(sp_ids, sp_acts):
                    envs[env_id].step(act)
            for i in rnd_ids:
                envs[i].step(random_action(envs[i]))

        # Retire done envs
        for i in active:
            env = envs[i]
            if env.done or step_cnt[i] >= config.MAX_STEPS_PER_EPISODE * 2:
                if not env.done:
                    env.winner = 0
                if env.winner == 1:    wins   += 1
                elif env.winner == -1: losses += 1
                else:                  draws  += 1
                completed += 1
                step_cnt[i] = 0
                if completed < num_games:
                    ep_offset[i] = completed
                    envs[i] = make_start_game(total_episodes + completed)
                else:
                    envs[i] = None

    # ── Phase 2: Batch ALL pending rollouts together ──────────────────
    if pending_rollouts:
        # Flatten: each pending entry has GROUP_SIZE rollouts
        flat_games   = []
        flat_actions = []
        entry_ids    = []   # which pending_rollouts entry each flat rollout belongs to
        action_ids   = []   # which action within the group

        for entry_idx, (game_snap, sampled_acts, ref_lps, obs_tok, mask_arr) in enumerate(pending_rollouts):
            for g, act in enumerate(sampled_acts):
                flat_games.append(game_snap)
                flat_actions.append(act)
                entry_ids.append(entry_idx)
                action_ids.append(g)

        # Run ALL rollouts in one parallel batch
        flat_rewards = parallel_rollouts(model, flat_games, flat_actions, device, total_episodes)

        # Reconstruct per-entry advantages
        entry_rewards = [[] for _ in range(len(pending_rollouts))]
        for flat_idx, (eid, gid, rew) in enumerate(zip(entry_ids, action_ids, flat_rewards)):
            entry_rewards[eid].append((gid, rew))

        # Compute group-relative advantages and assemble training data
        for entry_idx, (game_snap, sampled_acts, ref_lps, obs_tok, mask_arr) in enumerate(pending_rollouts):
            rewards_list = [r for _, r in sorted(entry_rewards[entry_idx], key=lambda x: x[0])]
            mean_r = np.mean(rewards_list)
            std_r  = np.std(rewards_list) + 1e-8

            # Log prob of best action from current policy (for training signal)
            tokens_t = torch.LongTensor(obs_tok).unsqueeze(0).to(device)
            mask_t_  = torch.FloatTensor(mask_arr).unsqueeze(0).to(device)
            with torch.no_grad():
                logits, _ = model(tokens_t, mask_t_)
                probs = F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)
                dist  = torch.distributions.Categorical(probs)

            for g, (act, ref_lp, reward) in enumerate(zip(sampled_acts, ref_lps, rewards_list)):
                lp  = dist.log_prob(torch.tensor([act]).to(device)).item()
                adv = (reward - mean_r) / std_r
                all_states.append(obs_tok);     all_actions.append(act)
                all_log_probs.append(lp);       all_ref_log_probs.append(ref_lp)
                all_advantages.append(adv);     all_masks.append(mask_arr)

    return dict(states=all_states, actions=all_actions, log_probs=all_log_probs,
                ref_log_probs=all_ref_log_probs, advantages=all_advantages, masks=all_masks,
                wins=wins, losses=losses, draws=draws)


# ══════════════════════════════════════════════════════════════════════
# UPDATE + EVAL + TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════

def grpo_update(model, optimizer, data, device):
    n = len(data['states'])
    if n == 0:
        return {'loss': 0, 'kl': 0, 'entropy': 0}
    states     = torch.LongTensor(np.array(data['states'])).to(device)
    actions    = torch.LongTensor(data['actions']).to(device)
    ref_lps    = torch.FloatTensor(data['ref_log_probs']).to(device)
    advantages = torch.FloatTensor(data['advantages']).to(device)
    masks      = torch.FloatTensor(np.array(data['masks'])).to(device)
    total_loss = total_kl = total_entropy = 0
    num_updates = 0
    for start in range(0, n, config.GRPO_BATCH_SIZE):
        end = min(start + config.GRPO_BATCH_SIZE, n)
        sl  = slice(start, end)
        logits, _ = model(states[sl], masks[sl])
        dist      = torch.distributions.Categorical(F.softmax(logits, dim=-1))
        new_lps   = dist.log_prob(actions[sl])
        entropy   = dist.entropy().mean()
        kl        = (new_lps - ref_lps[sl]).mean()
        loss      = -(advantages[sl] * new_lps).mean() + config.GRPO_KL_COEF * kl - GRPO_ENTROPY_COEF * entropy
        optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        total_loss += loss.item(); total_kl += kl.item(); total_entropy += entropy.item()
        num_updates += 1
    return dict(loss=total_loss/max(num_updates,1), kl=total_kl/max(num_updates,1),
                entropy=total_entropy/max(num_updates,1))


def evaluate_vs_random(model, num_games=100):
    policy = make_policy_fn(model, deterministic=True)
    wins   = sum(1 for _ in range(num_games)
                 if play_game(policy, lambda o, m: random_action(Connect4()))[0] == 1)
    return wins / num_games


def record_self_play(model, step, out_dir):
    policy = make_policy_fn(model, deterministic=False)
    _, log = play_game(policy, policy, record=True)
    with open(os.path.join(out_dir, f"selfplay_step{step}.json"), 'w') as f:
        json.dump({'step': step, 'log': log}, f, default=str)


def train_grpo():
    """Main GRPO training loop — vectorized parallel environments."""
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    model     = SmallTransformer().to(device)
    ref_model = copy.deepcopy(model); ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    print(f"Model parameters: {model.count_parameters():,}", flush=True)
    print(f"GRPO mode: {GRPO_MODE} | group_size={GRPO_GROUP_SIZE} | n_envs={N_ENVS}", flush=True)
    print(f"Entropy bonus: {GRPO_ENTROPY_COEF} | Temp: {config.TRAIN_TEMPERATURE}", flush=True)
    print(f"Epsilon: {config.EPSILON_START} -> {config.EPSILON_END} over {config.EPSILON_DECAY_STEPS} steps", flush=True)

    optimizer    = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    logger       = LiveLogger("grpo")
    tracker      = ComputeTracker()
    total_games  = 0

    selfplay_dir = os.path.join(config.OUTPUT_DIR, "grpo", "selfplay")
    os.makedirs(selfplay_dir, exist_ok=True)

    collect_fn = collect_perstep_grpo if GRPO_MODE == 'perstep' else collect_episode_grpo

    print(f"\n=== GRPO Training: {config.TOTAL_STEPS} steps ===", flush=True)
    print(f"Warmup: {config.WARMUP_EPISODES} episodes | Self-play: {config.SELF_PLAY_RATIO:.0%}", flush=True)
    print(f"Live log: {logger.csv_path}\n", flush=True)

    for step in range(0, config.TOTAL_STEPS, config.GRPO_BATCH_SIZE):
        tracker.step_start()

        data = collect_fn(model, ref_model, config.GRPO_BATCH_SIZE, total_games, device, step)
        total_games += config.GRPO_BATCH_SIZE

        losses_dict = grpo_update(model, optimizer, data, device)
        tracker.step_end()

        if step > 0 and step % 1000 == 0:
            ref_model.load_state_dict(model.state_dict())

        win_rate = evaluate_vs_random(model, config.EVAL_GAMES)
        phase    = "warmup" if total_games < config.WARMUP_EPISODES else "curriculum"
        epsilon  = get_epsilon(step)

        logger.log(dict(step=step, win_rate=win_rate, loss=losses_dict['loss'],
                        kl=losses_dict['kl'], entropy=losses_dict['entropy'],
                        epsilon=epsilon, wins=data['wins'], losses=data['losses'],
                        draws=data['draws'], phase=phase, elapsed_sec=tracker.elapsed(),
                        step_time_sec=tracker.avg_step_time(),
                        gpu_mem_mb=tracker.peak_gpu_mb(), total_games=total_games))

        print(f"[GRPO] Step {step:>5}/{config.TOTAL_STEPS} | "
              f"Win%: {win_rate:.1%} | Loss: {losses_dict['loss']:.4f} | "
              f"KL: {losses_dict['kl']:.4f} | Ent: {losses_dict['entropy']:.3f} | "
              f"Eps: {epsilon:.2f} | Phase: {phase} | {tracker.avg_step_time():.2f}s/step",
              flush=True)

        if step > 0 and step % 50 == 0:
            plot_rewards(logger)

        if step > 0 and step % config.SAVE_INTERVAL == 0:
            torch.save(model.state_dict(),
                       os.path.join(config.OUTPUT_DIR, "grpo", f"checkpoint_{step}.pt"))

        prev_games = total_games - config.GRPO_BATCH_SIZE
        if total_games // 500 > prev_games // 500:
            record_self_play(model, step, selfplay_dir)

    final_win_rate = evaluate_vs_random(model, 200)
    torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, "grpo", "final.pt"))
    plot_rewards(logger)
    record_self_play(model, config.TOTAL_STEPS, selfplay_dir)

    summary = tracker.summary()
    print(f"\n=== GRPO Training Complete ===", flush=True)
    print(f"Final win rate vs random: {final_win_rate:.1%}", flush=True)
    print(f"Total time: {summary['total_time_sec']:.1f}s ({summary['total_time_sec']/60:.1f} min)", flush=True)
    print(f"Avg time/step: {summary['avg_step_time_sec']:.3f}s | Peak GPU: {summary['peak_gpu_mb']:.0f}MB", flush=True)
    print(f"Total games: {total_games}", flush=True)

    return {
        'method': 'GRPO', 'final_win_rate': final_win_rate,
        'total_time_sec': summary['total_time_sec'],
        'avg_step_time_sec': summary['avg_step_time_sec'],
        'peak_gpu_mb': summary['peak_gpu_mb'],
        'total_games': total_games, 'params': model.count_parameters(),
    }


if __name__ == "__main__":
    results = train_grpo()
    print(f"\nResults: {json.dumps(results, indent=2)}")
