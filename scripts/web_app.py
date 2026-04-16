#!/usr/bin/env python3
"""
Connect 4 Web UI - Play against trained bots or watch them compete.

Run: python scripts/web_app.py
Open: http://localhost:8080

Features:
- Human vs any bot (PPO, GRPO, Co-trained PPO/GRPO, Random)
- Bot vs Bot auto-play with 0.3s per move
- Win/loss/draw counter
- Move log with color-coded entries
- Choose who goes first
"""
import os
import sys
import json
import time
import copy
import http.server
import socketserver
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src import config
from src.env.game import Connect4, random_action
from src.model.transformer import SmallTransformer, make_policy_fn, tokenize

PORT = 8080
device = torch.device("cpu")


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars and arrays."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# Load models at startup
models = {}

DISPLAY_NAMES = {
    'human': 'Human',
    'ppo': 'PPO',
    'grpo': 'GRPO',
    'ppo_co': 'PPO (Co-trained)',
    'grpo_co': 'GRPO (Co-trained)',
    'ppo_ht': 'PPO (Human-taught)',
    'grpo_ht': 'GRPO (Human-taught)',
    'ppo_co_ht': 'PPO-Co (Human-taught)',
    'grpo_co_ht': 'GRPO-Co (Human-taught)',
    'random': 'Random',
}


def load_models():
    global models
    model_paths = {
        'ppo': os.path.join(config.OUTPUT_DIR, "ppo", "final.pt"),
        'grpo': os.path.join(config.OUTPUT_DIR, "grpo", "final.pt"),
        'ppo_co': os.path.join(config.OUTPUT_DIR, "cotrain", "ppo_cotrained.pt"),
        'grpo_co': os.path.join(config.OUTPUT_DIR, "cotrain", "grpo_cotrained.pt"),
        'ppo_ht': os.path.join(config.OUTPUT_DIR, "human_trained", "ppo.pt"),
        'grpo_ht': os.path.join(config.OUTPUT_DIR, "human_trained", "grpo.pt"),
        'ppo_co_ht': os.path.join(config.OUTPUT_DIR, "human_trained", "ppo_co.pt"),
        'grpo_co_ht': os.path.join(config.OUTPUT_DIR, "human_trained", "grpo_co.pt"),
    }

    for name, path in model_paths.items():
        if os.path.exists(path):
            try:
                m = SmallTransformer().to(device)
                m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                m.eval()
                models[name] = m
                print(f"  Loaded {DISPLAY_NAMES.get(name, name)} from {path}", flush=True)
            except Exception as e:
                print(f"  Skipped {DISPLAY_NAMES.get(name, name)}: {e}", flush=True)

    print(f"Models loaded: {list(models.keys())}", flush=True)


games = {}

# ── Online Learning State ────────────────────────────────────────
optimizers = {}
grpo_refs = {}  # reference models for KL penalty
train_stats = {'games': 0, 'total_loss': 0.0, 'human_wins': 0}
LEARN_LR = 1e-4  # Lower LR for online learning (vs 3e-4 during training)
GRPO_ROLLOUT_DEPTH = 20
GRPO_STEP_SAMPLES = 4


def init_training():
    """Set up optimizers and GRPO reference models for online learning."""
    for name, model in models.items():
        optimizers[name] = torch.optim.Adam(model.parameters(), lr=LEARN_LR)
        # Keep a frozen reference copy for GRPO KL penalty
        ref = copy.deepcopy(model)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad = False
        grpo_refs[name] = ref
    print(f"  Training enabled for: {list(optimizers.keys())}", flush=True)


def _selfplay_rollout(model, game, first_action):
    """Roll out a game from current state after taking first_action, using model for both sides."""
    g = game.clone()
    g.step(first_action)
    steps = 0
    while not g.done and steps < GRPO_ROLLOUT_DEPTH:
        obs = g._get_obs()
        mask = g.valid_mask()
        act, _, _ = model.get_action(obs, mask)
        g.step(act)
        steps += 1
    if not g.done:
        g.winner = 0
    return 1.0 if g.winner == game.current_player else (-1.0 if g.winner == -game.current_player else 0.0)


def _reconstruct_game_state(obs, player_sign):
    """Reconstruct a Connect4 game from an observation for rollouts."""
    temp = Connect4()
    board_flat = obs[:42]
    for i in range(42):
        r, c = i // 7, i % 7
        if board_flat[i] > 0.5:
            temp.board[r, c] = player_sign
        elif board_flat[i] < -0.5:
            temp.board[r, c] = -player_sign
    temp.current_player = player_sign
    return temp


def _bc_update(model, optimizer, moves, weight):
    """Behavioral cloning update: train model to imitate the given moves."""
    if not moves or weight < 0.01:
        return 0.0
    states_np = np.array([tokenize(obs) for obs, mask, action in moves])
    masks_np = np.array([mask for obs, mask, action in moves])
    actions_list = [action for obs, mask, action in moves]

    states_t = torch.LongTensor(states_np).to(device)
    masks_t = torch.FloatTensor(masks_np).to(device)
    actions_t = torch.LongTensor(actions_list).to(device)

    logits, _ = model(states_t, masks_t)
    dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
    log_probs = dist.log_prob(actions_t)
    loss = -(log_probs * weight).mean()

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    optimizer.step()
    return loss.item()


def _grpo_update_from_moves(model, optimizer, ref_model, moves_with_player):
    """GRPO per-step rollout update on a set of (obs, mask, action, player_sign) tuples."""
    if len(moves_with_player) < 2:
        return 0.0

    all_states, all_actions, all_advantages, all_masks, all_ref_lps = [], [], [], [], []

    for obs, mask, action, player_sign in moves_with_player:
        tokens_t = torch.LongTensor(tokenize(obs)).unsqueeze(0).to(device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model(tokens_t, mask_t)
            probs = F.softmax(logits / config.TRAIN_TEMPERATURE, dim=-1)
            dist = torch.distributions.Categorical(probs)
            sampled = [action] + [dist.sample().item() for _ in range(GRPO_STEP_SAMPLES - 1)]
            if ref_model:
                ref_logits, _ = ref_model(tokens_t, mask_t)
                ref_dist = torch.distributions.Categorical(F.softmax(ref_logits, dim=-1))

        temp_game = _reconstruct_game_state(obs, player_sign)
        rollout_rewards = [_selfplay_rollout(model, temp_game, a) for a in sampled]
        mean_r = np.mean(rollout_rewards)
        std_r = np.std(rollout_rewards) + 1e-8

        for idx, a in enumerate(sampled):
            all_states.append(tokenize(obs))
            all_actions.append(a)
            all_advantages.append((rollout_rewards[idx] - mean_r) / std_r)
            all_masks.append(mask)
            if ref_model:
                all_ref_lps.append(ref_dist.log_prob(torch.tensor([a]).to(device)).item())
            else:
                all_ref_lps.append(0.0)

    if not all_states:
        return 0.0

    states_t = torch.LongTensor(np.array(all_states)).to(device)
    actions_t = torch.LongTensor(all_actions).to(device)
    adv_t = torch.FloatTensor(all_advantages).to(device)
    masks_t = torch.FloatTensor(np.array(all_masks)).to(device)
    ref_lps_t = torch.FloatTensor(all_ref_lps).to(device)

    logits, _ = model(states_t, masks_t)
    dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
    new_lps = dist.log_prob(actions_t)
    entropy = dist.entropy().mean()
    kl = (new_lps - ref_lps_t).mean()
    loss = -(adv_t * new_lps).mean() + 0.01 * kl - 0.02 * entropy

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    optimizer.step()
    return loss.item()


def train_from_game(history, winner, players_dict):
    """
    Train models from ANY completed game (human, co-train, or self-train).

    players_dict: {1: 'ppo', -1: 'grpo'} — maps player sign to model name.

    For each model that participated:
      1. GRPO rollout advantages on its own moves (RL signal, self-play rollouts)
      2. Behavioral cloning on opponent moves if opponent won (learn from winner)

    For models that did NOT participate (e.g. spectating models when human plays):
      Behavioral cloning on the winning side's moves.
    """
    if not history:
        return {}

    results = {}

    # Identify which model names actually played
    p1_name = players_dict.get(1, 'human')
    p2_name = players_dict.get(-1, 'human')
    winner_sign = winner  # 1, -1, or 0

    # Separate moves by player sign
    p1_moves = [(obs, mask, action, player) for obs, mask, action, player in history if player == 1]
    p2_moves = [(obs, mask, action, player) for obs, mask, action, player in history if player == -1]

    # Determine winner name and BC weight
    if winner_sign == 1:
        winner_name = p1_name
        winner_moves = [(obs, mask, action) for obs, mask, action, _ in p1_moves]
    elif winner_sign == -1:
        winner_name = p2_name
        winner_moves = [(obs, mask, action) for obs, mask, action, _ in p2_moves]
    else:
        winner_name = None
        winner_moves = []

    for name, model in models.items():
        if name not in optimizers:
            continue
        optimizer = optimizers[name]
        ref_model = grpo_refs.get(name)
        model.train()
        total_loss = 0.0
        n_updates = 0

        # Did this model play in this game?
        played_as_p1 = (p1_name == name)
        played_as_p2 = (p2_name == name)

        if played_as_p1 or played_as_p2:
            # ── RL on own moves (GRPO rollout advantages) ──
            own_moves = []
            if played_as_p1:
                own_moves.extend([(obs, mask, action, 1) for obs, mask, action, _ in p1_moves])
            if played_as_p2:
                own_moves.extend([(obs, mask, action, -1) for obs, mask, action, _ in p2_moves])

            if own_moves:
                rl_loss = _grpo_update_from_moves(model, optimizer, ref_model, own_moves)
                total_loss += rl_loss
                n_updates += 1

            # ── BC on opponent's moves if opponent won ──
            if winner_name and winner_name != name and winner_name != 'human':
                opp_moves_bc = [(obs, mask, action) for obs, mask, action, _ in
                                (p1_moves if winner_sign == 1 else p2_moves)]
                bc_loss = _bc_update(model, optimizer, opp_moves_bc, 0.5)
                total_loss += bc_loss
                n_updates += 1

        elif winner_name == 'human' and winner_moves:
            # Model didn't play but human won — learn from human
            bc_loss = _bc_update(model, optimizer, winner_moves, 1.0)
            total_loss += bc_loss
            n_updates += 1

        elif winner_moves and winner_name != 'human':
            # Model didn't play — light BC from winner's moves
            bc_loss = _bc_update(model, optimizer, winner_moves, 0.3)
            total_loss += bc_loss
            n_updates += 1

        model.eval()

        # Update reference model periodically
        if train_stats['games'] > 0 and train_stats['games'] % 10 == 0:
            if name in grpo_refs:
                grpo_refs[name].load_state_dict(model.state_dict())

        results[name] = total_loss / max(n_updates, 1)

    return results


def save_trained_models():
    """Save current model weights so learning persists across restarts."""
    save_dir = os.path.join(config.OUTPUT_DIR, "human_trained")
    os.makedirs(save_dir, exist_ok=True)
    for name, model in models.items():
        path = os.path.join(save_dir, f"{name}.pt")
        torch.save(model.state_dict(), path)
    return save_dir


HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Connect 4 - RL Study</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #0d1117; color: #e6edf3;
    display: flex; flex-direction: column; align-items: center;
    min-height: 100vh; padding: 20px;
}
h1 {
    color: #58a6ff; margin-bottom: 4px;
    font-size: 28px; letter-spacing: -0.5px;
}
.subtitle {
    color: #8b949e; font-size: 13px; margin-bottom: 16px;
}
.controls {
    display: flex; gap: 10px; margin: 10px 0; flex-wrap: wrap;
    justify-content: center; align-items: center;
}
select, button {
    padding: 8px 16px; border-radius: 8px; border: 1px solid #30363d;
    background: #161b22; color: #e6edf3; font-size: 14px; cursor: pointer;
    transition: all 0.15s;
}
select:hover { border-color: #58a6ff; }
button {
    background: #238636; border-color: #238636; font-weight: 600;
    padding: 8px 20px;
}
button:hover { background: #2ea043; transform: translateY(-1px); }
button.danger { background: #da3633; border-color: #da3633; }
button.danger:hover { background: #f85149; }
.vs-label {
    color: #8b949e; font-size: 14px; font-weight: 600;
    display: flex; align-items: center; gap: 6px;
}

.scoreboard {
    display: flex; gap: 24px; margin: 12px 0; font-size: 14px;
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 10px 24px;
}
.score-item { display: flex; align-items: center; gap: 6px; }
.score-item .label { color: #8b949e; }
.score-item .value { font-weight: 700; font-size: 18px; }
.score-item.p1 .value { color: #f1c40f; }
.score-item.p2 .value { color: #e74c3c; }
.score-item.draws .value { color: #8b949e; }

.legend {
    display: flex; gap: 20px; margin: 8px 0; font-size: 13px; color: #8b949e;
}
.legend span { display: flex; align-items: center; gap: 5px; }
.dot { width: 14px; height: 14px; border-radius: 50%; display: inline-block; }
.dot.yellow { background: #f1c40f; }
.dot.red { background: #e74c3c; }

.board-container { position: relative; margin: 10px 0; }
.col-hover {
    display: grid; grid-template-columns: repeat(7, 64px); gap: 4px;
    padding: 0 12px; margin-bottom: 0;
}
.col-hover-zone {
    height: 28px; display: flex; align-items: center; justify-content: center;
    cursor: pointer; border-radius: 6px 6px 0 0;
    transition: background 0.15s;
}
.col-hover-zone:hover { background: rgba(88,166,255,0.1); }
.col-hover-zone .arrow { color: #58a6ff; font-size: 18px; opacity: 0; transition: opacity 0.15s; }
.col-hover-zone:hover .arrow { opacity: 1; }
.board {
    display: grid; grid-template-columns: repeat(7, 64px);
    grid-template-rows: repeat(6, 64px); gap: 4px;
    background: linear-gradient(145deg, #1a5276, #154360);
    padding: 12px; border-radius: 12px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}
.cell {
    width: 64px; height: 64px; border-radius: 50%;
    cursor: pointer; transition: all 0.15s;
    border: 2px solid rgba(255,255,255,0.05);
}
.cell.empty {
    background: radial-gradient(circle at 35% 35%, #3d566e, #2c3e50);
}
.cell.yellow {
    background: radial-gradient(circle at 35% 35%, #f9e547, #f1c40f);
    box-shadow: inset 0 -4px 8px rgba(0,0,0,0.25), 0 2px 8px rgba(241,196,15,0.3);
}
.cell.red {
    background: radial-gradient(circle at 35% 35%, #f07070, #e74c3c);
    box-shadow: inset 0 -4px 8px rgba(0,0,0,0.25), 0 2px 8px rgba(231,76,60,0.3);
}
.cell.win-cell {
    animation: pulse 0.6s ease-in-out infinite alternate;
}
@keyframes pulse {
    from { transform: scale(1); }
    to { transform: scale(1.08); }
}
.cell.disabled { cursor: default; }
.cell:not(.disabled):hover { transform: scale(1.06); }

.status {
    font-size: 18px; margin: 10px 0; min-height: 30px;
    text-align: center; font-weight: 600;
}
.status.win { color: #3fb950; }
.status.lose { color: #f85149; }
.status.draw { color: #d29922; }

.log {
    width: 480px; max-height: 180px; overflow-y: auto;
    background: #161b22; border: 1px solid #30363d;
    border-radius: 8px; padding: 10px 12px; margin-top: 10px;
    font-family: 'Cascadia Code', 'Fira Code', monospace;
    font-size: 12px; line-height: 1.7;
}
.log-entry { color: #8b949e; }
.log-entry.p1 { color: #f1c40f; }
.log-entry.p2 { color: #e74c3c; }

.info {
    margin-top: 16px; font-size: 12px; color: #484f58;
    text-align: center; max-width: 500px; line-height: 1.5;
}
.info a { color: #58a6ff; text-decoration: none; }

/* Learning toggle */
.learn-row {
    display: flex; gap: 14px; align-items: center; justify-content: center;
    margin: 6px 0; flex-wrap: wrap;
}
.toggle-wrapper {
    display: flex; align-items: center; gap: 8px;
    color: #8b949e; font-size: 13px;
}
.toggle {
    position: relative; width: 40px; height: 22px;
    background: #30363d; border-radius: 11px; cursor: pointer;
    transition: background 0.2s;
}
.toggle.on { background: #238636; }
.toggle .knob {
    position: absolute; top: 2px; left: 2px;
    width: 18px; height: 18px; border-radius: 50%;
    background: #e6edf3; transition: left 0.2s;
}
.toggle.on .knob { left: 20px; }
.train-badge {
    display: inline-block; padding: 3px 10px; border-radius: 6px;
    font-size: 11px; font-weight: 600;
    background: #1f2937; border: 1px solid #30363d; color: #8b949e;
    transition: all 0.3s;
}
.train-badge.active {
    background: #0d2818; border-color: #238636; color: #3fb950;
    animation: trainPulse 1s ease-in-out;
}
@keyframes trainPulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.05); }
    100% { transform: scale(1); }
}
</style>
</head>
<body>
<h1>Connect 4</h1>
<div class="subtitle">PPO vs GRPO Reinforcement Learning Study</div>

<div class="controls">
    <select id="p1">
        <option value="human">Human</option>
        <option value="ppo" selected>PPO</option>
        <option value="grpo">GRPO</option>
        <option value="ppo_co">PPO (Co-trained)</option>
        <option value="grpo_co">GRPO (Co-trained)</option>
        <option value="ppo_ht">PPO (Human-taught)</option>
        <option value="grpo_ht">GRPO (Human-taught)</option>
        <option value="ppo_co_ht">PPO-Co (Human-taught)</option>
        <option value="grpo_co_ht">GRPO-Co (Human-taught)</option>
        <option value="random">Random</option>
    </select>
    <div class="vs-label">
        <span style="color:#f1c40f;font-size:16px;">&#9679;</span>
        vs
        <span style="color:#e74c3c;font-size:16px;">&#9679;</span>
    </div>
    <select id="p2">
        <option value="human">Human</option>
        <option value="ppo">PPO</option>
        <option value="grpo" selected>GRPO</option>
        <option value="ppo_co">PPO (Co-trained)</option>
        <option value="grpo_co">GRPO (Co-trained)</option>
        <option value="ppo_ht">PPO (Human-taught)</option>
        <option value="grpo_ht">GRPO (Human-taught)</option>
        <option value="ppo_co_ht">PPO-Co (Human-taught)</option>
        <option value="grpo_co_ht">GRPO-Co (Human-taught)</option>
        <option value="random">Random</option>
    </select>
    <button onclick="startGame()">New Game</button>
    <button class="danger" onclick="resetAll()">Reset</button>
</div>

<div class="controls" style="margin-top: 0;">
    <label style="color:#8b949e; font-size:13px; display:flex; align-items:center; gap:8px;">
        Temperature:
        <input type="range" id="tempSlider" min="0.1" max="3.0" step="0.1" value="0.8"
               style="width:140px; accent-color:#58a6ff;"
               oninput="document.getElementById('tempVal').textContent = this.value">
        <span id="tempVal" style="color:#58a6ff; font-weight:600; min-width:30px;">0.8</span>
    </label>
    <span style="color:#484f58; font-size:11px;">
        Low = greedy | High = random
    </span>
</div>

<div class="learn-row">
    <div class="toggle-wrapper">
        <span>Learn from Human</span>
        <div class="toggle on" id="learnToggle" onclick="toggleLearn()">
            <div class="knob"></div>
        </div>
    </div>
    <span class="train-badge" id="trainBadge">Games learned: 0</span>
    <button onclick="saveModels()" style="padding:4px 12px; font-size:12px; background:#1f6feb; border-color:#1f6feb;">
        Save Models
    </button>
</div>

<div class="learn-row">
    <button onclick="startCoTrain()" style="padding:6px 14px; font-size:13px; background:#8b5cf6; border-color:#8b5cf6;">
        Co-train PPO vs GRPO
    </button>
    <button onclick="startSelfTrain()" style="padding:6px 14px; font-size:13px; background:#d97706; border-color:#d97706;">
        Self-train Selected
    </button>
    <button onclick="stopTraining()" id="stopBtn" style="padding:6px 14px; font-size:13px; display:none;" class="danger">
        Stop
    </button>
</div>

<div id="trainStats" style="display:none; background:#161b22; border:1px solid #30363d; border-radius:8px; padding:8px 16px; margin:6px 0; font-size:12px; color:#8b949e; text-align:center;">
    <span id="trainProgress">Training...</span>
</div>

<div class="scoreboard">
    <div class="score-item p1">
        <span class="label" id="p1ScoreLabel">P1</span>
        <span class="value" id="p1Score">0</span>
    </div>
    <div class="score-item draws">
        <span class="label">Draws</span>
        <span class="value" id="drawScore">0</span>
    </div>
    <div class="score-item p2">
        <span class="label" id="p2ScoreLabel">P2</span>
        <span class="value" id="p2Score">0</span>
    </div>
</div>

<div class="legend">
    <span><div class="dot yellow"></div> <span id="p1Label">PPO</span> (first)</span>
    <span><div class="dot red"></div> <span id="p2Label">GRPO</span> (second)</span>
</div>

<div class="status" id="status">Select players and click New Game</div>

<div class="board-container">
    <div class="col-hover" id="colHover"></div>
    <div class="board" id="board"></div>
</div>

<div class="log" id="log"></div>

<div class="info">
    Tiny Transformer | PPO = critic-based | GRPO = per-step rollout |
    Learn from Human: both models imitate your moves + GRPO self-play rollouts |
    Temp: low = greedy, high = random
</div>

<script>
const NAMES = {
    'human': 'Human', 'ppo': 'PPO', 'grpo': 'GRPO',
    'ppo_co': 'PPO-Co', 'grpo_co': 'GRPO-Co',
    'ppo_ht': 'PPO-HT', 'grpo_ht': 'GRPO-HT',
    'ppo_co_ht': 'PPO-Co-HT', 'grpo_co_ht': 'GRPO-Co-HT',
    'random': 'Random'
};

let gameId = null;
let myTurn = false;
let autoPlay = false;
let gameOver = false;
let learnEnabled = true;
let trainingMode = false;  // true when co-train or self-train is running
let trainGamesTarget = 0;
let trainGamesCount = 0;
let scores = {p1: 0, p2: 0, draws: 0};

function toggleLearn() {
    learnEnabled = !learnEnabled;
    const el = document.getElementById('learnToggle');
    el.className = 'toggle' + (learnEnabled ? ' on' : '');
}

async function trainFromGame() {
    if (!learnEnabled || !gameId) return;

    const badge = document.getElementById('trainBadge');
    badge.textContent = 'Learning...';
    badge.className = 'train-badge active';

    try {
        const data = await apiCall('/api/train', {game_id: gameId});
        if (data.trained) {
            badge.textContent = `Games learned: ${data.games_trained}`;
            const lossStr = Object.entries(data.losses).map(([k,v]) => `${k}: ${v.toFixed(4)}`).join(' | ');
            addLog(`Trained (${lossStr})`, 0);
            if (data.saved) addLog('Models auto-saved', 0);

            // Update training mode stats
            if (trainingMode) {
                trainGamesCount++;
                const winsStr = data.wins ? Object.entries(data.wins).map(([k,v]) => `${k}:${v}`).join(' ') : '';
                updateTrainStats(`Game ${trainGamesCount} | Total trained: ${data.games_trained} | ${winsStr}`);
            }
        }
    } catch(e) {
        badge.textContent = 'Train error';
        console.error(e);
    }
    setTimeout(() => { badge.className = 'train-badge'; }, 2000);
}

async function saveModels() {
    const data = await apiCall('/api/save');
    if (data.saved) {
        const badge = document.getElementById('trainBadge');
        badge.textContent = 'Models saved!';
        badge.className = 'train-badge active';
        addLog('Models saved to disk', 0);
        setTimeout(() => { badge.className = 'train-badge'; }, 2000);
    }
}

function startCoTrain() {
    document.getElementById('p1').value = 'ppo';
    document.getElementById('p2').value = 'grpo';
    learnEnabled = true;
    document.getElementById('learnToggle').className = 'toggle on';
    trainingMode = true;
    trainGamesCount = 0;
    document.getElementById('stopBtn').style.display = '';
    document.getElementById('trainStats').style.display = '';
    updateTrainStats('Co-training PPO vs GRPO...');
    startGame();
}

function startSelfTrain() {
    // Use whatever is in p1 dropdown for both sides
    const sel = document.getElementById('p1').value;
    if (sel === 'human' || sel === 'random') {
        alert('Select a bot model in the left dropdown first');
        return;
    }
    document.getElementById('p2').value = sel;
    learnEnabled = true;
    document.getElementById('learnToggle').className = 'toggle on';
    trainingMode = true;
    trainGamesCount = 0;
    document.getElementById('stopBtn').style.display = '';
    document.getElementById('trainStats').style.display = '';
    updateTrainStats(`Self-training ${NAMES[sel] || sel}...`);
    startGame();
}

function stopTraining() {
    trainingMode = false;
    autoPlay = false;
    document.getElementById('stopBtn').style.display = 'none';
    updateTrainStats(`Stopped after ${trainGamesCount} games`);
    addLog(`Training stopped after ${trainGamesCount} games`, 0);
    saveModels();
}

function updateTrainStats(msg) {
    document.getElementById('trainProgress').textContent = msg;
}

function createBoard() {
    const board = document.getElementById('board');
    const hover = document.getElementById('colHover');
    board.innerHTML = '';
    hover.innerHTML = '';
    for (let c = 0; c < 7; c++) {
        const zone = document.createElement('div');
        zone.className = 'col-hover-zone';
        zone.innerHTML = '<span class="arrow">&#9660;</span>';
        zone.onclick = () => humanMove(c);
        hover.appendChild(zone);
    }
    for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 7; c++) {
            const cell = document.createElement('div');
            cell.className = 'cell empty';
            cell.id = `cell-${r}-${c}`;
            cell.onclick = () => humanMove(c);
            board.appendChild(cell);
        }
    }
}

function updateBoard(boardState) {
    for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 7; c++) {
            const cell = document.getElementById(`cell-${r}-${c}`);
            const val = boardState[r][c];
            cell.className = 'cell ' + (val === 1 ? 'yellow' : val === -1 ? 'red' : 'empty');
            if (gameOver || !myTurn) cell.classList.add('disabled');
        }
    }
}

function addLog(msg, player) {
    const log = document.getElementById('log');
    const cls = player === 1 ? 'p1' : player === -1 ? 'p2' : '';
    log.innerHTML += `<div class="log-entry ${cls}">${msg}</div>`;
    log.scrollTop = log.scrollHeight;
}

function updateScoreboard() {
    document.getElementById('p1Score').textContent = scores.p1;
    document.getElementById('p2Score').textContent = scores.p2;
    document.getElementById('drawScore').textContent = scores.draws;
}

async function apiCall(endpoint, params = {}) {
    const url = new URL(endpoint, window.location.origin);
    Object.entries(params).forEach(([k,v]) => url.searchParams.set(k, v));
    const res = await fetch(url);
    return res.json();
}

async function startGame() {
    const p1 = document.getElementById('p1').value;
    const p2 = document.getElementById('p2').value;
    const p1Name = NAMES[p1] || p1.toUpperCase();
    const p2Name = NAMES[p2] || p2.toUpperCase();
    document.getElementById('p1Label').textContent = p1Name;
    document.getElementById('p2Label').textContent = p2Name;
    document.getElementById('p1ScoreLabel').textContent = p1Name;
    document.getElementById('p2ScoreLabel').textContent = p2Name;

    createBoard();
    document.getElementById('log').innerHTML = '';
    gameOver = false;
    autoPlay = (p1 !== 'human' && p2 !== 'human');

    const data = await apiCall('/api/new', {p1, p2});
    gameId = data.game_id;
    updateBoard(data.board);
    addLog(`Game started: ${p1Name} vs ${p2Name}`, 0);

    if (data.current_is_human) {
        myTurn = true;
        setStatus('Your turn - click a column');
    } else {
        myTurn = false;
        setStatus(`${data.current_name} is thinking...`);
        setTimeout(() => botMove(), autoPlay ? 300 : 100);
    }
}

async function humanMove(col) {
    if (!myTurn || gameOver || !gameId) return;
    myTurn = false;
    const data = await apiCall('/api/move', {game_id: gameId, col});
    handleMoveResponse(data);
}

async function botMove() {
    if (gameOver || !gameId) return;
    const temp = document.getElementById('tempSlider').value;
    const data = await apiCall('/api/bot_move', {game_id: gameId, temp: temp});
    handleMoveResponse(data);
}

function handleMoveResponse(data) {
    if (data.error) { console.error(data.error); return; }
    updateBoard(data.board);
    addLog(`Move ${data.move_num}: ${data.player_name} -> Column ${data.col}`, data.player);

    if (data.done) {
        gameOver = true;
        updateBoard(data.board);  // re-render with disabled state
        if (data.winner !== 0 && data.win_cells) {
            data.win_cells.forEach(([r, c]) => {
                const cell = document.getElementById(`cell-${r}-${c}`);
                if (cell) cell.classList.add('win-cell');
            });
        }
        if (data.winner === 0) {
            setStatus('Draw!', 'draw');
            scores.draws++;
        } else {
            const name = data.winner_name;
            if (data.winner === 1) scores.p1++;
            else scores.p2++;
            setStatus(`${name} wins!`, data.winner === 1 ? 'win' : 'lose');
        }
        updateScoreboard();
        addLog(`Game over: ${data.winner === 0 ? 'Draw' : data.winner_name + ' wins!'}`, 0);

        // Train from this game if learning enabled, then auto-restart
        if (learnEnabled) {
            trainFromGame().then(() => {
                if (autoPlay && trainingMode) {
                    setTimeout(() => startGame(), 500);  // faster restart during training
                } else if (autoPlay) {
                    setTimeout(() => startGame(), 1500);
                }
            });
        } else if (autoPlay) {
            setTimeout(() => startGame(), 1500);
        }
        return;
    }

    if (data.next_is_human) {
        myTurn = true;
        setStatus('Your turn - click a column');
    } else {
        myTurn = false;
        setStatus(`${data.next_name} is thinking...`);
        setTimeout(() => botMove(), autoPlay ? 300 : 100);
    }
}

function setStatus(msg, cls = '') {
    const el = document.getElementById('status');
    el.textContent = msg;
    el.className = 'status ' + cls;
}

function resetAll() {
    gameId = null;
    gameOver = true;
    myTurn = false;
    scores = {p1: 0, p2: 0, draws: 0};
    updateScoreboard();
    createBoard();
    setStatus('Select players and click New Game');
    document.getElementById('log').innerHTML = '';
}

createBoard();
</script>
</body>
</html>"""


class GameHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Suppress default logging

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = {k: v[0] for k, v in parse_qs(parsed.query).items()}

        if path == '/' or path == '/index.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML.encode('utf-8'))

        elif path == '/api/new':
            p1_type = params.get('p1', 'human')
            p2_type = params.get('p2', 'ppo')
            game_id = str(int(time.time() * 1000))
            game = Connect4()
            games[game_id] = {
                'game': game,
                'players': {1: p1_type, -1: p2_type},
                'move_num': 0,
                'history': [],
            }
            current_type = games[game_id]['players'][1]
            self._json({
                'game_id': game_id,
                'board': game.board.tolist(),
                'current_player': 1,
                'current_is_human': current_type == 'human',
                'current_name': DISPLAY_NAMES.get(current_type, current_type.upper()),
            })

        elif path == '/api/move':
            game_id = params.get('game_id')
            col = int(params.get('col', 0))
            if game_id not in games:
                self._json({'error': 'Game not found'})
                return
            self._do_move(game_id, col)

        elif path == '/api/bot_move':
            game_id = params.get('game_id')
            temp = float(params.get('temp', '0.8'))
            if game_id not in games:
                self._json({'error': 'Game not found'})
                return
            gs = games[game_id]
            game = gs['game']
            player_type = gs['players'][game.current_player]
            col = self._get_bot_action(player_type, game, temperature=temp)
            self._do_move(game_id, col)

        elif path == '/api/train':
            game_id = params.get('game_id')
            if game_id not in games:
                self._json({'error': 'Game not found'})
                return
            gs = games[game_id]
            game = gs['game']
            if not game.done:
                self._json({'error': 'Game not over yet'})
                return

            history = gs.get('history', [])
            players_dict = {int(k): v for k, v in gs['players'].items()}

            results = train_from_game(history, int(game.winner), players_dict)

            train_stats['games'] += 1
            p1_name = players_dict.get(1, '?')
            p2_name = players_dict.get(-1, '?')
            if game.winner == 1:
                train_stats.setdefault('wins', {})[p1_name] = train_stats.get('wins', {}).get(p1_name, 0) + 1
            elif game.winner == -1:
                train_stats.setdefault('wins', {})[p2_name] = train_stats.get('wins', {}).get(p2_name, 0) + 1
            for loss in results.values():
                train_stats['total_loss'] += loss

            # Auto-save every 5 games
            saved = False
            if train_stats['games'] % 5 == 0:
                save_trained_models()
                saved = True

            self._json({
                'trained': True,
                'losses': results,
                'p1_moves': sum(1 for _, _, _, p in history if p == 1),
                'p2_moves': sum(1 for _, _, _, p in history if p == -1),
                'winner': int(game.winner),
                'games_trained': train_stats['games'],
                'wins': train_stats.get('wins', {}),
                'saved': saved,
            })
            print(f"  [Learn] Game #{train_stats['games']} | "
                  f"{DISPLAY_NAMES.get(p1_name, p1_name)} vs {DISPLAY_NAMES.get(p2_name, p2_name)} | "
                  f"Winner: {DISPLAY_NAMES.get(players_dict.get(int(game.winner), ''), 'Draw')} | "
                  f"Losses: {results}",
                  flush=True)

        elif path == '/api/save':
            save_dir = save_trained_models()
            self._json({'saved': True, 'path': save_dir})
            print(f"  [Save] Models saved to {save_dir}", flush=True)

        elif path == '/api/models':
            self._json({'models': list(models.keys()), 'train_stats': train_stats})

        else:
            self.send_response(404)
            self.end_headers()

    def _find_win_cells(self, game):
        """Return the (row, col) pairs of the 4 winning cells, or [] if no winner."""
        board = game.board
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for r in range(config.ROWS):
            for c in range(config.COLS):
                player = board[r, c]
                if player == 0:
                    continue
                for dr, dc in directions:
                    cells = [(r, c)]
                    for i in range(1, config.WIN_LENGTH):
                        nr, nc = r + dr * i, c + dc * i
                        if 0 <= nr < config.ROWS and 0 <= nc < config.COLS and board[nr, nc] == player:
                            cells.append((nr, nc))
                        else:
                            break
                    if len(cells) == config.WIN_LENGTH:
                        return cells
        return []

    def _do_move(self, game_id, col):
        gs = games[game_id]
        game = gs['game']
        player = game.current_player
        player_type = gs['players'][player]
        player_name = DISPLAY_NAMES.get(player_type, player_type.upper())
        gs['move_num'] += 1

        # Record move for training (before step changes state)
        if 'history' not in gs:
            gs['history'] = []
        gs['history'].append((
            game._get_obs().copy(),
            game.valid_mask().copy(),
            col,
            int(game.current_player),
        ))

        game.step(col)

        winner_type = gs['players'].get(game.winner, '')
        response = {
            'board': game.board.tolist(),
            'col': col,
            'player': player,
            'player_name': player_name,
            'move_num': gs['move_num'],
            'done': game.done,
            'winner': game.winner,
            'winner_name': DISPLAY_NAMES.get(winner_type, 'DRAW') if game.winner != 0 else 'DRAW',
        }

        if game.done and game.winner != 0:
            response['win_cells'] = self._find_win_cells(game)

        if not game.done:
            next_type = gs['players'][game.current_player]
            response['next_is_human'] = (next_type == 'human')
            response['next_name'] = DISPLAY_NAMES.get(next_type, next_type.upper())

        self._json(response)

    def _get_bot_action(self, bot_type, game, temperature=0.8):
        obs = game._get_obs()
        mask = game.valid_mask()

        if bot_type == 'random':
            return random_action(game)
        elif bot_type in models:
            # Stochastic: sample from policy with adjustable temperature
            action, _, _ = models[bot_type].get_action(
                obs, mask, deterministic=False, temperature=temperature
            )
            return action
        else:
            return random_action(game)

    def _json(self, data):
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, cls=NumpyEncoder).encode())


class ReusingTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


def main():
    print("\nLoading models...", flush=True)
    load_models()
    print("Initializing online learning...", flush=True)
    init_training()

    with ReusingTCPServer(("", PORT), GameHandler) as httpd:
        print(f"\n{'='*50}", flush=True)
        print(f"  Connect 4 Web UI", flush=True)
        print(f"  http://localhost:{PORT}", flush=True)
        print(f"{'='*50}", flush=True)
        print(f"Available bots: {[DISPLAY_NAMES.get(k,k) for k in models.keys()]}", flush=True)
        print(f"Press Ctrl+C to stop\n", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
