#!/usr/bin/env python3
"""
Analyze learned model strategies.

Generates:
1. Action distribution heatmap: at each board state during a game,
   what probabilities does the model assign to each column?
2. First-move distribution: where does the model prefer to start?
3. Response to common positions: blocking, center control, etc.
4. Comparison across models (PPO vs GRPO vs co-trained)

Run: python scripts/analyze_strategy.py
Output: output/analysis/
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src import config
from src.env.game import Connect4
from src.model.transformer import SmallTransformer, tokenize


device = torch.device("cpu")


def load_model(path):
    if not os.path.exists(path):
        return None
    m = SmallTransformer().to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    return m


def get_action_probs(model, game, temperature=1.0):
    """Get full probability distribution over columns for current board state."""
    obs = game._get_obs()
    mask = game.valid_mask()
    tokens = tokenize(obs)
    tokens_t = torch.LongTensor(tokens).unsqueeze(0).to(device)
    mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, value = model(tokens_t, mask_t)
        probs = F.softmax(logits / temperature, dim=-1)

    return probs.squeeze(0).numpy(), value.item()


def plot_first_move_distribution(models_dict, out_dir, temps=[0.5, 1.0, 2.0]):
    """Plot where each model prefers to place its first move at various temperatures."""
    fig, axes = plt.subplots(len(temps), 1, figsize=(10, 4 * len(temps)),
                              facecolor='#0d1117')
    fig.suptitle('First Move Preferences by Temperature',
                 fontsize=16, color='white', fontweight='bold', y=0.98)

    colors = {'ppo': '#3498db', 'grpo': '#e74c3c', 'ppo_co': '#2ecc71', 'grpo_co': '#f39c12'}
    col_labels = [f'Col {i}' for i in range(7)]

    for t_idx, temp in enumerate(temps):
        ax = axes[t_idx] if len(temps) > 1 else axes
        ax.set_facecolor('#161b22')

        game = Connect4()  # Empty board

        x = np.arange(7)
        width = 0.8 / max(len(models_dict), 1)

        for m_idx, (name, model) in enumerate(models_dict.items()):
            if model is None:
                continue
            probs, val = get_action_probs(model, game, temperature=temp)
            offset = (m_idx - len(models_dict) / 2 + 0.5) * width
            bars = ax.bar(x + offset, probs, width, label=f'{name} (V={val:.2f})',
                         color=colors.get(name, '#8b949e'), alpha=0.85, edgecolor='white',
                         linewidth=0.5)

        ax.set_xlabel('Column', color='#8b949e')
        ax.set_ylabel('Probability', color='#8b949e')
        ax.set_title(f'Temperature = {temp}', color='#e6edf3', fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(col_labels, color='#8b949e')
        ax.tick_params(colors='#8b949e')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=9, facecolor='#161b22', edgecolor='#30363d',
                 labelcolor='#e6edf3')
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(out_dir, 'first_move_distribution.png')
    plt.savefig(path, dpi=120, facecolor='#0d1117')
    plt.close()
    print(f"Saved: {path}")


def plot_game_action_heatmap(model, model_name, out_dir, temperature=1.0):
    """
    Play a self-play game and visualize the full action distribution at each step.
    Shows what the model was "thinking" at each decision point.
    """
    game = Connect4()
    all_probs = []
    all_values = []
    all_actions = []
    move_labels = []

    move_num = 0
    while not game.done and move_num < 42:
        probs, val = get_action_probs(model, game, temperature=1.0)  # Always temp=1 for analysis

        # Choose action (deterministic for reproducible analysis)
        valid = game.valid_mask()
        masked_probs = probs * valid
        action = np.argmax(masked_probs)

        all_probs.append(probs)
        all_values.append(val)
        all_actions.append(action)
        move_labels.append(f'M{move_num}\n{"Y" if game.current_player == 1 else "R"}')

        game.step(action)
        move_num += 1

    if not all_probs:
        return

    # Create heatmap
    prob_matrix = np.array(all_probs).T  # (7 cols, N moves)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(14, len(all_probs) * 0.6), 8),
                                     facecolor='#0d1117', gridspec_kw={'height_ratios': [3, 1]})

    # Heatmap
    im = ax1.imshow(prob_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    ax1.set_facecolor('#161b22')
    ax1.set_xlabel('Move Number', color='#8b949e')
    ax1.set_ylabel('Column', color='#8b949e')
    ax1.set_title(f'{model_name} - Action Distribution Over Self-Play Game',
                  color='#e6edf3', fontsize=14, fontweight='bold')
    ax1.set_yticks(range(7))
    ax1.set_yticklabels([f'Col {i}' for i in range(7)], color='#8b949e')
    ax1.set_xticks(range(len(move_labels)))
    ax1.set_xticklabels(move_labels, fontsize=8, color='#8b949e')

    # Mark chosen action with a star
    for i, a in enumerate(all_actions):
        ax1.plot(i, a, '*', color='white', markersize=8, markeredgecolor='black',
                markeredgewidth=0.5)

    cbar = plt.colorbar(im, ax=ax1, fraction=0.02, pad=0.02)
    cbar.ax.tick_params(colors='#8b949e')
    cbar.set_label('Probability', color='#8b949e')

    # Value estimate over time
    ax2.set_facecolor('#161b22')
    ax2.plot(range(len(all_values)), all_values, 'o-', color='#58a6ff',
             markersize=4, linewidth=1.5)
    ax2.axhline(y=0, color='#30363d', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Move Number', color='#8b949e')
    ax2.set_ylabel('Value Estimate', color='#8b949e')
    ax2.set_title(f'{model_name} - State Value Estimate', color='#e6edf3', fontsize=12)
    ax2.tick_params(colors='#8b949e')
    ax2.spines['bottom'].set_color('#30363d')
    ax2.spines['left'].set_color('#30363d')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # Show winner
    if game.winner == 1:
        ax2.text(len(all_values) - 1, all_values[-1], ' WIN',
                color='#3fb950', fontweight='bold', va='center')
    elif game.winner == -1:
        ax2.text(len(all_values) - 1, all_values[-1], ' LOSS',
                color='#f85149', fontweight='bold', va='center')
    else:
        ax2.text(len(all_values) - 1, all_values[-1], ' DRAW',
                color='#d29922', fontweight='bold', va='center')

    plt.tight_layout()
    path = os.path.join(out_dir, f'action_heatmap_{model_name.lower().replace(" ", "_")}.png')
    plt.savefig(path, dpi=120, facecolor='#0d1117')
    plt.close()
    print(f"Saved: {path}")


def plot_blocking_response(models_dict, out_dir):
    """
    Test: opponent has 3 in a row, model must block.
    Show probability of blocking column vs other columns.
    """
    # Create a board where opponent (player -1) has 3 in a row at bottom
    # Board: row 5 (bottom), cols 0,1,2 have opponent pieces
    # Model (player 1) should place at col 3 to block
    scenarios = [
        {
            'name': 'Block horizontal (col 3)',
            'setup': [(5, 0, -1), (5, 1, -1), (5, 2, -1)],  # opp has 3 in bottom-left
            'correct_col': 3,
        },
        {
            'name': 'Block horizontal (col 0)',
            'setup': [(5, 1, -1), (5, 2, -1), (5, 3, -1)],
            'correct_col': 0,  # or 4
        },
        {
            'name': 'Take center opening',
            'setup': [],  # Empty board
            'correct_col': 3,  # Center is generally best
        },
    ]

    fig, axes = plt.subplots(len(scenarios), 1, figsize=(10, 4 * len(scenarios)),
                              facecolor='#0d1117')

    colors = {'ppo': '#3498db', 'grpo': '#e74c3c', 'ppo_co': '#2ecc71', 'grpo_co': '#f39c12'}
    col_labels = [f'Col {i}' for i in range(7)]

    for s_idx, scenario in enumerate(scenarios):
        ax = axes[s_idx] if len(scenarios) > 1 else axes
        ax.set_facecolor('#161b22')

        game = Connect4()
        for r, c, p in scenario['setup']:
            game.board[r, c] = p

        x = np.arange(7)
        width = 0.8 / max(len(models_dict), 1)

        for m_idx, (name, model) in enumerate(models_dict.items()):
            if model is None:
                continue
            probs, val = get_action_probs(model, game, temperature=1.0)
            offset = (m_idx - len(models_dict) / 2 + 0.5) * width
            bars = ax.bar(x + offset, probs, width, label=name,
                         color=colors.get(name, '#8b949e'), alpha=0.85,
                         edgecolor='white', linewidth=0.5)

        # Highlight correct column
        ax.axvline(x=scenario['correct_col'], color='#3fb950', linestyle='--',
                   alpha=0.5, linewidth=2, label=f'Best: col {scenario["correct_col"]}')

        ax.set_title(scenario['name'], color='#e6edf3', fontsize=13)
        ax.set_xlabel('Column', color='#8b949e')
        ax.set_ylabel('Probability', color='#8b949e')
        ax.set_xticks(x)
        ax.set_xticklabels(col_labels, color='#8b949e')
        ax.tick_params(colors='#8b949e')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=9, facecolor='#161b22', edgecolor='#30363d',
                 labelcolor='#e6edf3')
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(out_dir, 'blocking_response.png')
    plt.savefig(path, dpi=120, facecolor='#0d1117')
    plt.close()
    print(f"Saved: {path}")


def plot_entropy_over_game(models_dict, out_dir):
    """
    How does action entropy change as the game progresses?
    Low entropy = confident, high entropy = uncertain.
    """
    fig, ax = plt.subplots(figsize=(12, 5), facecolor='#0d1117')
    ax.set_facecolor('#161b22')

    colors = {'ppo': '#3498db', 'grpo': '#e74c3c', 'ppo_co': '#2ecc71', 'grpo_co': '#f39c12'}

    for name, model in models_dict.items():
        if model is None:
            continue

        # Play 20 games, average entropy at each move number
        move_entropies = {}
        for _ in range(20):
            game = Connect4()
            move_num = 0
            while not game.done and move_num < 42:
                probs, _ = get_action_probs(model, game, temperature=1.0)
                valid = game.valid_mask()
                # Entropy of valid actions only
                valid_probs = probs * valid
                valid_probs = valid_probs / (valid_probs.sum() + 1e-8)
                entropy = -np.sum(valid_probs * np.log(valid_probs + 1e-8))

                if move_num not in move_entropies:
                    move_entropies[move_num] = []
                move_entropies[move_num].append(entropy)

                # Pick action
                action = np.argmax(valid_probs)
                game.step(action)
                move_num += 1

        # Plot average entropy
        moves = sorted(move_entropies.keys())
        mean_ent = [np.mean(move_entropies[m]) for m in moves]
        std_ent = [np.std(move_entropies[m]) for m in moves]
        ax.plot(moves, mean_ent, 'o-', color=colors.get(name, '#8b949e'),
                label=name, markersize=4, linewidth=1.5)
        ax.fill_between(moves,
                        [m - s for m, s in zip(mean_ent, std_ent)],
                        [m + s for m, s in zip(mean_ent, std_ent)],
                        color=colors.get(name, '#8b949e'), alpha=0.15)

    ax.set_xlabel('Move Number', color='#8b949e')
    ax.set_ylabel('Action Entropy (nats)', color='#8b949e')
    ax.set_title('Policy Entropy Over Game Progress (avg of 20 games)',
                 color='#e6edf3', fontsize=14, fontweight='bold')
    ax.tick_params(colors='#8b949e')
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    ax.spines['bottom'].set_color('#30363d')
    ax.spines['left'].set_color('#30363d')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(out_dir, 'entropy_over_game.png')
    plt.savefig(path, dpi=120, facecolor='#0d1117')
    plt.close()
    print(f"Saved: {path}")


def main():
    out_dir = os.path.join(config.OUTPUT_DIR, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading models...", flush=True)
    models_dict = {}

    paths = {
        'ppo': os.path.join(config.OUTPUT_DIR, "ppo", "final.pt"),
        'grpo': os.path.join(config.OUTPUT_DIR, "grpo", "final.pt"),
        'ppo_co': os.path.join(config.OUTPUT_DIR, "cotrain", "ppo_cotrained.pt"),
        'grpo_co': os.path.join(config.OUTPUT_DIR, "cotrain", "grpo_cotrained.pt"),
    }

    for name, path in paths.items():
        m = load_model(path)
        if m is not None:
            models_dict[name] = m
            print(f"  Loaded {name} ({m.count_parameters()} params)", flush=True)

    if not models_dict:
        print("No models found! Train first with: python scripts/run_all.py")
        return

    print(f"\nModels loaded: {list(models_dict.keys())}")
    print(f"Output: {out_dir}\n")

    # 1. First move distribution at different temperatures
    print("1. Plotting first move distributions...", flush=True)
    plot_first_move_distribution(models_dict, out_dir, temps=[0.5, 1.0, 2.0])

    # 2. Action heatmaps for each model (self-play game)
    print("\n2. Plotting action heatmaps (self-play)...", flush=True)
    for name, model in models_dict.items():
        plot_game_action_heatmap(model, name.upper(), out_dir)

    # 3. Blocking/tactical response
    print("\n3. Plotting blocking responses...", flush=True)
    plot_blocking_response(models_dict, out_dir)

    # 4. Entropy over game progress
    print("\n4. Plotting entropy over game...", flush=True)
    plot_entropy_over_game(models_dict, out_dir)

    print(f"\nAll analysis saved to: {out_dir}")
    print("Files:")
    for f in sorted(os.listdir(out_dir)):
        if f.endswith('.png'):
            print(f"  {f}")


if __name__ == "__main__":
    main()
