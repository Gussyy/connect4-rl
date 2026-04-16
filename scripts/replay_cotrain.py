#!/usr/bin/env python3
"""
Generate replay GIFs of co-trained PPO vs GRPO Connect 4 games.
Run: python scripts/replay_cotrain.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter

from src import config
from src.env.game import Connect4
from src.model.transformer import SmallTransformer, make_policy_fn

# Board colors
BLUE_BG = '#1a5276'
EMPTY_COLOR = '#2c3e50'
YELLOW = '#f1c40f'
RED = '#e74c3c'
WHITE = '#ecf0f1'


def load_model(path, device):
    model = SmallTransformer().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def record_game(p1_fn, p2_fn, p1_name, p2_name):
    """Play one game and record all board states."""
    game = Connect4()
    frames = [{
        'board': game.board.copy(), 'move': -1, 'player': None, 'col': -1,
        'p1_name': p1_name, 'p2_name': p2_name, 'winner': None, 'move_num': 0,
    }]

    players = {1: (p1_fn, p1_name), -1: (p2_fn, p2_name)}
    move_num = 0

    while not game.done and move_num < 42:
        obs = game._get_obs()
        mask = game.valid_mask()
        player_fn, player_name = players[game.current_player]
        col = player_fn(obs, mask)
        current_player = game.current_player
        game.step(col)
        move_num += 1

        frames.append({
            'board': game.board.copy(), 'move': move_num,
            'player': player_name, 'col': col,
            'p1_name': p1_name, 'p2_name': p2_name,
            'winner': game.winner if game.done else None,
            'move_num': move_num,
        })

    return frames


def draw_board(ax, board, title="", subtitle="", highlight_col=-1):
    """Draw a Connect 4 board with pieces."""
    ax.clear()
    rows, cols = board.shape
    ax.set_facecolor(BLUE_BG)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()

    for r in range(rows):
        for c in range(cols):
            cell = board[r, c]
            color = YELLOW if cell == 1 else RED if cell == -1 else EMPTY_COLOR
            circle = plt.Circle((c, r), 0.42, color=color, ec='white', linewidth=1.5)
            ax.add_patch(circle)

    if 0 <= highlight_col < cols:
        rect = patches.FancyBboxPatch(
            (highlight_col - 0.48, -0.48), 0.96, rows - 0.04,
            boxstyle="round,pad=0.02", linewidth=2,
            edgecolor='white', facecolor='none', alpha=0.6
        )
        ax.add_patch(rect)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
    if subtitle:
        ax.text(cols / 2 - 0.5, -0.8, subtitle, ha='center', va='center',
                fontsize=11, color=WHITE, style='italic')


def create_gif(frames, output_path, sec_per_step=0.3):
    """Create GIF from game frames."""
    fps = 1.0 / sec_per_step
    fig, ax = plt.subplots(1, 1, figsize=(8, 7), facecolor='#0d1117')
    fig.subplots_adjust(top=0.88, bottom=0.05)

    def animate(i):
        idx = min(i, len(frames) - 1)
        f = frames[idx]
        if f['move'] <= 0:
            title = f"CO-TRAINED: {f['p1_name']} vs {f['p2_name']}"
            sub = "Game Start"
        elif f['winner'] is not None:
            w = f['p1_name'] if f['winner'] == 1 else f['p2_name'] if f['winner'] == -1 else "DRAW"
            title = f"CO-TRAINED: {f['p1_name']} vs {f['p2_name']}"
            sub = f"WINNER: {w}!" if f['winner'] != 0 else "DRAW!"
        else:
            title = f"CO-TRAINED: {f['p1_name']} vs {f['p2_name']}"
            sub = f"Move {f['move_num']}: {f['player']} -> Col {f['col']}"
        draw_board(ax, f['board'], title, sub, f.get('col', -1))

    total_frames = len(frames) + int(fps * 2)  # 2 sec pause at end
    anim = FuncAnimation(fig, animate, frames=total_frames,
                         interval=sec_per_step * 1000, repeat=False)
    writer = PillowWriter(fps=fps)
    anim.save(output_path, writer=writer, dpi=80)
    plt.close()
    print(f"Saved: {output_path}", flush=True)


def main():
    device = torch.device("cpu")
    print("Loading co-trained models...", flush=True)

    ppo = load_model(os.path.join(config.OUTPUT_DIR, "cotrain", "ppo_cotrained.pt"), device)
    grpo = load_model(os.path.join(config.OUTPUT_DIR, "cotrain", "grpo_cotrained.pt"), device)

    ppo_det = make_policy_fn(ppo, deterministic=True)
    grpo_det = make_policy_fn(grpo, deterministic=True)
    ppo_stoch = make_policy_fn(ppo, deterministic=False)
    grpo_stoch = make_policy_fn(grpo, deterministic=False)

    out_dir = os.path.join(config.OUTPUT_DIR, "cotrain", "replays")
    os.makedirs(out_dir, exist_ok=True)

    # Game 1: PPO first (deterministic)
    print("\nGame 1: PPO first (deterministic)...", flush=True)
    f1 = record_game(ppo_det, grpo_det, "PPO (Yellow)", "GRPO (Red)")
    w1 = f1[-1]['winner']
    print(f"  {len(f1)} frames, winner: {'PPO' if w1==1 else 'GRPO' if w1==-1 else 'Draw'}", flush=True)
    create_gif(f1, os.path.join(out_dir, "cotrain_game1_ppo_first.gif"))

    # Game 2: GRPO first (deterministic)
    print("\nGame 2: GRPO first (deterministic)...", flush=True)
    f2 = record_game(grpo_det, ppo_det, "GRPO (Yellow)", "PPO (Red)")
    w2 = f2[-1]['winner']
    print(f"  {len(f2)} frames, winner: {'GRPO' if w2==1 else 'PPO' if w2==-1 else 'Draw'}", flush=True)
    create_gif(f2, os.path.join(out_dir, "cotrain_game2_grpo_first.gif"))

    # Game 3: PPO first (stochastic for variety)
    print("\nGame 3: PPO first (stochastic)...", flush=True)
    f3 = record_game(ppo_stoch, grpo_stoch, "PPO (Yellow)", "GRPO (Red)")
    w3 = f3[-1]['winner']
    print(f"  {len(f3)} frames, winner: {'PPO' if w3==1 else 'GRPO' if w3==-1 else 'Draw'}", flush=True)
    create_gif(f3, os.path.join(out_dir, "cotrain_game3_stochastic.gif"))

    print(f"\nAll co-trained replays saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
