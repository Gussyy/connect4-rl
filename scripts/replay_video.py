#!/usr/bin/env python3
"""
Generate replay videos of PPO vs GRPO Connect 4 games.
Saves as MP4 with 0.3 sec per move, colored board visualization.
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
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

from src import config
from src.env.game import Connect4, play_game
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


def record_game(ppo_model, grpo_model, ppo_first=True):
    """Play one game and record all board states + actions."""
    ppo_policy = make_policy_fn(ppo_model, deterministic=True)
    grpo_policy = make_policy_fn(grpo_model, deterministic=True)

    if ppo_first:
        p1, p2 = ppo_policy, grpo_policy
        p1_name, p2_name = "PPO (Yellow)", "GRPO (Red)"
    else:
        p1, p2 = grpo_policy, ppo_policy
        p1_name, p2_name = "GRPO (Yellow)", "PPO (Red)"

    game = Connect4()
    frames = []

    # Initial empty board
    frames.append({
        'board': game.board.copy(),
        'move': -1,
        'player': None,
        'col': -1,
        'p1_name': p1_name,
        'p2_name': p2_name,
        'winner': None,
        'move_num': 0,
    })

    players = {1: (p1, p1_name), -1: (p2, p2_name)}
    move_num = 0

    while not game.done:
        obs = game._get_obs()
        mask = game.valid_mask()
        player_fn, player_name = players[game.current_player]
        col = player_fn(obs, mask)
        current_player = game.current_player
        game.step(col)
        move_num += 1

        frames.append({
            'board': game.board.copy(),
            'move': move_num,
            'player': player_name,
            'col': col,
            'p1_name': p1_name,
            'p2_name': p2_name,
            'winner': game.winner if game.done else None,
            'move_num': move_num,
            'current_player': current_player,
        })

    return frames


def draw_board(ax, board, title="", subtitle="", highlight_col=-1):
    """Draw a Connect 4 board with pieces."""
    ax.clear()
    rows, cols = board.shape

    # Blue background
    ax.set_facecolor(BLUE_BG)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()

    # Draw grid of circles
    for r in range(rows):
        for c in range(cols):
            cell = board[r, c]
            if cell == 1:
                color = YELLOW
            elif cell == -1:
                color = RED
            else:
                color = EMPTY_COLOR

            circle = plt.Circle((c, r), 0.42, color=color, ec='white', linewidth=1.5)
            ax.add_patch(circle)

    # Highlight last move column
    if 0 <= highlight_col < cols:
        rect = patches.FancyBboxPatch(
            (highlight_col - 0.48, -0.48), 0.96, rows - 0.04,
            boxstyle="round,pad=0.02", linewidth=2,
            edgecolor='white', facecolor='none', alpha=0.6
        )
        ax.add_patch(rect)

    # Column numbers
    for c in range(cols):
        ax.text(c, rows - 0.1, str(c), ha='center', va='top',
                fontsize=10, color='white', alpha=0.5)

    ax.set_xticks([])
    ax.set_yticks([])

    # Title
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
    if subtitle:
        ax.text(cols / 2 - 0.5, -0.8, subtitle, ha='center', va='center',
                fontsize=11, color=WHITE, style='italic')


def create_video(frames, output_path, fps=None, sec_per_step=0.3):
    """Create MP4 or GIF video from frames."""
    if fps is None:
        fps = 1.0 / sec_per_step

    fig, ax = plt.subplots(1, 1, figsize=(8, 7), facecolor='#0d1117')
    fig.subplots_adjust(top=0.88, bottom=0.05)

    def animate(i):
        frame = frames[i]
        board = frame['board']
        p1 = frame['p1_name']
        p2 = frame['p2_name']

        if frame['move'] <= 0:
            title = f"CONNECT 4: {p1} vs {p2}"
            subtitle = "Game Start"
        elif frame['winner'] is not None:
            if frame['winner'] == 1:
                winner_name = p1
            elif frame['winner'] == -1:
                winner_name = p2
            else:
                winner_name = "DRAW"
            title = f"CONNECT 4: {p1} vs {p2}"
            subtitle = f"WINNER: {winner_name}!" if frame['winner'] != 0 else "DRAW!"
        else:
            title = f"CONNECT 4: {p1} vs {p2}"
            subtitle = f"Move {frame['move_num']}: {frame['player']} -> Column {frame['col']}"

        draw_board(ax, board, title=title, subtitle=subtitle,
                   highlight_col=frame.get('col', -1))

    # Add extra frames at end to pause on result
    all_frames = frames + [frames[-1]] * int(fps * 2)  # 2 sec pause at end

    def animate_wrapper(i):
        return animate(min(i, len(frames) - 1))

    anim = FuncAnimation(fig, animate_wrapper, frames=len(all_frames),
                         interval=sec_per_step * 1000, repeat=False)

    # Try MP4 first, fallback to GIF
    if output_path.endswith('.mp4'):
        try:
            writer = FFMpegWriter(fps=fps, metadata={'title': 'Connect 4 PPO vs GRPO'})
            anim.save(output_path, writer=writer, dpi=100)
            print(f"Saved MP4: {output_path}", flush=True)
        except Exception as e:
            # Fallback to GIF
            gif_path = output_path.replace('.mp4', '.gif')
            writer = PillowWriter(fps=fps)
            anim.save(gif_path, writer=writer, dpi=80)
            print(f"MP4 failed ({e}), saved GIF: {gif_path}", flush=True)
    else:
        writer = PillowWriter(fps=fps)
        anim.save(output_path, writer=writer, dpi=80)
        print(f"Saved GIF: {output_path}", flush=True)

    plt.close()


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print("Loading models...", flush=True)

    ppo_path = os.path.join(config.OUTPUT_DIR, "ppo", "final.pt")
    grpo_path = os.path.join(config.OUTPUT_DIR, "grpo", "final.pt")

    ppo_model = load_model(ppo_path, device)
    grpo_model = load_model(grpo_path, device)

    out_dir = os.path.join(config.OUTPUT_DIR, "replays")
    os.makedirs(out_dir, exist_ok=True)

    # Game 1: PPO goes first
    print("\nRecording Game 1: PPO first...", flush=True)
    frames1 = record_game(ppo_model, grpo_model, ppo_first=True)
    print(f"  {len(frames1)} frames, winner: {frames1[-1]['winner']}", flush=True)
    create_video(frames1, os.path.join(out_dir, "game1_ppo_first.gif"), sec_per_step=0.3)

    # Game 2: GRPO goes first
    print("\nRecording Game 2: GRPO first...", flush=True)
    frames2 = record_game(ppo_model, grpo_model, ppo_first=False)
    print(f"  {len(frames2)} frames, winner: {frames2[-1]['winner']}", flush=True)
    create_video(frames2, os.path.join(out_dir, "game2_grpo_first.gif"), sec_per_step=0.3)

    # Game 3: Another PPO first (different seed)
    print("\nRecording Game 3: PPO first (run 2)...", flush=True)
    frames3 = record_game(ppo_model, grpo_model, ppo_first=True)
    create_video(frames3, os.path.join(out_dir, "game3_ppo_first_v2.gif"), sec_per_step=0.3)

    print(f"\nAll replays saved to: {out_dir}", flush=True)
    print("Open the .gif files to watch the games!", flush=True)


if __name__ == "__main__":
    main()
