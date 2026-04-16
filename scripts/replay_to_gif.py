#!/usr/bin/env python3
"""
Convert self-play JSON replay logs into GIF animations.

Usage:
  python scripts/replay_to_gif.py                    # Convert ALL replays from all phases
  python scripts/replay_to_gif.py output/ppo/selfplay # Convert replays from one directory
  python scripts/replay_to_gif.py path/to/replay.json # Convert a single replay file

Reads the JSON logs saved by record_self_play() during training and generates
animated GIFs showing piece-by-piece board progression.
"""
import os
import sys
import json
import glob
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter

from src import config

# Board colors
BLUE_BG = '#1a5276'
EMPTY_COLOR = '#2c3e50'
YELLOW = '#f1c40f'
RED = '#e74c3c'
WHITE = '#ecf0f1'

ROWS = config.ROWS
COLS = config.COLS


def parse_board_str(board_str):
    """Parse a board render string back into a numpy array."""
    board = np.zeros((ROWS, COLS), dtype=int)
    lines = board_str.strip().split('\n')

    for i, line in enumerate(lines):
        if i >= ROWS:
            break
        # Board render format: |.| |X|O|.| | etc.
        cols_found = 0
        for ch in line:
            if ch in '.XO ':
                if cols_found < COLS:
                    if ch == 'X':
                        board[i, cols_found] = 1
                    elif ch == 'O':
                        board[i, cols_found] = -1
                    cols_found += 1

    return board


def parse_replay_json(path):
    """Parse a replay JSON file into a list of frames."""
    with open(path) as f:
        data = json.load(f)

    log = data.get('log', [])
    step_or_ep = data.get('step', data.get('episode', '?'))
    frames = []

    for entry in log:
        if isinstance(entry, (list, tuple)):
            board_str = entry[0]
            player = entry[1] if len(entry) > 1 else 0
            action = entry[2] if len(entry) > 2 else -1
        else:
            continue

        board = parse_board_str(board_str)
        frames.append({
            'board': board,
            'player': player,
            'action': action,
        })

    return frames, step_or_ep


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
            if cell == 1:
                color = YELLOW
            elif cell == -1:
                color = RED
            else:
                color = EMPTY_COLOR

            circle = plt.Circle((c, r), 0.42, color=color, ec='white', linewidth=1.5)
            ax.add_patch(circle)

    if 0 <= highlight_col < cols:
        rect = patches.FancyBboxPatch(
            (highlight_col - 0.48, -0.48), 0.96, rows - 0.04,
            boxstyle="round,pad=0.02", linewidth=2,
            edgecolor='white', facecolor='none', alpha=0.6
        )
        ax.add_patch(rect)

    for c in range(cols):
        ax.text(c, rows - 0.1, str(c), ha='center', va='top',
                fontsize=10, color='white', alpha=0.5)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
    if subtitle:
        ax.text(cols / 2 - 0.5, -0.8, subtitle, ha='center', va='center',
                fontsize=11, color=WHITE, style='italic')


def create_gif(frames, output_path, label="Self-Play", sec_per_step=0.4):
    """Create a GIF from parsed frames."""
    if not frames:
        print(f"  No frames to render, skipping")
        return

    fps = 1.0 / sec_per_step
    fig, ax = plt.subplots(1, 1, figsize=(8, 7), facecolor='#0d1117')
    fig.subplots_adjust(top=0.88, bottom=0.05)

    def animate(i):
        if i >= len(frames):
            frame = frames[-1]
        else:
            frame = frames[i]

        board = frame['board']
        player = frame.get('player', 0)
        action = frame.get('action', -1)

        if i == 0:
            title = label
            subtitle = "Game Start"
        elif i >= len(frames) - 1 or frame.get('player', 0) == 0:
            # Final frame — determine winner from board
            title = label
            p1_count = np.sum(board == 1)
            p2_count = np.sum(board == -1)
            subtitle = f"Game Over (Move {i})"
        else:
            player_name = "P1 (Yellow)" if player == 1 else "P2 (Red)"
            title = label
            subtitle = f"Move {i}: {player_name} -> Col {action}"

        draw_board(ax, board, title=title, subtitle=subtitle,
                   highlight_col=action if action >= 0 else -1)

    # Add pause frames at the end
    total_frames = len(frames) + int(fps * 2)

    anim = FuncAnimation(fig, animate, frames=total_frames,
                         interval=sec_per_step * 1000, repeat=False)

    writer = PillowWriter(fps=fps)
    anim.save(output_path, writer=writer, dpi=80)
    plt.close()
    print(f"  Saved: {output_path}")


def convert_directory(replay_dir, gif_dir=None, label_prefix=""):
    """Convert all JSON replays in a directory to GIFs."""
    if gif_dir is None:
        gif_dir = os.path.join(replay_dir, "gifs")
    os.makedirs(gif_dir, exist_ok=True)

    json_files = sorted(glob.glob(os.path.join(replay_dir, "*.json")))
    if not json_files:
        print(f"No JSON replays found in {replay_dir}")
        return

    print(f"Converting {len(json_files)} replays from {replay_dir}...")

    for jf in json_files:
        basename = os.path.splitext(os.path.basename(jf))[0]
        gif_path = os.path.join(gif_dir, f"{basename}.gif")

        # Extract step/episode number for label
        nums = re.findall(r'\d+', basename)
        num_str = nums[-1] if nums else "?"

        if "cotrain" in basename:
            label = f"{label_prefix}Co-Train Episode {num_str}"
        elif "selfplay" in basename:
            label = f"{label_prefix}Self-Play Step {num_str}"
        else:
            label = f"{label_prefix}{basename}"

        frames, step = parse_replay_json(jf)
        if frames:
            create_gif(frames, gif_path, label=label)
        else:
            print(f"  Skipping {basename} (no frames)")


def main():
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if target.endswith('.json'):
            # Single file
            frames, step = parse_replay_json(target)
            gif_path = target.replace('.json', '.gif')
            label = f"Replay (step {step})"
            create_gif(frames, gif_path, label=label)
        elif os.path.isdir(target):
            convert_directory(target)
        else:
            print(f"Not found: {target}")
            sys.exit(1)
    else:
        # Convert ALL replay directories
        print("=" * 60)
        print("Converting all replay logs to GIFs")
        print("=" * 60)

        dirs_to_convert = [
            (os.path.join(config.OUTPUT_DIR, "ppo", "selfplay"), "PPO "),
            (os.path.join(config.OUTPUT_DIR, "grpo", "selfplay"), "GRPO "),
            (os.path.join(config.OUTPUT_DIR, "cotrain", "replays"), ""),
        ]

        for replay_dir, prefix in dirs_to_convert:
            if os.path.isdir(replay_dir):
                gif_dir = os.path.join(replay_dir, "gifs")
                convert_directory(replay_dir, gif_dir, label_prefix=prefix)
            else:
                print(f"Skipping {replay_dir} (not found)")

        print("\nDone! GIFs saved in each replay directory under gifs/")


if __name__ == "__main__":
    main()
