"""
Shared utilities: live CSV logging, reward plotting, compute tracking.
"""
import os
import csv
import time
import json
import torch
import numpy as np
from pathlib import Path
from src import config


class LiveLogger:
    """
    Writes a CSV log that updates every step.
    You can open the CSV at any time to see current training progress.
    """

    def __init__(self, method: str):
        self.method = method
        self.dir = os.path.join(config.OUTPUT_DIR, method)
        os.makedirs(self.dir, exist_ok=True)

        self.csv_path = os.path.join(self.dir, "training_log.csv")
        self.json_path = os.path.join(self.dir, "training_log.json")
        self.rows = []

        # CSV header
        self.fields = [
            'step', 'win_rate', 'loss', 'wins', 'losses', 'draws',
            'phase', 'elapsed_sec', 'step_time_sec', 'gpu_mem_mb',
            'total_games', 'entropy', 'kl', 'value_loss', 'policy_loss',
        ]
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fields)
            writer.writeheader()

    def log(self, metrics: dict):
        """Append one row to CSV and JSON log (flushed immediately)."""
        # Fill missing fields with 0
        row = {k: metrics.get(k, 0) for k in self.fields}
        self.rows.append(row)

        # Append to CSV (opens, appends, closes = always readable)
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fields)
            writer.writerow(row)

        # Also write full JSON (overwrite each time)
        with open(self.json_path, 'w') as f:
            json.dump(self.rows, f, indent=2)

    def get_metric_history(self, key: str) -> list:
        return [r.get(key, 0) for r in self.rows]


def plot_rewards(logger: LiveLogger, save_path: str = None):
    """
    Plot training reward curves and save as PNG.
    Called every 50 steps so you can watch progress.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        return  # Skip if matplotlib not installed

    if len(logger.rows) < 2:
        return

    steps = logger.get_metric_history('step')
    win_rates = logger.get_metric_history('win_rate')
    losses = logger.get_metric_history('loss')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Win rate over training
    axes[0].plot(steps, win_rates, 'b-', linewidth=2, label='Win Rate vs Random')
    axes[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50% baseline')
    axes[0].set_xlabel('Training Step')
    axes[0].set_ylabel('Win Rate')
    axes[0].set_title(f'{logger.method.upper()} - Win Rate vs Random Opponent')
    axes[0].legend()
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.3)

    # Note: mixed 90/10 starts after first ~10 episodes (essentially step 0)
    # No phase transition line needed — it's mixed from the start

    # Plot 2: Loss over training
    axes[1].plot(steps, losses, 'r-', linewidth=2)
    axes[1].set_xlabel('Training Step')
    axes[1].set_ylabel('Loss')
    axes[1].set_title(f'{logger.method.upper()} - Training Loss')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(logger.dir, "reward_curve.png")
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def plot_comparison(ppo_log_path: str, grpo_log_path: str, save_path: str):
    """Plot PPO vs GRPO comparison chart."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    with open(ppo_log_path) as f:
        ppo_data = json.load(f)
    with open(grpo_log_path) as f:
        grpo_data = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Win rate comparison
    ppo_steps = [r['step'] for r in ppo_data]
    ppo_wr = [r['win_rate'] for r in ppo_data]
    grpo_steps = [r['step'] for r in grpo_data]
    grpo_wr = [r['win_rate'] for r in grpo_data]

    axes[0].plot(ppo_steps, ppo_wr, 'b-', linewidth=2, label='PPO')
    axes[0].plot(grpo_steps, grpo_wr, 'r-', linewidth=2, label='GRPO')
    axes[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('Win Rate vs Random')
    axes[0].set_title('Win Rate: PPO vs GRPO')
    axes[0].legend()
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.3)

    # Loss comparison
    ppo_loss = [r['loss'] for r in ppo_data]
    grpo_loss = [r['loss'] for r in grpo_data]
    axes[1].plot(ppo_steps, ppo_loss, 'b-', linewidth=2, label='PPO')
    axes[1].plot(grpo_steps, grpo_loss, 'r-', linewidth=2, label='GRPO')
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training Loss: PPO vs GRPO')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Step time comparison
    ppo_time = [r['step_time_sec'] for r in ppo_data]
    grpo_time = [r['step_time_sec'] for r in grpo_data]
    axes[2].plot(ppo_steps, ppo_time, 'b-', linewidth=2, label='PPO')
    axes[2].plot(grpo_steps, grpo_time, 'r-', linewidth=2, label='GRPO')
    axes[2].set_xlabel('Step')
    axes[2].set_ylabel('Seconds / Step')
    axes[2].set_title('Compute Time: PPO vs GRPO')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


class ComputeTracker:
    """Track compute usage: time, GPU memory, total games."""

    def __init__(self):
        self.start_time = time.time()
        self.step_times = []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def step_start(self):
        self._step_t = time.time()

    def step_end(self):
        self.step_times.append(time.time() - self._step_t)

    def elapsed(self) -> float:
        return time.time() - self.start_time

    def avg_step_time(self, last_n=10) -> float:
        if not self.step_times:
            return 0
        return float(np.mean(self.step_times[-last_n:]))

    def peak_gpu_mb(self) -> float:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1024**2
        return 0

    def summary(self) -> dict:
        return {
            'total_time_sec': self.elapsed(),
            'avg_step_time_sec': float(np.mean(self.step_times)) if self.step_times else 0,
            'peak_gpu_mb': self.peak_gpu_mb(),
            'total_steps': len(self.step_times),
        }
