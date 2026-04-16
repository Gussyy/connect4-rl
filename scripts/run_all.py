#!/usr/bin/env python3
"""
Run the complete study pipeline:
  Phase 1: Train PPO (15K steps, warmup -> self-play with epsilon decay)
  Phase 2: Train GRPO (15K steps, same schedule)
  Phase 3: Head-to-Head Competition (1000 games)
  Phase 4: Co-Training (20K episodes, both learn against each other)
  Phase 5: Strategy Analysis (action distributions, blocking, entropy)

Produces replays every 500 episodes throughout all phases.
"""
import os
import sys
import json
import time
import subprocess
import torch

# Add project root to path so 'src' package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config


def main():
    print("=" * 70)
    print("CONNECT 4 RL STUDY: PPO vs GRPO")
    print("=" * 70)
    print(f"Model: Small Transformer (~1K params)")
    print(f"  EMBED_DIM={config.EMBED_DIM}, HEADS={config.NUM_HEADS}, "
          f"LAYERS={config.NUM_LAYERS}, FFN={config.FFN_DIM}")
    print(f"Training: {config.TOTAL_STEPS} steps each")
    print(f"Warmup: {config.WARMUP_EPISODES} episodes (100% random opponent)")
    print(f"Then: self-play ({config.SELF_PLAY_RATIO:.0%}) with curriculum")
    print(f"Exploration: temp={config.TRAIN_TEMPERATURE}, "
          f"epsilon={config.EPSILON_START}->{config.EPSILON_END}")
    print(f"Co-training: 20K episodes")
    print(f"Replays: every 500 episodes")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    study_start = time.time()

    # === Phase 1: Train PPO ===
    print("\n" + "=" * 70)
    print("PHASE 1: TRAINING PPO (15K steps)")
    print("=" * 70)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    from src.trainers.ppo import train_ppo
    ppo_results = train_ppo()
    phase1_time = time.time() - study_start
    print(f"Phase 1 complete in {phase1_time:.1f}s")

    # === Phase 2: Train GRPO ===
    print("\n" + "=" * 70)
    print("PHASE 2: TRAINING GRPO (15K steps)")
    print("=" * 70)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    from src.trainers.grpo import train_grpo
    grpo_results = train_grpo()
    phase2_time = time.time() - study_start - phase1_time
    print(f"Phase 2 complete in {phase2_time:.1f}s")

    # === Phase 3: Head-to-Head Competition ===
    print("\n" + "=" * 70)
    print("PHASE 3: HEAD-TO-HEAD COMPETITION (1000 games)")
    print("=" * 70)

    from src.eval.compete import load_model, compete
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    ppo_model = load_model(os.path.join(config.OUTPUT_DIR, "ppo", "final.pt"), device)
    grpo_model = load_model(os.path.join(config.OUTPUT_DIR, "grpo", "final.pt"), device)
    comp_results, _ = compete(ppo_model, grpo_model, num_games=1000)

    # === Phase 4: Co-Training ===
    print("\n" + "=" * 70)
    print("PHASE 4: CO-TRAINING PPO vs GRPO (20K episodes)")
    print("=" * 70)

    # Import and run co-training
    import subprocess
    cotrain_script = os.path.join(os.path.dirname(__file__), "co_train.py")
    result = subprocess.run(
        [sys.executable, cotrain_script],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        capture_output=False
    )
    if result.returncode != 0:
        print(f"WARNING: Co-training exited with code {result.returncode}")

    # === Phase 5: Strategy Analysis ===
    print("\n" + "=" * 70)
    print("PHASE 5: STRATEGY ANALYSIS")
    print("=" * 70)

    analyze_script = os.path.join(os.path.dirname(__file__), "analyze_strategy.py")
    if os.path.exists(analyze_script):
        result = subprocess.run(
            [sys.executable, analyze_script],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=False
        )
        if result.returncode != 0:
            print(f"WARNING: Analysis exited with code {result.returncode}")
    else:
        print("analyze_strategy.py not found, skipping")

    # === Phase 6: Generate Replay GIFs ===
    print("\n" + "=" * 70)
    print("PHASE 6: GENERATING REPLAY GIFs")
    print("=" * 70)

    gif_script = os.path.join(os.path.dirname(__file__), "replay_to_gif.py")
    if os.path.exists(gif_script):
        result = subprocess.run(
            [sys.executable, gif_script],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=False
        )
        if result.returncode != 0:
            print(f"WARNING: GIF generation exited with code {result.returncode}")
    else:
        print("replay_to_gif.py not found, skipping")

    total_time = time.time() - study_start

    # === Final Report ===
    report = {
        'study': 'Connect 4 RL: PPO vs GRPO',
        'model_params': ppo_results['params'],
        'model_config': {
            'embed_dim': config.EMBED_DIM,
            'num_heads': config.NUM_HEADS,
            'num_layers': config.NUM_LAYERS,
            'ffn_dim': config.FFN_DIM,
        },
        'training_steps': config.TOTAL_STEPS,
        'warmup_episodes': config.WARMUP_EPISODES,
        'epsilon_schedule': f"{config.EPSILON_START} -> {config.EPSILON_END} over {config.EPSILON_DECAY_STEPS} steps",
        'temperature': config.TRAIN_TEMPERATURE,
        'ppo': ppo_results,
        'grpo': grpo_results,
        'competition': comp_results,
        'cotrain_episodes': 20000,
        'compute_comparison': {
            'ppo_total_time_sec': ppo_results['total_time_sec'],
            'grpo_total_time_sec': grpo_results['total_time_sec'],
            'ppo_avg_step_time': ppo_results['avg_step_time_sec'],
            'grpo_avg_step_time': grpo_results['avg_step_time_sec'],
            'ppo_peak_gpu_mb': ppo_results['peak_gpu_mb'],
            'grpo_peak_gpu_mb': grpo_results['peak_gpu_mb'],
            'ppo_total_games': ppo_results['total_games'],
            'grpo_total_games': grpo_results['total_games'],
            'time_ratio': grpo_results['total_time_sec'] / max(ppo_results['total_time_sec'], 0.001),
        },
        'total_study_time_sec': total_time,
    }

    with open(os.path.join(config.OUTPUT_DIR, "study_report.json"), 'w') as f:
        json.dump(report, f, indent=2)

    # Print summary
    print("\n" + "=" * 70)
    print("FINAL STUDY REPORT")
    print("=" * 70)

    print(f"\n--- Model ---")
    print(f"Parameters: ~{ppo_results['params']:,}")
    print(f"Architecture: {config.NUM_LAYERS}L, {config.NUM_HEADS}H, d={config.EMBED_DIM}")

    print(f"\n--- Win Rate vs Random ---")
    print(f"PPO:  {ppo_results['final_win_rate']:.1%}")
    print(f"GRPO: {grpo_results['final_win_rate']:.1%}")

    print(f"\n--- Head-to-Head (1000 games) ---")
    print(f"PPO wins:  {comp_results['ppo_wins']} ({comp_results['ppo_win_rate']:.1%})")
    print(f"GRPO wins: {comp_results['grpo_wins']} ({comp_results['grpo_win_rate']:.1%})")
    print(f"Draws:     {comp_results['draws']} ({comp_results['draw_rate']:.1%})")

    print(f"\n--- Compute Comparison ---")
    print(f"{'Metric':<25} {'PPO':>12} {'GRPO':>12} {'Ratio':>8}")
    print("-" * 60)
    print(f"{'Total time (sec)':<25} {ppo_results['total_time_sec']:>12.1f} {grpo_results['total_time_sec']:>12.1f} {report['compute_comparison']['time_ratio']:>7.2f}x")
    print(f"{'Avg step time (sec)':<25} {ppo_results['avg_step_time_sec']:>12.4f} {grpo_results['avg_step_time_sec']:>12.4f}")
    print(f"{'Peak GPU (MB)':<25} {ppo_results['peak_gpu_mb']:>12.0f} {grpo_results['peak_gpu_mb']:>12.0f}")
    print(f"{'Total games played':<25} {ppo_results['total_games']:>12} {grpo_results['total_games']:>12}")

    if comp_results['ppo_wins'] > comp_results['grpo_wins']:
        print(f"\n>>> WINNER: PPO")
    elif comp_results['grpo_wins'] > comp_results['ppo_wins']:
        print(f"\n>>> WINNER: GRPO")
    else:
        print(f"\n>>> RESULT: DRAW")

    print(f"\nTotal study time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Report saved to: {config.OUTPUT_DIR}/study_report.json")
    print(f"Replays saved every 500 episodes in output/{{ppo,grpo}}/selfplay/ and output/cotrain/replays/")


if __name__ == "__main__":
    main()
