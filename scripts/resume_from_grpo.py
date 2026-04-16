#!/usr/bin/env python3
"""
Resume study from Phase 2 (GRPO) with reduced steps.
PPO already completed - skip to GRPO training then continue all remaining phases.
"""
import os
import sys
import json
import time
import subprocess
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config

# GRPO steps — now using episode-level sampling so this is fast (~same speed as PPO)
GRPO_STEPS = 15000

def main():
    print("=" * 70)
    print("RESUMING STUDY: GRPO at 3K steps + remaining phases")
    print("=" * 70)
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    study_start = time.time()

    # === Phase 2: Train GRPO (3K steps) ===
    print("\n" + "=" * 70)
    print(f"PHASE 2: TRAINING GRPO ({GRPO_STEPS} steps)")
    print("=" * 70)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Temporarily override config
    original_steps = config.TOTAL_STEPS
    config.TOTAL_STEPS = GRPO_STEPS

    from src.trainers.grpo import train_grpo
    grpo_results = train_grpo()
    phase2_time = time.time() - study_start
    print(f"Phase 2 complete in {phase2_time:.1f}s")

    # Restore config
    config.TOTAL_STEPS = original_steps

    # Load PPO results from saved report or re-derive
    ppo_final = os.path.join(config.OUTPUT_DIR, "ppo", "final.pt")
    ppo_log = os.path.join(config.OUTPUT_DIR, "ppo", "training_log.csv")

    # === Phase 3: Head-to-Head Competition ===
    print("\n" + "=" * 70)
    print("PHASE 3: HEAD-TO-HEAD COMPETITION (1000 games)")
    print("=" * 70)

    from src.eval.compete import load_model, compete
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    ppo_model = load_model(os.path.join(config.OUTPUT_DIR, "ppo", "final.pt"), device)
    grpo_model = load_model(os.path.join(config.OUTPUT_DIR, "grpo", "final.pt"), device)
    comp_results, _ = compete(ppo_model, grpo_model, num_games=1000)

    print(f"PPO wins:  {comp_results['ppo_wins']} ({comp_results['ppo_win_rate']:.1%})")
    print(f"GRPO wins: {comp_results['grpo_wins']} ({comp_results['grpo_win_rate']:.1%})")
    print(f"Draws:     {comp_results['draws']} ({comp_results['draw_rate']:.1%})")

    # === Phase 4: Co-Training ===
    print("\n" + "=" * 70)
    print("PHASE 4: CO-TRAINING PPO vs GRPO (20K episodes)")
    print("=" * 70)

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

    # === Final Summary ===
    print("\n" + "=" * 70)
    print("STUDY COMPLETE")
    print("=" * 70)
    print(f"\nGRPO trained for {GRPO_STEPS} steps")
    print(f"GRPO final win rate vs random: {grpo_results['final_win_rate']:.1%}")
    print(f"\nHead-to-Head (1000 games):")
    print(f"  PPO wins:  {comp_results['ppo_wins']} ({comp_results['ppo_win_rate']:.1%})")
    print(f"  GRPO wins: {comp_results['grpo_wins']} ({comp_results['grpo_win_rate']:.1%})")
    print(f"  Draws:     {comp_results['draws']} ({comp_results['draw_rate']:.1%})")
    print(f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f} min)")

    # Save report
    report = {
        'grpo_steps': GRPO_STEPS,
        'grpo_results': grpo_results,
        'competition': comp_results,
        'total_time_sec': total_time,
    }
    with open(os.path.join(config.OUTPUT_DIR, "resume_report.json"), 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to: {config.OUTPUT_DIR}/resume_report.json")


if __name__ == "__main__":
    main()
