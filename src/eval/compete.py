#!/usr/bin/env python3
"""
Head-to-head competition: PPO vs GRPO trained models.
Plays 1000 games with each model taking turns going first.
Both models have their policies locked (deterministic play).
"""
import os
import json
import torch
import numpy as np
from collections import defaultdict

from src import config
from src.env.game import Connect4, play_game
from src.model.transformer import SmallTransformer, make_policy_fn


def load_model(path, device):
    """Load a trained model from checkpoint."""
    model = SmallTransformer().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def compete(ppo_model, grpo_model, num_games=1000, record_games=10):
    """
    Run head-to-head competition.
    Half the games PPO goes first, half GRPO goes first.
    """
    ppo_policy = make_policy_fn(ppo_model, deterministic=True)
    grpo_policy = make_policy_fn(grpo_model, deterministic=True)

    results = defaultdict(int)
    recorded = []

    for i in range(num_games):
        # Alternate who goes first
        if i % 2 == 0:
            # PPO is player 1, GRPO is player 2
            winner, log = play_game(ppo_policy, grpo_policy, record=(i < record_games))
            if winner == 1:
                results['ppo_wins'] += 1
            elif winner == -1:
                results['grpo_wins'] += 1
            else:
                results['draws'] += 1
            if log:
                recorded.append({'game': i, 'ppo_player': 1, 'winner': winner, 'log': log})
        else:
            # GRPO is player 1, PPO is player 2
            winner, log = play_game(grpo_policy, ppo_policy, record=(i < record_games))
            if winner == 1:
                results['grpo_wins'] += 1
            elif winner == -1:
                results['ppo_wins'] += 1
            else:
                results['draws'] += 1
            if log:
                recorded.append({'game': i, 'grpo_player': 1, 'winner': winner, 'log': log})

    results['total'] = num_games
    results['ppo_win_rate'] = results['ppo_wins'] / num_games
    results['grpo_win_rate'] = results['grpo_wins'] / num_games
    results['draw_rate'] = results['draws'] / num_games

    return dict(results), recorded


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

    ppo_path = os.path.join(config.OUTPUT_DIR, "ppo", "final.pt")
    grpo_path = os.path.join(config.OUTPUT_DIR, "grpo", "final.pt")

    if not os.path.exists(ppo_path):
        print(f"ERROR: PPO model not found at {ppo_path}. Train PPO first.")
        return
    if not os.path.exists(grpo_path):
        print(f"ERROR: GRPO model not found at {grpo_path}. Train GRPO first.")
        return

    print("Loading models...")
    ppo_model = load_model(ppo_path, device)
    grpo_model = load_model(grpo_path, device)

    print(f"\n{'='*60}")
    print("CONNECT 4 CHAMPIONSHIP: PPO vs GRPO")
    print(f"{'='*60}")
    print(f"1000 games | Alternating first player | Deterministic play")
    print(f"{'='*60}\n")

    results, recorded_games = compete(ppo_model, grpo_model, num_games=1000)

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"PPO wins:    {results['ppo_wins']:>4} ({results['ppo_win_rate']:.1%})")
    print(f"GRPO wins:   {results['grpo_wins']:>4} ({results['grpo_win_rate']:.1%})")
    print(f"Draws:       {results['draws']:>4} ({results['draw_rate']:.1%})")
    print(f"{'='*60}")

    if results['ppo_wins'] > results['grpo_wins']:
        margin = results['ppo_win_rate'] - results['grpo_win_rate']
        print(f"\nWINNER: PPO (by {margin:.1%} margin)")
    elif results['grpo_wins'] > results['ppo_wins']:
        margin = results['grpo_win_rate'] - results['ppo_win_rate']
        print(f"\nWINNER: GRPO (by {margin:.1%} margin)")
    else:
        print(f"\nRESULT: DRAW")

    # Save results
    os.makedirs(os.path.join(config.OUTPUT_DIR, "competition"), exist_ok=True)

    with open(os.path.join(config.OUTPUT_DIR, "competition", "results.json"), 'w') as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(config.OUTPUT_DIR, "competition", "games.json"), 'w') as f:
        json.dump(recorded_games, f, indent=2, default=str)

    print(f"\nResults saved to {config.OUTPUT_DIR}/competition/")


if __name__ == "__main__":
    main()
