"""Debug: print a full game move-by-move to see what's happening."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src import config
from src.env.game import Connect4
from src.model.transformer import SmallTransformer, make_policy_fn

device = torch.device("cpu")

ppo = SmallTransformer().to(device)
ppo.load_state_dict(torch.load("./output/ppo/final.pt", map_location=device, weights_only=True))
ppo.eval()

grpo = SmallTransformer().to(device)
grpo.load_state_dict(torch.load("./output/grpo/final.pt", map_location=device, weights_only=True))
grpo.eval()

ppo_fn = make_policy_fn(ppo, deterministic=True)
grpo_fn = make_policy_fn(grpo, deterministic=True)

game = Connect4()
players = {1: ("PPO", ppo_fn), -1: ("GRPO", grpo_fn)}

print("=== PPO (X) vs GRPO (O) ===")
print(f"Player 1 (X) = PPO, Player -1 (O) = GRPO\n")
print(game.render())
print()

move = 0
while not game.done and move < 42:
    name, fn = players[game.current_player]
    obs = game._get_obs()
    mask = game.valid_mask()
    col = fn(obs, mask)

    print(f"Move {move+1}: {name} (player {game.current_player}) -> Column {col}")
    game.step(col)
    print(game.render())
    print()
    move += 1

if game.winner == 1:
    print("WINNER: PPO (X)")
elif game.winner == -1:
    print("WINNER: GRPO (O)")
else:
    print("DRAW")
