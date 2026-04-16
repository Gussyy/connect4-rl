# Connect 4 RL Study — PPO vs GRPO

A comparative study of two reinforcement learning algorithms — **PPO** (Proximal Policy Optimization) and **GRPO** (Group Relative Policy Optimization) — learning to play Connect 4 with a tiny transformer model (~10K parameters).

## Key Findings

| Run | Setup | Head-to-Head Result | Insight |
|-----|-------|-------------------|---------|
| Run 2 | Naive GRPO (game-level grouping) | **PPO 1000 – GRPO 0** | Game-level credit assignment is too noisy |
| Run 3 | Per-step GRPO (move-level grouping) | **GRPO 1000 – PPO 0** | Move-level rollouts give exact advantages |
| Run 4 | Co-training (online adversarial) | **PPO 72.9% – GRPO 13.6%** | PPO's critic adapts faster to a changing opponent |

**The core trade-off:** GRPO's per-step rollouts produce a superior static policy (10x compute), but PPO's cheap critic enables faster adaptation in dynamic/adversarial settings.

## Model Architecture

```
SmallTransformer (~10,504 params)
  Input:  43 tokens (42 board cells + 1 turn token)
  Vocab:  10 tokens (EMPTY, MY_PIECE, OPP_PIECE, COL_0..COL_6)
  Embed:  Token(10, 32) + Position(43, 32)
  Body:   1 TransformerEncoder layer, 4 heads, 32d, 64 FFN
  Output: Policy head (7 cols) + Value head (1)
```

## Training Curves

<p align="center">
  <img src="output/ppo/reward_curve.png" width="45%" alt="PPO training curve"/>
  <img src="output/grpo/reward_curve.png" width="45%" alt="GRPO training curve"/>
</p>
<p align="center">
  <img src="output/cotrain/cotrain_curve.png" width="60%" alt="Co-training curve"/>
</p>

## Replay GIFs

| PPO goes first | GRPO goes first |
|:-:|:-:|
| ![game1](output/replays/game1_ppo_first.gif) | ![game2](output/replays/game2_grpo_first.gif) |

## How to Run

### Setup

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

### Train from Scratch

```bash
# Full study: PPO solo → GRPO solo → head-to-head → co-training
python scripts/run_all.py

# Or run individual training scripts:
python scripts/run_grpo_perstep.py   # Per-step GRPO only
python scripts/co_train.py           # Co-training (needs pre-trained checkpoints)
```

### Play in the Browser

```bash
python scripts/web_app.py
# Open http://localhost:8080
```

The web UI lets you:

- **Play** as human vs any trained model (PPO, GRPO, co-trained variants)
- **Watch** bots play each other in real-time
- **Co-train** PPO vs GRPO live — watch them play and learn simultaneously
- **Self-train** any model against itself
- **Learn from human** — models update their weights by observing your moves

### Project Structure

```
connect4-rl/
├── src/
│   ├── config.py              # All hyperparameters
│   ├── model/transformer.py   # SmallTransformer with tokenized input
│   ├── env/game.py            # Connect 4 environment
│   ├── trainers/              # PPO and GRPO training loops
│   ├── eval/                  # Evaluation and head-to-head competition
│   └── utils.py               # Logging, replay, etc.
├── scripts/
│   ├── web_app.py             # Browser UI with live training
│   ├── run_all.py             # Full experiment pipeline
│   ├── co_train.py            # PPO vs GRPO co-training
│   └── run_grpo_perstep.py    # Per-step GRPO training
├── output/                    # Trained weights, curves, replays
└── EXPERIMENT_LOG.md          # Full experiment details & math
```

## Full Experiment Details

See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for the complete write-up including:

- Mathematical formulations for PPO, naive GRPO, and per-step GRPO
- Detailed training dynamics for each run
- Analysis of why per-step GRPO beats PPO in static evaluation but loses in co-training
- Reward function design (sparse + shaping)
- Compute comparisons

## Hardware

Trained on NVIDIA RTX 4070 Ti (12GB VRAM), Windows. Total training time across all runs: ~3.5 hours. Peak GPU usage: 26MB — this study is entirely compute-friendly.
