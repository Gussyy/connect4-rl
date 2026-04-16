"""
Configuration for Connect 4 RL study.
PPO vs GRPO comparison on a ~1K param Transformer.
"""

# ── Game ───────────────────────────────────────────────────────
ROWS = 6
COLS = 7
WIN_LENGTH = 4

# ── Model (~1K params) ────────────────────────────────────────
EMBED_DIM = 8           # Internal dimension (small!)
NUM_HEADS = 2           # Attention heads (8/2 = 4 dim per head)
NUM_LAYERS = 1          # Single transformer layer
FFN_DIM = 16            # Feed-forward hidden dim
INPUT_DIM = 50          # 42 board + 1 turn + 7 valid mask
OUTPUT_DIM = 7          # 7 columns

# ── Training ──────────────────────────────────────────────────
TOTAL_STEPS = 15_000
WARMUP_EPISODES = 100           # First 100 episodes: play against random opponent only
SELF_PLAY_RATIO = 0.95          # After warmup: 95% self-play, 5% random opponent
# After warmup: self-play training with gradual curriculum
# Progress: at episode E, probability of random mid-game start = min((E - WARMUP) / 10000, 0.8)

LEARNING_RATE = 3e-4
GAMMA = 0.99                    # Discount factor
MAX_STEPS_PER_EPISODE = 20      # Max moves per player per game (game draws if exceeded)
DEVICE = "cuda"                 # Will fallback to CPU if no GPU

# ── Exploration ───────────────────────────────────────────────
TRAIN_TEMPERATURE = 2.0         # High temp during training for diverse action sampling
EVAL_TEMPERATURE = 1.0          # Standard temp at evaluation time
PLAY_TEMPERATURE = 0.8          # Slightly below 1.0 for web play (stochastic but sensible)
EPSILON_START = 0.30            # 30% chance of random move at start of training
EPSILON_END = 0.05              # Decays to 5% by end of training
EPSILON_DECAY_STEPS = 12_000    # Linear decay over this many training steps

# ── PPO-Specific ──────────────────────────────────────────────
PPO_CLIP_EPS = 0.2
PPO_EPOCHS = 4                  # PPO update epochs per batch
PPO_BATCH_SIZE = 64             # Games per update
PPO_GAE_LAMBDA = 0.95
PPO_VALUE_COEF = 0.5
PPO_ENTROPY_COEF = 0.01

# ── GRPO-Specific ─────────────────────────────────────────────
GRPO_GROUP_SIZE = 8             # Games per group (play 8 games from same state)
GRPO_BATCH_SIZE = 64            # Games per update
GRPO_KL_COEF = 0.01            # KL penalty coefficient

# ── Logging ───────────────────────────────────────────────────
LOG_INTERVAL = 100              # Log every N steps
SAVE_INTERVAL = 5000            # Save checkpoint every N steps
EVAL_GAMES = 100                # Games to evaluate at each log interval
OUTPUT_DIR = "./output"
