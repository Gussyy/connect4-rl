"""
Small Transformer for Connect 4 with tokenized input (~10K params).

Tokenizer:
  Board tokens:  EMPTY=0, MY_PIECE=1, OPP_PIECE=2
  Action tokens: COL_0=3, COL_1=4, COL_2=5, COL_3=6, COL_4=7, COL_5=8, COL_6=9
  Total vocab: 10

Input sequence: 43 tokens
  [42 board cells (row-major, each one of {0,1,2})] + [1 turn token]
  Turn token = action token of the last-played column (or COL_3 at game start)

Output: logits over 7 action tokens (columns 0-6)

Architecture:
  TokenEmbedding(10, 32) + PositionEmbedding(43, 32)
  -> 1x TransformerEncoderLayer(32 dim, 4 heads, 64 ffn)
  -> mean pool -> policy head (7) + value head (1)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src import config


# ── Token Vocabulary ───────────────────────────────────────────
TOKEN_EMPTY = 0
TOKEN_MY_PIECE = 1
TOKEN_OPP_PIECE = 2
TOKEN_COL_0 = 3
TOKEN_COL_1 = 4
TOKEN_COL_2 = 5
TOKEN_COL_3 = 6
TOKEN_COL_4 = 7
TOKEN_COL_5 = 8
TOKEN_COL_6 = 9

VOCAB_SIZE = 10
SEQ_LENGTH = 43  # 42 board + 1 turn


def tokenize(obs: np.ndarray) -> np.ndarray:
    """
    Convert raw observation to token sequence.

    Input obs: [42 board floats, 1 turn_ratio, 7 valid_mask]
    Output: [42 board tokens, 1 turn token] = 43 int64 tokens

    The valid_mask is NOT tokenized -- it's used separately
    to mask invalid actions in the output logits.
    """
    tokens = np.zeros(SEQ_LENGTH, dtype=np.int64)

    # Board: float -> discrete token
    for i in range(42):
        cell = obs[i]
        if cell > 0.5:
            tokens[i] = TOKEN_MY_PIECE
        elif cell < -0.5:
            tokens[i] = TOKEN_OPP_PIECE
        else:
            tokens[i] = TOKEN_EMPTY

    # Turn token: encode game progress as a column token
    # turn_ratio in [0, 1] -> map to one of 7 column tokens
    turn_ratio = obs[42]
    turn_bin = min(int(turn_ratio * 7), 6)
    tokens[42] = TOKEN_COL_0 + turn_bin

    return tokens


def tokenize_batch(obs_batch: np.ndarray) -> np.ndarray:
    """Tokenize a batch of observations. Returns (batch, 43) int64."""
    return np.stack([tokenize(obs) for obs in obs_batch])


class SmallTransformer(nn.Module):
    """
    Tiny Transformer with tokenized input for Connect 4.
    ~10K parameters. Shared backbone with policy + value heads.
    """

    def __init__(self):
        super().__init__()

        # Embeddings
        self.token_emb = nn.Embedding(VOCAB_SIZE, config.EMBED_DIM)
        self.pos_emb = nn.Embedding(SEQ_LENGTH, config.EMBED_DIM)

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.EMBED_DIM,
            nhead=config.NUM_HEADS,
            dim_feedforward=config.FFN_DIM,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=config.NUM_LAYERS
        )

        # Output heads
        self.policy_head = nn.Linear(config.EMBED_DIM, config.OUTPUT_DIM)  # 7 columns
        self.value_head = nn.Linear(config.EMBED_DIM, 1)

        # Position indices (constant buffer)
        self.register_buffer('pos_indices', torch.arange(SEQ_LENGTH))

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor = None):
        """
        Args:
            tokens: (batch, 43) int64 -- tokenized board + turn
            valid_mask: (batch, 7) float -- 1=valid, 0=full column

        Returns:
            logits: (batch, 7) -- policy logits (masked)
            value: (batch, 1) -- state value estimate
        """
        # Embed: tokens -> vectors, add positional encoding
        h = self.token_emb(tokens) + self.pos_emb(self.pos_indices)

        # Transform
        h = self.transformer(h)  # (batch, 43, 32)

        # Pool: mean over all token positions
        h = h.mean(dim=1)  # (batch, 32)

        # Policy
        logits = self.policy_head(h)
        if valid_mask is not None:
            logits = logits.masked_fill(valid_mask == 0, float('-inf'))

        # Value
        value = self.value_head(h)

        return logits, value

    def get_action(self, obs: np.ndarray, valid_mask_np: np.ndarray,
                   deterministic: bool = False,
                   temperature: float = 1.0) -> tuple:
        """
        Select action from raw observation.
        Handles tokenization internally.

        Args:
            obs: raw observation array
            valid_mask_np: valid action mask
            deterministic: if True, always pick argmax (no sampling)
            temperature: controls randomness. >1.0 = more random, <1.0 = more greedy

        Returns: (action_int, log_prob_float, value_float)
        """
        device = next(self.parameters()).device

        tokens = tokenize(obs)
        tokens_t = torch.LongTensor(tokens).unsqueeze(0).to(device)
        mask_t = torch.FloatTensor(valid_mask_np).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, value = self(tokens_t, mask_t)
            # Apply temperature scaling before softmax
            scaled_logits = logits / max(temperature, 1e-8)
            probs = F.softmax(scaled_logits, dim=-1)
            dist = torch.distributions.Categorical(probs)

            if deterministic:
                action = probs.argmax(dim=-1)
            else:
                action = dist.sample()

            # Log prob under the ORIGINAL (unscaled) distribution for training
            orig_probs = F.softmax(logits, dim=-1)
            orig_dist = torch.distributions.Categorical(orig_probs)
            log_prob = orig_dist.log_prob(action)

        return action.item(), log_prob.item(), value.item()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_policy_fn(model: SmallTransformer, deterministic: bool = False,
                   temperature: float = 1.0):
    """Create a policy function for play_game()."""
    def policy(obs, valid_mask):
        action, _, _ = model.get_action(obs, valid_mask,
                                        deterministic=deterministic,
                                        temperature=temperature)
        return action
    return policy
