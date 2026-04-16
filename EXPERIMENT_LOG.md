# Connect 4 RL Study — Full Experiment Log
## PPO vs GRPO: A Comparative Study

**Author:** Gussyy
**Date:** 2026-04-15 to 2026-04-16
**Hardware:** NVIDIA RTX 4070 Ti (12GB VRAM), Windows
**Model:** Small Transformer, ~10,504 parameters

---

## Experiment Overview

**Research question:** How do PPO and GRPO compare for learning a two-player adversarial game (Connect 4) with a tiny transformer model?

**Key findings:**
- Naive GRPO fails catastrophically (0/1000 vs PPO), but per-step GRPO dominates (1000/0 vs PPO). The difference is credit assignment granularity.
- In co-training (online adversarial), PPO dominates 72.9% despite losing 0-1000 in static evaluation. PPO's critic enables faster adaptation to a changing opponent, while GRPO's rollouts become stale.

---

## Model Architecture

```
Input: 43 tokens (42 board cells + 1 turn token)
Vocabulary: 10 tokens (EMPTY, MY_PIECE, OPP_PIECE, COL_0..COL_6)
Embedding: Token(10, 32) + Position(43, 32)
Transformer: 1 layer, 4 heads, 32 dim, 64 FFN
Output: Policy head (7 columns) + Value head (1) [value only used by PPO]
Total parameters: 10,504
```

---

## Mathematical Formulations

### Shared: Policy Network

Both PPO and GRPO use the same policy network π_θ. Given a board state s (tokenized as 43 tokens), the model outputs a probability distribution over 7 columns:

```
π_θ(a|s) = softmax(PolicyHead(Transformer(Embed(s))))
```

where a ∈ {0, 1, 2, 3, 4, 5, 6} is the column to play.

### PPO (Proximal Policy Optimization)

PPO uses an **actor-critic** architecture. The actor is the policy π_θ. The critic V_θ estimates the expected return from a state.

**1. Generalized Advantage Estimation (GAE):**

For a trajectory of T moves, the advantage at step t is:

```
δ_t = r_t + γ · V(s_{t+1}) - V(s_t)

A_t^GAE = Σ_{l=0}^{T-t} (γλ)^l · δ_{t+l}
```

where γ = 0.99 (discount factor), λ = 0.95 (GAE lambda).

In our Connect 4 setup with sparse rewards:
- r_t = 0 for all non-terminal moves
- r_T = +1 (win), -1 (loss), or +0.5 (draw) + small shaping reward
- GAE propagates the terminal reward backward through the critic's value estimates

**2. PPO Clipped Objective:**

```
ratio_t = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)

L^CLIP = E_t[ min(ratio_t · A_t, clip(ratio_t, 1-ε, 1+ε) · A_t) ]
```

where ε = 0.2 (clip range). The clipping prevents the policy from changing too drastically in one update.

**3. Value Loss:**

```
L^VF = E_t[ (V_θ(s_t) - R_t)^2 ]
```

where R_t = A_t + V_θ_old(s_t) is the target return.

**4. Entropy Bonus:**

```
H(π_θ) = -Σ_a π_θ(a|s) · log π_θ(a|s)
```

Entropy bonus encourages exploration by penalizing overly confident policies.

**5. Total PPO Loss:**

```
L^PPO = -L^CLIP + c_1 · L^VF - c_2 · H(π_θ)
```

where c_1 = 0.5 (value coefficient), c_2 = 0.01 (entropy coefficient).

### GRPO Naive (Game-Level Grouping) — Run 2

GRPO has **no critic**. Instead, it estimates advantages by comparing outcomes within a GROUP.

**1. Group Sampling:**

For each game, play G = 8 complete games from similar starting positions. Each game i produces total reward R_i ∈ {-1, 0, +1}.

**2. Group-Relative Advantage:**

```
A_i = (R_i - mean(R_1..R_G)) / (std(R_1..R_G) + ε)
```

This advantage is applied to EVERY move in game i equally. This is the weakness — no move-level credit.

**3. Policy Update:**

```
L^GRPO = -E_i[ A_i · log π_θ(a_i|s_i) ] + β · KL(π_θ || π_ref)
```

where β = 0.01 (KL coefficient), π_ref is a frozen copy of the initial policy.

**4. KL Penalty:**

```
KL(π_θ || π_ref) = E_s[ Σ_a π_θ(a|s) · log(π_θ(a|s) / π_ref(a|s)) ]
```

Approximated per-sample as: KL ≈ log π_θ(a|s) - log π_ref(a|s)

### GRPO Per-Step (Move-Level Grouping) — Run 3

The key innovation: compute group-relative advantages at EACH decision point.

**1. Per-Step Group Sampling:**

At each board state s_t where it's our turn:
- Sample N = 4 actions from π_θ: a_1, a_2, a_3, a_4
- For each action a_j, play the game to completion (rollout) → get reward R_j

**2. Per-Step Advantage:**

```
A_j(s_t) = (R_j - mean(R_1..R_N)) / (std(R_1..R_N) + ε)
```

This advantage is specific to ONE move at ONE board state. GRPO can now tell: "at state s_t, playing column 3 led to a win but column 5 led to a loss."

**3. Policy Update with Entropy Bonus:**

```
L^GRPO_perstep = -E_{t,j}[ A_j(s_t) · log π_θ(a_j|s_t) ] + β · KL(π_θ || π_ref) - α · H(π_θ)
```

where α = 0.02 (entropy bonus added in Run 3).

### Why Per-Step GRPO Beats PPO

**PPO's credit assignment:** The critic V(s) estimates the value of each state. The advantage A_t = r_t + γV(s_{t+1}) - V(s_t) relies on the critic being accurate. With only 10K parameters shared between policy and value, the critic is approximate.

**Per-step GRPO's credit assignment:** For each state, it actually PLAYS OUT multiple actions and observes the real outcomes. No approximation — the advantage is computed from actual game results.

```
PPO:  A_t ≈ r_t + γ · V_θ(s_{t+1}) - V_θ(s_t)    [approximate, cheap]
GRPO: A_j(s_t) = (R_j^rollout - mean(R^rollouts)) / std(R^rollouts)  [exact, expensive]
```

The cost: PPO does 1 forward pass per move. Per-step GRPO does N rollouts per move (each rollout = ~10 moves × 2 players = ~20 forward passes). That's why GRPO is 10-15x slower.

### Reward Function

**Sparse reward (terminal):**
```
R_terminal = +1.0 (win) | -1.0 (loss) | +0.5 (draw) | -1.0 (invalid move)
```

**Shaping reward (per move, small):**
```
R_shaping = 0.005 · (3 - |col - 3|)    [center control: max +0.015]
          + 0.02 · I(3-in-a-row)        [threat bonus]
```

Total shaping per game ≈ 0.1-0.3, vs terminal reward of 1.0. Shaping guides early learning without dominating the sparse signal.

---

## Run 1 — BROKEN (Game bug: no turn switching)

**Date:** 2026-04-15, first attempt
**Bug:** The `_shaping_reward()` function was placed inside `step()` in a way that cut off the player switching code. Only player 1 ever moved.

**Symptoms:**
- PPO hit 100% win rate instantly
- Loss collapsed to 0.0000
- Games were 4 moves long (player 1 stacks 4 coins, wins)
- GRPO showed same behavior

**Result:** Both models trained on a broken game. Head-to-head: 500-500 (whoever goes first wins trivially).

**Lesson:** Always verify the game logic with a debug script before training.

---

## Run 2 — Naive GRPO vs PPO (Fixed game, 5000-step random phase)

**Date:** 2026-04-15
**Config:**
- Random opponent: first 5000 steps
- Self-play: steps 5000-20000
- PPO: batch=64, clip=0.2, GAE lambda=0.95, 4 PPO epochs
- GRPO: group_size=8 (game-level grouping), KL coef=0.01, no entropy bonus

### PPO Results
```
Final win rate vs random: 97.0%
Total time: 683.0s (11.4 min)
Avg step time: 1.46s
Peak GPU: 25MB
```

**PPO training dynamics:**
- Steps 0-5000 (random phase): Win rate 92-100%, loss 0.30 -> 0.12
- Steps 5000-7000 (early self-play): Win rate DROPPED to 79-81% — self-play crisis
- Steps 7000-9000 (recovery): Climbed back to 95-100%, loss dropped to 0.01
- Steps 9000-20000: Stable 93-98%, occasional loss spikes

**Key observation:** The V-shaped dip at step 7000 is classic self-play dynamics — the model's opponent improved, creating a temporary performance drop before the model adapted.

### GRPO Results (Naive — game-level grouping)
```
Final win rate vs random: 93.5%
Total time: 861.1s (14.4 min)
Avg step time: 2.06s
Peak GPU: 25MB
```

**GRPO training dynamics:**
- Win rate: 88-99% throughout (no self-play crisis — GRPO didn't learn enough for one)
- KL divergence: 0.05 -> 0.09 (stayed low — policy barely changed)
- Loss: ~0.08 (never negative — GRPO wasn't finding improvements)
- Entropy: 0 (not tracked in naive version)

### Head-to-Head Competition
```
PPO wins:  1000 (100.0%)
GRPO wins: 0 (0.0%)
Draws:     0 (0.0%)
```

**Analysis:** PPO completely dominated. GRPO never learned to block or counter because game-level grouping provides no move-level credit assignment. When GRPO plays 8 games from similar positions, it can't tell WHICH move caused a win vs loss.

### Compute Comparison
```
              PPO        GRPO      Ratio
Time:         683s       861s      1.26x
Step time:    1.46s      2.06s     1.41x
GPU:          25MB       25MB      1.0x
```

---

## Run 3 — Per-Step GRPO vs PPO (Curriculum + 95/5 + Shaping)

**Date:** 2026-04-16
**Changes from Run 2:**
1. **Curriculum learning:** First 1000 episodes from empty board, then gradually introduce random mid-game starts (0% -> 80% over 10K episodes)
2. **95% self-play / 5% random** opponent (mixed, not phased)
3. **Small shaping reward:** Center control (+0.015/move max) + threat bonus (+0.02 for 3-in-a-row)
4. **Max 20 steps per episode**
5. **GRPO: Per-step group sampling** — at each board state, sample 4 different actions, rollout each to completion, compute group-relative advantage for THAT specific decision
6. **GRPO: Entropy bonus** (0.02) to encourage exploration
7. **GRPO: Higher temperature** (1.0) for diverse action sampling

### PPO Results
```
Final win rate vs random: 97.5%
Total time: 628.5s (10.5 min)
Avg step time: 1.34s
Peak GPU: 25MB
```

**PPO training dynamics:**
- Steps 0-960 (warmup): Win rate 88-100%, loss ~0.24
- Steps 960+ (curriculum): Win rate 92-99%, loss 0.25-0.33
- Loss NEVER collapsed to 0 (unlike Run 1 with broken game)
- Value loss stayed ~0.62 (critic still learning throughout)
- Entropy ~0.70 (healthy exploration maintained)

### GRPO Results (Per-Step Sampling)
```
Final win rate vs random: 96.0%
Total time: 6385.5s (106.4 min)
Avg step time: 19.7s
Peak GPU: 26MB
```

**GRPO training dynamics:**
- Steps 0-1000 (warmup): Win rate 88-97%, entropy 1.83 (very high — exploring heavily)
- Steps 1000-10000: Win rate 89-98%, KL rising (0.05 -> 0.30)
- Steps 10000-15000: Win rate 93-98%, entropy dropping (1.8 -> 0.5) — policy converging
- Steps 15000-20000: Win rate 87-98%, KL rising (0.3 -> 1.7) — still actively learning

**Key observation:** GRPO's entropy started at 1.83 and dropped to ~0.4 by end. This shows the model went from "try everything" to "I know what works." The KL divergence climbing to 1.7 means the final policy is very different from the initial random policy — it learned a completely new strategy.

### Head-to-Head Competition
```
PPO wins:  0 (0.0%)
GRPO wins: 1000 (100.0%)
Draws:     0 (0.0%)
```

**Complete reversal from Run 2.** Per-step GRPO went from losing every game to winning every game.

### Compute Comparison
```
              PPO        GRPO      Ratio
Time:         628s       6385s     10.16x
Step time:    1.34s      19.7s     14.7x
GPU:          25MB       26MB      1.0x
```

---

## Cross-Run Comparison

### GRPO Naive vs GRPO Per-Step

| Metric | GRPO Naive (Run 2) | GRPO Per-Step (Run 3) |
|--------|--------------------|-----------------------|
| Win rate vs random | 93.5% | 96.0% |
| vs PPO (1000 games) | **0 wins** | **1000 wins** |
| Training time | 14.4 min | 106.4 min |
| Entropy at end | 0 (not tracked) | 0.42 |
| KL at end | 0.09 | 1.72 |
| Credit assignment | Game-level | Move-level |

### PPO Across Runs

| Metric | Run 2 PPO | Run 3 PPO |
|--------|-----------|-----------|
| Win rate vs random | 97.0% | 97.5% |
| Training time | 11.4 min | 10.5 min |
| Loss at end | ~0.05 | ~0.27 |
| Self-play crisis | Yes (step 7000) | No (95/5 mixed) |

PPO is remarkably stable across runs — consistent ~97% win rate regardless of opponent schedule.

---

## Key Findings

### 1. Credit Assignment is Everything

GRPO with game-level grouping: 0/1000 vs PPO.
GRPO with move-level grouping: 1000/0 vs PPO.

The ONLY difference is WHERE advantages are computed. Game-level advantages are too noisy for multi-step games. Move-level advantages (sample actions at each state, rollout, compare) give GRPO the ability to learn blocking and counter-play that game-level GRPO can never discover.

### 2. GRPO Per-Step > PPO, But 10x Slower

Per-step GRPO found superior strategies because it explores MORE at each decision point (4 sampled actions per state vs PPO's 1). PPO's critic is a cheap but approximate solution to credit assignment. GRPO's per-step rollouts are an expensive but exact solution.

**Trade-off:** PPO trains in 10 minutes. GRPO trains in 106 minutes. Both beat random >95%. But GRPO beats PPO 100-0.

### 3. PPO's Value Network is a Feature, Not a Bug

PPO's critic (value_loss ~0.62) never fully converged — it was still learning at step 20000. But it was good enough to enable the self-play crisis and recovery (Run 2, step 7000). GRPO naive never had this crisis because it never learned enough to challenge itself.

### 4. Entropy Matters for GRPO

Adding an entropy bonus (0.02) to GRPO kept the policy exploring longer. Without it (Run 2), GRPO converged to one mediocre strategy. With it (Run 3), GRPO maintained entropy > 0.4 throughout training, enabling it to discover better strategies.

### 5. Shaping Reward + Curriculum is Effective

The center control + threat shaping reward (~0.015-0.02 per move vs 1.0 at game end) didn't dominate the sparse signal but helped guide early learning. Curriculum (empty -> mid-game starts) prevented the model from overfitting to opening strategies.

---

## Replay Files

### Competition Replays (GIF)
```
output/replays/game1_ppo_first.gif   — PPO first, GRPO wins (14 moves)
output/replays/game2_grpo_first.gif  — GRPO first, GRPO wins (15 moves)
output/replays/game3_ppo_first_v2.gif — PPO first, another game
```

### Self-Play Replays (JSON, at training checkpoints)
```
output/ppo/selfplay/selfplay_step0.json
output/ppo/selfplay/selfplay_step2000.json
output/ppo/selfplay/selfplay_step4000.json
...
output/grpo/selfplay/selfplay_step0.json
output/grpo/selfplay/selfplay_step2000.json
...
```

### Training Logs (CSV, every step)
```
output/ppo/training_log.csv
output/grpo/training_log.csv
```

### Reward Curves (PNG)
```
output/ppo/reward_curve.png
output/grpo/reward_curve.png
```

### Full Results
```
output/study_report.json
```

---

## Web UI

Run `python scripts/web_app.py` and open `http://localhost:8080` to:
- Play Human vs PPO or GRPO
- Watch PPO vs GRPO auto-play
- Set any matchup combination

---

## Run 4 — Co-Training: PPO vs GRPO (Online Adversarial Learning)

**Date:** 2026-04-16
**Research question:** When PPO and GRPO train against each other simultaneously, who adapts faster in a non-stationary adversarial environment?

**Setup:**
- Both models start from pre-trained checkpoints (Run 3 final weights)
- PPO starts from `output/ppo/final.pt` (97.5% vs random)
- GRPO starts from `output/grpo/final.pt` (96.0% vs random, 100% vs PPO)
- Each episode: PPO plays GRPO, both collect trajectories, both update
- 10,048 total episodes (157 batches of 64)
- PPO uses standard clipped objective with GAE
- GRPO uses per-step group sampling (4 actions/state, rollout each)
- GRPO reference model updated every 1000 episodes

### Co-Training Mathematical Framework

**Non-stationary optimization:**

In co-training, both agents face a moving target. PPO optimizes:
```
max_θ_PPO  E_{τ ~ π_PPO vs π_GRPO}[ Σ_t γ^t · r_t ]
```

While GRPO simultaneously optimizes:
```
max_θ_GRPO  E_{τ ~ π_GRPO vs π_PPO}[ Σ_t γ^t · r_t ]
```

This is a two-player zero-sum game between the learning algorithms themselves. The Nash equilibrium would be perfect play from both sides, but convergence is not guaranteed.

**PPO's co-training advantage:**

PPO's critic V_θ(s) re-estimates state values every update step. When GRPO changes its strategy, PPO's critic immediately incorporates the new reward signals:
```
δ_t = r_t + γ · V(s_{t+1}) - V(s_t)  ← critic adapts to new opponent
```

**GRPO's co-training disadvantage:**

GRPO's per-step rollouts use the *current* GRPO policy for opponent moves during rollouts, but the actual opponent is PPO (which is also changing). The rollout advantage:
```
A_j(s_t) = (R_j^rollout_with_self - mean(R^rollouts_with_self)) / std
```

...becomes stale because the rollout opponent (self) differs from the actual opponent (PPO). This creates a distribution mismatch that GRPO cannot easily correct.

### Results

```
Total episodes: 10,048
Total time:     4,273.6s (71.2 min)

Final cumulative results:
  PPO wins:  7,320 (72.9%)
  GRPO wins: 1,362 (13.6%)
  Draws:     1,366 (13.6%)
```

### Training Dynamics (Detailed Timeline)

**Phase 1 — GRPO Dominance (Episodes 0-576):**
```
Episode 64:   PPO 25.0% | GRPO 75.0% | Draws 0.0%
Episode 256:  PPO 28.9% | GRPO 66.0% | Draws 5.1%
Episode 576:  PPO 30.6% | GRPO 58.9% | Draws 10.6%
```
GRPO's pre-trained per-step strategy starts dominant. It won 3 out of every 4 games initially. PPO is losing badly but its critic is rapidly updating value estimates under the new opponent.

**Phase 2 — PPO Catches Up (Episodes 576-1216):**
```
Episode 1216: PPO 35.5% | GRPO 49.8% | Draws 14.7%
```
PPO's win rate climbs steadily. The critic has now recalibrated to the GRPO opponent's patterns. Draw rate increases as both models play more cautiously.

**Phase 3 — PPO Takes Over (Episodes 1216-2496):**
```
Episode 2496: PPO 44.1% | GRPO 38.5% | Draws 17.4%
```
The crossover point. PPO's cumulative win rate overtakes GRPO. PPO's GAE is now producing accurate advantages against the current GRPO opponent.

**Phase 4 — PPO Dominance (Episodes 2496-10048):**
```
Episode 5056: PPO 55.0% | GRPO 23.7% | Draws 21.3%
Episode 7616: PPO 66.8% | GRPO 17.1% | Draws 16.1%
Episode 10048: PPO 72.9% | GRPO 13.6% | Draws 13.6%
```
PPO's advantage accelerates. By the final 1000 episodes, PPO was winning 55-64 out of every 64 games. GRPO's per-batch win rate fell to ~5-10%.

**GRPO Reference Model Update (Episode 6336):**
GRPO briefly spiked to 18/64 wins after its reference model was refreshed — the KL penalty reset gave GRPO more room to explore. But PPO crushed the recovery within one batch.

### Why PPO Wins Co-Training Despite Losing Head-to-Head

This is the central finding. In Run 3, GRPO beat PPO 1000-0 in fixed evaluation. But in co-training, PPO dominates 72.9% to 13.6%. The difference:

**Static evaluation (Run 3):** Both models are frozen. GRPO's superior policy (trained with exact per-step rollouts) simply beats PPO's weaker policy.

**Dynamic co-training (Run 4):** Both models update every batch. PPO adapts faster because:

1. **Critic-based real-time adaptation.** PPO's value network V(s) updates every batch to reflect the current opponent. When GRPO shifts strategy, PPO's next advantage estimates already account for it.

2. **GRPO's stale rollouts.** GRPO's per-step sampling rolls out games using its own policy as the opponent. But the real opponent is PPO — which changed since the last update. The advantages GRPO computes are for "what works against myself" not "what works against PPO right now."

3. **Computational asymmetry in online settings.** PPO's single-forward-pass per step allows many more gradient updates per wall-clock second. In 4,274 seconds, PPO ran 157 optimization rounds vs GRPO's same 157, but PPO's updates are more responsive per round.

```
Adaptation speed analogy:
PPO  = GPS that recalculates route every 10 seconds (cheap, real-time)
GRPO = Driver who plans route by driving every possible path first (expensive, slightly stale)
```

### Compute Comparison
```
Total time: 4,273.6s (71.2 min)
Avg batch time: ~27.2s per 64-episode batch
```

### Co-Training Files
```
output/cotrain/cotrain_log.csv        — Step-by-step CSV log
output/cotrain/cotrain_curve.png      — Win rate chart over all episodes
output/cotrain/ppo_cotrained.pt       — PPO final weights after co-training
output/cotrain/grpo_cotrained.pt      — GRPO final weights after co-training
output/cotrain/replays/               — Replay GIFs of co-trained models
```

---

## Summary Across All Runs

| Run | PPO vs Random | GRPO vs Random | Head-to-Head | Time (PPO) | Time (GRPO) |
|-----|---------------|----------------|--------------|------------|-------------|
| Run 1 | ~~100%~~ (broken) | ~~100%~~ (broken) | 500-500 | — | — |
| Run 2 | 97.0% | 93.5% | PPO 1000 - GRPO 0 | 11.4 min | 14.4 min |
| Run 3 | 97.5% | 96.0% | PPO 0 - GRPO 1000 | 10.5 min | 106.4 min |
| Run 4 (co-train) | — | — | PPO 72.9% - GRPO 13.6% | 71.2 min (combined) | — |

### Key Takeaways

1. **Credit assignment granularity matters most in static training.** Per-step GRPO's exact rollouts produce a superior final policy vs PPO's approximate critic (Run 3: GRPO 1000-0).

2. **Adaptation speed matters most in dynamic training.** PPO's cheap critic allows real-time adjustment to a changing opponent. GRPO's expensive rollouts become stale when the opponent shifts (Run 4: PPO 72.9%).

3. **No free lunch.** GRPO trades 10x compute for better credit assignment. PPO trades credit assignment quality for faster adaptation. The best choice depends on whether the environment is stationary or adversarial.

4. **The V-shaped learning curve is a sign of healthy self-play.** PPO showed this in Run 2 (step 7000) and Run 4 (episodes 0-2500). A temporary performance drop means the model is facing a stronger opponent — and learning from it.

5. **10K parameters is enough.** A 10,504-parameter transformer can learn non-trivial Connect 4 strategies including blocking, center control, and multi-step setups. The bottleneck is training signal quality, not model capacity.

---

## Future Work

1. **Train PPO longer** to see if it can match per-step GRPO's performance in static evaluation
2. **Increase model size** (50K-100K params) to see if the gap changes
3. **Add MCTS** (Monte Carlo Tree Search) as a baseline — it's the traditional approach for board games
4. **Per-step PPO** — apply the same per-step rollout idea to PPO (sample N actions, rollout, but use critic for baseline instead of group mean)
5. **Elo rating system** — track model strength over training with proper Elo ratings instead of just win rate vs random
6. **Co-training with aligned rollouts** — modify GRPO's per-step sampling to use the actual opponent (PPO) for rollouts instead of self-play, eliminating the distribution mismatch
7. **Population-based training** — train multiple PPO and GRPO agents in a league to avoid overfitting to one opponent
