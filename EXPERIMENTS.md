# Experiments

Measured on branch `fix/score-config-and-experiments`: Apple M4 Pro, CPU only (no GPU), Python 3.12, TensorFlow 2.21.
Every number below can be reproduced with the commands shown. Result files are in `experiments/results/`.

**Summary:**
- The original scoring was about 4.7× too high (E0).
- With the `light` configuration, 100 generations of the genetic algorithm did **not** produce a player better than a three-line corner heuristic, and the final networks play at roughly random level (E2–E4).
- Section 4 shows why, with measurements: a freshly initialised network barely prefers any move, so the 5-game fitness is almost pure luck (r = 0.06 between two evaluations of the same networks).

---

## E0: How wrong was the old score?

The same 1,000 seeded random games were played on the original engine (`upstream/main`) and on the fixed one. Each engine's reported score is compared with an independent recount of the merges actually made.

| Engine | Mean reported score | Mean true score | Reported / true | Final max tile not on the board |
|---|---|---|---|---|
| Original | 5,265 | 1,137 | 4.68× (range 3.77–6.64×) | 40 of 1,000 games |
| Fixed | 1,137 | 1,137 | 1.00× | 0 of 1,000 |

```bash
git worktree add /tmp/2048ai-old upstream/main
python -I experiments/score_inflation_check.py /tmp/2048ai-old
python -I experiments/score_inflation_check.py .
```

**Why about 5×:** `get_valid_moves()` ran before every move and tried all four directions, adding each direction's merges to the score. Left and right usually find the same row merges, and up and down the same column merges. So a turn added about four phantom copies of the available merges, plus the real move.

## E1: Baselines

Each policy played 1,000 games. Game *i* uses seed *i* for its tiles, for every policy. Games are played to the end. Board rotation is on, as in training. The "±" is the standard error of the mean.

| Policy | Mean score | Median | Max | Mean moves | Reached 256 | Reached 512 |
|---|---|---|---|---|---|---|
| random | 1,137 ± 18 | 1,078 | 4,400 | 121 | 10% | 0.1% |
| corner (left > up > right > down) | 2,238 ± 36 | 1,962 | 6,932 | 203 | 44% | 2% |
| greedy (most points now) | 2,871 ± 50 | 2,654 | 11,808 | 245 | 54% | 12% |

Without the board rotation (`--no-board-transform`), greedy does better (3,126 ± 47) and corner about the same (2,273 ± 34). The rotation isn't free for every strategy.

```bash
python benchmark.py --policy random corner greedy --games 1000 --json experiments/results/e1_baselines.json
python benchmark.py --policy random corner greedy --games 1000 --no-board-transform
```

## E2–E4: Genetic-algorithm ablation

All three runs use `configs/ga/light.py`:
- population 30, 5 elites, tournament size 5, crossover rate 0.8, mutation rate 0.1;
- 5 games per network, with the in-game early stop after 10 moves without a score rise;
- 100 generations with generation-level early stopping off (`configs/training/ablation.py`), and seed 0.

| Run | Network | Mutation σ | Training time |
|---|---|---|---|
| E2 | default, 706,820 parameters | 0.2 (the original default) | 8.5 min |
| E3 | default, 706,820 parameters | 0.02 | 7.7 min |
| E4 | `small.py`, 37,204 parameters | 0.02 | 5.9 min |

```bash
COMMON="--ga-config light.py --training-config ablation.py --generations 100 --seed 0"
python train.py $COMMON --experiment e2_sigma0.2
python train.py $COMMON --mutation-strength 0.02 --experiment e3_sigma0.02
python train.py $COMMON --mutation-strength 0.02 --model-config small.py --experiment e4_small_sigma0.02
```

### Results on fixed games

Every saved checkpoint (the best network of every 10th generation) played the **same 100 seeded games**, choosing its most likely legal move. "Sampled" means it drew its moves from its probabilities, as during training.

![Checkpoint score on 100 fixed seeded games](experiments/results/checkpoints.png)

| | Best checkpoint | Final (gen 100) | Final, sampled |
|---|---|---|---|
| E2: default net, σ 0.2 | 2,396 ± 130 (gen 40) | 1,042 ± 53 | 1,164 ± 64 |
| E3: default net, σ 0.02 | 1,851 ± 93 (gen 10) | 1,372 ± 76 | 1,265 ± 68 |
| E4: small net, σ 0.02 | 973 ± 53 (gen 10) | 805 ± 43 | 1,078 ± 53 |
| *Same 100 seeds:* random / corner / greedy | 991 ± 46 / 2,321 ± 114 / 3,276 ± 181 | | |

"Best checkpoint" was picked after seeing these 100 games, so it is an optimistic number.

```bash
python experiments/benchmark_checkpoints.py \
  --run "E2 default net, σ 0.2=training_data/e2_sigma0.2" \
  --run "E3 default net, σ 0.02=training_data/e3_sigma0.02" \
  --run "E4 small net, σ 0.02=training_data/e4_small_sigma0.02:small.py" \
  --baselines experiments/results/e1_baselines.json --games 100 \
  --csv experiments/results/checkpoints.csv --out experiments/results/checkpoints.png
python benchmark.py --policy model model-sample --model training_data/e2_sigma0.2/generation_0100_model.pkl
```

### Training curves

The population's mean fitness doesn't rise in any run. Over generations 1–10 vs 91–100 it went from 5,213 to 4,326 (E2), 4,212 to 4,118 (E3) and 4,170 to 4,144 (E4). The tall spikes in "best fitness" are single networks that reached a 512 tile in one lucky game: 20 × 512 = 10,240 fitness from that term alone.

![Training metrics per generation](experiments/results/training_curves.png)

Raw per-generation metrics and each run's `config.json` are in `experiments/results/metrics/`.

## Why the GA did not learn: diagnosis

```bash
python experiments/diagnose_fitness_noise.py \
  "E2 gen 40=training_data/e2_sigma0.2/generation_0040_model.pkl" \
  "E3 gen 100=training_data/e3_sigma0.02/generation_0100_model.pkl" \
  "E4 gen 100=training_data/e4_small_sigma0.02/generation_0100_model.pkl:small.py"
python experiments/priority_rule_check.py training_data/e2_sigma0.2/generation_0040_model.pkl
```

1. **New networks barely prefer any move.** Across 300 boards, a freshly initialised network's top move has probability 0.279 on average; uniform would be 0.250. Its entropy is 1.381 nats, against a maximum of 1.386. Sampling its moves is almost the same as playing randomly.
2. **So a 5-game fitness is mostly luck.** The same 30 networks, evaluated twice exactly as in training, give a fitness correlation of **r = 0.06** (average score: r = 0.04). Only 1 of the top 5 is in the top 5 again, and chance alone gives about 0.8. Selection was choosing lucky networks, not better ones.
3. **Large mutations make the network deterministic, not smarter.** With σ = 0.2, weights grow until the softmax saturates: E2's networks put probability 1.000 on one move. One mutation moves the default network's weights by 1.92× their own size (0.19× at σ = 0.02).
4. **The best network found was a fixed rule.** 92.1% of E2 generation 40's choices are explained by the priority "left, else up, else down, else right", nearly the corner heuristic. That is why it scores like the corner heuristic. Evolution did not keep it. By generation 100, the best network follows "up > down > left > right" (80.9%) and plays at random level.
5. **Argmax of a near-uniform network is an arbitrary rule.** E3 and E4 stayed closer to uniform (max probability 0.620 and 0.317). Taking their most likely move gives an essentially arbitrary fixed policy, which can be worse than random (E4: 805 vs 991).

## What would likely help (not tested here)

- **Common random numbers:** evaluate every network on the same seeded games each generation (as `benchmark.py` does), and use more games, so fitness differences reflect skill rather than tile luck.
- **Evaluate with the most likely move** instead of sampling, so a network's fitness describes the policy it actually represents.
- **Make fitness less luck-driven:** e.g. average the max tile instead of taking the maximum over games.
- **Use fewer parameters or better features**, with a method suited to them: CMA-ES on a small network or on a linear evaluation of board features.
- **Use a method that learns from every move:** n-tuple networks with temporal-difference learning are the standard strong approach for 2048.
