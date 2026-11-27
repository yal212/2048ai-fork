"""
Why did the GA not improve? Two measurements on a fresh population (seed 0):

1. How peaked are a network's move probabilities? (uniform = 0.25 max-probability)
2. Is fitness repeatable? Evaluate the same 30 networks twice, exactly as training
   does (5 games, sampled moves, early stop after 10 moves without a score rise),
   and correlate the two results.

Optionally pass saved checkpoints (label=path[:model_config.py]) to measure (1) for them.

    python experiments/diagnose_fitness_noise.py \\
        "E2 gen 40=training_data/e2_sigma0.2/generation_0040_model.pkl"
"""
import os
import random
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from cnn_model import CNN2048  # noqa: E402
from config import MODEL_CONFIG, get_fitness_function, load_config  # noqa: E402
from game2048 import Game2048  # noqa: E402
from genetic_algorithm import _evaluate_model_core  # noqa: E402
from utils import load_model_weights  # noqa: E402

fitness = get_fitness_function()
tf.keras.utils.set_random_seed(0)
population = [CNN2048(config=dict(MODEL_CONFIG)) for _ in range(30)]

# Boards from random play, to probe the networks on
random.seed(123)
boards, game = [], Game2048(4)
game.reset()
while len(boards) < 300:
    moves = game.get_valid_moves()
    if not moves:
        game.reset()
        continue
    boards.append(game.get_state())
    game.step(random.choice(moves))
X = tf.convert_to_tensor(np.array(boards), dtype=tf.float32)


def peakedness(model):
    p = model.model(X).numpy()
    return p.max(axis=1).mean(), (-(p * np.log(p + 1e-12)).sum(axis=1)).mean()


peaks = [peakedness(m) for m in population]
print(f"(1) 30 freshly initialised networks: mean max-probability {np.mean([a for a, _ in peaks]):.3f} "
      f"(uniform 0.250), entropy {np.mean([b for _, b in peaks]):.3f} nats (uniform {np.log(4):.3f})")
for spec in sys.argv[1:]:
    label, rest = spec.split('=', 1)
    path, _, model_config = rest.partition(':')
    config = dict(MODEL_CONFIG)
    if model_config:
        load_config(model_config, 'model', config, verbose=False)
    model = CNN2048(config=config)
    model.set_weights(load_model_weights(path)['weights'])
    a, b = peakedness(model)
    print(f"    {label}: mean max-probability {a:.3f}, entropy {b:.3f} nats")


def evaluate(seed):
    random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    results = []
    for model in population:
        r = _evaluate_model_core(model, num_games=5, max_moves_per_game=1000, early_stop_moves=10)
        results.append((fitness(r), r['avg_score']))
    return np.array(results)


first, second = evaluate(1), evaluate(2)
top_first = set(np.argsort(-first[:, 0])[:5])
top_second = set(np.argsort(-second[:, 0])[:5])
print("(2) the same 30 networks, evaluated twice (5 games each):")
print(f"    correlation of fitness   r = {np.corrcoef(first[:, 0], second[:, 0])[0, 1]:.2f}")
print(f"    correlation of avg score r = {np.corrcoef(first[:, 1], second[:, 1])[0, 1]:.2f}")
print(f"    in the top 5 both times: {len(top_first & top_second)} of 5 (chance alone: about 0.8)")
