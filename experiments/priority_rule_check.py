"""
Does a trained network behave like a fixed move-priority rule ("left, else up, ...")?
Plays 30 seeded games with the network (most likely legal move), then finds the
fixed priority order that agrees with the most of its choices.

    python experiments/priority_rule_check.py training_data/e2_sigma0.2/generation_0040_model.pkl
    python experiments/priority_rule_check.py <pkl> small.py   # if trained with configs/model/small.py
"""
import itertools
import os
import random
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cnn_model import CNN2048  # noqa: E402
from config import MODEL_CONFIG, load_config  # noqa: E402
from game2048 import Game2048  # noqa: E402
from utils import load_model_weights  # noqa: E402

NAMES = ['up', 'down', 'left', 'right']
config = dict(MODEL_CONFIG)
if len(sys.argv) > 2:
    load_config(sys.argv[2], 'model', config, verbose=False)
model = CNN2048(config=config)
model.set_weights(load_model_weights(sys.argv[1])['weights'])

choices = []  # (legal moves, chosen move)
for seed in range(30):
    random.seed(seed)
    game = Game2048(4)
    game.reset()
    while not game.game_over:
        moves = game.get_valid_moves()
        if not moves:
            break
        move = model.evaluate_state(game.get_state(), moves)
        choices.append((tuple(moves), move))
        game.step(move)


def agreement(order):
    return sum(next(m for m in order if m in legal) == chosen for legal, chosen in choices) / len(choices)


best = max(itertools.permutations(range(4)), key=agreement)
print(f"best fixed priority: {' > '.join(NAMES[m] for m in best)} "
      f"explains {100 * agreement(best):.1f}% of {len(choices)} choices")
