"""
Benchmark 2048 policies on the same seeded games.

Game i uses seed (seed_offset + i) for its random tiles, for every policy, so
all policies face the same tile stream. Each game is played to the end (no
early stop) or until --max-moves.

Policies:
    random        uniform over the legal moves
    corner        fixed priority left > up > right > down: keeps big tiles in one
                  corner (with the board transform on, that is the top-left)
    greedy        the legal move that scores the most points right now
                  (ties: corner priority)
    model         a trained CNN; picks the legal move with the highest output
    model-sample  a trained CNN; samples a legal move from its outputs, as
                  training does

Examples:
    python benchmark.py --policy random corner greedy --games 1000
    python benchmark.py --policy model --model training_data/<exp>/generation_0030_model.pkl
    python benchmark.py --policy model --model <pkl> --model-config small.py --json out.json
"""

import argparse
import json
import random
import statistics
import time

from config import GA_CONFIG, MODEL_CONFIG, load_config
from game2048 import Game2048

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
CORNER_PRIORITY = [LEFT, UP, RIGHT, DOWN]
TILE_THRESHOLDS = [256, 512, 1024, 2048]


def corner_policy(game, valid_moves, rng):
    return next(move for move in CORNER_PRIORITY if move in valid_moves)


def random_policy(game, valid_moves, rng):
    return rng.choice(valid_moves)


def greedy_policy(game, valid_moves, rng):
    gains = {move: Game2048._slide(game.board, move)[1] for move in valid_moves}
    best = max(gains.values())
    return next(move for move in CORNER_PRIORITY if move in valid_moves and gains[move] == best)


def make_model_policy(model_path, sample):
    """Load a saved model (.pkl from training) and wrap it as a policy."""
    import tensorflow as tf
    from cnn_model import CNN2048
    from utils import load_model_weights

    data = load_model_weights(model_path)
    model = CNN2048(config=MODEL_CONFIG.copy())
    try:
        model.set_weights(data['weights'])
    except ValueError as error:
        raise SystemExit(
            f"The saved weights do not fit the current model architecture ({error}).\n"
            f"Pass the --model-config the model was trained with, e.g. --model-config small.py"
        )

    def policy(game, valid_moves, rng):
        state = game.get_state()
        if not sample:
            return model.evaluate_state(state, valid_moves)
        state_tensor = tf.convert_to_tensor(state.reshape(1, *state.shape), dtype=tf.float32)
        valid_tensor = tf.constant([move in valid_moves for move in range(4)], dtype=tf.bool)
        return int(model.choose_action(state_tensor, valid_tensor).numpy())

    return policy


def play_game(policy, seed, max_moves):
    """Play one game. Tiles come from Python's global `random`, seeded per game;
    the policy gets its own generator so it does not shift the tile stream."""
    random.seed(seed)
    game = Game2048(board_size=4)
    game.reset()
    rng = random.Random(10_000_019 + seed)

    while not game.game_over and game.move_count < max_moves:
        valid_moves = game.get_valid_moves()
        if not valid_moves:
            break
        game.step(policy(game, valid_moves, rng))

    return {'seed': seed, 'score': int(game.score), 'max_tile': int(game.max_tile),
            'moves': int(game.move_count)}


def summarize(name, games, seconds):
    scores = [g['score'] for g in games]
    tiles = [g['max_tile'] for g in games]
    summary = {
        'policy': name,
        'games': len(games),
        'mean_score': statistics.mean(scores),
        'median_score': statistics.median(scores),
        'max_score': max(scores),
        # standard error of the mean: how far the mean could move with other seeds
        'sem_score': statistics.stdev(scores) / len(scores) ** 0.5 if len(scores) > 1 else 0.0,
        'mean_moves': statistics.mean(g['moves'] for g in games),
        'best_tile': max(tiles),
        'seconds': seconds,
    }
    for threshold in TILE_THRESHOLDS:
        summary[f'reached_{threshold}'] = sum(t >= threshold for t in tiles) / len(tiles)
    return summary


def markdown_table(summaries):
    header = ('| Policy | Games | Mean score (± s.e.) | Median | Max | Mean moves | '
              + ' | '.join(f'≥{t}' for t in TILE_THRESHOLDS) + ' |')
    rule = '|' + '---|' * (6 + len(TILE_THRESHOLDS))
    rows = [header, rule]
    for s in summaries:
        reached = ' | '.join(f"{100 * s[f'reached_{t}']:.0f}%" for t in TILE_THRESHOLDS)
        rows.append(f"| {s['policy']} | {s['games']} | {s['mean_score']:,.0f} (± {s['sem_score']:,.0f}) | "
                    f"{s['median_score']:,.0f} | {s['max_score']:,} | {s['mean_moves']:,.0f} | {reached} |")
    return '\n'.join(rows)


def main():
    parser = argparse.ArgumentParser(description='Benchmark 2048 policies on seeded games')
    parser.add_argument('--policy', nargs='+', default=['random', 'corner', 'greedy'],
                        choices=['random', 'corner', 'greedy', 'model', 'model-sample'])
    parser.add_argument('--games', type=int, default=100, help='Games per policy (default 100)')
    parser.add_argument('--seed-offset', type=int, default=0, help='Game i uses seed offset + i')
    parser.add_argument('--max-moves', type=int, default=10_000)
    parser.add_argument('--model', help='Saved model weights (.pkl) for the model policies')
    parser.add_argument('--model-config', help='configs/model file the model was trained with')
    parser.add_argument('--label', help='Name for the model in the table (default: the policy name)')
    parser.add_argument('--no-board-transform', action='store_true',
                        help='Do not rotate the board after each move (training uses the rotation)')
    parser.add_argument('--json', help='Also write per-game results and summaries to this file')
    args = parser.parse_args()

    if args.no_board_transform:
        GA_CONFIG['use_board_transform'] = False
    if args.model_config:
        load_config(args.model_config, 'model', MODEL_CONFIG)

    policies = {'random': random_policy, 'corner': corner_policy, 'greedy': greedy_policy}
    for name in ('model', 'model-sample'):
        if name in args.policy:
            if not args.model:
                parser.error(f'--policy {name} needs --model <path to .pkl>')
            if name == 'model-sample':
                import tensorflow as tf
                tf.keras.utils.set_random_seed(args.seed_offset)
            policies[name] = make_model_policy(args.model, sample=(name == 'model-sample'))

    summaries, results = [], {}
    for name in args.policy:
        start = time.time()
        games = [play_game(policies[name], args.seed_offset + i, args.max_moves)
                 for i in range(args.games)]
        label = args.label if (args.label and name.startswith('model')) else name
        summaries.append(summarize(label, games, time.time() - start))
        results[label] = games

    print(markdown_table(summaries))
    print(f"\nSeeds {args.seed_offset}..{args.seed_offset + args.games - 1}; "
          f"board transform {'on' if GA_CONFIG.get('use_board_transform') else 'off'}.")

    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'summaries': summaries, 'games': results,
                       'board_transform': bool(GA_CONFIG.get('use_board_transform'))}, f, indent=2)
        print(f"Wrote {args.json}")


if __name__ == '__main__':
    main()
