"""
E0: how wrong was the old score? Plays the same seeded random games as
`benchmark.py --policy random` and compares the engine's reported score with an
independent recount of the merges actually made.

    # the old engine, from the original repository:
    git worktree add /tmp/2048ai-old upstream/main
    python -I experiments/score_inflation_check.py /tmp/2048ai-old
    # the fixed engine:
    python -I experiments/score_inflation_check.py .
"""
import os
import random
import statistics
import sys

ENGINE_DIR = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '.')
GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
sys.path.insert(0, ENGINE_DIR)
os.chdir(ENGINE_DIR)

import numpy as np  # noqa: E402
from game2048 import Game2048  # noqa: E402


def true_gain(board, direction):
    """Points a move earns, written independently of game2048.py."""
    board = np.array(board)
    if direction in (0, 1):  # up / down work on columns
        board = board.T
    total = 0
    for row in board:
        tiles = [int(v) for v in row if v]
        if direction in (1, 3):  # down / right merge from the far end
            tiles.reverse()
        i = 0
        while i < len(tiles) - 1:
            if tiles[i] == tiles[i + 1]:
                total += 2 * tiles[i]
                i += 2
            else:
                i += 1
    return total


reported, true, ratios, phantom = [], [], [], 0
for seed in range(GAMES):
    random.seed(seed)                       # same tile stream as benchmark.py
    rng = random.Random(10_000_019 + seed)  # same move stream as benchmark.py
    game = Game2048(board_size=4)
    game.reset()
    total = 0
    while not game.game_over and game.move_count < 10_000:
        moves = game.get_valid_moves()
        if not moves:
            break
        move = rng.choice(moves)
        total += true_gain(game.board, move)
        game.step(move)
    reported.append(int(game.score))
    true.append(total)
    ratios.append(game.score / total)
    phantom += int(game.max_tile != game.board.max())

print(f"engine: {ENGINE_DIR}   games: {GAMES}")
print(f"mean reported score {statistics.mean(reported):,.1f} | mean true score {statistics.mean(true):,.1f}")
print(f"reported / true: mean {statistics.mean(ratios):.2f}, min {min(ratios):.2f}, max {max(ratios):.2f}")
print(f"games whose final max_tile is not on the board: {phantom}/{GAMES}")
