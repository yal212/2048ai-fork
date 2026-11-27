"""
Tests for the core 2048 rules in game2048.py.

The most important property checked here: asking "which moves are legal?" or
"is the game over?" must never change the score. Both questions are answered by
simulating moves, and a simulation must not count as a real move.
"""

import random
import unittest

import numpy as np

from game2048 import Game2048

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def reference_gain(board, direction):
    """Points a move would earn, written independently of game2048.py."""
    board = np.array(board)
    if direction in (UP, DOWN):
        board = board.T
    total = 0
    for row in board:
        tiles = [int(v) for v in row if v != 0]
        if direction in (RIGHT, DOWN):
            tiles.reverse()
        i = 0
        while i < len(tiles) - 1:
            if tiles[i] == tiles[i + 1]:
                total += 2 * tiles[i]
                i += 2
            else:
                i += 1
    return total


def make_game(board):
    """A game whose board is exactly `board`, with score and counters at zero."""
    game = Game2048(board_size=len(board))
    game.board = np.array(board, dtype=int)
    game.score = 0
    game.total_tiles_combined = 0
    game.max_tile = int(game.board.max())
    return game


class TestSlide(unittest.TestCase):
    """_slide is pure: it returns the new board and what the move would earn."""

    def slide_row(self, row, direction=LEFT):
        board = np.array([row, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        new_board, gain, merges = Game2048._slide(board, direction)
        return list(new_board[0]), gain, merges

    def test_two_pairs_merge_separately(self):
        self.assertEqual(self.slide_row([2, 2, 2, 2]), ([4, 4, 0, 0], 8, 2))

    def test_no_chain_merge(self):
        # 4+4 makes an 8, but that new 8 does not merge again with the old 8.
        self.assertEqual(self.slide_row([4, 4, 8, 0]), ([8, 8, 0, 0], 8, 1))

    def test_gap_is_closed_before_merging(self):
        self.assertEqual(self.slide_row([2, 0, 0, 2]), ([4, 0, 0, 0], 4, 1))

    def test_three_equal_tiles_merge_front_pair(self):
        self.assertEqual(self.slide_row([2, 2, 2, 0]), ([4, 2, 0, 0], 4, 1))

    def test_right_merges_from_the_right(self):
        self.assertEqual(self.slide_row([2, 2, 2, 0], RIGHT), ([0, 0, 2, 4], 4, 1))

    def test_up_and_down(self):
        board = np.array([[2, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0]])
        up, gain, _ = Game2048._slide(board, UP)
        self.assertEqual(list(up[:, 0]), [4, 4, 0, 0])
        self.assertEqual(gain, 4)
        down, gain, _ = Game2048._slide(board, DOWN)
        self.assertEqual(list(down[:, 0]), [0, 0, 4, 4])
        self.assertEqual(gain, 4)

    def test_input_board_is_not_modified(self):
        board = np.array([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
        before = board.copy()
        Game2048._slide(board, LEFT)
        np.testing.assert_array_equal(board, before)


class TestQueriesDoNotChangeState(unittest.TestCase):
    """The bug: these queries used to add phantom merges to the score."""

    def test_get_valid_moves_keeps_score(self):
        game = make_game([[2, 2, 4, 4], [0] * 4, [0] * 4, [0] * 4])
        self.assertEqual(game.get_valid_moves(), [DOWN, LEFT, RIGHT])
        self.assertEqual(game.score, 0)
        self.assertEqual(game.max_tile, 4)
        self.assertEqual(game.total_tiles_combined, 0)

    def test_is_game_over_keeps_score_and_max_tile(self):
        # Full board; the only possible move is merging the two 1024s.
        game = make_game([
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 1024, 1024],
        ])
        self.assertFalse(game._is_game_over())
        self.assertEqual(game.score, 0)
        self.assertEqual(game.max_tile, 1024)  # used to report a phantom 2048

    def test_is_game_over_on_dead_board(self):
        game = make_game([
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 4, 2],
        ])
        self.assertTrue(game._is_game_over())
        self.assertEqual(game.get_valid_moves(), [])


class TestScoreAccounting(unittest.TestCase):

    def test_step_adds_only_the_real_merge(self):
        game = make_game([[2, 2, 4, 4], [0] * 4, [0] * 4, [0] * 4])
        game.step(LEFT)  # 2+2 -> 4 and 4+4 -> 8: gain 12
        self.assertEqual(game.score, 12)
        self.assertEqual(game.total_tiles_combined, 2)

    def test_invalid_move_changes_nothing(self):
        game = make_game([[2, 4, 0, 0], [0] * 4, [0] * 4, [0] * 4])
        before = game.board.copy()
        _, reward, done, info = game.step(LEFT)
        np.testing.assert_array_equal(game.board, before)
        self.assertEqual(game.score, 0)
        self.assertEqual(game.move_count, 0)
        self.assertFalse(done)
        self.assertEqual(info['message'], 'Invalid move')

    def test_max_tile_matches_board_after_reset(self):
        # A new game can start with a 4; max_tile used to stay at 2.
        for seed in range(50):
            random.seed(seed)
            game = Game2048(board_size=4)
            game.reset()
            self.assertEqual(game.max_tile, int(game.board.max()))

    def test_random_game_score_equals_sum_of_real_merges(self):
        """Replay a whole random game and recount the score independently."""
        for seed in range(5):
            random.seed(seed)
            game = Game2048(board_size=4)
            game.reset()
            true_score = 0
            while not game.game_over and game.move_count < 3000:
                moves = game.get_valid_moves()
                if not moves:
                    break
                action = random.choice(moves)
                true_score += reference_gain(game.board, action)
                game.step(action)
            self.assertEqual(game.score, true_score)
            self.assertEqual(game.max_tile, int(game.board.max()))


if __name__ == '__main__':
    unittest.main()
