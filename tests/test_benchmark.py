"""Tests for benchmark.py: policies pick legal moves and games are reproducible."""

import random
import unittest

import numpy as np

import benchmark
from game2048 import Game2048


class TestBenchmark(unittest.TestCase):

    def test_same_seed_same_game(self):
        for policy in (benchmark.random_policy, benchmark.corner_policy, benchmark.greedy_policy):
            self.assertEqual(benchmark.play_game(policy, seed=7, max_moves=10_000),
                             benchmark.play_game(policy, seed=7, max_moves=10_000))

    def test_policies_choose_legal_moves(self):
        game = Game2048(board_size=4)
        game.board = np.array([[2, 4, 0, 0], [0] * 4, [0] * 4, [0] * 4])
        valid = game.get_valid_moves()  # left is illegal here
        rng = random.Random(0)
        for policy in (benchmark.random_policy, benchmark.corner_policy, benchmark.greedy_policy):
            for _ in range(20):
                self.assertIn(policy(game, valid, rng), valid)

    def test_greedy_takes_the_biggest_merge(self):
        game = Game2048(board_size=4)
        # Left/right merge the two 2s (+4); up/down merge the two 64s (+128)
        game.board = np.array([[2, 2, 0, 64], [0, 0, 0, 64], [0] * 4, [0] * 4])
        self.assertEqual(benchmark.greedy_policy(game, game.get_valid_moves(), None), benchmark.UP)

    def test_games_are_played_to_the_end(self):
        # No early stop: a game only ends when no legal move is left (or at max_moves)
        result = benchmark.play_game(benchmark.random_policy, seed=3, max_moves=10_000)
        self.assertLess(result['moves'], 10_000)
        short = benchmark.play_game(benchmark.random_policy, seed=3, max_moves=5)
        self.assertEqual(short['moves'], 5)


if __name__ == '__main__':
    unittest.main()
