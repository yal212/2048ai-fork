import unittest
import numpy as np

from game2048 import Game2048


class TestRotation(unittest.TestCase):
    def setUp(self):
        self.game = Game2048(board_size=4)

    def test_no_rotation_top_left_best(self):
        board = np.array([
            [16, 8, 0, 0],
            [4,  2, 0, 0],
            [0,  0, 1, 1],
            [0,  0, 1, 1],
        ])
        rotated, has_rotated, scores = self.game._transform_board(board)
        self.assertFalse(has_rotated)
        self.assertTrue(np.array_equal(rotated, board))

    def test_rotation_top_right_best(self):
        board = np.array([
            [0, 0, 16, 8],
            [0, 0, 4,  2],
            [1, 1, 0,  0],
            [1, 1, 0,  0],
        ])
        rotated, has_rotated, scores = self.game._transform_board(board)
        self.assertTrue(has_rotated)
        # k=3 means rotate 270 degrees CCW -> equivalent to 90 degrees CW
        expected = np.rot90(board, k=3)
        self.assertTrue(np.array_equal(rotated, expected))

    def test_rotation_bottom_left_best(self):
        board = np.array([
            [1, 1, 0,  0],
            [1, 1, 0,  0],
            [16,8, 0,  0],
            [4, 2, 0,  0],
        ])
        rotated, has_rotated, scores = self.game._transform_board(board)
        self.assertTrue(has_rotated)
        expected = np.rot90(board, k=1)
        self.assertTrue(np.array_equal(rotated, expected))

    def test_rotation_bottom_right_best(self):
        board = np.array([
            [1, 1, 0,  0],
            [1, 1, 0,  0],
            [0, 0, 16, 8],
            [0, 0, 4,  2],
        ])
        rotated, has_rotated, scores = self.game._transform_board(board)
        self.assertTrue(has_rotated)
        expected = np.rot90(board, k=2)
        self.assertTrue(np.array_equal(rotated, expected))

    def test_tie_no_rotation(self):
        # Construct near-tie between top-left and top-right
        board = np.array([
            [4, 2, 4, 2],
            [2, 1, 2, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        rotated, has_rotated, scores = self.game._transform_board(board)
        # With eps tolerance, tie should avoid rotation if margin is tiny
        self.assertFalse(has_rotated)
        self.assertTrue(np.array_equal(rotated, board))

    def test_non_4x4_no_rotation(self):
        game6 = Game2048(board_size=6)
        board = np.zeros((6,6), dtype=int)
        rotated, has_rotated, scores = game6._transform_board(board)
        self.assertFalse(has_rotated)
        self.assertTrue(np.array_equal(rotated, board))

    def test_second_highest_tiebreak_rotation(self):
        board = np.array([
            [16, 2, 16, 4],
            [0,  0,  0,  0],
            [0,  0,  0,  0],
            [0,  0,  0,  0],
        ])
        rotated, has_rotated, scores = self.game._transform_board(board)
        self.assertTrue(has_rotated)
        expected = np.rot90(board, k=3)
        self.assertTrue(np.array_equal(rotated, expected))

    def test_third_highest_tiebreak_no_rotation(self):
        board = np.array([
            [16, 4, 16, 4],
            [1,  0,  0,  0],
            [0,  0,  0,  0],
            [0,  0,  0,  0],
        ])
        rotated, has_rotated, scores = self.game._transform_board(board)
        self.assertFalse(has_rotated)
        self.assertTrue(np.array_equal(rotated, board))


if __name__ == '__main__':
    unittest.main()