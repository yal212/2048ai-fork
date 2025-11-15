import unittest
import numpy as np

from game2048 import Game2048


class TestQuadrantTransform(unittest.TestCase):
    def setUp(self):
        self.game = Game2048(board_size=4)

    def test_quadrant_scores_logging_in_move_info(self):
        # Create a board with higher values in bottom-right
        self.game.board = np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 8, 4],
            [0, 0, 2, 1],
        ])
        state, reward, done, info = self.game.step(2)  # Left move; focus on transform
        self.assertIn('quadrant_scores', info)
        self.assertEqual(len(info['quadrant_scores']), 4)

if __name__ == '__main__':
    unittest.main()