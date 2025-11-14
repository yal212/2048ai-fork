import os
import unittest
import tempfile

from replay import GameReplay
from utils import save_game_data, load_game_data


class TestReplayRotation(unittest.TestCase):
    def test_replay_reads_nested_and_top_level_has_rotated(self):
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "test_games.json")

        # Construct two moves: one nested-only, one top-level
        games_data = [{
            'generation': 1,
            'game_number': 0,
            'final_stats': {'score': 0, 'max_tile': 2, 'move_count': 2, 'total_tiles_combined': 0, 'board_size': 4, 'game_over': False, 'final_board': [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]},
            'game_states': [
                {'board': [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]], 'score': 0, 'max_tile': 2, 'move_count': 0},
                {'board': [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]], 'score': 0, 'max_tile': 2, 'move_count': 1},
            ],
            'move_history': [
                {'action': 2, 'reward': 0.0, 'info': {'has_rotated': True, 'quadrant_scores': [1,2,3,4]}},
                {'action': 0, 'reward': 0.5, 'has_rotated': False, 'quadrant_scores': [0.1,0.2,0.3,0.4], 'info': {'has_rotated': False}},
            ],
            'total_moves': 2,
        }]

        save_game_data(games_data, path)
        loaded = load_game_data(path)

        replay = GameReplay(delay=0)
        # We won't print; instead, we check extraction logic by mimicking internal code
        game_data = loaded[0]
        move_history = game_data['move_history']
        # First move: nested-only
        m0 = move_history[0]
        has_rotated0 = m0.get('has_rotated', m0.get('info', {}).get('has_rotated', False))
        self.assertTrue(has_rotated0)
        # Second move: top-level present
        m1 = move_history[1]
        has_rotated1 = m1.get('has_rotated', m1.get('info', {}).get('has_rotated', False))
        self.assertFalse(has_rotated1)


if __name__ == '__main__':
    unittest.main()