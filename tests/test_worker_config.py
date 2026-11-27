"""
Config files chosen on the command line must also reach worker processes.

train.py uses the 'spawn' start method, so every worker starts a fresh Python
interpreter and re-imports config.py. Anything train.py loaded with load_config()
lives only in the main process unless the worker loads it again. These tests
start a real spawned worker and ask it which config it sees.
"""

import multiprocessing as mp
import os
import unittest
from concurrent.futures import ProcessPoolExecutor

import config

CONFIGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')

CUSTOM_FITNESS = '''def fitness(fitness_data):
    return 42.0

FITNESS_CONFIG = {
    'fitness_type': 'constant_for_test',
    'fitness_function': fitness,
}
'''

CUSTOM_GA = '''GA_CONFIG = {
    'use_board_transform': False,
    'population_size': 3,
}
'''


def probe_worker_config():
    """Runs inside the worker: report the config the worker actually uses."""
    from config import FITNESS_CONFIG, GA_CONFIG, GAME_CONFIG, get_fitness_function
    return {
        'fitness_type': FITNESS_CONFIG['fitness_type'],
        'fitness_value': get_fitness_function()({'avg_score': 100.0, 'max_tile': 64, 'avg_moves': 50.0}),
        'use_board_transform': GA_CONFIG.get('use_board_transform'),
        'board_size': GAME_CONFIG['board_size'],
    }


def run_in_spawned_worker(initializer=None, initargs=()):
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx,
                             initializer=initializer, initargs=initargs) as pool:
        return pool.submit(probe_worker_config).result(timeout=120)


class TestWorkerConfig(unittest.TestCase):

    def setUp(self):
        self.files = {
            'fitness': ('fitness', 'test_worker_tmp.py', CUSTOM_FITNESS),
            'ga': ('ga', 'test_worker_tmp.py', CUSTOM_GA),
        }
        for config_type, name, content in self.files.values():
            with open(os.path.join(CONFIGS_DIR, config_type, name), 'w') as f:
                f.write(content)

    def tearDown(self):
        for config_type, name, _ in self.files.values():
            path = os.path.join(CONFIGS_DIR, config_type, name)
            if os.path.exists(path):
                os.remove(path)

    def test_spawned_worker_without_initializer_sees_defaults(self):
        """This is the old behaviour: the custom fitness function is lost."""
        seen = run_in_spawned_worker()
        self.assertEqual(seen['fitness_type'], 'multi_objective')
        self.assertNotEqual(seen['fitness_value'], 42.0)

    def test_init_worker_config_replays_config_files(self):
        config_files = {'fitness': 'test_worker_tmp.py', 'ga': 'test_worker_tmp.py'}
        seen = run_in_spawned_worker(
            initializer=config.init_worker_config,
            initargs=(config_files, {'game': {'board_size': 5}}),
        )
        self.assertEqual(seen['fitness_type'], 'constant_for_test')
        self.assertEqual(seen['fitness_value'], 42.0)
        self.assertFalse(seen['use_board_transform'])
        self.assertEqual(seen['board_size'], 5)


if __name__ == '__main__':
    unittest.main()
