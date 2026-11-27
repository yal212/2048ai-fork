"""
Tests for the generation loop: statistics, early stopping and the summary.

TensorFlow is mocked (as in test_fitness_config.py) because these tests only
exercise bookkeeping, never a real model.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.modules.setdefault('tensorflow', MagicMock())
sys.modules.setdefault('tqdm', MagicMock())
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from genetic_algorithm import GeneticTrainer  # noqa: E402
from train import TrainingManager  # noqa: E402


def bare_trainer():
    """A GeneticTrainer with its bookkeeping but no population or TensorFlow."""
    trainer = GeneticTrainer.__new__(GeneticTrainer)
    trainer.generation = 1
    trainer.population = []
    trainer.fitness_scores = []
    trainer.best_fitness_history = []
    trainer.avg_fitness_history = []
    trainer.last_results = []
    trainer.training_stats = {key: [] for key in (
        'generation', 'best_fitness', 'avg_fitness', 'worst_fitness',
        'best_score', 'best_max_tile', 'population_diversity')}
    return trainer


def result(fitness, score=100.0, max_tile=64, moves=50.0):
    return {'fitness': fitness, 'avg_score': score, 'max_tile': max_tile,
            'avg_moves': moves, 'games_completed': 1, 'total_games': 1}


class TestTrainingStats(unittest.TestCase):

    def test_update_training_stats_fills_fitness_history(self):
        trainer = bare_trainer()
        trainer._update_training_stats([result(10.0), result(30.0), result(20.0)])
        self.assertEqual(trainer.best_fitness_history, [30.0])
        self.assertEqual(trainer.avg_fitness_history, [20.0])


class TestEarlyStopping(unittest.TestCase):

    def manager_with_history(self, history):
        manager = TrainingManager.__new__(TrainingManager)
        manager.trainer = bare_trainer()
        manager.trainer.best_fitness_history = list(history)
        return manager

    def check(self, history):
        settings = {'enabled': True, 'patience': 3, 'min_improvement': 50}
        with patch.dict('train.TRAINING_CONFIG', {'early_stopping': settings}):
            return self.manager_with_history(history)._check_early_stopping()

    def test_stops_when_best_fitness_stalls(self):
        # Best before the window: 1000. Best inside the last 3 generations: 1010.
        self.assertTrue(self.check([900, 1000, 990, 1005, 1010]))

    def test_keeps_going_while_improving(self):
        self.assertFalse(self.check([900, 1000, 1100, 1200, 1300]))

    def test_needs_patience_generations_first(self):
        self.assertFalse(self.check([1000, 1000]))


class TestGenerationSummary(unittest.TestCase):

    def test_summary_reuses_stored_results_without_replaying(self):
        trainer = bare_trainer()
        results = [result(10.0, score=111.0), result(30.0, score=333.0, max_tile=256)]
        trainer.fitness_scores = [r['fitness'] for r in results]
        trainer.last_results = results
        trainer.population = [object(), object()]
        trainer.evaluate_fitness = MagicMock(side_effect=AssertionError('must not replay games'))

        with patch('builtins.print') as mock_print:
            trainer.print_generation_summary()

        printed = '\n'.join(str(call.args[0]) for call in mock_print.call_args_list if call.args)
        self.assertIn('Score: 333.0', printed)
        self.assertIn('Max Tile: 256', printed)


if __name__ == '__main__':
    unittest.main()
