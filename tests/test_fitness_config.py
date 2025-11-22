import sys
import os
import unittest
from unittest.mock import patch, MagicMock

# Mock dependencies before importing train
sys.modules['tensorflow'] = MagicMock()
sys.modules['tensorflow.config'] = MagicMock()
sys.modules['tensorflow.config.experimental'] = MagicMock()
sys.modules['tqdm'] = MagicMock()
sys.modules['tqdm.tqdm'] = MagicMock()

# Add project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from train import load_config
from config import FITNESS_CONFIG, get_fitness_function


class TestFitnessConfig(unittest.TestCase):
    """Test fitness config loading functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Save original FITNESS_CONFIG
        self.original_fitness_config = FITNESS_CONFIG.copy()
        
        # Get the actual configs directory
        project_root = os.path.dirname(os.path.dirname(__file__))
        self.configs_dir = os.path.join(project_root, 'configs')
        self.fitness_dir = os.path.join(self.configs_dir, 'fitness')
        
        # Ensure fitness directory exists
        os.makedirs(self.fitness_dir, exist_ok=True)

    def tearDown(self):
        """Clean up after tests."""
        # Restore original FITNESS_CONFIG
        FITNESS_CONFIG.clear()
        FITNESS_CONFIG.update(self.original_fitness_config)
        
        # Clean up test config file if it exists
        test_config_path = os.path.join(self.fitness_dir, 'test_custom.py')
        if os.path.exists(test_config_path):
            os.remove(test_config_path)
        
        # Clean up invalid test config if it exists
        invalid_config_path = os.path.join(self.fitness_dir, 'test_invalid.py')
        if os.path.exists(invalid_config_path):
            os.remove(invalid_config_path)

    def test_load_custom_fitness_config(self):
        """Test loading a custom fitness config file."""
        # Create a custom fitness config file in the actual configs directory
        custom_fitness_config_content = '''def fitness(fitness_data):
    """Custom fitness function for testing."""
    # Custom logic: emphasize score more heavily
    avg_score = fitness_data.get('avg_score', 0.0)
    max_tile = fitness_data.get('max_tile', 2)
    avg_moves = fitness_data.get('avg_moves', 0.0)
    
    # Custom weights: more emphasis on score
    fitness_value = (
        avg_score * 0.9 +  # Higher weight on score
        max_tile * 100 * 0.1  # Lower weight on max tile
    )
    return float(fitness_value)

FITNESS_CONFIG = {
    'fitness_type': 'custom_test',
    'fitness_function': fitness
}
'''
        custom_config_path = os.path.join(self.fitness_dir, 'test_custom.py')
        with open(custom_config_path, 'w') as f:
            f.write(custom_fitness_config_content)
        
        try:
            # Reset FITNESS_CONFIG to default before loading custom
            FITNESS_CONFIG.clear()
            FITNESS_CONFIG.update(self.original_fitness_config)
            
            # Load the custom config
            with patch('builtins.print'):  # Suppress print output during test
                load_config('test_custom.py', 'fitness', FITNESS_CONFIG)
            
            # Verify the config was loaded
            self.assertEqual(FITNESS_CONFIG['fitness_type'], 'custom_test')
            self.assertIn('fitness_function', FITNESS_CONFIG)
            self.assertTrue(callable(FITNESS_CONFIG['fitness_function']))
            
            # Test that get_fitness_function works
            fitness_func = get_fitness_function()
            self.assertEqual(fitness_func.__name__, 'fitness')
            
            # Test the fitness function with sample data
            test_data = {
                'avg_score': 100.0,
                'max_tile': 8,
                'avg_moves': 50.0,
                'games_completed': 5,
                'total_games': 10
            }
            result = fitness_func(test_data)
            expected = 100.0 * 0.9 + 8 * 100 * 0.1  # Custom formula
            self.assertEqual(result, expected)
        finally:
            # Clean up
            if os.path.exists(custom_config_path):
                os.remove(custom_config_path)

    def test_load_fitness_config_with_missing_function(self):
        """Test that loading a config without fitness_function shows warning."""
        # Create a config file without fitness_function
        invalid_config_content = '''FITNESS_CONFIG = {
    'fitness_type': 'invalid',
    # Missing 'fitness_function' key
}
'''
        invalid_config_path = os.path.join(self.fitness_dir, 'test_invalid.py')
        with open(invalid_config_path, 'w') as f:
            f.write(invalid_config_content)
        
        try:
            # Reset FITNESS_CONFIG
            FITNESS_CONFIG.clear()
            FITNESS_CONFIG.update(self.original_fitness_config)
            
            # Load the invalid config (should not raise error, but should warn)
            with patch('builtins.print') as mock_print:
                load_config('test_invalid.py', 'fitness', FITNESS_CONFIG)
                # Check that warning was printed
                print_calls = [str(call) for call in mock_print.call_args_list]
                warning_found = any('Warning' in str(call) or 'fitness_function' in str(call) for call in print_calls)
                self.assertTrue(warning_found, "Expected warning about missing fitness_function")
        finally:
            # Clean up
            if os.path.exists(invalid_config_path):
                os.remove(invalid_config_path)

    def test_get_fitness_function_with_default_config(self):
        """Test that get_fitness_function works with default config."""
        # Ensure we're using the default config
        FITNESS_CONFIG.clear()
        FITNESS_CONFIG.update(self.original_fitness_config)
        
        # Should be able to get the fitness function
        fitness_func = get_fitness_function()
        self.assertTrue(callable(fitness_func))
        
        # Test with sample data
        test_data = {
            'avg_score': 50.0,
            'max_tile': 4,
            'avg_moves': 30.0,
            'games_completed': 2,
            'total_games': 5
        }
        result = fitness_func(test_data)
        self.assertIsInstance(result, float)
        # Default fitness function: avg_score * 0.7 + max_tile * 100 * 0.2 + avg_moves * 0.1
        expected = 50.0 * 0.7 + 4 * 100 * 0.2 + 30.0 * 0.1
        self.assertEqual(result, expected)

    def test_fitness_function_signature(self):
        """Test that fitness function accepts the correct parameters."""
        fitness_func = get_fitness_function()
        
        # Test with minimal data
        minimal_data = {
            'avg_score': 0.0,
            'max_tile': 2,
            'avg_moves': 0.0,
            'games_completed': 0,
            'total_games': 1
        }
        result = fitness_func(minimal_data)
        self.assertIsInstance(result, float)
        
        # Test with full data
        full_data = {
            'avg_score': 100.0,
            'max_tile': 16,
            'avg_moves': 50.0,
            'games_completed': 5,
            'total_games': 10
        }
        result = fitness_func(full_data)
        self.assertIsInstance(result, float)

    def test_load_config_nonexistent_file(self):
        """Test that loading a nonexistent config file exits with error."""
        with patch('train.sys.exit') as mock_exit, patch('builtins.print'):
            try:
                load_config('nonexistent_file_that_does_not_exist.py', 'fitness', FITNESS_CONFIG)
            except SystemExit:
                pass  # sys.exit raises SystemExit
            except FileNotFoundError:
                # The function checks file existence before loading, so FileNotFoundError is also valid
                pass
            # Verify that sys.exit was called with error code 1
            mock_exit.assert_called_once_with(1)

    def test_load_default_fitness_config(self):
        """Test that default fitness config can be loaded."""
        # Reset to default
        FITNESS_CONFIG.clear()
        FITNESS_CONFIG.update(self.original_fitness_config)
        
        # Load default config
        with patch('builtins.print'):  # Suppress print output
            load_config('default.py', 'fitness', FITNESS_CONFIG)
        
        # Verify default config is loaded
        self.assertIn('fitness_type', FITNESS_CONFIG)
        self.assertIn('fitness_function', FITNESS_CONFIG)
        self.assertTrue(callable(FITNESS_CONFIG['fitness_function']))
        
        # Verify get_fitness_function works
        fitness_func = get_fitness_function()
        self.assertTrue(callable(fitness_func))


if __name__ == '__main__':
    unittest.main()

