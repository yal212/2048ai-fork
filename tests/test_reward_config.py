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
from config import REWARD_CONFIG, get_reward_function


class TestRewardConfig(unittest.TestCase):
    """Test reward config loading functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Save original REWARD_CONFIG
        self.original_reward_config = REWARD_CONFIG.copy()
        
        # Get the actual configs directory
        project_root = os.path.dirname(os.path.dirname(__file__))
        self.configs_dir = os.path.join(project_root, 'configs')
        self.reward_dir = os.path.join(self.configs_dir, 'reward')
        
        # Ensure reward directory exists
        os.makedirs(self.reward_dir, exist_ok=True)

    def tearDown(self):
        """Clean up after tests."""
        # Restore original REWARD_CONFIG
        REWARD_CONFIG.clear()
        REWARD_CONFIG.update(self.original_reward_config)
        
        # Clean up test config file if it exists
        test_config_path = os.path.join(self.reward_dir, 'test_custom.py')
        if os.path.exists(test_config_path):
            os.remove(test_config_path)
        
        # Clean up invalid test config if it exists
        invalid_config_path = os.path.join(self.reward_dir, 'test_invalid.py')
        if os.path.exists(invalid_config_path):
            os.remove(invalid_config_path)

    def test_load_custom_reward_config(self):
        """Test loading a custom reward config file."""
        # Create a custom reward config file in the actual configs directory
        custom_reward_config_content = '''def reward(reward_data):
    """Custom reward function for testing."""
    # Custom logic: reward based on score_diff and tiles_combined
    score_reward = reward_data.get('score_diff', 0.0) * 1.0
    combine_reward = reward_data.get('tiles_combined', 0) * 0.5
    return float(score_reward + combine_reward)

REWARD_CONFIG = {
    'reward_type': 'custom_test',
    'reward_function': reward
}
'''
        custom_config_path = os.path.join(self.reward_dir, 'test_custom.py')
        with open(custom_config_path, 'w') as f:
            f.write(custom_reward_config_content)
        
        try:
            # Reset REWARD_CONFIG to default before loading custom
            REWARD_CONFIG.clear()
            REWARD_CONFIG.update(self.original_reward_config)
            
            # Load the custom config
            with patch('builtins.print'):  # Suppress print output during test
                load_config('test_custom.py', 'reward', REWARD_CONFIG)
            
            # Verify the config was loaded
            self.assertEqual(REWARD_CONFIG['reward_type'], 'custom_test')
            self.assertIn('reward_function', REWARD_CONFIG)
            self.assertTrue(callable(REWARD_CONFIG['reward_function']))
            
            # Test that get_reward_function works
            reward_func = get_reward_function()
            self.assertEqual(reward_func.__name__, 'reward')
            
            # Test the reward function with sample data
            test_data = {
                'score_diff': 10.0,
                'tiles_combined': 2,
                'max_tile': 8,
                'move_count': 5
            }
            result = reward_func(test_data)
            expected = 10.0 * 1.0 + 2 * 0.5  # score_reward + combine_reward
            self.assertEqual(result, expected)
        finally:
            # Clean up
            if os.path.exists(custom_config_path):
                os.remove(custom_config_path)

    def test_load_reward_config_with_missing_function(self):
        """Test that loading a config without reward_function shows warning."""
        # Create a config file without reward_function
        invalid_config_content = '''REWARD_CONFIG = {
    'reward_type': 'invalid',
    # Missing 'reward_function' key
}
'''
        invalid_config_path = os.path.join(self.reward_dir, 'test_invalid.py')
        with open(invalid_config_path, 'w') as f:
            f.write(invalid_config_content)
        
        try:
            # Reset REWARD_CONFIG
            REWARD_CONFIG.clear()
            REWARD_CONFIG.update(self.original_reward_config)
            
            # Load the invalid config (should not raise error, but should warn)
            with patch('builtins.print') as mock_print:
                load_config('test_invalid.py', 'reward', REWARD_CONFIG)
                # Check that warning was printed
                print_calls = [str(call) for call in mock_print.call_args_list]
                warning_found = any('Warning' in str(call) or 'reward_function' in str(call) for call in print_calls)
                self.assertTrue(warning_found, "Expected warning about missing reward_function")
        finally:
            # Clean up
            if os.path.exists(invalid_config_path):
                os.remove(invalid_config_path)

    def test_get_reward_function_with_default_config(self):
        """Test that get_reward_function works with default config."""
        # Ensure we're using the default config
        REWARD_CONFIG.clear()
        REWARD_CONFIG.update(self.original_reward_config)
        
        # Should be able to get the reward function
        reward_func = get_reward_function()
        self.assertTrue(callable(reward_func))
        
        # Test with sample data
        test_data = {
            'score_diff': 5.0,
            'tiles_combined': 1,
            'max_tile': 4
        }
        result = reward_func(test_data)
        self.assertIsInstance(result, float)
        # Default reward function returns score_diff
        self.assertEqual(result, 5.0)

    def test_reward_function_signature(self):
        """Test that reward function accepts the correct parameters."""
        reward_func = get_reward_function()
        
        # Test with minimal data
        minimal_data = {'score_diff': 0.0}
        result = reward_func(minimal_data)
        self.assertIsInstance(result, float)
        
        # Test with full data
        full_data = {
            'score_diff': 10.0,
            'tiles_combined': 2,
            'max_tile': 16,
            'move_count': 10,
            'has_rotated': False,
            'quadrant_scores': [1.0, 2.0, 3.0, 4.0]
        }
        result = reward_func(full_data)
        self.assertIsInstance(result, float)

    def test_load_config_nonexistent_file(self):
        """Test that loading a nonexistent config file exits with error."""
        with patch('train.sys.exit') as mock_exit, patch('builtins.print'):
            try:
                load_config('nonexistent_file_that_does_not_exist.py', 'reward', REWARD_CONFIG)
            except SystemExit:
                pass  # sys.exit raises SystemExit
            except FileNotFoundError:
                # The function checks file existence before loading, so FileNotFoundError is also valid
                pass
            # Verify that sys.exit was called with error code 1
            mock_exit.assert_called_once_with(1)

    def test_load_default_reward_config(self):
        """Test that default reward config can be loaded."""
        # Reset to default
        REWARD_CONFIG.clear()
        REWARD_CONFIG.update(self.original_reward_config)
        
        # Load default config
        with patch('builtins.print'):  # Suppress print output
            load_config('default.py', 'reward', REWARD_CONFIG)
        
        # Verify default config is loaded
        self.assertIn('reward_type', REWARD_CONFIG)
        self.assertIn('reward_function', REWARD_CONFIG)
        self.assertTrue(callable(REWARD_CONFIG['reward_function']))
        
        # Verify get_reward_function works
        reward_func = get_reward_function()
        self.assertTrue(callable(reward_func))


if __name__ == '__main__':
    unittest.main()

