import sys
import os
import unittest
from unittest.mock import patch, MagicMock
import tensorflow as tf

# Add project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from train import verify_gpu_support

class TestTrain(unittest.TestCase):

    @patch('train.tf.config.list_physical_devices')
    @patch('train.tf.config.experimental.set_memory_growth')
    @patch('builtins.print')
    def test_verify_gpu_support_with_gpu(self, mock_print, mock_set_memory_growth, mock_list_physical_devices):
        # Mock a GPU device
        mock_gpu = MagicMock()
        mock_list_physical_devices.return_value = [mock_gpu]

        # Mock device details to be more complete
        device_details = {'device_name': 'TEST_GPU', 'compute_capability': (7, 5)}
        with patch('train.tf.config.experimental.get_device_details', return_value=device_details):
            verify_gpu_support()

        # Check that memory growth was set
        mock_set_memory_growth.assert_called_once_with(mock_gpu, True)

        # Check that the correct messages were printed with more specific assertions
        print_calls = [call.args[0] for call in mock_print.call_args_list]
        self.assertIn('=' * 50, print_calls)
        self.assertIn('✅ Found 1 GPU(s):', print_calls)
        self.assertIn('  GPU 0:', print_calls)
        self.assertIn('    Name: TEST_GPU', print_calls)
        self.assertIn('    Compute Capability: (7, 5)', print_calls)
        self.assertIn('    Memory Growth: Enabled', print_calls)

    @patch('train.tf.config.list_physical_devices')
    @patch('builtins.print')
    def test_verify_gpu_support_no_gpu(self, mock_print, mock_list_physical_devices):
        # Mock no GPU devices
        mock_list_physical_devices.return_value = []

        verify_gpu_support()

        # Check that the correct message was printed
        print_calls = [call.args[0] for call in mock_print.call_args_list]
        self.assertIn("⚠️ No GPU found. Training will run on CPU.", print_calls)

if __name__ == '__main__':
    unittest.main()
