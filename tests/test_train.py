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

        # Mock device details
        with patch('train.tf.config.experimental.get_device_details', return_value={'device_name': 'TEST_GPU'}):
            verify_gpu_support()

        # Check that memory growth was set
        mock_set_memory_growth.assert_called_once_with(mock_gpu, True)

        # Check that the correct messages were printed
        all_prints = "\n".join([call.args[0] for call in mock_print.call_args_list])
        self.assertIn("Found 1 GPU(s)", all_prints)
        self.assertIn("Name: TEST_GPU", all_prints)
        self.assertIn("Memory Growth: Enabled", all_prints)

    @patch('train.tf.config.list_physical_devices')
    @patch('builtins.print')
    def test_verify_gpu_support_no_gpu(self, mock_print, mock_list_physical_devices):
        # Mock no GPU devices
        mock_list_physical_devices.return_value = []

        verify_gpu_support()

        # Check that the correct message was printed
        all_prints = "\n".join([call.args[0] for call in mock_print.call_args_list])
        self.assertIn("No GPU found", all_prints)

if __name__ == '__main__':
    unittest.main()
