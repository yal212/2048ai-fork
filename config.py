"""
Configuration file for AI 2048 Game
Aggregates all configuration from the configs sub-packages.
"""

from configs.game.default import GAME_CONFIG
from configs.reward.default import REWARD_CONFIG
from configs.model.default import MODEL_CONFIG
from configs.multiprocessing.default import MULTIPROCESSING_CONFIG
from configs.ga.default import GA_CONFIG
from configs.training.default import TRAINING_CONFIG
from configs.data.default import DATA_CONFIG

def get_model_input_shape():
    """Get the input shape for the CNN model based on board size."""
    board_size = GAME_CONFIG['board_size']
    MODEL_CONFIG['input_shape'] = (board_size, board_size, 1)
    return MODEL_CONFIG['input_shape']

def get_reward_function():
    """
    Return the reward function from REWARD_CONFIG.
    
    Returns:
        callable: The reward function that takes reward_data dict and returns float
    """
    if 'reward_function' not in REWARD_CONFIG:
        raise ValueError("REWARD_CONFIG must contain 'reward_function' key")
    
    reward_func = REWARD_CONFIG['reward_function']
    if not callable(reward_func):
        raise TypeError("REWARD_CONFIG['reward_function'] must be callable")
    
    return reward_func

def print_config():
    """Print current configuration for debugging."""
    print("=== AI 2048 Configuration ===")
    print(f"Board Size: {GAME_CONFIG['board_size']}x{GAME_CONFIG['board_size']}")
    print(f"Population Size: {GA_CONFIG['population_size']}")
    print(f"Generations: {GA_CONFIG['generations']}")
    print(f"Reward Type: {REWARD_CONFIG['reward_type']}")
    print(f"Mutation Rate: {GA_CONFIG['mutation_rate']}")
    print("=============================")

if __name__ == "__main__":
    print_config()
