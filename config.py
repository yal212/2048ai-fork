"""
Configuration file for AI 2048 Game
Aggregates all configuration from the configs sub-packages.
"""

import importlib.util
import os
import sys

from configs.game.default import GAME_CONFIG
from configs.reward.default import REWARD_CONFIG
from configs.fitness.default import FITNESS_CONFIG
from configs.model.default import MODEL_CONFIG
from configs.multiprocessing.default import MULTIPROCESSING_CONFIG
from configs.ga.default import GA_CONFIG
from configs.training.default import TRAINING_CONFIG
from configs.data.default import DATA_CONFIG

CONFIGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs')

# Config type (the folder name under configs/) -> the dictionary it updates
CONFIG_DICTS = {
    'ga': GA_CONFIG,
    'reward': REWARD_CONFIG,
    'fitness': FITNESS_CONFIG,
    'training': TRAINING_CONFIG,
    'game': GAME_CONFIG,
    'model': MODEL_CONFIG,
    'multiprocessing': MULTIPROCESSING_CONFIG,
    'data': DATA_CONFIG,
}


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

def get_fitness_function():
    """
    Return the fitness function from FITNESS_CONFIG.
    
    Returns:
        callable: The fitness function that takes fitness_data dict and returns float
    """
    if 'fitness_function' not in FITNESS_CONFIG:
        raise ValueError("FITNESS_CONFIG must contain 'fitness_function' key")
    
    fitness_func = FITNESS_CONFIG['fitness_function']
    if not callable(fitness_func):
        raise TypeError("FITNESS_CONFIG['fitness_function'] must be callable")
    
    return fitness_func

def load_config(config_name, config_type, config_dict, verbose=True):
    """
    Load configs/<config_type>/<config_name> and merge its <TYPE>_CONFIG into config_dict.

    Args:
        config_name: File name inside configs/<config_type>/, e.g. "light.py"
        config_type: Folder name, e.g. "ga", "reward" or "fitness"
        config_dict: The dictionary to update, e.g. GA_CONFIG
        verbose: Print what was loaded (worker processes pass False)
    """
    if not config_name:
        return

    config_path = os.path.join(CONFIGS_DIR, config_type, config_name)
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}")
        sys.exit(1)
        return  # only reached when sys.exit is mocked in tests

    spec = importlib.util.spec_from_file_location(f"{config_type}_config_module", config_path)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)

    # Get the config dictionary from the loaded module
    loaded_config = getattr(config_module, f"{config_type.upper()}_CONFIG", None)
    if not loaded_config:
        return
    config_dict.update(loaded_config)

    if not verbose:
        return

    # Special handling for reward configs
    if config_type == 'reward':
        if 'reward_function' in loaded_config:
            print(f"✓ Loaded reward config: {config_name}")
            print(f"  Reward type: {loaded_config.get('reward_type', 'N/A')}")
            print(f"  Reward function: {loaded_config['reward_function'].__name__}")
        else:
            print(f"⚠ Warning: Reward config {config_name} does not contain 'reward_function' key")

    # Special handling for fitness configs
    if config_type == 'fitness':
        if 'fitness_function' in loaded_config:
            print(f"✓ Loaded fitness config: {config_name}")
            print(f"  Fitness type: {loaded_config.get('fitness_type', 'N/A')}")
            print(f"  Fitness function: {loaded_config['fitness_function'].__name__}")
        else:
            print(f"⚠ Warning: Fitness config {config_name} does not contain 'fitness_function' key")


def apply_config_files(config_files, verbose=True):
    """
    Load every chosen config file, e.g. {'ga': 'light.py', 'fitness': 'custom.py'}.
    """
    for config_type, config_name in (config_files or {}).items():
        load_config(config_name, config_type, CONFIG_DICTS[config_type], verbose=verbose)
    # The GA config holds a reference to the multiprocessing config; keep them in step
    GA_CONFIG['multiprocessing'] = MULTIPROCESSING_CONFIG


def init_worker_config(config_files, plain_overrides=None):
    """
    Initializer for worker processes.

    With the 'spawn' start method a worker is a fresh interpreter: it re-imports
    this module and sees only the default configs. Replaying the same config files
    (and the plain, picklable overrides such as GAME_CONFIG) makes the worker play
    by the same rules as the main process.

    Args:
        config_files: {config_type: file name}, as chosen on the command line
        plain_overrides: {config_type: dict of values}, e.g. {'game': {'board_size': 5}}
    """
    apply_config_files(config_files, verbose=False)
    for config_type, values in (plain_overrides or {}).items():
        CONFIG_DICTS[config_type].update(values)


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
