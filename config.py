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
    Return the appropriate reward function based on configuration.
    TODO: Implement custom reward function option
    """
    reward_type = REWARD_CONFIG['reward_type']

    if reward_type == 'score':
        return lambda score_diff, max_tile, game_over, tiles_combined: score_diff * REWARD_CONFIG['score_weight']
    elif reward_type == 'combine':
        return lambda score_diff, max_tile, game_over, tiles_combined: tiles_combined * REWARD_CONFIG['combine_weight']
    elif reward_type == 'survival':
        return lambda score_diff, max_tile, game_over, tiles_combined: (
            REWARD_CONFIG['survival_weight'] if not game_over else REWARD_CONFIG['penalty_weight']
        )
    else:
        # Default to score-based
        return lambda score_diff, max_tile, game_over, tiles_combined: score_diff * REWARD_CONFIG['score_weight']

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
