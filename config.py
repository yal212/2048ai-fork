"""
Configuration file for AI 2048 Game
Contains all customizable parameters for the game, CNN model, and genetic algorithm.
"""

# Game Configuration
GAME_CONFIG = {
    'board_size': 4,  # n×n grid size (default: 4×4)
    'max_tile': 2048,  # Target tile to reach (default: 2048)
    'win_tile': 2048,  # Tile value considered as winning
}

# Reward Configuration
REWARD_CONFIG = {
    'reward_type': 'score',  # Options: 'score', 'combine', 'survival', 'custom'
    'score_weight': 1.0,  # Weight for score-based rewards
    'combine_weight': 0.1,  # Weight for tile combination rewards
    'survival_weight': 0.01,  # Weight for survival (non-losing moves)
    'max_tile_weight': 10.0,  # Weight for reaching higher tiles
    'penalty_weight': -1.0,  # Weight for losing moves
}

# CNN Model Configuration
MODEL_CONFIG = {
    'input_shape': None,  # Will be set dynamically based on board_size
    'conv_layers': [
        {'filters': 32, 'kernel_size': (2, 2), 'activation': 'relu'},
        {'filters': 64, 'kernel_size': (2, 2), 'activation': 'relu'},
    ],
    'dense_layers': [128, 64],  # Dense layer sizes
    'output_activation': 'softmax',
    'dropout_rate': 0.2,
}

# Multiprocessing Configuration
MULTIPROCESSING_CONFIG = {
    'enabled': True,
    'num_workers': None,  # None = auto-detect (min(cpu_count, 8))
    'method': 'process',  # 'process' or 'thread'
    'chunk_size': 1,  # For batch processing
    'timeout': 300,  # Timeout per model evaluation (seconds)
    'fallback_to_sequential': True,  # Fall back to sequential if multiprocessing fails
}

# Genetic Algorithm Configuration
GA_CONFIG = {
    'population_size': 30,  # Number of agents in population
    'generations': 80,  # Number of generations to train
    'mutation_rate': 0.1,  # Probability of mutating weights
    'mutation_strength': 0.2,  # Strength of mutations
    'crossover_rate': 0.8,  # Probability of crossover
    'elite_size': 3,  # Number of best agents to preserve
    'tournament_size': 5,  # Size of tournament for parent selection
    'games_per_agent': 5,  # Number of games each agent plays for evaluation
    'max_moves_per_game': 1000,  # Maximum moves before game ends
    'early_stop_moves': 10,  # Stop game early if score hasn't improved for this many moves
    'multiprocessing': MULTIPROCESSING_CONFIG,  # Multiprocessing configuration
}

# Training Configuration
TRAINING_CONFIG = {
    'save_interval': 10,  # Save data every N generations
    'log_interval': 5,  # Print progress every N generations
    'early_stopping': {
        'enabled': True,
        'patience': 20,  # Stop if no improvement for N generations
        'min_improvement': 50,  # Minimum score improvement to consider
    }
}

# Data Saving Configuration
DATA_CONFIG = {
    'save_dir': 'training_data',
    'save_models': True,  # Save model weights as pickle
    'save_games': True,  # Save best games as JSON
    'save_metrics': True,  # Save training metrics as CSV
    'max_games_to_save': 10,  # Maximum number of games to save per generation
}

# TODO: Add curriculum learning parameters
# TODO: Add dynamic difficulty adjustment
# TODO: Add board symmetry detection parameters
# TODO: Add look-ahead heuristic parameters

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
    print(f"Board Size: {GAME_CONFIG['board_size']}×{GAME_CONFIG['board_size']}")
    print(f"Population Size: {GA_CONFIG['population_size']}")
    print(f"Generations: {GA_CONFIG['generations']}")
    print(f"Reward Type: {REWARD_CONFIG['reward_type']}")
    print(f"Mutation Rate: {GA_CONFIG['mutation_rate']}")
    print("=============================")

if __name__ == "__main__":
    print_config()
