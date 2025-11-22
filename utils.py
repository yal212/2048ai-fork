"""
Utility functions for saving and loading training data
Supports JSON, Pickle, and CSV formats for different data types.
"""

import os
import json
import pickle
import csv
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional
from config import DATA_CONFIG


def ensure_dir(directory: str):
    """Ensure directory exists, create if it doesn't."""
    if not os.path.exists(directory):
        os.makedirs(directory)


def get_timestamp() -> str:
    """Get current timestamp as string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_model_weights(model, filepath: str):
    """
    Save model weights to pickle file.

    Args:
        model: CNN2048 model to save
        filepath: Path to save the weights
    """
    ensure_dir(os.path.dirname(filepath))

    weights = model.get_weights()
    model_info = model.get_model_info()

    data = {
        'weights': weights,
        'model_info': model_info,
        'timestamp': get_timestamp()
    }

    with open(filepath, 'wb') as f:
        pickle.dump(data, f)

    print(f"Model weights saved to: {filepath}")


def load_model_weights(filepath: str) -> Dict:
    """
    Load model weights from pickle file.

    Args:
        filepath: Path to load weights from

    Returns:
        Dictionary containing weights and model info
    """
    with open(filepath, 'rb') as f:
        data = pickle.load(f)

    print(f"Model weights loaded from: {filepath}")
    return data


def save_game_data(games_data: List[Dict], filepath: str):
    """
    Save game data to JSON file.

    Args:
        games_data: List of game data dictionaries
        filepath: Path to save the data
    """
    ensure_dir(os.path.dirname(filepath))

    # Convert numpy arrays to lists for JSON serialization
    serializable_data = []
    for game_data in games_data:
        serializable_game = _make_serializable(game_data)
        serializable_data.append(serializable_game)

    data = {
        'games': serializable_data,
        'timestamp': get_timestamp(),
        'num_games': len(serializable_data)
    }

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Game data saved to: {filepath}")


def load_game_data(filepath: str) -> List[Dict]:
    """
    Load game data from JSON file.

    Args:
        filepath: Path to load data from

    Returns:
        List of game data dictionaries
    """
    with open(filepath, 'r') as f:
        data = json.load(f)

    print(f"Game data loaded from: {filepath}")
    return data.get('games', [])


def _make_serializable(obj: Any) -> Any:
    """Recursively make objects JSON serializable."""
    if isinstance(obj, dict):
        return {key: _make_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_make_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    else:
        return obj


def save_training_metrics(metrics: Dict, filepath: str):
    """
    Save training metrics to CSV file.

    Args:
        metrics: Dictionary of training metrics
        filepath: Path to save the CSV
    """
    ensure_dir(os.path.dirname(filepath))

    # Ensure all lists have same length
    max_length = max(len(v) for v in metrics.values() if isinstance(v, list))

    # Pad shorter lists with None
    padded_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, list):
            padded_metrics[key] = value + [None] * (max_length - len(value))
        else:
            padded_metrics[key] = value

    # Write CSV
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()

        # Write rows
        for i in range(max_length):
            row = {key: (value[i] if isinstance(value, list) else value)
                   for key, value in padded_metrics.items()}
            writer.writerow(row)

    print(f"Training metrics saved to: {filepath}")


def load_training_metrics(filepath: str) -> Dict:
    """
    Load training metrics from CSV file.

    Args:
        filepath: Path to load metrics from

    Returns:
        Dictionary of training metrics
    """
    metrics = {}

    with open(filepath, 'r', newline='') as f:
        reader = csv.DictReader(f)

        # Convert to lists
        for row in reader:
            for key, value in row.items():
                if key not in metrics:
                    metrics[key] = []

                # Try to convert to float, keep as string if fails
                try:
                    if value is not None and value != '':
                        metrics[key].append(float(value))
                    else:
                        metrics[key].append(None)
                except ValueError:
                    metrics[key].append(value)

    print(f"Training metrics loaded from: {filepath}")
    return metrics


def save_generation_data(generation: int, best_model, best_games: List[Dict],
                        metrics: Dict, save_dir: str = None):
    """
    Save comprehensive data for a generation.

    Args:
        generation: Generation number
        best_model: Best performing model
        best_games: List of best games played
        metrics: Training metrics of multiple generations
        save_dir: Directory to save data (defaults to config)
    """
    save_dir = save_dir or DATA_CONFIG['save_dir']

    # Save model weights
    if DATA_CONFIG['save_models'] and best_model:
        model_path = os.path.join(save_dir, f"generation_{generation:04d}_model.pkl")
        save_model_weights(best_model, model_path)

    # Save best games
    if DATA_CONFIG['save_games'] and best_games:
        # Limit number of games to save
        games_to_save = best_games[:DATA_CONFIG['max_games_to_save']]
        games_path = os.path.join(save_dir, f"generation_{generation:04d}_games.json")
        save_game_data(games_to_save, games_path)

    # Save metrics
    if DATA_CONFIG['save_metrics'] and metrics:
        metrics_path = os.path.join(save_dir, f"generation_performence_metrics.csv")
        save_training_metrics(metrics, metrics_path)


def create_experiment_folder(experiment_name: str = None) -> str:
    """
    Create folder for experiment data.

    Args:
        experiment_name: Name of experiment (defaults to timestamp)

    Returns:
        Path to created experiment folder
    """
    if experiment_name is None:
        experiment_name = f"experiment_{get_timestamp()}"

    experiment_dir = os.path.join(DATA_CONFIG['save_dir'], experiment_name)
    ensure_dir(experiment_dir)

    # Save configuration
    config_path = os.path.join(experiment_dir, "config.json")
    save_config_to_file(config_path)

    print(f"Experiment folder created: {experiment_dir}")
    return experiment_dir


def _make_config_serializable(obj: Any) -> Any:
    """Recursively make config objects JSON serializable, handling functions."""
    if isinstance(obj, dict):
        return {key: _make_config_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_make_config_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif callable(obj) and not isinstance(obj, (str, type)):
        # Convert function objects to their name
        return f"<function: {obj.__name__}>"
    else:
        return obj


def save_config_to_file(filepath: str):
    """Save current configuration to JSON file."""
    from config import GAME_CONFIG, REWARD_CONFIG, MODEL_CONFIG, GA_CONFIG, TRAINING_CONFIG, FITNESS_CONFIG

    config = {
        'game_config': GAME_CONFIG,
        'reward_config': REWARD_CONFIG,
        'fitness_config': FITNESS_CONFIG,
        'model_config': MODEL_CONFIG,
        'ga_config': GA_CONFIG,
        'training_config': TRAINING_CONFIG,
        'data_config': DATA_CONFIG,
        'timestamp': get_timestamp()
    }

    # Make config serializable (convert functions to strings)
    serializable_config = _make_config_serializable(config)

    with open(filepath, 'w') as f:
        json.dump(serializable_config, f, indent=2)

    print(f"Configuration saved to: {filepath}")


def load_experiment_config(experiment_dir: str) -> Dict:
    """
    Load configuration from experiment folder.

    Args:
        experiment_dir: Path to experiment directory

    Returns:
        Configuration dictionary
    """
    config_path = os.path.join(experiment_dir, "config.json")

    with open(config_path, 'r') as f:
        config = json.load(f)

    print(f"Configuration loaded from: {config_path}")
    return config


def list_experiments(save_dir: str = None) -> List[str]:
    """
    List all available experiments.

    Args:
        save_dir: Directory to search (defaults to config)

    Returns:
        List of experiment folder names
    """
    save_dir = save_dir or DATA_CONFIG['save_dir']

    if not os.path.exists(save_dir):
        return []

    experiments = []
    for item in os.listdir(save_dir):
        item_path = os.path.join(save_dir, item)
        if os.path.isdir(item_path):
            # Check if it has a config file
            config_path = os.path.join(item_path, "config.json")
            if os.path.exists(config_path):
                experiments.append(item)

    return sorted(experiments)


def get_latest_experiment(save_dir: str = None) -> Optional[str]:
    """
    Get the most recent experiment folder.

    Args:
        save_dir: Directory to search (defaults to config)

    Returns:
        Name of latest experiment folder or None
    """
    experiments = list_experiments(save_dir)

    if not experiments:
        return None

    # Sort by timestamp in folder name
    experiments.sort(reverse=True)
    return experiments[0]


# TODO: Add data visualization functions
# TODO: Add data analysis functions for training insights
# TODO: Add model comparison utilities
# TODO: Add export functions for different formats


def test_utils():
    """Test function for utility functions."""
    print("Testing utility functions...")

    # Test directory creation
    test_dir = "test_data"
    ensure_dir(test_dir)
    print(f"Directory created: {os.path.exists(test_dir)}")

    # Test timestamp
    timestamp = get_timestamp()
    print(f"Timestamp: {timestamp}")

    # Test experiment folder creation
    exp_dir = create_experiment_folder("test_experiment")
    print(f"Experiment folder: {exp_dir}")

    # Clean up
    import shutil
    if os.path.exists("test_data"):
        shutil.rmtree("test_data")

    print("Utility functions test completed!")


if __name__ == "__main__":
    test_utils()
