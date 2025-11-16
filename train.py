"""
Main training script for AI 2048 game
Orchestrates genetic algorithm training with comprehensive data logging.
"""

import tensorflow as tf
import os
import sys
import argparse
import time
import random
import numpy as np
import multiprocessing as mp
from typing import Dict, List, Optional
from config import (
    GA_CONFIG, TRAINING_CONFIG, GAME_CONFIG, REWARD_CONFIG, FITNESS_CONFIG,
    MODEL_CONFIG, MULTIPROCESSING_CONFIG, DATA_CONFIG, print_config,
    get_reward_function, get_fitness_function
)
from genetic_algorithm import GeneticTrainer
from game2048 import Game2048
from utils import (
    save_generation_data, create_experiment_folder,
    save_training_metrics, get_timestamp
)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress informational messages, only show warnings and errors
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations


def verify_gpu_support():
    """
    Check for GPU devices, print their details, and configure memory growth.
    Enabling memory growth is crucial for multiprocessing with TensorFlow.
    """
    try:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print("=" * 50)
            print(f"✅ Found {len(gpus)} GPU(s):")
            for i, gpu in enumerate(gpus):
                tf.config.experimental.set_memory_growth(gpu, True)
                details = tf.config.experimental.get_device_details(gpu)
                print(f"  GPU {i}:")
                print(f"    Name: {details.get('device_name', 'N/A')}")
                print(f"    Compute Capability: {details.get('compute_capability', 'N/A')}")
                print(f"    Memory Growth: Enabled")
            print("=" * 50)
        else:
            print("=" * 50)
            print("⚠️ No GPU found. Training will run on CPU.")
            print("=" * 50)
    except Exception as e:
        print(f"An error occurred during GPU verification: {type(e).__name__}: {e}")


class TrainingManager:
    """
    Manages the complete training process with logging and checkpointing.

    TODO: Add early stopping based on convergence criteria
    TODO: Implement checkpointing for resuming training
    TODO: Add real-time monitoring of training progress
    Finished TODO: Implement parallel evaluation for faster training
    """

    def __init__(self, experiment_name: str = None, config_overrides: Dict = None):
        """
        Initialize training manager.

        Args:
            experiment_name: Name for this training experiment
            config_overrides: Dictionary to override default config values
        """
        self.experiment_name = experiment_name or f"training_{get_timestamp()}"
        self.experiment_dir = None
        self.start_time = None

        # Apply config overrides if provided
        if config_overrides:
            self._apply_config_overrides(config_overrides)

        # Initialize trainer
        self.trainer = GeneticTrainer()

        # Training history
        self.training_history = []
        self.best_games_history = []

    def _apply_config_overrides(self, overrides: Dict):
        """Apply configuration overrides."""
        for config_name, updates in overrides.items():
            if config_name == 'ga_config':
                GA_CONFIG.update(updates)
            elif config_name == 'training_config':
                TRAINING_CONFIG.update(updates)
            elif config_name == 'game_config':
                GAME_CONFIG.update(updates)

    def setup_experiment(self):
        """Set up experiment directory and initial configuration."""
        print("Setting up training experiment...")

        # Create experiment folder
        self.experiment_dir = create_experiment_folder(self.experiment_name)

        # Print configuration
        print_config()

        # Save initial configuration
        config_summary = {
            'experiment_name': self.experiment_name,
            'start_time': get_timestamp(),
            'board_size': GAME_CONFIG['board_size'],
            'population_size': GA_CONFIG['population_size'],
            'generations': GA_CONFIG['generations'],
            'games_per_agent': GA_CONFIG['games_per_agent'],
            'reward_type': GA_CONFIG.get('reward_type', 'score')
        }

        # Get model info
        if self.trainer.population:
            model_info = self.trainer.population[0].get_model_info()
            config_summary['model_params'] = model_info['total_params']

        print(f"\nExperiment Configuration:")
        for key, value in config_summary.items():
            print(f"  {key}: {value}")

        print(f"\nExperiment directory: {self.experiment_dir}")
        print("=" * 50)

    def collect_best_games(self, generation: int, num_games: int = 5) -> List[Dict]:
        """
        Collect best games from the best model in current generation.

        Args:
            generation: Current generation number
            num_games: Number of games to collect

        Returns:
            List of game data dictionaries
        """
        best_model, _ = self.trainer.get_best_model()
        games_data = []

        print(f"Collecting {num_games} games from best model in generation {generation}...")

        for game_num in range(num_games):
            game = Game2048()
            state = game.reset()
            game_over = False
            moves = 0

            game_states = []
            move_history = []

            while not game_over and moves < GA_CONFIG['max_moves_per_game']:
                # Store current state
                game_states.append({
                    'board': game.board.copy().tolist(),
                    'score': game.score,
                    'max_tile': game.max_tile,
                    'move_count': game.move_count
                })

                # Get valid moves
                valid_moves = game.get_valid_moves()
                if not valid_moves:
                    break

                # Get model prediction
                action_probs = best_model.predict(state)

                # Choose action
                if len(valid_moves) < 4:
                    valid_probs = np.array([action_probs[i] for i in valid_moves])
                    if np.sum(valid_probs) > 0:
                        valid_probs = valid_probs / np.sum(valid_probs)  # Renormalize
                    else:
                        # Assign uniform probability if all valid moves have zero probability
                        valid_probs = np.ones(len(valid_moves)) / len(valid_moves)
                    action_idx = random.choices(
                        range(len(valid_moves)), weights=valid_probs)[0]
                    action = valid_moves[action_idx]
                else:
                    action = random.choices(range(4), weights=action_probs)[0]

                # Execute move
                state, reward, game_over, info = game.step(action)
                move_history.append({
                    'action': action,
                    'reward': reward,
                    'has_rotated': info.get('has_rotated', False),
                    'quadrant_scores': info.get('quadrant_scores', []),
                    'info': info
                })
                moves += 1

            # Store final game state
            final_stats = game.get_game_stats()

            games_data.append({
                'generation': generation,
                'game_number': game_num,
                'final_stats': final_stats,
                'game_states': game_states,
                'move_history': move_history,
                'total_moves': moves
            })

        return games_data

    def save_checkpoint(self, generation: int):
        """Save training checkpoint."""
        if not self.experiment_dir:
            return

        # Get best model and games
        best_model, best_metrics = self.trainer.get_best_model()
        best_games = self.collect_best_games(generation, 5)

        # Save generation data
        save_generation_data(
            generation=generation,
            best_model=best_model,
            best_games=best_games,
            metrics=self.trainer.training_stats,
            save_dir=self.experiment_dir
        )

        # Store in history
        self.training_history.append({
            'generation': generation,
            'best_metrics': best_metrics,
            'timestamp': get_timestamp()
        })

        self.best_games_history.extend(best_games)

    def train(self, num_generations: int = None):
        """
        Main training loop.

        Args:
            num_generations: Number of generations to train (defaults to config)
        """
        num_generations = num_generations or GA_CONFIG['generations']

        print(f"Starting training for {num_generations} generations...")
        self.start_time = time.time()

        # Training loop
        for generation_num in range(1, num_generations + 1):
            print(f"\n{'='*60}")
            print(f"GENERATION {generation_num}/{num_generations}")
            print(f"{'='*60}")

            # Evaluate current population
            fitness_results = self.trainer.evaluate_population()

            # Print generation summary
            self.trainer.print_generation_summary()

            # Save checkpoint if needed (and always save the last one)
            if generation_num % TRAINING_CONFIG['save_interval'] == 0 or generation_num == num_generations:
                print(f"\nSaving checkpoint for generation {generation_num}...")
                self.save_checkpoint(generation_num)

            # Check early stopping
            if self._check_early_stopping():
                print("\nEarly stopping triggered!")
                break

            # Evolve to next generation (except for last generation)
            if generation_num < num_generations:
                self.trainer.evolve_generation()

        # Training summary
        self._print_training_summary()

    def _check_early_stopping(self) -> bool:
        """Check if early stopping criteria are met."""
        if not TRAINING_CONFIG['early_stopping']['enabled']:
            return False

        patience = TRAINING_CONFIG['early_stopping']['patience']
        min_improvement = TRAINING_CONFIG['early_stopping']['min_improvement']

        if len(self.trainer.best_fitness_history) < patience:
            return False

        # Check if best fitness has improved significantly in last 'patience' generations
        recent_best = max(self.trainer.best_fitness_history[-patience:])
        older_best = max(self.trainer.best_fitness_history[:-patience]) if len(self.trainer.best_fitness_history) > patience else 0

        return (recent_best - older_best) < min_improvement

    def _print_training_summary(self):
        """Print comprehensive training summary."""
        if not self.trainer.training_stats['best_fitness']:
            print("No training data available.")
            return

        training_time = time.time() - self.start_time if self.start_time else 0

        print(f"\n{'='*60}")
        print("TRAINING SUMMARY")
        print(f"{'='*60}")
        print(f"Total training time: {training_time:.1f} seconds ({training_time/60:.1f} minutes)")
        print(f"Generations completed: {len(self.trainer.training_stats['generation'])}")
        print(f"Total evaluations: {len(self.trainer.training_stats['generation']) * GA_CONFIG['population_size']}")

        # Best performance
        best_fitness = max(self.trainer.training_stats['best_fitness'])
        best_score = max(self.trainer.training_stats['best_score'])
        best_max_tile = max(self.trainer.training_stats['best_max_tile'])

        print(f"\nBest Performance:")
        print(f"  Best Fitness: {best_fitness:.2f}")
        print(f"  Best Score: {best_score:.1f}")
        print(f"  Best Max Tile: {best_max_tile}")

        # Final generation stats
        final_gen = self.trainer.training_stats['generation'][-1]
        final_best = self.trainer.training_stats['best_fitness'][-1]
        final_avg = self.trainer.training_stats['avg_fitness'][-1]

        print(f"\nFinal Generation ({final_gen}):")
        print(f"  Best Fitness: {final_best:.2f}")
        print(f"  Average Fitness: {final_avg:.2f}")
        print(f"  Population Diversity: {self.trainer.training_stats['population_diversity'][-1]:.2f}")

        print(f"\nExperiment data saved to: {self.experiment_dir}")
        print(f"{'='*60}")


def load_config(config_name, config_type, config_dict):
    if config_name:
        config_path = os.path.join('configs', config_type, config_name)
        if not os.path.exists(config_path):
            print(f"Error: Config file not found at {config_path}")
            sys.exit(1)

        import importlib.util
        spec = importlib.util.spec_from_file_location(f"{config_type}_config_module", config_path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        # Get the config dictionary from the loaded module
        loaded_config = getattr(config_module, f"{config_type.upper()}_CONFIG", None)
        if loaded_config:
            config_dict.update(loaded_config)
            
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


def main():
    """Main function for training script."""
    # Verify GPU support at the start
    verify_gpu_support()

    parser = argparse.ArgumentParser(description='Train AI 2048 with Genetic Algorithm')

    # Config arguments
    parser.add_argument('--ga-config', type=str, help='Name of the GA config file in configs/ga folder')
    parser.add_argument('--reward-config', type=str, 
                       help='Name of the reward config file in configs/reward folder (e.g., "default.py" or "custom.py")')
    parser.add_argument('--fitness-config', type=str,
                       help='Name of the fitness config file in configs/fitness folder (e.g., "default.py" or "custom.py")')
    parser.add_argument('--training-config', type=str, help='Name of the training config file in configs/training folder')
    parser.add_argument('--game-config', type=str, help='Name of the game config file in configs/game folder')
    parser.add_argument('--model-config', type=str, help='Name of the model config file in configs/model folder')
    parser.add_argument('--multiprocessing-config', type=str, help='Name of the multiprocessing config file in configs/multiprocessing folder')
    parser.add_argument('--data-config', type=str, help='Name of the data config file in configs/data folder')


    parser.add_argument('--experiment', type=str, help='Experiment name')
    parser.add_argument('--generations', type=int, help='Number of generations to train')
    parser.add_argument('--population', type=int, help='Population size')
    parser.add_argument('--games-per-agent', type=int, help='Games per agent for evaluation')
    parser.add_argument('--board-size', type=int, help='Board size (n×n)')
    parser.add_argument('--mutation-rate', type=float, help='Mutation rate')
    parser.add_argument('--reward-type', type=str, choices=['score', 'combine', 'survival'],
                       help='Reward function type')

    # Multiprocessing arguments
    parser.add_argument('--workers', type=int,
                        help='Number of parallel workers')
    parser.add_argument('--no-multiprocessing', action='store_true',
                        help='Disable multiprocessing (use sequential evaluation)')

    args = parser.parse_args()

    configs_to_load = [
        (args.ga_config, 'ga', GA_CONFIG),
        (args.reward_config, 'reward', REWARD_CONFIG),
        (args.fitness_config, 'fitness', FITNESS_CONFIG),
        (args.training_config, 'training', TRAINING_CONFIG),
        (args.game_config, 'game', GAME_CONFIG),
        (args.model_config, 'model', MODEL_CONFIG),
        (args.multiprocessing_config, 'multiprocessing', MULTIPROCESSING_CONFIG),
        (args.data_config, 'data', DATA_CONFIG),
    ]
    for config_name, config_type, config_dict in configs_to_load:
        load_config(config_name, config_type, config_dict)

    # Verify reward function is accessible after config loading
    try:
        reward_func = get_reward_function()
        if not args.reward_config:
            print(f"Using default reward config: reward function '{reward_func.__name__}'")
    except (ValueError, TypeError) as e:
        print(f"Error: Failed to load reward function: {e}")
        sys.exit(1)
    
    # Verify fitness function is accessible after config loading
    try:
        fitness_func = get_fitness_function()
        if not args.fitness_config:
            print(f"Using default fitness config: fitness function '{fitness_func.__name__}'")
    except (ValueError, TypeError) as e:
        print(f"Error: Failed to load fitness function: {e}")
        sys.exit(1)

    # Re-establish config dependencies to ensure consistency
    GA_CONFIG['multiprocessing'] = MULTIPROCESSING_CONFIG

    # Prepare config overrides
    config_overrides = {}

    if args.generations:
        config_overrides.setdefault('ga_config', {})['generations'] = args.generations
    if args.population:
        config_overrides.setdefault('ga_config', {})['population_size'] = args.population
    if args.games_per_agent:
        config_overrides.setdefault('ga_config', {})['games_per_agent'] = args.games_per_agent
    if args.board_size:
        config_overrides.setdefault('game_config', {})['board_size'] = args.board_size
    if args.mutation_rate:
        config_overrides.setdefault('ga_config', {})['mutation_rate'] = args.mutation_rate
    if args.reward_type:
        config_overrides.setdefault('ga_config', {})['reward_type'] = args.reward_type

    # Multiprocessing overrides
    if args.workers is not None or args.no_multiprocessing:
        # Get current multiprocessing config or default
        mp_config = config_overrides.setdefault('ga_config', {}).get('multiprocessing', MULTIPROCESSING_CONFIG.copy())

        # Apply command-line arguments
        if args.workers is not None:
            mp_config['num_workers'] = args.workers
        if args.no_multiprocessing:
            mp_config['enabled'] = False

        config_overrides['ga_config']['multiprocessing'] = mp_config

    # Create and run training
    trainer_manager = TrainingManager(
        experiment_name=args.experiment,
        config_overrides=config_overrides if config_overrides else None
    )

    try:
        trainer_manager.setup_experiment()
        trainer_manager.train(args.generations)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        print("Saving current progress...")
        if trainer_manager.trainer.generation > 0:
            trainer_manager.save_checkpoint(trainer_manager.trainer.generation)
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("Training session ended.")



if __name__ == "__main__":
    # Set multiprocessing start method for Windows compatibility
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set
    main()
