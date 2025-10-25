"""
Genetic Algorithm for training 2048 CNN models
Implements population management, selection, crossover, and mutation operations.
"""

import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple
import tensorflow as tf

import numpy as np
from tqdm import tqdm

from cnn_model import CNN2048
from config import GA_CONFIG, GAME_CONFIG, get_model_input_shape
from game2048 import Game2048


# --- Worker Initialization for Multiprocessing ---
# These functions are defined at the top level to be pickleable.

def worker_init(model_config, input_shape):
    """
    Initializer for each worker in the ProcessPoolExecutor.
    Creates a single, reusable model instance per worker process.
    """
    global worker_model
    # Suppress TensorFlow logs in worker processes
    import os
    import tensorflow as tf
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    # --- CRITICAL FIX ---
    # Each worker process must configure its own GPU memory growth.
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Enable memory growth for each GPU
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print(f"Worker {os.getpid()}: Error setting memory growth: {e}")
    else:
        # CPU-only mode optimization:
        # Limit TensorFlow's internal parallelism to avoid thread oversubscription
        # when using multiple worker processes. This is crucial for performance.
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
        os.environ['TF_NUM_INTEROP_THREADS'] = '1'
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)

    from cnn_model import CNN2048
    worker_model = CNN2048(input_shape=input_shape, config=model_config)


def _evaluate_model_core(model, num_games: int, max_moves_per_game: int, board_size: int = 4, early_stop_moves: int = 10) -> Dict:
    """
    Core evaluation logic for a model. Plays games and calculates fitness metrics.

    This is a private helper function used by both evaluate_fitness and evaluate_model_parallel
    to avoid code duplication.

    Args:
        model: CNN2048 model to evaluate
        num_games: Number of games to play
        max_moves_per_game: Maximum moves allowed per game
        board_size: Size of the game board (default: 4)
        early_stop_moves: Stop game early if score hasn't improved for this many moves

    Returns:
        Dictionary with fitness metrics
    """
    total_score = 0
    total_moves = 0
    max_tile_reached = 2
    games_completed = 0

    for _ in range(num_games):
        game = Game2048(board_size=board_size)
        state = game.reset()
        game_over = False
        moves = 0
        last_score_improvement = 0
        current_score = 0

        while not game_over and moves < max_moves_per_game:
            # Get valid moves
            valid_moves = game.get_valid_moves()
            if not valid_moves:
                break

            # --- Optimized Action Selection ---
            # Convert state and valid moves to tensors for the compiled function
            state_tensor = tf.convert_to_tensor(state.reshape(1, *state.shape), dtype=tf.float32)
            valid_moves_tensor = tf.constant([i in valid_moves for i in range(4)], dtype=tf.bool)

            # Use the optimized choose_action method
            action_tensor = model.choose_action(state_tensor, valid_moves_tensor)
            action = int(action_tensor.numpy())

            # Execute move
            state, reward, game_over, info = game.step(action)
            moves += 1

            # Check for score improvement
            new_score = game.score
            if new_score > current_score:
                current_score = new_score
                last_score_improvement = moves

            # Early stopping: if no score improvement for early_stop_moves consecutive moves
            if moves - last_score_improvement >= early_stop_moves:
                break

        # Collect game statistics
        stats = game.get_game_stats()
        total_score += stats['score']
        total_moves += stats['move_count']
        max_tile_reached = max(max_tile_reached, stats['max_tile'])

        if game_over:
            games_completed += 1

    # Calculate metrics
    avg_score = total_score / num_games
    avg_moves = total_moves / num_games

    # Multi-objective fitness function
    fitness = (
        avg_score * 0.7 +  # Primary: average score
        max_tile_reached * 100 * 0.2 +  # Secondary: max tile reached
        avg_moves * 0.1  # Tertiary: survival (more moves = better)
    )

    return {
        'fitness': fitness,
        'avg_score': avg_score,
        'max_tile': max_tile_reached,
        'avg_moves': avg_moves,
        'games_completed': games_completed,
        'total_games': num_games
    }


def worker_evaluate(weights: List[np.ndarray], eval_config: Dict) -> Dict:
    """
    The target function for worker processes. It uses the globally-scoped,
    pre-initialized model to evaluate a set of weights.

    Args:
        weights: The model weights to evaluate.
        eval_config: Evaluation configuration (games_per_agent, max_moves, etc.)

    Returns:
        Dictionary with fitness metrics
    """
    worker_model.set_weights(weights)
    return _evaluate_model_core(
        model=worker_model,
        num_games=eval_config['games_per_agent'],
        max_moves_per_game=eval_config['max_moves_per_game'],
        board_size=eval_config['board_size'],
        early_stop_moves=eval_config.get('early_stop_moves', 50)
    )


class GeneticTrainer:
    """
    Genetic Algorithm trainer for 2048 CNN models.

    TODO: Implement elitism strategy for preserving best performers
    TODO: Add adaptive mutation rates based on population diversity
    TODO: Implement multi-objective fitness functions
    TODO: Add diversity maintenance mechanisms
    TODO: Implement different selection strategies (roulette wheel, rank-based)
    """

    def __init__(self, config: dict = None):
        """
        Initialize the genetic algorithm trainer.

        Args:
            config: GA configuration dictionary
        """
        self.config = config or GA_CONFIG.copy()
        self.population: List[CNN2048] = []
        self.fitness_scores: List[float] = []
        self.generation = 0
        self.best_fitness_history: List[float] = []
        self.avg_fitness_history: List[float] = []

        # Training statistics
        self.training_stats = {
            'generation': [],
            'best_fitness': [],
            'avg_fitness': [],
            'worst_fitness': [],
            'best_score': [],
            'best_max_tile': [],
            'population_diversity': []
        }

        # Multiprocessing configuration
        multiprocessing_config = self.config.get('multiprocessing', {})
        self.use_multiprocessing = multiprocessing_config.get('enabled', True)
        self.num_workers = multiprocessing_config.get('num_workers')
        if self.num_workers is None:
            self.num_workers = min(mp.cpu_count(), 4)

        self.executor: Optional[ProcessPoolExecutor] = None
        if self.use_multiprocessing and self.num_workers > 0:
            self._initialize_worker_pool()

        print(
            f"Initialized trainer with {self.num_workers} parallel workers (multiprocessing: {self.use_multiprocessing})")

        self._initialize_population()

    def _initialize_worker_pool(self):
        """Initializes the persistent worker pool."""
        if not self.use_multiprocessing or self.num_workers <= 0:
            return

        try:
            mp.set_start_method("spawn", force=True)
            print("Multiprocessing start method set to 'spawn'.")
        except RuntimeError as e:
            print(f"Could not set start method: {e}")

        # Get model config from a temporary model
        # This is needed for the worker initializer
        temp_model = CNN2048(get_model_input_shape())
        initializer_args = (temp_model.config, temp_model.input_shape)

        self.executor = ProcessPoolExecutor(
            max_workers=self.num_workers,
            initializer=worker_init,
            initargs=initializer_args
        )
        print(f"Persistent worker pool with {self.num_workers} workers initialized.")

    def shutdown(self):
        """Shutdown the worker pool."""
        if self.executor:
            print("Shutting down worker pool...")
            self.executor.shutdown()
            self.executor = None

    def _initialize_population(self):
        """Initialize the population with random models."""
        input_shape = get_model_input_shape()

        print(f"Initializing population of {self.config['population_size']} models...")

        for i in range(self.config['population_size']):
            model = CNN2048(input_shape)
            self.population.append(model)

        print("Population initialized successfully!")

    def evaluate_fitness(self, model: CNN2048, num_games: int = None) -> Dict:
        """
        Evaluate fitness of a single model by playing games.

        Args:
            model: CNN model to evaluate
            num_games: Number of games to play (defaults to config)

        Returns:
            Dictionary with fitness metrics
        """
        num_games = num_games or self.config['games_per_agent']

        # Use core evaluation logic
        return _evaluate_model_core(
            model=model,
            num_games=num_games,
            max_moves_per_game=self.config['max_moves_per_game'],
            board_size=GAME_CONFIG['board_size'],
            early_stop_moves=self.config.get('early_stop_moves', 50)
        )

    def evaluate_population(self) -> List[Dict]:
        """
        Evaluate fitness for entire population.

        Returns:
            List of fitness dictionaries for each model
        """
        if self.use_multiprocessing and self.num_workers > 1 and self.executor:
            results = self.evaluate_population_parallel()
        else:
            results = self.evaluate_population_sequential()

        # Extract fitness scores
        self.fitness_scores = [result['fitness'] for result in results]

        # Update training statistics
        self._update_training_stats(results)

        return results

    def evaluate_population_sequential(self) -> List[Dict]:
        """
        Evaluate fitness for entire population sequentially.

        Returns:
            List of fitness dictionaries for each model
        """
        print(f"Evaluating generation {self.generation} sequentially...")

        fitness_results = []
        for model in tqdm(self.population, desc=f"Evaluating Generation {self.generation} (Sequential)"):
            result = self.evaluate_fitness(model)
            fitness_results.append(result)

        print(f"Generation {self.generation} evaluation complete!")

        return fitness_results

    def evaluate_population_parallel(self) -> List[Dict]:
        """
        Evaluate fitness for entire population using multiprocessing.

        Returns:
            List of fitness dictionaries for each model
        """
        print(
            f"Evaluating generation {self.generation} with {self.num_workers} parallel workers...")

        try:
            # Evaluation configuration
            eval_config = {
                'games_per_agent': self.config['games_per_agent'],
                'max_moves_per_game': self.config['max_moves_per_game'],
                'board_size': GAME_CONFIG['board_size'],
                'early_stop_moves': self.config.get('early_stop_moves', 50)
            }

            # Submit all evaluation tasks
            future_to_index = {
                self.executor.submit(worker_evaluate, model.get_weights(), eval_config): i
                for i, model in enumerate(self.population)
            }

            # Collect results as they complete
            results = [None] * len(self.population)
            with tqdm(total=len(self.population), desc=f"Evaluating Generation {self.generation} (Parallel)") as pbar:
                # A flag to ensure the initialization message is printed only once
                workers_initialized_message_sent = False
                for future in as_completed(future_to_index):
                    if not workers_initialized_message_sent:
                        pbar.write("All worker processes initialized and starting evaluation.")
                        workers_initialized_message_sent = True

                    index = future_to_index[future]
                    try:
                        result = future.result()
                        results[index] = result
                    except Exception as e:
                        pbar.write(f"Error evaluating model {index}: {e}. This may be due to memory constraints.")
                        pbar.write("Consider reducing 'num_workers' in your configuration if this persists.")
                        # Fallback to sequential evaluation for this model
                        pbar.write(f"Falling back to sequential evaluation for model {index}...")
                        results[index] = self.evaluate_fitness(self.population[index])
                    finally:
                        pbar.update(1)

            print(f"Generation {self.generation} parallel evaluation complete!")
            return results

        except Exception as e:
            print(f"\nMultiprocessing failed: {e}")
            if self.config.get('multiprocessing', {}).get('fallback_to_sequential', True):
                print("Falling back to sequential evaluation...")
                return self.evaluate_population_sequential()
            else:
                raise

    def _update_training_stats(self, fitness_results: List[Dict]):
        """Update training statistics."""
        fitness_scores = [r['fitness'] for r in fitness_results]
        scores = [r['avg_score'] for r in fitness_results]
        max_tiles = [r['max_tile'] for r in fitness_results]

        self.training_stats['generation'].append(self.generation)
        self.training_stats['best_fitness'].append(max(fitness_scores))
        self.training_stats['avg_fitness'].append(np.mean(fitness_scores))
        self.training_stats['worst_fitness'].append(min(fitness_scores))
        self.training_stats['best_score'].append(max(scores))
        self.training_stats['best_max_tile'].append(max(max_tiles))

        # Calculate population diversity (standard deviation of fitness)
        self.training_stats['population_diversity'].append(np.std(fitness_scores))

    def tournament_selection(self, tournament_size: int = None) -> CNN2048:
        """
        Select parent using tournament selection.

        Args:
            tournament_size: Size of tournament (defaults to config)

        Returns:
            Selected parent model
        """
        tournament_size = tournament_size or self.config['tournament_size']

        # Randomly select tournament participants
        tournament_indices = random.sample(
            range(len(self.population)),
            min(tournament_size, len(self.population))
        )

        # Find winner (highest fitness)
        winner_idx = max(tournament_indices, key=lambda i: self.fitness_scores[i])

        return self.population[winner_idx]

    def create_offspring(self, parent1: CNN2048, parent2: CNN2048) -> CNN2048:
        """
        Create offspring from two parents using crossover and mutation.

        Args:
            parent1: First parent model
            parent2: Second parent model

        Returns:
            New offspring model
        """
        # Create offspring as clone of parent1
        offspring = parent1.clone()

        # Perform crossover
        if random.random() < self.config['crossover_rate']:
            offspring.crossover_weights(parent2, 0.5)

        # Perform mutation
        offspring.mutate_weights(
            self.config['mutation_rate'],
            self.config['mutation_strength']
        )

        return offspring

    def evolve_generation(self):
        """Evolve the population to the next generation."""
        if not self.fitness_scores:
            raise ValueError("Population must be evaluated before evolution!")

        print(f"Evolving generation {self.generation}...")

        # Sort population by fitness (descending)
        sorted_indices = sorted(
            range(len(self.population)),
            key=lambda i: self.fitness_scores[i],
            reverse=True
        )

        # Create new population
        new_population = []

        # Elitism: preserve best individuals
        elite_size = self.config.get('elite_size', 0)
        for i in range(elite_size):
            if i < len(sorted_indices):
                elite_model = self.population[sorted_indices[i]].clone()
                new_population.append(elite_model)

        # Generate offspring to fill remaining population
        while len(new_population) < self.config['population_size']:
            # Select parents
            parent1 = self.tournament_selection()
            parent2 = self.tournament_selection()

            # Create offspring
            offspring = self.create_offspring(parent1, parent2)
            new_population.append(offspring)

        # Update population
        self.population = new_population
        self.fitness_scores = []
        self.generation += 1

    def get_best_model(self) -> Tuple[CNN2048, Dict]:
        """
        Get the best performing model and its metrics.

        Returns:
            Tuple of (best_model, fitness_metrics)
        """
        if not self.fitness_scores:
            raise ValueError("Population must be evaluated first!")

        best_idx = np.argmax(self.fitness_scores)
        return self.population[best_idx], self.evaluate_fitness(self.population[best_idx], 10)

    def print_generation_summary(self):
        """Print summary of current generation."""
        if not self.fitness_scores:
            print("No evaluation data available.")
            return

        best_idx = np.argmax(self.fitness_scores)
        worst_idx = np.argmin(self.fitness_scores)

        print(f"\n=== Generation {self.generation} Summary ===")
        print(f"Best Fitness: {self.fitness_scores[best_idx]:.2f}")
        print(f"Worst Fitness: {self.fitness_scores[worst_idx]:.2f}")
        print(f"Average Fitness: {np.mean(self.fitness_scores):.2f}")
        print(f"Fitness Std Dev: {np.std(self.fitness_scores):.2f}")

        # Get best model details
        best_model = self.population[best_idx]
        best_result = self.evaluate_fitness(best_model, 5)
        print(f"Best Model - Score: {best_result['avg_score']:.1f}, "
              f"Max Tile: {best_result['max_tile']}, "
              f"Moves: {best_result['avg_moves']:.1f}")
        print("=" * 40)

    def train(self, num_generations: int = None) -> Dict:
        """
        Train the population for specified number of generations.

        Args:
            num_generations: Number of generations to train (defaults to config)

        Returns:
            Training results dictionary
        """
        num_generations = num_generations or self.config['generations']

        print(f"Starting training for {num_generations} generations...")
        print(f"Population size: {self.config['population_size']}")
        print(f"Games per agent: {self.config['games_per_agent']}")

        # Initial evaluation
        self.evaluate_population()
        self.print_generation_summary()

        # Training loop
        for gen in range(num_generations):
            # Evolve to next generation
            self.evolve_generation()

            # Evaluate new generation
            self.evaluate_population()

            # Print progress
            if (gen + 1) % self.config.get('log_interval', 5) == 0:
                self.print_generation_summary()

        print("\nTraining completed!")

        # Final summary
        best_model, best_metrics = self.get_best_model()
        print(f"\nFinal Best Model:")
        print(f"  Fitness: {best_metrics['fitness']:.2f}")
        print(f"  Average Score: {best_metrics['avg_score']:.1f}")
        print(f"  Max Tile: {best_metrics['max_tile']}")
        print(f"  Average Moves: {best_metrics['avg_moves']:.1f}")

        return {
            'best_model': best_model,
            'best_metrics': best_metrics,
            'training_stats': self.training_stats,
            'generation': self.generation
        }


def test_genetic_algorithm():
    """Test function for genetic algorithm."""
    print("Testing Genetic Algorithm...")

    # Create trainer with small population for testing
    test_config = GA_CONFIG.copy()
    test_config['population_size'] = 5
    test_config['generations'] = 2
    test_config['games_per_agent'] = 2

    trainer = GeneticTrainer(test_config)

    # Run short training
    results = trainer.train(2)

    trainer.shutdown()

    print("Genetic Algorithm test completed!")
    print(f"Best fitness: {results['best_metrics']['fitness']:.2f}")


if __name__ == "__main__":
    test_genetic_algorithm()