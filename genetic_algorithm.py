"""
Genetic Algorithm for training 2048 CNN models
Implements population management, selection, crossover, and mutation operations.
"""

import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from cnn_model import CNN2048
from config import GA_CONFIG, GAME_CONFIG, get_model_input_shape, get_fitness_function, init_worker_config
from game2048 import Game2048


def _evaluate_model_core(model, num_games: int, max_moves_per_game: int, board_size: int = 4, early_stop_moves: int = 10) -> Dict:
    """
    Core evaluation logic for a model. Plays games and returns the raw game metrics.

    Fitness is NOT computed here. This function also runs inside worker processes,
    and the fitness function is applied once, in the main process, by
    GeneticTrainer._with_fitness, so every evaluation path uses the same function.

    This is a private helper function used by both evaluate_fitness and evaluate_model_parallel
    to avoid code duplication.

    Args:
        model: CNN2048 model to evaluate
        num_games: Number of games to play
        max_moves_per_game: Maximum moves allowed per game
        board_size: Size of the game board (default: 4)
        early_stop_moves: Stop game early if score hasn't improved for this many moves

    Returns:
        Dictionary with avg_score, max_tile, avg_moves, games_completed, total_games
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
                # print(f"Early stopped after {moves} moves") # This can be noisy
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

    return {
        'avg_score': avg_score,
        'max_tile': max_tile_reached,
        'avg_moves': avg_moves,
        'games_completed': games_completed,
        'total_games': num_games
    }


def evaluate_model_parallel(model_data: Dict, eval_config: Dict) -> Dict:
    """
    Evaluate a single model in a separate process for parallel processing.

    Args:
        model_data: Dictionary containing model weights and configuration
        eval_config: Evaluation configuration (games_per_agent, max_moves, etc.)

    Returns:
        Dictionary with raw game metrics (the caller adds fitness)
    """
    # Import inside function to avoid pickling issues
    from cnn_model import CNN2048

    # Reproducible runs: each (generation, model) task gets its own fixed seed,
    # so results do not depend on which worker happens to pick up which task.
    if eval_config.get('seed') is not None:
        from tensorflow import keras
        keras.utils.set_random_seed(eval_config['seed'])

    # Recreate model from weights
    model = CNN2048(
        input_shape=model_data['input_shape'],
        config=model_data['model_config']
    )
    model.set_weights(model_data['weights'])

    # Use core evaluation logic
    return _evaluate_model_core(
        model=model,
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

    def __init__(self, config: dict = None, config_files: dict = None):
        """
        Initialize the genetic algorithm trainer.

        Args:
            config: GA configuration dictionary
            config_files: Config files chosen on the command line, e.g.
                {'fitness': 'custom.py'}. Worker processes load them again.
        """
        self.config = config or GA_CONFIG.copy()
        self.config_files = dict(config_files or {})
        self.population: List[CNN2048] = []
        self.fitness_scores: List[float] = []
        self.generation = 1
        self.best_fitness_history: List[float] = []
        self.avg_fitness_history: List[float] = []
        self.fitness_func = get_fitness_function()
        self.seed = self.config.get('seed')  # None = not reproducible
        self.last_results: List[Dict] = []  # metrics of the latest evaluation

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

        # --- GPU / Multiprocessing Configuration ---
        self.use_gpu = bool(tf.config.list_physical_devices('GPU'))
        if self.use_gpu:
            print("GPU detected. Using batched evaluation for performance.")
            self.use_multiprocessing = False
        else:
            print("No GPU detected. Falling back to multiprocessing for evaluation.")
            multiprocessing_config = self.config.get('multiprocessing', {})
            self.use_multiprocessing = multiprocessing_config.get('enabled', True)
            self.num_workers = multiprocessing_config.get('num_workers')
            if self.num_workers is None:
                self.num_workers = min(mp.cpu_count(), 8)
            print(f"Initialized trainer with {self.num_workers} parallel workers (multiprocessing: {self.use_multiprocessing})")


        self._initialize_population()

    def _initialize_population(self):
        """Initialize the population with random models."""
        input_shape = get_model_input_shape()

        print(f"Initializing population of {self.config['population_size']} models...")

        for i in range(self.config['population_size']):
            model = CNN2048(input_shape)
            self.population.append(model)

        print("Population initialized successfully!")

    def _with_fitness(self, metrics: Dict) -> Dict:
        """Add the fitness value to a metrics dict, using the configured fitness function."""
        fitness_data = {key: metrics[key] for key in
                        ('avg_score', 'max_tile', 'avg_moves', 'games_completed', 'total_games')}
        return {'fitness': float(self.fitness_func(fitness_data)), **metrics}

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
        metrics = _evaluate_model_core(
            model=model,
            num_games=num_games,
            max_moves_per_game=self.config['max_moves_per_game'],
            board_size=GAME_CONFIG['board_size'],
            early_stop_moves=self.config.get('early_stop_moves', 50)
        )
        return self._with_fitness(metrics)

    def evaluate_population(self) -> List[Dict]:
        """
        Evaluate fitness for entire population.
        Chooses the evaluation strategy based on hardware (GPU vs CPU) and settings.
        """
        if self.use_gpu:
            results = self.evaluate_population_batched()
        elif self.use_multiprocessing and self.num_workers > 1:
            results = self.evaluate_population_parallel()
        else:
            results = self.evaluate_population_sequential()

        # Extract fitness scores
        self.fitness_scores = [result['fitness'] for result in results]
        self.last_results = results

        # Update training statistics
        self._update_training_stats(results)

        return results

    def evaluate_population_sequential(self) -> List[Dict]:
        """
        Evaluate fitness for entire population sequentially.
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
        """
        print(f"Evaluating generation {self.generation} with {self.num_workers} parallel workers...")

        try:
            # Prepare model data for parallel processing
            model_data_list = []
            for model in self.population:
                model_data = {
                    'weights': model.get_weights(),
                    'input_shape': model.input_shape,
                    'model_config': model.config
                }
                model_data_list.append(model_data)

            # Evaluation configuration
            eval_config = {
                'games_per_agent': self.config['games_per_agent'],
                'max_moves_per_game': self.config['max_moves_per_game'],
                'board_size': GAME_CONFIG['board_size'],
                'early_stop_moves': self.config.get('early_stop_moves', 50)
            }

            def task_config(index):
                if self.seed is None:
                    return eval_config
                # Fixed seed per (run seed, generation, model index)
                seed = (self.seed * 1_000_003 + self.generation * 10_007 + index) % (2 ** 31)
                return {**eval_config, 'seed': seed}

            # Parallel evaluation
            results = [None] * len(self.population)
            # Each worker is a fresh interpreter ('spawn'): replay the chosen config
            # files there, or it would silently use the default configs.
            worker_overrides = {'game': dict(GAME_CONFIG), 'ga': dict(self.config)}
            with ProcessPoolExecutor(max_workers=self.num_workers,
                                     initializer=init_worker_config,
                                     initargs=(self.config_files, worker_overrides)) as executor:
                future_to_index = {
                    executor.submit(evaluate_model_parallel, model_data, task_config(i)):
                    i for i, model_data in enumerate(model_data_list)
                }

                with tqdm(total=len(self.population), desc=f"Evaluating Generation {self.generation} (Parallel)") as pbar:
                    for future in as_completed(future_to_index):
                        index = future_to_index[future]
                        try:
                            results[index] = self._with_fitness(future.result())
                        except Exception as e:
                            pbar.write(f"Error evaluating model {index}: {e}")
                            # Fallback for safety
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

    def evaluate_population_batched(self) -> List[Dict]:
        """
        Evaluate fitness for the entire population using batched inference.
        This method is much more efficient on GPU than process-based parallelism.

        Returns:
            List of fitness dictionaries for each model.
        """
        print(f"Evaluating generation {self.generation} with batched inference...")

        population_size = len(self.population)
        games_per_agent = self.config['games_per_agent']
        num_total_games = population_size * games_per_agent
        board_size = GAME_CONFIG['board_size']
        max_moves_per_game = self.config['max_moves_per_game']
        early_stop_moves = self.config.get('early_stop_moves', 50)

        # Create game instances
        games = [Game2048(board_size=board_size) for _ in range(num_total_games)]
        for game in games:
            game.reset()

        # Map each game to a model index
        game_to_model_idx = [i for i in range(population_size) for _ in range(games_per_agent)]

        # Game-specific tracking
        active_game_indices = list(range(num_total_games))
        game_moves = [0] * num_total_games
        last_score_improvement = [0] * num_total_games
        current_scores = [0] * num_total_games

        # Final results storage
        final_results = [None] * population_size
        game_stats = [None] * num_total_games

        with tqdm(total=num_total_games, desc=f"Evaluating Generation {self.generation} (Batched)") as pbar:
            while active_game_indices:
                # --- Collect states and valid moves from active games ---
                batch_states = []
                batch_valid_moves = []
                # This maps the index within the batch to the original game index
                batch_to_game_idx = []

                next_active_game_indices = []
                for game_idx in active_game_indices:
                    game = games[game_idx]
                    moves = game_moves[game_idx]

                    # Check for termination conditions
                    if game.game_over or moves >= max_moves_per_game or (moves - last_score_improvement[game_idx] >= early_stop_moves):
                        game_stats[game_idx] = game.get_game_stats()
                        pbar.update(1)
                        continue

                    valid_moves = game.get_valid_moves()
                    if not valid_moves:
                        game_stats[game_idx] = game.get_game_stats()
                        pbar.update(1)
                        continue

                    # Add to batch for prediction
                    batch_states.append(game.get_state())
                    batch_valid_moves.append([i in valid_moves for i in range(4)])
                    batch_to_game_idx.append(game_idx)
                    next_active_game_indices.append(game_idx)

                active_game_indices = next_active_game_indices
                if not active_game_indices:
                    break

                # --- Group states by model for batched prediction ---
                model_to_batch_indices: Dict[int, List[int]] = {i: [] for i in range(population_size)}
                for i, game_idx in enumerate(batch_to_game_idx):
                    model_idx = game_to_model_idx[game_idx]
                    model_to_batch_indices[model_idx].append(i)

                # --- Perform batched predictions ---
                batch_actions = [0] * len(batch_states)
                for model_idx, indices in model_to_batch_indices.items():
                    if not indices:
                        continue

                    model = self.population[model_idx]

                    # Prepare tensors for this model's batch
                    states_tensor = tf.convert_to_tensor(np.array([batch_states[i] for i in indices]), dtype=tf.float32)
                    valid_moves_tensor = tf.constant([batch_valid_moves[i] for i in indices], dtype=tf.bool)

                    # Get actions for the batch
                    chosen_actions = model.choose_action_batch(states_tensor, valid_moves_tensor).numpy()

                    # Store actions back in the correct batch order
                    for i, action in zip(indices, chosen_actions):
                        batch_actions[i] = action

                # --- Apply actions to games ---
                for i, game_idx in enumerate(batch_to_game_idx):
                    action = batch_actions[i]
                    game = games[game_idx]
                    game.step(action)
                    game_moves[game_idx] += 1

                    # Update score improvement tracking
                    new_score = game.score
                    if new_score > current_scores[game_idx]:
                        current_scores[game_idx] = new_score
                        last_score_improvement[game_idx] = game_moves[game_idx]

        # --- Aggregate results ---
        for model_idx in range(population_size):
            model_game_indices = [i for i, m_idx in enumerate(game_to_model_idx) if m_idx == model_idx]

            total_score = sum(game_stats[i]['score'] for i in model_game_indices)
            total_moves = sum(game_stats[i]['move_count'] for i in model_game_indices)
            max_tile = max(game_stats[i]['max_tile'] for i in model_game_indices)
            # Same meaning as the CPU paths: games that ended because no move was left
            games_completed = sum(1 for i in model_game_indices if game_stats[i]['game_over'])

            final_results[model_idx] = self._with_fitness({
                'avg_score': total_score / games_per_agent,
                'max_tile': max_tile,
                'avg_moves': total_moves / games_per_agent,
                'games_completed': games_completed,
                'total_games': games_per_agent
            })

        print(f"Generation {self.generation} batched evaluation complete!")
        return final_results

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

        # Per-generation history; train.py's early stopping reads best_fitness_history
        self.best_fitness_history.append(max(fitness_scores))
        self.avg_fitness_history.append(float(np.mean(fitness_scores)))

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

        # Best model details: the same games that produced its fitness above
        # (replaying extra games here cost time and printed different numbers)
        best_result = self.last_results[best_idx]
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

    print("Genetic Algorithm test completed!")
    print(f"Best fitness: {results['best_metrics']['fitness']:.2f}")


if __name__ == "__main__":
    test_genetic_algorithm()
