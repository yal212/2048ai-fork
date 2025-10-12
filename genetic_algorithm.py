"""
Genetic Algorithm for training 2048 CNN models
Implements population management, selection, crossover, and mutation operations.
"""

import numpy as np
import random
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple, Dict, Optional
from cnn_model import CNN2048
from game2048 import Game2048
from config import GA_CONFIG, GAME_CONFIG, get_model_input_shape


def evaluate_model_parallel(model_data: Dict, eval_config: Dict) -> Dict:
    """
    Evaluate a single model in a separate process for parallel processing.

    Args:
        model_data: Dictionary containing model weights and configuration
        eval_config: Evaluation configuration (games_per_agent, max_moves, etc.)

    Returns:
        Dictionary with fitness metrics
    """
    # Import inside function to avoid pickling issues
    from cnn_model import CNN2048
    from game2048 import Game2048

    # Recreate model from weights
    model = CNN2048(
        input_shape=model_data['input_shape'],
        config=model_data['model_config']
    )
    model.set_weights(model_data['weights'])

    # Evaluate fitness
    total_score = 0
    total_moves = 0
    max_tile_reached = 2
    games_completed = 0

    for _ in range(eval_config['games_per_agent']):
        game = Game2048(board_size=eval_config['board_size'])
        state = game.reset()
        game_over = False
        moves = 0

        while not game_over and moves < eval_config['max_moves_per_game']:
            # Get valid moves
            valid_moves = game.get_valid_moves()
            if not valid_moves:
                break

            # Get model prediction
            action_probs = model.predict(state)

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
            moves += 1

        # Collect game statistics
        stats = game.get_game_stats()
        total_score += stats['score']
        total_moves += stats['move_count']
        max_tile_reached = max(max_tile_reached, stats['max_tile'])

        if game_over:
            games_completed += 1

    # Calculate metrics
    avg_score = total_score / eval_config['games_per_agent']
    avg_moves = total_moves / eval_config['games_per_agent']

    # Calculate fitness using same formula as original
    fitness = (avg_score * 0.7 + max_tile_reached *
               100 * 0.2 + avg_moves * 0.1)

    return {
        'fitness': fitness,
        'avg_score': avg_score,
        'max_tile': max_tile_reached,
        'avg_moves': avg_moves,
        'games_completed': games_completed,
        'total_games': eval_config['games_per_agent']
    }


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
            self.num_workers = min(mp.cpu_count(), 8)

        print(
            f"Initialized trainer with {self.num_workers} parallel workers (multiprocessing: {self.use_multiprocessing})")

        self._initialize_population()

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
        games = [Game2048() for _ in range(num_games)]

        total_score = 0
        total_moves = 0
        max_tile_reached = 2
        games_completed = 0

        for game in games:
            state = game.reset()
            game_over = False
            moves = 0

            while not game_over and moves < self.config['max_moves_per_game']:
                # Get valid moves
                valid_moves = game.get_valid_moves()
                if not valid_moves:
                    break

                # Get model prediction
                action_probs = model.predict(state)

                # Choose action (filter to valid moves if needed)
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
                moves += 1

            # Collect game statistics
            stats = game.get_game_stats()
            total_score += stats['score']
            total_moves += stats['move_count']
            max_tile_reached = max(max_tile_reached, stats['max_tile'])

            if game_over:
                games_completed += 1

        # Calculate fitness metrics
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

    def evaluate_population(self) -> List[Dict]:
        """
        Evaluate fitness for entire population.

        Returns:
            List of fitness dictionaries for each model
        """
        if self.use_multiprocessing and self.num_workers > 1:
            return self.evaluate_population_parallel()
        else:
            return self.evaluate_population_sequential()

    def evaluate_population_sequential(self) -> List[Dict]:
        """
        Evaluate fitness for entire population sequentially.

        Returns:
            List of fitness dictionaries for each model
        """
        print(f"Evaluating generation {self.generation} sequentially...")

        fitness_results = []
        for i, model in enumerate(self.population):
            print(f"  Evaluating model {i+1}/{len(self.population)}", end='\r')
            result = self.evaluate_fitness(model)
            fitness_results.append(result)

        print(f"\nGeneration {self.generation} evaluation complete!")

        # Extract fitness scores
        self.fitness_scores = [result['fitness'] for result in fitness_results]

        # Update training statistics
        self._update_training_stats(fitness_results)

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
            # Prepare model data for parallel processing
            model_data_list = []
            for model in self.population:
                model_data = {
                    'weights': model.get_weights(),
                    'input_shape': model.input_shape,
                    'model_config': {
                        'conv_layers': model.config['conv_layers'],
                        'dense_layers': model.config['dense_layers'],
                        'dropout_rate': model.config['dropout_rate'],
                        'output_activation': model.config['output_activation']
                    }
                }
                model_data_list.append(model_data)

            # Evaluation configuration
            eval_config = {
                'games_per_agent': self.config['games_per_agent'],
                'max_moves_per_game': self.config['max_moves_per_game'],
                'board_size': GAME_CONFIG['board_size']
            }

            # Parallel evaluation
            fitness_results = []

            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                # Submit all evaluation tasks
                future_to_index = {
                    executor.submit(evaluate_model_parallel, model_data, eval_config): i
                    for i, model_data in enumerate(model_data_list)
                }

                # Collect results as they complete
                results = [None] * len(self.population)
                completed = 0
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    try:
                        result = future.result()
                        results[index] = result
                        completed += 1
                        print(
                            f"  Completed {completed}/{len(self.population)} evaluations", end='\r')
                    except Exception as e:
                        print(f"\nError evaluating model {index}: {e}")
                        # Fallback to sequential evaluation for this model
                        results[index] = self.evaluate_fitness(
                            self.population[index])
                        completed += 1
                        print(
                            f"  Fallback evaluation completed {completed}/{len(self.population)}", end='\r')

            # Extract fitness scores
            self.fitness_scores = [result['fitness'] for result in results]

            # Update training statistics
            self._update_training_stats(results)

            print(
                f"\nGeneration {self.generation} parallel evaluation complete!")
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

    print("Genetic Algorithm test completed!")
    print(f"Best fitness: {results['best_metrics']['fitness']:.2f}")


if __name__ == "__main__":
    test_genetic_algorithm()
