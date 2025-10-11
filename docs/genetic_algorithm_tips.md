# Genetic Algorithm Implementation Tips

## Overview
The `genetic_algorithm.py` file contains the genetic algorithm implementation for training the 2048 AI. This guide provides detailed explanations and implementation hints for all TODO items.

## TODO: Implement elitism strategy for preserving best performers

### What it means:
Elitism ensures that the best individuals from each generation are preserved and passed to the next generation without modification.

### Why it's important:
- Prevents loss of good solutions
- Guarantees monotonic improvement
- Speeds up convergence
- Maintains diversity of good solutions

### How to implement:

#### Method 1: Basic elitism implementation
```python
class ElitistGeneticTrainer(GeneticTrainer):
    """Genetic trainer with elitism strategy."""

    def __init__(self, config=None):
        super().__init__(config)
        self.elite_size = self.config.get('elite_size', 3)
        self.elite_individuals = []

    def evolve_generation_with_elitism(self):
        """Evolve generation while preserving elite individuals."""
        if not self.fitness_scores:
            raise ValueError("Population must be evaluated before evolution!")

        print(f"Evolving generation {self.generation} with elitism...")

        # Sort population by fitness (descending)
        sorted_indices = sorted(
            range(len(self.population)),
            key=lambda i: self.fitness_scores[i],
            reverse=True
        )

        # Select elite individuals
        self.elite_individuals = []
        for i in range(self.elite_size):
            elite_idx = sorted_indices[i]
            elite_model = self.population[elite_idx].clone()
            self.elite_individuals.append(elite_model)

        # Create new population starting with elite
        new_population = self.elite_individuals.copy()

        # Generate remaining individuals through crossover and mutation
        while len(new_population) < self.config['population_size']:
            # Select parents (excluding elite to maintain diversity)
            parent1 = self.tournament_selection_exclude_elite()
            parent2 = self.tournament_selection_exclude_elite()

            # Create offspring
            offspring = self.create_offspring(parent1, parent2)
            new_population.append(offspring)

        # Update population
        self.population = new_population
        self.fitness_scores = []
        self.generation += 1

        # Track elite performance
        self._track_elite_performance()

    def tournament_selection_exclude_elite(self):
        """Tournament selection excluding elite individuals."""
        tournament_size = self.config.get('tournament_size', 5)

        # Get non-elite individuals
        non_elite_indices = []
        for i, model in enumerate(self.population):
            is_elite = any(
                np.array_equal(model.get_weights(), elite.get_weights())
                for elite in self.elite_individuals
            )
            if not is_elite:
                non_elite_indices.append(i)

        # If all individuals are elite, use regular tournament selection
        if not non_elite_indices:
            return self.tournament_selection()

        # Tournament selection from non-elite
        tournament_indices = random.sample(
            non_elite_indices,
            min(tournament_size, len(non_elite_indices))
        )

        winner_idx = max(tournament_indices, key=lambda i: self.fitness_scores[i])
        return self.population[winner_idx]

    def _track_elite_performance(self):
        """Track performance of elite individuals over generations."""
        if not hasattr(self, 'elite_history'):
            self.elite_history = []

        elite_fitness = [self.fitness_scores[i] for i in range(self.elite_size)]
        self.elite_history.append({
            'generation': self.generation,
            'elite_fitness': elite_fitness,
            'best_fitness': max(elite_fitness),
            'avg_elite_fitness': np.mean(elite_fitness)
        })
```

#### Method 2: Adaptive elitism
```python
class AdaptiveElitistTrainer(ElitistGeneticTrainer):
    """Trainer with adaptive elitism based on population diversity."""

    def __init__(self, config=None):
        super().__init__(config)
        self.diversity_threshold = 0.1  # Threshold for low diversity
        self.min_elite_size = 1
        self.max_elite_size = 5

    def calculate_population_diversity(self):
        """Calculate population diversity based on fitness variance."""
        if len(self.fitness_scores) < 2:
            return 1.0

        fitness_variance = np.var(self.fitness_scores)
        fitness_mean = np.mean(self.fitness_scores)

        # Coefficient of variation
        if fitness_mean > 0:
            diversity = np.sqrt(fitness_variance) / fitness_mean
        else:
            diversity = 1.0

        return min(diversity, 1.0)

    def evolve_generation_adaptive_elitism(self):
        """Evolve with adaptive elitism based on diversity."""
        # Calculate population diversity
        diversity = self.calculate_population_diversity()

        # Adjust elite size based on diversity
        if diversity < self.diversity_threshold:
            # Low diversity: increase elite size to preserve more solutions
            self.elite_size = min(self.max_elite_size, self.elite_size + 1)
        else:
            # High diversity: decrease elite size to allow more exploration
            self.elite_size = max(self.min_elite_size, self.elite_size - 1)

        print(f"Diversity: {diversity:.3f}, Elite size: {self.elite_size}")

        # Use standard elitism evolution
        self.evolve_generation_with_elitism()
```

## TODO: Add adaptive mutation rates

### What it means:
Dynamically adjust mutation rates based on population performance, diversity, or other factors.

### Why it's important:
- Prevents premature convergence
- Maintains exploration vs exploitation balance
- Adapts to different phases of evolution
- Improves overall performance

### How to implement:

#### Method 1: Fitness-based adaptive mutation
```python
class AdaptiveMutationTrainer(GeneticTrainer):
    """Trainer with adaptive mutation rates."""

    def __init__(self, config=None):
        super().__init__(config)
        self.base_mutation_rate = self.config.get('mutation_rate', 0.1)
        self.min_mutation_rate = 0.01
        self.max_mutation_rate = 0.5
        self.mutation_history = []

    def calculate_adaptive_mutation_rate(self):
        """Calculate mutation rate based on population fitness."""
        if len(self.fitness_scores) < 2:
            return self.base_mutation_rate

        # Calculate fitness improvement over recent generations
        if len(self.best_fitness_history) >= 5:
            recent_improvement = (
                self.best_fitness_history[-1] - self.best_fitness_history[-5]
            )
        else:
            recent_improvement = 0

        # Calculate population diversity
        fitness_std = np.std(self.fitness_scores)
        fitness_mean = np.mean(self.fitness_scores)
        diversity = fitness_std / max(fitness_mean, 1e-8)

        # Adjust mutation rate based on improvement and diversity
        if recent_improvement < 10:  # Low improvement
            mutation_rate = self.base_mutation_rate * 1.5  # Increase exploration
        elif recent_improvement > 50:  # High improvement
            mutation_rate = self.base_mutation_rate * 0.7  # Decrease exploration
        else:
            mutation_rate = self.base_mutation_rate

        # Adjust based on diversity
        if diversity < 0.1:  # Low diversity
            mutation_rate *= 1.3  # Increase mutation
        elif diversity > 0.3:  # High diversity
            mutation_rate *= 0.8  # Decrease mutation

        # Clamp to valid range
        mutation_rate = np.clip(mutation_rate, self.min_mutation_rate, self.max_mutation_rate)

        return mutation_rate

    def create_offspring_adaptive_mutation(self, parent1, parent2):
        """Create offspring with adaptive mutation."""
        # Create offspring as clone of parent1
        offspring = parent1.clone()

        # Perform crossover
        if random.random() < self.config['crossover_rate']:
            offspring.crossover_weights(parent2, 0.5)

        # Calculate adaptive mutation rate
        mutation_rate = self.calculate_adaptive_mutation_rate()

        # Perform mutation with adaptive rate
        offspring.mutate_weights(
            mutation_rate,
            self.config['mutation_strength']
        )

        # Store mutation rate for analysis
        self.mutation_history.append({
            'generation': self.generation,
            'mutation_rate': mutation_rate,
            'fitness_std': np.std(self.fitness_scores) if self.fitness_scores else 0
        })

        return offspring
```

#### Method 2: Generation-based adaptive mutation
```python
class GenerationAdaptiveTrainer(AdaptiveMutationTrainer):
    """Trainer with generation-based adaptive mutation."""

    def __init__(self, config=None):
        super().__init__(config)
        self.exploration_phase_generations = 20  # Initial exploration phase
        self.exploitation_phase_generations = 30  # Final exploitation phase

    def calculate_generation_based_mutation_rate(self):
        """Calculate mutation rate based on generation number."""
        total_generations = self.config.get('generations', 100)
        current_gen = self.generation

        if current_gen < self.exploration_phase_generations:
            # Exploration phase: high mutation rate
            progress = current_gen / self.exploration_phase_generations
            mutation_rate = self.max_mutation_rate * (1 - progress * 0.5)

        elif current_gen < total_generations - self.exploitation_phase_generations:
            # Balanced phase: moderate mutation rate
            mutation_rate = self.base_mutation_rate

        else:
            # Exploitation phase: low mutation rate
            remaining_gens = total_generations - current_gen
            progress = remaining_gens / self.exploitation_phase_generations
            mutation_rate = self.base_mutation_rate * progress

        return np.clip(mutation_rate, self.min_mutation_rate, self.max_mutation_rate)
```

## TODO: Implement multi-objective fitness

### What it means:
Optimize multiple objectives simultaneously (e.g., score, efficiency, tile combinations).

### Why it's important:
- Balances different aspects of good play
- Prevents over-optimization of single metric
- Creates more robust solutions
- Mimics real-world optimization problems

### How to implement:

#### Method 1: Weighted sum approach
```python
class MultiObjectiveTrainer(GeneticTrainer):
    """Trainer with multi-objective fitness function."""

    def __init__(self, config=None):
        super().__init__(config)
        self.objective_weights = {
            'score': 0.5,
            'efficiency': 0.2,
            'max_tile': 0.2,
            'consistency': 0.1
        }

    def calculate_multi_objective_fitness(self, game_results):
        """Calculate fitness considering multiple objectives."""
        # Extract individual objectives
        score_fitness = game_results['avg_score']
        efficiency_fitness = game_results['avg_moves'] / max(game_results['avg_score'], 1)
        max_tile_fitness = game_results['max_tile'] * 100
        consistency_fitness = 1.0 / (1.0 + np.std(game_results.get('scores_per_game', [0])))

        # Weighted sum
        total_fitness = (
            self.objective_weights['score'] * score_fitness +
            self.objective_weights['efficiency'] * efficiency_fitness +
            self.objective_weights['max_tile'] * max_tile_fitness +
            self.objective_weights['consistency'] * consistency_fitness
        )

        return {
            'total_fitness': total_fitness,
            'score_fitness': score_fitness,
            'efficiency_fitness': efficiency_fitness,
            'max_tile_fitness': max_tile_fitness,
            'consistency_fitness': consistency_fitness
        }

    def evaluate_fitness_multi_objective(self, model, num_games=None):
        """Evaluate fitness with multiple objectives."""
        num_games = num_games or self.config['games_per_agent']
        games = [Game2048() for _ in range(num_games)]

        total_score = 0
        total_moves = 0
        max_tile_reached = 2
        scores_per_game = []

        for game in games:
            state = game.reset()
            game_over = False
            moves = 0

            while not game_over and moves < self.config['max_moves_per_game']:
                valid_moves = game.get_valid_moves()
                if not valid_moves:
                    break

                action_probs = model.predict(state)

                if len(valid_moves) < 4:
                    valid_probs = [action_probs[i] for i in valid_moves]
                    valid_probs = [p / sum(valid_probs) for p in valid_probs]
                    action_idx = np.random.choice(len(valid_moves), p=valid_probs)
                    action = valid_moves[action_idx]
                else:
                    action = np.random.choice(4, p=action_probs)

                state, reward, game_over, info = game.step(action)
                moves += 1

            stats = game.get_game_stats()
            total_score += stats['score']
            total_moves += stats['move_count']
            max_tile_reached = max(max_tile_reached, stats['max_tile'])
            scores_per_game.append(stats['score'])

        # Calculate individual metrics
        game_results = {
            'avg_score': total_score / num_games,
            'avg_moves': total_moves / num_games,
            'max_tile': max_tile_reached,
            'scores_per_game': scores_per_game,
            'total_games': num_games
        }

        # Calculate multi-objective fitness
        fitness_results = self.calculate_multi_objective_fitness(game_results)
        fitness_results.update(game_results)

        return fitness_results
```

#### Method 2: Pareto dominance approach
```python
class ParetoTrainer(MultiObjectiveTrainer):
    """Trainer using Pareto dominance for multi-objective optimization."""

    def __init__(self, config=None):
        super().__init__(config)
        self.pareto_front = []

    def dominates(self, individual1, individual2):
        """Check if individual1 dominates individual2."""
        obj1 = individual1['objectives']
        obj2 = individual2['objectives']

        # At least one objective is better
        better_in_one = any(obj1[i] > obj2[i] for i in range(len(obj1)))

        # No objective is worse
        worse_in_none = all(obj1[i] >= obj2[i] for i in range(len(obj1)))

        return better_in_one and worse_in_none

    def calculate_pareto_rank(self, individual, population):
        """Calculate Pareto rank (number of individuals that dominate this one)."""
        rank = 0
        for other in population:
            if self.dominates(other, individual):
                rank += 1
        return rank

    def update_pareto_front(self, population):
        """Update Pareto front with non-dominated solutions."""
        self.pareto_front = []

        for individual in population:
            is_dominated = False
            for other in population:
                if other != individual and self.dominates(other, individual):
                    is_dominated = True
                    break

            if not is_dominated:
                self.pareto_front.append(individual)

    def select_pareto_based(self, population, num_select):
        """Select individuals based on Pareto ranking."""
        # Calculate Pareto ranks
        for individual in population:
            individual['pareto_rank'] = self.calculate_pareto_rank(individual, population)

        # Sort by Pareto rank (lower is better)
        sorted_population = sorted(population, key=lambda x: x['pareto_rank'])

        return sorted_population[:num_select]
```

## TODO: Add diversity maintenance mechanisms

### What it means:
Implement strategies to maintain genetic diversity in the population to prevent premature convergence.

### Why it's important:
- Prevents getting stuck in local optima
- Maintains exploration capability
- Improves final solution quality
- Reduces risk of population collapse

### How to implement:

#### Method 1: Fitness sharing
```python
class DiversityMaintenanceTrainer(GeneticTrainer):
    """Trainer with diversity maintenance mechanisms."""

    def __init__(self, config=None):
        super().__init__(config)
        self.sharing_factor = 0.1  # Fitness sharing factor
        self.min_distance = 0.01  # Minimum distance for sharing

    def calculate_genetic_distance(self, model1, model2):
        """Calculate genetic distance between two models."""
        weights1 = model1.get_weights()
        weights2 = model2.get_weights()

        total_distance = 0
        total_params = 0

        for w1, w2 in zip(weights1, weights2):
            for w1_array, w2_array in zip(w1, w2):
                distance = np.sum((w1_array - w2_array) ** 2)
                total_distance += distance
                total_params += w1_array.size

        return np.sqrt(total_distance / max(total_params, 1))

    def apply_fitness_sharing(self, population, fitness_scores):
        """Apply fitness sharing to maintain diversity."""
        shared_fitness = []

        for i, fitness in enumerate(fitness_scores):
            sharing_sum = 0
            for j, other_fitness in enumerate(fitness_scores):
                if i != j:
                    distance = self.calculate_genetic_distance(
                        population[i], population[j]
                    )
                    if distance > self.min_distance:
                        sharing_sum += 1 - (distance / self.sharing_factor)

            # Shared fitness
            if sharing_sum > 0:
                shared_fitness.append(fitness / (1 + sharing_sum))
            else:
                shared_fitness.append(fitness)

        return shared_fitness

    def evolve_generation_with_diversity(self):
        """Evolve generation while maintaining diversity."""
        # Apply fitness sharing
        shared_fitness = self.apply_fitness_sharing(self.population, self.fitness_scores)

        # Use shared fitness for selection
        original_fitness = self.fitness_scores.copy()
        self.fitness_scores = shared_fitness

        # Standard evolution
        self.evolve_generation()

        # Restore original fitness for tracking
        self.fitness_scores = original_fitness
```

#### Method 2: Crowding distance
```python
class CrowdingDistanceTrainer(DiversityMaintenanceTrainer):
    """Trainer with crowding distance for diversity maintenance."""

    def calculate_crowding_distance(self, individual, population):
        """Calculate crowding distance for an individual."""
        # Sort population by each objective
        objectives = ['total_fitness', 'avg_score', 'max_tile']
        distances = []

        for obj in objectives:
            sorted_pop = sorted(population, key=lambda x: x.get(obj, 0))

            # Find position of individual
            try:
                pos = sorted_pop.index(individual)
            except ValueError:
                continue

            # Calculate distance to neighbors
            if pos == 0 or pos == len(sorted_pop) - 1:
                distance = float('inf')  # Boundary points
            else:
                obj_range = sorted_pop[-1].get(obj, 0) - sorted_pop[0].get(obj, 0)
                if obj_range > 0:
                    distance = (
                        sorted_pop[pos + 1].get(obj, 0) -
                        sorted_pop[pos - 1].get(obj, 0)
                    ) / obj_range
                else:
                    distance = 0

            distances.append(distance)

        return sum(distances)

    def select_with_crowding_distance(self, population, num_select):
        """Select individuals using crowding distance."""
        # Calculate crowding distance for all individuals
        for individual in population:
            individual['crowding_distance'] = self.calculate_crowding_distance(
                individual, population
            )

        # Sort by Pareto rank first, then by crowding distance
        sorted_population = sorted(
            population,
            key=lambda x: (-x.get('pareto_rank', 0), -x['crowding_distance'])
        )

        return sorted_population[:num_select]
```

## TODO: Implement different selection strategies

### What it means:
Implement various parent selection methods beyond tournament selection.

### Why it's important:
- Different selection methods have different properties
- Some may work better for specific problems
- Allows exploration of selection pressure effects
- Can improve convergence behavior

### How to implement:

#### Method 1: Roulette wheel selection
```python
class RouletteWheelTrainer(GeneticTrainer):
    """Trainer with roulette wheel selection."""

    def roulette_wheel_selection(self):
        """Select parent using roulette wheel selection."""
        if not self.fitness_scores:
            raise ValueError("Population must be evaluated before selection!")

        # Handle negative fitness values
        min_fitness = min(self.fitness_scores)
        if min_fitness < 0:
            adjusted_fitness = [f - min_fitness + 1 for f in self.fitness_scores]
        else:
            adjusted_fitness = self.fitness_scores

        # Calculate total fitness
        total_fitness = sum(adjusted_fitness)

        if total_fitness == 0:
            # If all fitness values are 0, select randomly
            return random.choice(self.population)

        # Generate random number
        random_value = random.uniform(0, total_fitness)

        # Find selected individual
        cumulative_fitness = 0
        for i, fitness in enumerate(adjusted_fitness):
            cumulative_fitness += fitness
            if cumulative_fitness >= random_value:
                return self.population[i]

        # Fallback (should not happen)
        return self.population[-1]

    def create_offspring_roulette(self, parent1=None, parent2=None):
        """Create offspring using roulette wheel selection."""
        if parent1 is None:
            parent1 = self.roulette_wheel_selection()
        if parent2 is None:
            parent2 = self.roulette_wheel_selection()

        return self.create_offspring(parent1, parent2)
```

#### Method 2: Rank-based selection
```python
class RankBasedTrainer(GeneticTrainer):
    """Trainer with rank-based selection."""

    def __init__(self, config=None):
        super().__init__(config)
        self.selection_pressure = 2.0  # Higher values = more selective

    def rank_based_selection(self):
        """Select parent using rank-based selection."""
        if not self.fitness_scores:
            raise ValueError("Population must be evaluated before selection!")

        # Sort population by fitness
        sorted_indices = sorted(
            range(len(self.population)),
            key=lambda i: self.fitness_scores[i]
        )

        # Assign ranks (1 = worst, N = best)
        ranks = [0] * len(self.population)
        for rank, idx in enumerate(sorted_indices, 1):
            ranks[idx] = rank

        # Linear ranking: rank_value = 2 - SP + 2*(SP-1)*(rank-1)/(N-1)
        N = len(self.population)
        rank_values = []

        for rank in ranks:
            if N == 1:
                rank_value = 1.0
            else:
                rank_value = 2 - self.selection_pressure + 2 * (self.selection_pressure - 1) * (rank - 1) / (N - 1)
            rank_values.append(max(rank_value, 0.1))  # Minimum rank value

        # Roulette wheel selection based on ranks
        total_rank = sum(rank_values)
        random_value = random.uniform(0, total_rank)

        cumulative_rank = 0
        for i, rank_value in enumerate(rank_values):
            cumulative_rank += rank_value
            if cumulative_rank >= random_value:
                return self.population[i]

        return self.population[-1]
```

#### Method 3: Stochastic universal sampling
```python
class StochasticUniversalTrainer(GeneticTrainer):
    """Trainer with stochastic universal sampling."""

    def stochastic_universal_sampling(self, num_parents):
        """Select multiple parents using stochastic universal sampling."""
        if not self.fitness_scores:
            raise ValueError("Population must be evaluated before selection!")

        # Handle negative fitness values
        min_fitness = min(self.fitness_scores)
        if min_fitness < 0:
            adjusted_fitness = [f - min_fitness + 1 for f in self.fitness_scores]
        else:
            adjusted_fitness = self.fitness_scores

        total_fitness = sum(adjusted_fitness)

        if total_fitness == 0:
            return random.sample(self.population, num_parents)

        # Calculate pointer distance
        pointer_distance = total_fitness / num_parents

        # Generate starting point
        start = random.uniform(0, pointer_distance)

        # Select parents
        selected_parents = []
        cumulative_fitness = 0
        pointer = start

        for i, fitness in enumerate(adjusted_fitness):
            cumulative_fitness += fitness
            while pointer <= cumulative_fitness and len(selected_parents) < num_parents:
                selected_parents.append(self.population[i])
                pointer += pointer_distance

        return selected_parents
```

## TODO: Add adaptive crossover strategies

### What it means:
Implement different crossover strategies and adapt them based on population characteristics.

### Why it's important:
- Different crossover methods have different exploration properties
- Adaptive strategies can improve performance
- Allows balancing exploration vs exploitation
- Can prevent premature convergence

### How to implement:

#### Method 1: Multiple crossover strategies
```python
class AdaptiveCrossoverTrainer(GeneticTrainer):
    """Trainer with adaptive crossover strategies."""

    def __init__(self, config=None):
        super().__init__(config)
        self.crossover_strategies = {
            'uniform': self.uniform_crossover,
            'single_point': self.single_point_crossover,
            'two_point': self.two_point_crossover,
            'arithmetic': self.arithmetic_crossover,
            'blend': self.blend_crossover
        }
        self.strategy_performance = {strategy: [] for strategy in self.crossover_strategies}

    def uniform_crossover(self, parent1, parent2, crossover_rate=0.5):
        """Uniform crossover with random mask."""
        offspring = parent1.clone()
        weights1 = parent1.get_weights()
        weights2 = parent2.get_weights()

        new_weights = []
        for layer1, layer2 in zip(weights1, weights2):
            new_layer = []
            for w1, w2 in zip(layer1, layer2):
                # Create random mask
                mask = np.random.random(w1.shape) < crossover_rate

                # Combine weights
                new_w = w1.copy()
                new_w[mask] = w2[mask]
                new_layer.append(new_w)
            new_weights.append(new_layer)

        offspring.set_weights(new_weights)
        return offspring

    def single_point_crossover(self, parent1, parent2):
        """Single-point crossover."""
        offspring = parent1.clone()
        weights1 = parent1.get_weights()
        weights2 = parent2.get_weights()

        new_weights = []
        for layer1, layer2 in zip(weights1, weights2):
            new_layer = []
            for w1, w2 in zip(layer1, layer2):
                # Choose random crossover point
                crossover_point = random.randint(0, w1.size)

                # Flatten arrays for crossover
                flat_w1 = w1.flatten()
                flat_w2 = w2.flatten()

                # Perform crossover
                new_flat = flat_w1.copy()
                new_flat[crossover_point:] = flat_w2[crossover_point:]

                # Reshape back
                new_w = new_flat.reshape(w1.shape)
                new_layer.append(new_w)
            new_weights.append(new_layer)

        offspring.set_weights(new_weights)
        return offspring

    def arithmetic_crossover(self, parent1, parent2, alpha=0.5):
        """Arithmetic crossover (blending)."""
        offspring = parent1.clone()
        weights1 = parent1.get_weights()
        weights2 = parent2.get_weights()

        new_weights = []
        for layer1, layer2 in zip(weights1, weights2):
            new_layer = []
            for w1, w2 in zip(layer1, layer2):
                # Blend weights
                new_w = alpha * w1 + (1 - alpha) * w2
                new_layer.append(new_w)
            new_weights.append(new_layer)

        offspring.set_weights(new_weights)
        return offspring

    def select_crossover_strategy(self):
        """Select crossover strategy based on performance history."""
        if not any(self.strategy_performance.values()):
            return random.choice(list(self.crossover_strategies.keys()))

        # Calculate average performance for each strategy
        strategy_scores = {}
        for strategy, performances in self.strategy_performance.items():
            if performances:
                strategy_scores[strategy] = np.mean(performances[-10:])  # Last 10 performances
            else:
                strategy_scores[strategy] = 0

        # Select strategy with highest performance
        best_strategy = max(strategy_scores, key=strategy_scores.get)

        # Add some randomness to avoid getting stuck
        if random.random() < 0.1:  # 10% chance of random selection
            return random.choice(list(self.crossover_strategies.keys()))

        return best_strategy

    def create_offspring_adaptive_crossover(self, parent1, parent2):
        """Create offspring using adaptive crossover strategy."""
        # Select crossover strategy
        strategy = self.select_crossover_strategy()

        # Create offspring using selected strategy
        offspring = self.crossover_strategies[strategy](parent1, parent2)

        # Apply mutation
        offspring.mutate_weights(
            self.config['mutation_rate'],
            self.config['mutation_strength']
        )

        return offspring, strategy
```

## Implementation Priority

1. **Start with elitism** - Easy to implement, immediate benefits
2. **Add adaptive mutation rates** - Good balance of complexity and benefit
3. **Implement different selection strategies** - Moderate complexity, good learning value
4. **Add diversity maintenance** - More complex but important for long-term performance
5. **Implement multi-objective fitness** - Most complex but very powerful
6. **Add adaptive crossover** - Advanced feature for fine-tuning

## Testing Tips

- Test each component individually before combining
- Use small population sizes for initial testing
- Monitor convergence behavior and diversity metrics
- Compare performance across different strategies
- Use statistical significance testing for comparisons

## Common Pitfalls

1. **Too much elitism**: Can reduce diversity and exploration
2. **Adaptive rates too aggressive**: Can destabilize training
3. **Multi-objective complexity**: Start with simple weighted sum
4. **Selection pressure**: Too high can cause premature convergence
5. **Diversity maintenance overhead**: Can slow down training significantly

