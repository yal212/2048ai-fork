# Training Script Implementation Tips

## Overview
The `train.py` file orchestrates the complete training process using genetic algorithms. This guide provides detailed explanations and implementation hints for all TODO items.

## TODO: Add early stopping based on convergence criteria

### What it means:
Early stopping prevents overfitting and saves computational resources by stopping training when the AI stops improving.

### Why it's important:
- Saves time and computational resources
- Prevents overfitting to training data
- Helps identify when further training won't help

### How to implement:

#### Method 1: Fitness-based early stopping
```python
def _check_early_stopping(self) -> bool:
    """Enhanced early stopping with multiple criteria."""
    if not TRAINING_CONFIG['early_stopping']['enabled']:
        return False

    patience = TRAINING_CONFIG['early_stopping']['patience']
    min_improvement = TRAINING_CONFIG['early_stopping']['min_improvement']

    # Check if we have enough generations
    if len(self.trainer.best_fitness_history) < patience:
        return False

    # Method 1: Check if best fitness has plateaued
    recent_best = max(self.trainer.best_fitness_history[-patience:])
    older_best = max(self.trainer.best_fitness_history[:-patience])

    fitness_improvement = recent_best - older_best

    # Method 2: Check if average fitness has plateaued
    recent_avg = np.mean(self.trainer.avg_fitness_history[-patience:])
    older_avg = np.mean(self.trainer.avg_fitness_history[:-patience])

    avg_improvement = recent_avg - older_avg

    # Method 3: Check population diversity (optional)
    recent_diversity = np.mean(self.trainer.training_stats['population_diversity'][-patience:])
    diversity_threshold = 10.0  # Adjust based on your needs

    return (fitness_improvement < min_improvement and
            avg_improvement < min_improvement * 0.5 and
            recent_diversity < diversity_threshold)
```

#### Method 2: Score-based early stopping
```python
def _check_score_plateau(self) -> bool:
    """Check if the best score has plateaued."""
    if len(self.trainer.training_stats['best_score']) < 10:
        return False

    recent_scores = self.trainer.training_stats['best_score'][-10:]
    score_variance = np.var(recent_scores)
    score_mean = np.mean(recent_scores)

    # Stop if coefficient of variation is very low
    cv = score_variance / (score_mean + 1e-8)
    return cv < 0.01  # Adjust threshold as needed
```

### Configuration updates needed:
```python
# In config.py
TRAINING_CONFIG = {
    'early_stopping': {
        'enabled': True,
        'patience': 15,  # Generations to wait
        'min_improvement': 50,  # Minimum fitness improvement
        'score_plateau_threshold': 0.01,  # Score variance threshold
        'diversity_threshold': 10.0,  # Population diversity threshold
        'restart_on_stagnation': True,  # Restart with new random population
    }
}
```

## TODO: Implement checkpointing for resuming training

### What it means:
Save training state periodically so you can resume training from where you left off.

### Why it's important:
- Prevents loss of progress due to crashes
- Allows for long training sessions
- Enables experimentation with different parameters

### How to implement:

#### Step 1: Create checkpoint data structure
```python
def save_checkpoint(self, generation: int, is_final: bool = False):
    """Enhanced checkpoint saving with full state."""
    checkpoint_data = {
        'generation': generation,
        'trainer_state': {
            'population_weights': [model.get_weights() for model in self.trainer.population],
            'fitness_scores': self.trainer.fitness_scores,
            'generation': self.trainer.generation,
            'training_stats': self.trainer.training_stats,
        },
        'config': {
            'game_config': GAME_CONFIG.copy(),
            'ga_config': GA_CONFIG.copy(),
            'training_config': TRAINING_CONFIG.copy(),
        },
        'timestamp': get_timestamp(),
        'is_final': is_final
    }

    checkpoint_path = os.path.join(
        self.experiment_dir,
        f"checkpoint_gen_{generation:04d}_{get_timestamp()}.pkl"
    )

    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint_data, f)

    # Save latest checkpoint reference
    latest_path = os.path.join(self.experiment_dir, "latest_checkpoint.pkl")
    with open(latest_path, 'wb') as f:
        pickle.dump(checkpoint_data, f)

    print(f"Checkpoint saved: {checkpoint_path}")
```

#### Step 2: Create checkpoint loading function
```python
def load_checkpoint(self, checkpoint_path: str = None) -> bool:
    """Load training state from checkpoint."""
    if checkpoint_path is None:
        latest_path = os.path.join(self.experiment_dir, "latest_checkpoint.pkl")
        if not os.path.exists(latest_path):
            print("No checkpoint found.")
            return False
        checkpoint_path = latest_path

    try:
        with open(checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)

        # Restore trainer state
        self.trainer.generation = checkpoint_data['trainer_state']['generation']
        self.trainer.training_stats = checkpoint_data['trainer_state']['training_stats']

        # Restore population weights
        for i, weights in enumerate(checkpoint_data['trainer_state']['population_weights']):
            if i < len(self.trainer.population):
                self.trainer.population[i].set_weights(weights)

        print(f"Checkpoint loaded from generation {self.trainer.generation}")
        return True

    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return False
```

#### Step 3: Add resume functionality to main training
```python
def train(self, num_generations: int = None, resume_from_checkpoint: bool = True):
    """Enhanced training with checkpoint resuming."""
    num_generations = num_generations or GA_CONFIG['generations']

    # Try to resume from checkpoint
    if resume_from_checkpoint:
        if self.load_checkpoint():
            print(f"Resuming training from generation {self.trainer.generation}")
            remaining_generations = num_generations - self.trainer.generation
            if remaining_generations <= 0:
                print("Training already completed!")
                return
        else:
            print("Starting fresh training.")

    # Continue with existing training loop...
```

### Command line argument for resuming:
```python
# In main() function
parser.add_argument('--resume', action='store_true',
                   help='Resume training from latest checkpoint')
parser.add_argument('--checkpoint', type=str,
                   help='Path to specific checkpoint file')
```

## TODO: Add real-time monitoring of training progress

### What it means:
Monitor training progress in real-time with visual indicators, live plots, or web dashboards.

### Why it's important:
- Provides immediate feedback on training effectiveness
- Helps identify issues early
- Makes training more engaging and informative

### How to implement:

#### Method 1: Enhanced console output with progress bars
```python
from tqdm import tqdm
import time

def train_with_progress(self, num_generations: int = None):
    """Training with enhanced progress monitoring."""
    num_generations = num_generations or GA_CONFIG['generations']

    # Create progress bars
    gen_progress = tqdm(range(num_generations), desc="Generations")
    eval_progress = tqdm(total=GA_CONFIG['population_size'], desc="Evaluating", leave=False)

    for generation in gen_progress:
        # Update generation progress bar
        gen_progress.set_description(f"Generation {generation + 1}/{num_generations}")

        # Evaluate population with progress
        eval_progress.reset()
        fitness_results = []

        for i, model in enumerate(self.trainer.population):
            result = self.evaluate_fitness(model)
            fitness_results.append(result)
            eval_progress.update(1)
            eval_progress.set_description(f"Model {i+1}/{len(self.trainer.population)}")

        # Update progress bar with current best
        best_fitness = max([r['fitness'] for r in fitness_results])
        gen_progress.set_postfix({
            'best_fitness': f"{best_fitness:.1f}",
            'avg_score': f"{np.mean([r['avg_score'] for r in fitness_results]):.1f}"
        })

        # Evolve generation
        if generation < num_generations - 1:
            self.trainer.evolve_generation()

    eval_progress.close()
    gen_progress.close()
```

#### Method 2: Live plotting with matplotlib
```python
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

class LiveTrainingMonitor:
    def __init__(self):
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8))
        self.generations = []
        self.best_fitness = []
        self.avg_fitness = []
        self.best_scores = []

    def update(self, generation, fitness_results):
        """Update the live plot."""
        self.generations.append(generation)
        self.best_fitness.append(max([r['fitness'] for r in fitness_results]))
        self.avg_fitness.append(np.mean([r['fitness'] for r in fitness_results]))
        self.best_scores.append(max([r['avg_score'] for r in fitness_results]))

        # Clear and redraw
        self.ax1.clear()
        self.ax2.clear()

        # Plot fitness
        self.ax1.plot(self.generations, self.best_fitness, 'b-', label='Best Fitness')
        self.ax1.plot(self.generations, self.avg_fitness, 'r--', label='Avg Fitness')
        self.ax1.set_title('Fitness Over Time')
        self.ax1.set_xlabel('Generation')
        self.ax1.set_ylabel('Fitness')
        self.ax1.legend()
        self.ax1.grid(True)

        # Plot scores
        self.ax2.plot(self.generations, self.best_scores, 'g-', label='Best Score')
        self.ax2.set_title('Game Scores Over Time')
        self.ax2.set_xlabel('Generation')
        self.ax2.set_ylabel('Score')
        self.ax2.legend()
        self.ax2.grid(True)

        plt.tight_layout()
        plt.pause(0.01)  # Small pause to update display

# Usage in training:
def train_with_live_plot(self, num_generations: int = None):
    """Training with live plotting."""
    monitor = LiveTrainingMonitor()

    for generation in range(num_generations):
        fitness_results = self.trainer.evaluate_population()
        monitor.update(generation, fitness_results)

        if generation < num_generations - 1:
            self.trainer.evolve_generation()

    plt.show()  # Keep plot open at the end
```

#### Method 3: Simple web dashboard with Flask (Advanced)
```python
from flask import Flask, render_template, jsonify
import threading
import json

class WebDashboard:
    def __init__(self):
        self.app = Flask(__name__)
        self.training_data = {
            'generations': [],
            'best_fitness': [],
            'avg_fitness': [],
            'best_scores': []
        }

        @self.app.route('/')
        def index():
            return render_template('training_dashboard.html')

        @self.app.route('/api/data')
        def get_data():
            return jsonify(self.training_data)

    def update_data(self, generation, fitness_results):
        """Update training data."""
        self.training_data['generations'].append(generation)
        self.training_data['best_fitness'].append(max([r['fitness'] for r in fitness_results]))
        self.training_data['avg_fitness'].append(np.mean([r['fitness'] for r in fitness_results]))
        self.training_data['best_scores'].append(max([r['avg_score'] for r in fitness_results]))

    def run(self, host='localhost', port=5000):
        """Run the web dashboard."""
        threading.Thread(target=lambda: self.app.run(host=host, port=port, debug=False)).start()
        print(f"Dashboard available at http://{host}:{port}")
```

## TODO: Implement parallel evaluation for faster training

### What it means:
Evaluate multiple models simultaneously using multiple CPU cores or processes.

### Why it's important:
- Dramatically speeds up training (2-10x faster)
- Better utilization of modern multi-core systems
- Enables larger population sizes

### How to implement:

#### Method 1: Multiprocessing with ProcessPoolExecutor
```python
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

def evaluate_model_parallel(model_weights, model_config, num_games):
    """Evaluate a single model (for multiprocessing)."""
    # Recreate model from weights
    from cnn_model import CNN2048
    from game2048 import Game2048
    from genetic_algorithm import GeneticTrainer

    model = CNN2048(model_config['input_shape'], model_config)
    model.set_weights(model_weights)

    # Evaluate fitness
    games = [Game2048() for _ in range(num_games)]
    total_score = 0
    total_moves = 0
    max_tile_reached = 2
    games_completed = 0

    for game in games:
        state = game.reset()
        game_over = False
        moves = 0

        while not game_over and moves < GA_CONFIG['max_moves_per_game']:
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

        if game_over:
            games_completed += 1

    avg_score = total_score / num_games
    avg_moves = total_moves / num_games

    fitness = (avg_score * 0.7 + max_tile_reached * 100 * 0.2 + avg_moves * 0.1)

    return {
        'fitness': fitness,
        'avg_score': avg_score,
        'max_tile': max_tile_reached,
        'avg_moves': avg_moves,
        'games_completed': games_completed,
        'total_games': num_games
    }

class ParallelGeneticTrainer(GeneticTrainer):
    def __init__(self, config=None, num_workers=None):
        super().__init__(config)
        self.num_workers = num_workers or min(mp.cpu_count(), 8)
        print(f"Using {self.num_workers} parallel workers")

    def evaluate_population_parallel(self):
        """Evaluate population using parallel processing."""
        print(f"Evaluating generation {self.generation} with {self.num_workers} workers...")

        # Prepare data for parallel processing
        model_data = []
        for model in self.population:
            model_data.append({
                'weights': model.get_weights(),
                'config': model.config,
                'input_shape': model.input_shape
            })

        fitness_results = []

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit all evaluation tasks
            future_to_model = {
                executor.submit(
                    evaluate_model_parallel,
                    data['weights'],
                    {'input_shape': data['input_shape'], 'conv_layers': data['config']['conv_layers'],
                     'dense_layers': data['config']['dense_layers'], 'dropout_rate': data['config']['dropout_rate'],
                     'output_activation': data['config']['output_activation']},
                    self.config['games_per_agent']
                ): i for i, data in enumerate(model_data)
            }

            # Collect results as they complete
            for future in as_completed(future_to_model):
                result = future.result()
                fitness_results.append(result)

        # Sort results to match original population order
        fitness_results.sort(key=lambda x: future_to_model[x] if hasattr(x, 'future') else 0)

        # Extract fitness scores
        self.fitness_scores = [result['fitness'] for result in fitness_results]

        # Update training statistics
        self._update_training_stats(fitness_results)

        print(f"Generation {self.generation} evaluation complete!")
        return fitness_results
```

#### Method 2: Threading for I/O bound operations
```python
from concurrent.futures import ThreadPoolExecutor
import threading

class ThreadedGeneticTrainer(GeneticTrainer):
    def __init__(self, config=None, num_threads=None):
        super().__init__(config)
        self.num_threads = num_threads or min(8, len(self.population))
        self.lock = threading.Lock()

    def evaluate_population_threaded(self):
        """Evaluate population using threading (good for I/O bound tasks)."""
        print(f"Evaluating generation {self.generation} with {self.num_threads} threads...")

        fitness_results = [None] * len(self.population)

        def evaluate_single_model(idx, model):
            result = self.evaluate_fitness(model)
            with self.lock:
                fitness_results[idx] = result

        with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
            futures = [
                executor.submit(evaluate_single_model, i, model)
                for i, model in enumerate(self.population)
            ]

            # Wait for all evaluations to complete
            for future in futures:
                future.result()

        # Extract fitness scores
        self.fitness_scores = [result['fitness'] for result in fitness_results]

        # Update training statistics
        self._update_training_stats(fitness_results)

        print(f"Generation {self.generation} evaluation complete!")
        return fitness_results
```

### Configuration for parallel processing:
```python
# In config.py
TRAINING_CONFIG = {
    'parallel_evaluation': {
        'enabled': True,
        'method': 'multiprocessing',  # 'multiprocessing' or 'threading'
        'num_workers': None,  # None = auto-detect, or specify number
        'chunk_size': 1,  # For batch processing
    }
}
```

## Implementation Priority

1. **Start with early stopping** - Easy to implement, immediate benefits
2. **Add checkpointing** - Essential for long training runs
3. **Implement basic progress monitoring** - Console output with progress bars
4. **Add parallel evaluation** - Biggest performance improvement
5. **Advanced monitoring** - Live plots or web dashboard

## Testing Tips

- Test each feature with small population sizes first
- Use `--generations 5 --population 10` for quick testing
- Verify checkpoint loading/saving works correctly
- Monitor memory usage with parallel processing
- Test early stopping with artificially poor fitness

## Common Pitfalls

1. **Memory issues with parallel processing**: Limit number of workers
2. **Checkpoint file corruption**: Always test loading after saving
3. **Early stopping too aggressive**: Start with higher patience values
4. **Progress monitoring overhead**: Don't update too frequently
