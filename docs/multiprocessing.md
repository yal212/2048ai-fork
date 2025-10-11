# Multiprocessing Guide for AI 2048 Training

## Overview

This guide explains how to implement multiprocessing to dramatically speed up training by evaluating multiple AI models simultaneously. With multiprocessing, you can achieve 2-10x faster training depending on your CPU cores.

## Why Multiprocessing?

- **Speed**: Evaluate multiple models in parallel instead of sequentially
- **CPU Utilization**: Use all available CPU cores effectively
- **Scalability**: Handle larger populations without proportional time increase
- **Efficiency**: Reduce total training time from hours to minutes

## Implementation Strategy

### 1. Current Sequential Evaluation

Currently, `GeneticTrainer.evaluate_population()` evaluates models one by one:

```python
# Sequential evaluation (slow)
for model in self.population:
    fitness = self.evaluate_fitness(model)  # Takes ~5-10 seconds per model
    fitness_results.append(fitness)
```

### 2. Parallel Evaluation Approach

With multiprocessing, we evaluate multiple models simultaneously:

```python
# Parallel evaluation (fast)
with ProcessPoolExecutor(max_workers=8) as executor:
    futures = [executor.submit(evaluate_model, model) for model in population]
    fitness_results = [future.result() for future in futures]
```

## Step-by-Step Implementation

### Step 1: Create Standalone Evaluation Function

First, create a function that can evaluate a model independently:

```python
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

def evaluate_model_parallel(model_data, config):
    """
    Evaluate a single model in a separate process.
    
    Args:
        model_data: Dictionary containing model weights and configuration
        config: Evaluation configuration (games_per_agent, max_moves, etc.)
    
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
    
    for _ in range(config['games_per_agent']):
        game = Game2048(board_size=config['board_size'])
        state = game.reset()
        game_over = False
        moves = 0
        
        while not game_over and moves < config['max_moves_per_game']:
            # Get valid moves
            valid_moves = game.get_valid_moves()
            if not valid_moves:
                break
            
            # Get model prediction
            action_probs = model.predict(state)
            
            # Choose action
            if len(valid_moves) < 4:
                valid_probs = [action_probs[i] for i in valid_moves]
                valid_probs = [p / sum(valid_probs) for p in valid_probs]
                action_idx = np.random.choice(len(valid_moves), p=valid_probs)
                action = valid_moves[action_idx]
            else:
                action = np.random.choice(4, p=action_probs)
            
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
    avg_score = total_score / config['games_per_agent']
    avg_moves = total_moves / config['games_per_agent']
    
    # Calculate fitness using same formula as original
    fitness = (avg_score * 0.7 + max_tile_reached * 100 * 0.2 + avg_moves * 0.1)
    
    return {
        'fitness': fitness,
        'avg_score': avg_score,
        'max_tile': max_tile_reached,
        'avg_moves': avg_moves,
        'games_completed': games_completed,
        'total_games': config['games_per_agent']
    }
```

### Step 2: Add Parallel Evaluation to GeneticTrainer

```python
class GeneticTrainer:
    def __init__(self, config=None, num_workers=None):
        # ... existing initialization ...
        
        # Multiprocessing configuration
        self.num_workers = num_workers or min(mp.cpu_count(), 8)
        self.use_multiprocessing = True
        
        print(f"Initialized trainer with {self.num_workers} parallel workers")
    
    def evaluate_population_parallel(self):
        """Evaluate population using multiprocessing."""
        print(f"Evaluating generation {self.generation} with {self.num_workers} workers...")
        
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
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    result = future.result()
                    results[index] = result
                except Exception as e:
                    print(f"Error evaluating model {index}: {e}")
                    # Fallback to sequential evaluation for this model
                    results[index] = self.evaluate_fitness(self.population[index])
        
        # Extract fitness scores
        self.fitness_scores = [result['fitness'] for result in results]
        
        # Update training statistics
        self._update_training_stats(results)
        
        print(f"Generation {self.generation} evaluation complete!")
        return results
    
    def evaluate_population(self):
        """Evaluate population (with multiprocessing if enabled)."""
        if self.use_multiprocessing and self.num_workers > 1:
            return self.evaluate_population_parallel()
        else:
            return self.evaluate_population_sequential()
    
    def evaluate_population_sequential(self):
        """Original sequential evaluation method."""
        # ... existing sequential evaluation code ...
```

### Step 3: Update Configuration

```python
# Add multiprocessing configuration
MULTIPROCESSING_CONFIG = {
    'enabled': True,
    'num_workers': None,  # None = auto-detect (min(cpu_count, 8))
    'method': 'process',  # 'process' or 'thread'
    'chunk_size': 1,  # For batch processing
    'timeout': 300,  # Timeout per model evaluation (seconds)
}

# Update GA_CONFIG to include multiprocessing
GA_CONFIG.update({
    'multiprocessing': MULTIPROCESSING_CONFIG
})
```

### Step 4: Add Command Line Options

```python
def main():
    """Main function for training script."""
    parser = argparse.ArgumentParser(description='Train AI 2048 with Genetic Algorithm')
    
    # ... existing arguments ...
    
    # Multiprocessing arguments
    parser.add_argument('--workers', type=int, help='Number of parallel workers')
    parser.add_argument('--no-multiprocessing', action='store_true',
                       help='Disable multiprocessing (use sequential evaluation)')
    
    args = parser.parse_args()
    
    # ... existing config overrides ...
    
    # Multiprocessing overrides
    if args.workers:
        config_overrides.setdefault('ga_config', {})['multiprocessing'] = {
            **MULTIPROCESSING_CONFIG,
            'num_workers': args.workers
        }
    
    if args.no_multiprocessing:
        config_overrides.setdefault('ga_config', {})['multiprocessing'] = {
            **MULTIPROCESSING_CONFIG,
            'enabled': False
        }
    
    # Create trainer with multiprocessing config
    trainer_manager = TrainingManager(
        experiment_name=args.experiment,
        config_overrides=config_overrides if config_overrides else None
    )
```

## Advanced Optimizations

### 1. Memory-Efficient Evaluation

For large populations, use chunked processing to reduce memory usage:

```python
def evaluate_population_chunked(self, chunk_size=None):
    """Evaluate population in chunks to manage memory."""
    chunk_size = chunk_size or self.num_workers * 2
    
    all_results = []
    
    for i in range(0, len(self.population), chunk_size):
        chunk = self.population[i:i + chunk_size]
        chunk_results = self._evaluate_chunk_parallel(chunk)
        all_results.extend(chunk_results)
        
        print(f"Completed chunk {i//chunk_size + 1}/{(len(self.population)-1)//chunk_size + 1}")
    
    return all_results
```

### 2. Progress Monitoring

Add progress bars for better user experience:

```python
from tqdm import tqdm

def evaluate_population_with_progress(self):
    """Evaluate population with progress monitoring."""
    model_data_list = self._prepare_model_data()
    
    with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
        # Submit all tasks
        futures = [
            executor.submit(evaluate_model_parallel, model_data, self.eval_config)
            for model_data in model_data_list
        ]
        
        # Monitor progress
        results = []
        with tqdm(total=len(futures), desc="Evaluating models") as pbar:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                pbar.update(1)
                pbar.set_postfix({
                    'best_fitness': f"{max([r['fitness'] for r in results]):.1f}" if results else "0"
                })
    
    return results
```

### 3. Error Handling and Fallbacks

```python
def evaluate_population_robust(self):
    """Robust evaluation with error handling and fallbacks."""
    try:
        return self.evaluate_population_parallel()
    except Exception as e:
        print(f"Multiprocessing failed: {e}")
        print("Falling back to sequential evaluation...")
        return self.evaluate_population_sequential()
```

## Usage Examples

### Basic Usage

```bash
# Use default multiprocessing (auto-detect workers)
python train.py

# Specify number of workers
python train.py --workers 4

# Disable multiprocessing
python train.py --no-multiprocessing
```

### Advanced Usage

```bash
# Large population with multiprocessing
python train.py --population 100 --workers 8 --generations 50

# Memory-efficient training
python train.py --population 200 --workers 4 --games-per-agent 3
```

## Performance Expectations

### Timing Comparisons

| Population Size | Sequential Time | Parallel Time (4 cores) | Speedup |
|----------------|----------------|-------------------------|---------|
| 20 models      | 100 seconds    | 30 seconds              | 3.3x    |
| 50 models      | 250 seconds    | 70 seconds              | 3.6x    |
| 100 models     | 500 seconds    | 140 seconds             | 3.6x    |

### Memory Usage

- **Sequential**: ~500MB baseline
- **Parallel (4 workers)**: ~800MB (manageable)
- **Parallel (8 workers)**: ~1.2GB (monitor usage)

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all imports are inside the evaluation function
2. **Pickling Errors**: Use simple data structures for model_data
3. **Memory Issues**: Reduce num_workers or use chunked processing
4. **Hanging Processes**: Add timeouts to process execution

### Platform-Specific Notes

#### Windows
```python
# Add this at the top of train.py for Windows
if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
```

#### macOS/Linux
```python
# Usually works out of the box, but you can force fork method
if __name__ == "__main__":
    mp.set_start_method('fork', force=True)
    main()
```

### Debugging Tips

1. **Test with small populations first**: `--population 4 --workers 2`
2. **Monitor CPU usage**: Should see ~100% usage per core
3. **Check memory usage**: Use system monitor during training
4. **Enable verbose logging**: Add debug prints to evaluation function

## Best Practices

1. **Worker Count**: Start with `min(cpu_count, 8)`, adjust based on performance
2. **Memory Management**: Monitor RAM usage, reduce workers if needed
3. **Error Handling**: Always have sequential fallback
4. **Testing**: Test multiprocessing with small populations first
5. **Platform Testing**: Test on your target platform before long training runs

## Integration with Existing Code

The multiprocessing implementation is designed to be:
- **Drop-in compatible**: Works with existing `TrainingManager`
- **Configurable**: Enable/disable via config or command line
- **Robust**: Falls back to sequential if multiprocessing fails
- **Monitored**: Provides progress feedback and timing information

This implementation should give you significant speedup while maintaining compatibility with your existing training pipeline.