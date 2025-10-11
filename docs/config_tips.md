# Configuration Implementation Tips

## Overview
The `config.py` file contains all customizable parameters for the AI 2048 game. This guide provides detailed explanations and implementation hints for all TODO items.

## TODO: Add curriculum learning parameters

### What it means:
Curriculum learning gradually increases the difficulty of training tasks to improve learning efficiency.

### Why it's important:
- Helps AI learn basic strategies before complex ones
- Improves convergence speed
- Prevents getting stuck in local optima
- Mimics human learning progression

### How to implement:

#### Method 1: Board size curriculum
```python
# Add to config.py
CURRICULUM_CONFIG = {
    'enabled': True,
    'type': 'board_size',  # Options: 'board_size', 'reward_complexity', 'difficulty'
    'stages': [
        {
            'generations': 20,  # Train for 20 generations
            'board_size': 3,    # Start with 3x3 board
            'reward_type': 'score',
            'population_size': 20,
            'description': 'Learn basic 2048 mechanics on small board'
        },
        {
            'generations': 30,
            'board_size': 4,    # Move to 4x4 board
            'reward_type': 'combine',
            'population_size': 30,
            'description': 'Learn combination strategies'
        },
        {
            'generations': 30,
            'board_size': 4,
            'reward_type': 'score',
            'population_size': 30,
            'description': 'Optimize for high scores'
        },
        {
            'generations': 20,
            'board_size': 5,    # Challenge with 5x5 board
            'reward_type': 'score',
            'population_size': 40,
            'description': 'Scale up to larger board'
        }
    ],
    'transition_criteria': {
        'min_fitness_threshold': 1000,  # Minimum fitness to advance
        'fitness_plateau_generations': 5,  # Generations without improvement
        'min_score_threshold': 500,  # Minimum average score
        'min_max_tile': 256  # Minimum max tile reached
    }
}

class CurriculumManager:
    """Manages curriculum learning progression."""

    def __init__(self, curriculum_config):
        self.config = curriculum_config
        self.current_stage = 0
        self.stage_start_generation = 0
        self.stage_best_fitness = 0
        self.stage_plateau_count = 0

    def get_current_config(self):
        """Get configuration for current curriculum stage."""
        if not self.config['enabled'] or self.current_stage >= len(self.config['stages']):
            return None

        stage = self.config['stages'][self.current_stage]
        return {
            'board_size': stage['board_size'],
            'reward_type': stage['reward_type'],
            'population_size': stage['population_size'],
            'generations': stage['generations'],
            'description': stage['description']
        }

    def should_advance_stage(self, current_generation, best_fitness, avg_score, max_tile):
        """Check if curriculum should advance to next stage."""
        if self.current_stage >= len(self.config['stages']) - 1:
            return False

        criteria = self.config['transition_criteria']

        # Check fitness threshold
        if best_fitness < criteria['min_fitness_threshold']:
            return False

        # Check score threshold
        if avg_score < criteria['min_score_threshold']:
            return False

        # Check max tile threshold
        if max_tile < criteria['min_max_tile']:
            return False

        # Check for plateau
        if best_fitness > self.stage_best_fitness:
            self.stage_best_fitness = best_fitness
            self.stage_plateau_count = 0
        else:
            self.stage_plateau_count += 1

        # Check plateau criteria
        if self.stage_plateau_count >= criteria['fitness_plateau_generations']:
            return True

        # Check generation limit
        generations_in_stage = current_generation - self.stage_start_generation
        current_stage_config = self.config['stages'][self.current_stage]
        if generations_in_stage >= current_stage_config['generations']:
            return True

        return False

    def advance_stage(self, current_generation):
        """Advance to next curriculum stage."""
        self.current_stage += 1
        self.stage_start_generation = current_generation
        self.stage_best_fitness = 0
        self.stage_plateau_count = 0

        if self.current_stage < len(self.config['stages']):
            stage = self.config['stages'][self.current_stage]
            print(f"\n🎓 Advancing to curriculum stage {self.current_stage + 1}: {stage['description']}")
            print(f"   Board size: {stage['board_size']}×{stage['board_size']}")
            print(f"   Reward type: {stage['reward_type']}")
            print(f"   Population size: {stage['population_size']}")
            print("=" * 60)

    def get_progress_info(self):
        """Get current curriculum progress information."""
        if not self.config['enabled']:
            return "Curriculum learning disabled"

        current_stage = self.current_stage + 1
        total_stages = len(self.config['stages'])
        progress = (current_stage / total_stages) * 100

        return f"Curriculum Stage {current_stage}/{total_stages} ({progress:.1f}% complete)"
```

#### Method 2: Reward complexity curriculum
```python
# Alternative curriculum based on reward complexity
REWARD_CURRICULUM_CONFIG = {
    'enabled': True,
    'stages': [
        {
            'generations': 15,
            'reward_type': 'survival',  # Learn to not lose
            'reward_weight': 1.0,
            'description': 'Learn basic survival'
        },
        {
            'generations': 20,
            'reward_type': 'combine',  # Learn to combine tiles
            'reward_weight': 1.0,
            'description': 'Learn tile combination strategies'
        },
        {
            'generations': 25,
            'reward_type': 'score',  # Learn to maximize score
            'reward_weight': 1.0,
            'description': 'Optimize for high scores'
        },
        {
            'generations': 30,
            'reward_type': 'custom',  # Custom multi-objective reward
            'reward_weights': {
                'score': 0.6,
                'combine': 0.2,
                'survival': 0.1,
                'max_tile': 0.1
            },
            'description': 'Multi-objective optimization'
        }
    ]
}

class RewardCurriculumManager:
    """Manages reward-based curriculum learning."""

    def __init__(self, curriculum_config):
        self.config = curriculum_config
        self.current_stage = 0
        self.stage_start_generation = 0

    def get_reward_function(self):
        """Get reward function for current stage."""
        if not self.config['enabled'] or self.current_stage >= len(self.config['stages']):
            return get_reward_function()  # Use default

        stage = self.config['stages'][self.current_stage]

        if stage['reward_type'] == 'custom':
            weights = stage['reward_weights']
            return lambda score_diff, max_tile, game_over, tiles_combined: (
                score_diff * weights['score'] +
                tiles_combined * weights['combine'] +
                (1.0 if not game_over else -1.0) * weights['survival'] +
                max_tile * weights['max_tile']
            )
        else:
            return lambda score_diff, max_tile, game_over, tiles_combined: {
                'survival': 1.0 if not game_over else -1.0,
                'combine': tiles_combined,
                'score': score_diff
            }[stage['reward_type']]
```

## TODO: Add dynamic difficulty adjustment

### What it means:
Automatically adjust game difficulty based on AI performance to maintain optimal learning conditions.

### Why it's important:
- Keeps training challenging but not overwhelming
- Prevents plateauing due to too easy or too hard tasks
- Maintains steady learning progress
- Adapts to individual AI capabilities

### How to implement:

#### Method 1: Performance-based difficulty adjustment
```python
# Add to config.py
DYNAMIC_DIFFICULTY_CONFIG = {
    'enabled': True,
    'adjustment_interval': 5,  # Adjust every N generations
    'performance_window': 10,  # Look at last N generations
    'target_win_rate': 0.3,   # Target 30% games reaching 2048
    'difficulty_range': {
        'min_board_size': 3,
        'max_board_size': 6,
        'min_spawn_4_probability': 0.05,  # 5% chance of spawning 4
        'max_spawn_4_probability': 0.2    # 20% chance of spawning 4
    },
    'adjustment_strategy': 'performance_based'  # Options: 'performance_based', 'adaptive_spawning'
}

class DynamicDifficultyManager:
    """Manages dynamic difficulty adjustment."""

    def __init__(self, difficulty_config):
        self.config = difficulty_config
        self.current_difficulty = 1.0  # 1.0 = normal difficulty
        self.performance_history = []
        self.adjustment_history = []

    def update_performance(self, generation, performance_metrics):
        """Update performance metrics for difficulty adjustment."""
        self.performance_history.append({
            'generation': generation,
            'win_rate': performance_metrics.get('win_rate', 0),
            'avg_score': performance_metrics.get('avg_score', 0),
            'max_tile_rate': performance_metrics.get('max_tile_rate', 0),
            'difficulty': self.current_difficulty
        })

    def should_adjust_difficulty(self, current_generation):
        """Check if difficulty should be adjusted."""
        if not self.config['enabled']:
            return False

        # Check if enough time has passed
        if len(self.adjustment_history) == 0:
            return current_generation >= self.config['adjustment_interval']

        last_adjustment = self.adjustment_history[-1]['generation']
        return current_generation - last_adjustment >= self.config['adjustment_interval']

    def calculate_target_performance(self):
        """Calculate target performance based on current difficulty."""
        # Easier difficulty should have higher win rates
        target_win_rate = self.config['target_win_rate'] * (2.0 - self.current_difficulty)
        target_win_rate = max(0.1, min(0.8, target_win_rate))  # Clamp between 10% and 80%

        return {
            'target_win_rate': target_win_rate,
            'target_score_range': (500 * self.current_difficulty, 2000 * self.current_difficulty)
        }

    def adjust_difficulty(self, current_generation):
        """Adjust difficulty based on recent performance."""
        if not self.should_adjust_difficulty(current_generation):
            return

        # Get recent performance
        recent_performance = self.performance_history[-self.config['performance_window']:]

        if len(recent_performance) < 3:
            return

        # Calculate average performance metrics
        avg_win_rate = np.mean([p['win_rate'] for p in recent_performance])
        avg_score = np.mean([p['avg_score'] for p in recent_performance])

        # Get target performance
        targets = self.calculate_target_performance()

        # Calculate difficulty adjustment
        win_rate_error = targets['target_win_rate'] - avg_win_rate
        score_error = (targets['target_score_range'][1] - avg_score) / targets['target_score_range'][1]

        # Adjust difficulty
        difficulty_change = 0.0

        if abs(win_rate_error) > 0.1:  # If win rate is off by more than 10%
            difficulty_change += win_rate_error * 0.2

        if abs(score_error) > 0.2:  # If score is off by more than 20%
            difficulty_change += score_error * 0.1

        # Apply difficulty change
        old_difficulty = self.current_difficulty
        self.current_difficulty += difficulty_change

        # Clamp difficulty to valid range
        self.current_difficulty = max(0.5, min(2.0, self.current_difficulty))

        # Record adjustment
        self.adjustment_history.append({
            'generation': current_generation,
            'old_difficulty': old_difficulty,
            'new_difficulty': self.current_difficulty,
            'win_rate_error': win_rate_error,
            'score_error': score_error
        })

        # Print adjustment info
        if abs(difficulty_change) > 0.05:  # Only print significant changes
            print(f"\n🎯 Difficulty adjusted: {old_difficulty:.2f} → {self.current_difficulty:.2f}")
            print(f"   Win rate: {avg_win_rate:.2f} (target: {targets['target_win_rate']:.2f})")
            print(f"   Avg score: {avg_score:.0f}")

    def get_game_config(self):
        """Get game configuration based on current difficulty."""
        base_config = GAME_CONFIG.copy()

        # Adjust board size based on difficulty
        if self.config['enabled']:
            difficulty_range = self.config['difficulty_range']
            board_size = int(difficulty_range['min_board_size'] +
                           (difficulty_range['max_board_size'] - difficulty_range['min_board_size']) *
                           (self.current_difficulty - 0.5) / 1.5)
            base_config['board_size'] = max(3, min(6, board_size))

        return base_config

    def get_spawn_probability(self):
        """Get spawn probability for 4-tiles based on difficulty."""
        if not self.config['enabled']:
            return 0.1  # Default 10%

        difficulty_range = self.config['difficulty_range']

        # Higher difficulty = higher probability of spawning 4
        spawn_prob = (difficulty_range['min_spawn_4_probability'] +
                     (difficulty_range['max_spawn_4_probability'] - difficulty_range['min_spawn_4_probability']) *
                     (self.current_difficulty - 0.5) / 1.5)

        return max(0.05, min(0.2, spawn_prob))
```

#### Method 2: Adaptive spawning difficulty
```python
class AdaptiveSpawningManager:
    """Manages adaptive spawning difficulty."""

    def __init__(self):
        self.spawn_history = []
        self.performance_targets = {
            'easy': {'target_score': 1000, 'spawn_4_prob': 0.05},
            'medium': {'target_score': 2000, 'spawn_4_prob': 0.1},
            'hard': {'target_score': 4000, 'spawn_4_prob': 0.15}
        }
        self.current_difficulty = 'medium'

    def update_spawn_history(self, game_result):
        """Update history of spawn patterns and game results."""
        self.spawn_history.append({
            'spawn_4_prob': game_result.get('spawn_4_probability', 0.1),
            'final_score': game_result.get('final_score', 0),
            'max_tile': game_result.get('max_tile', 2),
            'game_length': game_result.get('game_length', 0)
        })

    def adjust_spawn_probability(self, recent_performance):
        """Adjust spawn probability based on recent performance."""
        if len(self.spawn_history) < 10:
            return 0.1  # Default probability

        recent_games = self.spawn_history[-10:]
        avg_score = np.mean([g['final_score'] for g in recent_games])

        target = self.performance_targets[self.current_difficulty]

        if avg_score < target['target_score'] * 0.8:
            # Performance too low, make easier
            new_prob = target['spawn_4_prob'] * 0.7
            self.current_difficulty = 'easy' if self.current_difficulty == 'medium' else self.current_difficulty
        elif avg_score > target['target_score'] * 1.2:
            # Performance too high, make harder
            new_prob = target['spawn_4_prob'] * 1.3
            self.current_difficulty = 'hard' if self.current_difficulty == 'medium' else self.current_difficulty
        else:
            new_prob = target['spawn_4_prob']

        return max(0.05, min(0.2, new_prob))
```

## TODO: Add board symmetry detection parameters

### What it means:
Configure parameters for detecting and handling board symmetries to reduce state space.

### Why it's important:
- Reduces effective state space size
- Improves training efficiency
- Makes AI rotation-invariant
- Prevents redundant learning

### How to implement:

#### Method 1: Symmetry detection configuration
```python
# Add to config.py
SYMMETRY_CONFIG = {
    'enabled': True,
    'detection_methods': {
        'rotation': True,      # Detect 90° rotations
        'reflection': True,    # Detect horizontal/vertical reflections
        'diagonal': False      # Detect diagonal reflections (more complex)
    },
    'canonical_representation': {
        'method': 'lexicographic',  # Options: 'lexicographic', 'center_based', 'corner_based'
        'cache_size': 10000,        # Size of symmetry cache
        'cache_enabled': True
    },
    'augmentation': {
        'enabled': True,
        'use_symmetric_states': True,    # Use symmetric states for training
        'symmetric_batch_ratio': 0.3,   # 30% of batch from symmetric states
        'max_symmetries_per_state': 8   # Maximum symmetric states per original
    },
    'performance_optimization': {
        'lazy_evaluation': True,     # Only compute symmetries when needed
        'parallel_processing': True, # Use multiple cores for symmetry detection
        'precompute_common': True   # Precompute common symmetric patterns
    }
}

class SymmetryManager:
    """Manages board symmetry detection and handling."""

    def __init__(self, symmetry_config):
        self.config = symmetry_config
        self.symmetry_cache = {} if symmetry_config['canonical_representation']['cache_enabled'] else None
        self.cache_hits = 0
        self.cache_misses = 0

    def detect_board_symmetries(self, board):
        """Detect all symmetric variations of a board."""
        symmetries = set()

        # Add original
        symmetries.add(tuple(board.flatten()))

        if self.config['detection_methods']['rotation']:
            # Add rotations
            rotated = board
            for _ in range(3):  # 90°, 180°, 270°
                rotated = np.rot90(rotated)
                symmetries.add(tuple(rotated.flatten()))

        if self.config['detection_methods']['reflection']:
            # Add reflections
            symmetries.add(tuple(np.fliplr(board).flatten()))  # Horizontal
            symmetries.add(tuple(np.flipud(board).flatten()))  # Vertical
            symmetries.add(tuple(np.flipud(np.fliplr(board)).flatten()))  # Both

        if self.config['detection_methods']['diagonal']:
            # Add diagonal reflections
            symmetries.add(tuple(np.transpose(board).flatten()))  # Main diagonal
            symmetries.add(tuple(np.fliplr(np.transpose(board)).flatten()))  # Anti-diagonal

        return list(symmetries)

    def get_canonical_board(self, board):
        """Get canonical representation of board."""
        if self.config['canonical_representation']['cache_enabled']:
            board_tuple = tuple(board.flatten())
            if board_tuple in self.symmetry_cache:
                self.cache_hits += 1
                return self.symmetry_cache[board_tuple]
            self.cache_misses += 1

        # Get all symmetries
        symmetries = self.detect_board_symmetries(board)

        # Find canonical representation
        canonical = None
        method = self.config['canonical_representation']['method']

        if method == 'lexicographic':
            canonical = min(symmetries)
        elif method == 'center_based':
            canonical = self._center_based_canonical(symmetries, board.shape)
        elif method == 'corner_based':
            canonical = self._corner_based_canonical(symmetries, board.shape)

        canonical_board = np.array(canonical).reshape(board.shape)

        # Cache result
        if self.config['canonical_representation']['cache_enabled']:
            if len(self.symmetry_cache) < self.config['canonical_representation']['cache_size']:
                self.symmetry_cache[board_tuple] = canonical_board

        return canonical_board

    def _center_based_canonical(self, symmetries, board_shape):
        """Get canonical representation based on center tile value."""
        # Prefer symmetries with larger center tile
        def center_score(symmetry_tuple):
            center_idx = len(symmetry_tuple) // 2
            return symmetry_tuple[center_idx]

        return max(symmetries, key=center_score)

    def _corner_based_canonical(self, symmetries, board_shape):
        """Get canonical representation based on corner tile values."""
        # Prefer symmetries with larger corner tiles
        def corner_score(symmetry_tuple):
            board_size = int(np.sqrt(len(symmetry_tuple)))
            corners = [
                symmetry_tuple[0],  # Top-left
                symmetry_tuple[board_size-1],  # Top-right
                symmetry_tuple[-board_size],  # Bottom-left
                symmetry_tuple[-1]  # Bottom-right
            ]
            return sum(corners)

        return max(symmetries, key=corner_score)

    def get_cache_stats(self):
        """Get symmetry cache statistics."""
        if not self.symmetry_cache:
            return "Cache disabled"

        hit_rate = self.cache_hits / max(self.cache_hits + self.cache_misses, 1)
        return f"Cache hit rate: {hit_rate:.2%} ({self.cache_hits}/{self.cache_hits + self.cache_misses})"
```

## TODO: Add look-ahead heuristic parameters

### What it means:
Configure parameters for look-ahead heuristics to help AI make better strategic decisions.

### Why it's important:
- Improves AI decision-making quality
- Reduces need for extensive training
- Enables strategic thinking
- Mimics human gameplay patterns

### How to implement:

#### Method 1: Look-ahead configuration
```python
# Add to config.py
LOOKAHEAD_CONFIG = {
    'enabled': True,
    'depth': 2,  # How many moves to look ahead
    'beam_width': 3,  # Number of best moves to consider at each level
    'evaluation_functions': {
        'score_heuristic': {
            'weight': 0.4,
            'enabled': True
        },
        'monotonicity_heuristic': {
            'weight': 0.2,
            'enabled': True
        },
        'smoothness_heuristic': {
            'weight': 0.2,
            'enabled': True
        },
        'empty_cells_heuristic': {
            'weight': 0.2,
            'enabled': True
        }
    },
    'search_strategy': {
        'method': 'beam_search',  # Options: 'beam_search', 'mcts', 'minimax'
        'time_limit_ms': 100,     # Maximum time per move decision
        'parallel_evaluation': True
    },
    'pruning': {
        'enabled': True,
        'alpha_beta': True,       # Alpha-beta pruning for minimax
        'transposition_table': True,  # Cache evaluated positions
        'table_size': 10000
    }
}

class LookAheadManager:
    """Manages look-ahead heuristics and evaluation."""

    def __init__(self, lookahead_config):
        self.config = lookahead_config
        self.transposition_table = {} if lookahead_config['pruning']['transposition_table'] else None
        self.evaluation_cache = {}

    def evaluate_board_heuristic(self, board):
        """Evaluate board using configured heuristics."""
        evaluation = 0.0

        for heuristic_name, heuristic_config in self.config['evaluation_functions'].items():
            if not heuristic_config['enabled']:
                continue

            if heuristic_name == 'score_heuristic':
                score = self._score_heuristic(board)
            elif heuristic_name == 'monotonicity_heuristic':
                score = self._monotonicity_heuristic(board)
            elif heuristic_name == 'smoothness_heuristic':
                score = self._smoothness_heuristic(board)
            elif heuristic_name == 'empty_cells_heuristic':
                score = self._empty_cells_heuristic(board)
            else:
                score = 0.0

            evaluation += heuristic_config['weight'] * score

        return evaluation

    def _score_heuristic(self, board):
        """Score-based heuristic (sum of all tiles)."""
        return np.sum(board)

    def _monotonicity_heuristic(self, board):
        """Monotonicity heuristic (prefer increasing/decreasing sequences)."""
        def monotonicity_in_direction(values):
            increases = sum(1 for i in range(len(values)-1) if values[i] < values[i+1])
            decreases = sum(1 for i in range(len(values)-1) if values[i] > values[i+1])
            return abs(increases - decreases) / max(len(values)-1, 1)

        row_monotonicity = sum(monotonicity_in_direction(row) for row in board)
        col_monotonicity = sum(monotonicity_in_direction(col) for col in board.T)

        return (row_monotonicity + col_monotonicity) / (2 * board.shape[0])

    def _smoothness_heuristic(self, board):
        """Smoothness heuristic (prefer similar adjacent tiles)."""
        smoothness = 0.0
        total_pairs = 0

        # Check horizontal pairs
        for row in board:
            for i in range(len(row)-1):
                if row[i] > 0 and row[i+1] > 0:
                    smoothness -= abs(np.log2(row[i]) - np.log2(row[i+1]))
                    total_pairs += 1

        # Check vertical pairs
        for col in board.T:
            for i in range(len(col)-1):
                if col[i] > 0 and col[i+1] > 0:
                    smoothness -= abs(np.log2(col[i]) - np.log2(col[i+1]))
                    total_pairs += 1

        return smoothness / max(total_pairs, 1)

    def _empty_cells_heuristic(self, board):
        """Empty cells heuristic (prefer more empty cells)."""
        empty_cells = np.sum(board == 0)
        total_cells = board.size
        return empty_cells / total_cells

    def get_best_moves_lookahead(self, board, valid_moves):
        """Get best moves using look-ahead search."""
        if not self.config['enabled'] or not valid_moves:
            return valid_moves

        method = self.config['search_strategy']['method']

        if method == 'beam_search':
            return self._beam_search(board, valid_moves)
        elif method == 'mcts':
            return self._mcts_search(board, valid_moves)
        elif method == 'minimax':
            return self._minimax_search(board, valid_moves)
        else:
            return valid_moves

    def _beam_search(self, board, valid_moves):
        """Beam search for best moves."""
        beam_width = self.config['beam_width']
        depth = self.config['depth']

        # Evaluate immediate moves
        move_scores = []
        for move in valid_moves:
            score = self._evaluate_move_lookahead(board, move, depth)
            move_scores.append((move, score))

        # Sort by score and return top moves
        move_scores.sort(key=lambda x: x[1], reverse=True)
        return [move for move, score in move_scores[:beam_width]]

    def _evaluate_move_lookahead(self, board, move, depth):
        """Evaluate a move with look-ahead."""
        if depth <= 0:
            return self.evaluate_board_heuristic(board)

        # Make the move
        temp_board = board.copy()
        if move == 0:  # Up
            temp_board = self._move_up(temp_board)
        elif move == 1:  # Down
            temp_board = self._move_down(temp_board)
        elif move == 2:  # Left
            temp_board = self._move_left(temp_board)
        elif move == 3:  # Right
            temp_board = self._move_right(temp_board)

        # Add random tile
        self._add_random_tile(temp_board)

        # Evaluate resulting position
        return self.evaluate_board_heuristic(temp_board)
```

## Implementation Priority

1. **Start with curriculum learning** - Biggest impact on learning efficiency
2. **Add dynamic difficulty adjustment** - Important for maintaining optimal training conditions
3. **Implement symmetry detection** - Good for reducing state space
4. **Add look-ahead heuristics** - Most complex but very powerful

## Testing Tips

- Test curriculum stages individually before combining
- Monitor difficulty adjustments to ensure they're reasonable
- Verify symmetry detection with known symmetric boards
- Test look-ahead heuristics with simple positions first

## Common Pitfalls

1. **Curriculum too aggressive**: Can cause training instability
2. **Difficulty oscillations**: Can prevent steady learning
3. **Symmetry cache memory**: Can consume too much memory
4. **Look-ahead too deep**: Can be computationally expensive
5. **Heuristic conflicts**: Different heuristics may contradict each other

