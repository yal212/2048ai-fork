# AI 2048 Game with CNN + Genetic Algorithm

## Project Structure

```
ai2048/
├── game2048.py          # Core game environment (n×n grid, score tracking)
├── cnn_model.py         # Simple CNN model with 4 outputs
├── genetic_algorithm.py # GA trainer with customizable population/generations
├── train.py             # Training script with data saving
├── replay.py            # Replay saved games in console
├── config.py            # Customizable parameters (board size, rewards, GA params)
├── utils.py             # Helper functions (save/load data)
├── requirements.txt     # Dependencies (numpy, tensorflow/keras)
└── README.md            # Instructions and improvement suggestions
```

## Core Components

### 1. Game Environment (`game2048.py`)

- `Game2048` class with customizable n×n board (default 4×4)
- Methods: `reset()`, `step(action)`, `get_state()`, `is_game_over()`
- Score tracking and move validation
- Return rewards based on: score increase, tile combinations, or custom formula
- **TODO areas**: Add look-ahead heuristics, board symmetry detection

### 2. CNN Model (`cnn_model.py`)

- Simple Sequential model:
  - Input: n×n×1 (raw board values, log-transformed)
  - 2-3 Conv2D layers with ReLU
  - Flatten layer
  - 1-2 Dense layers
  - Output: 4 neurons (up, down, left, right) with softmax
- **TODO areas**: Experiment with different architectures, add batch normalization, try residual connections

### 3. Genetic Algorithm (`genetic_algorithm.py`)

- `GeneticTrainer` class with customizable:
  - Population size (default: 20-50)
  - Number of generations (default: 50-100)
  - Mutation rate
  - Crossover strategy
- Fitness function based on game score + max tile reached
- Tournament selection for parent selection
- Weight mutation and crossover operations
- **TODO areas**: Implement elitism strategy, adaptive mutation rates, multi-objective fitness

### 4. Configuration (`config.py`)

- Centralized config for:
  - Board size (n×n)
  - Reward types: 'score', 'combine', 'survival', 'custom'
  - GA parameters: population, generations, mutation_rate
  - Training parameters: games_per_agent, max_moves
- **TODO areas**: Add curriculum learning params, dynamic difficulty adjustment

### 5. Training Script (`train.py`)

- Train AI using GA
- Save data every N generations:
  - **JSON**: Best game states, move sequences, generation stats
  - **Pickle**: Model weights for top performers
  - **CSV**: Training metrics (avg score, max tile, best fitness per generation)
- Progress visualization in console
- **TODO areas**: Add tensorboard logging, parallel fitness evaluation

### 6. Replay System (`replay.py`)

- Load saved game states from JSON
- Text-based console visualization
- Step-by-step or automatic playback
- Display score and move history
- **TODO areas**: Add speed control, rewind functionality

## Key Improvement Areas for Students

### Beginner Level

- Tune hyperparameters (learning rate analogs in GA: mutation rate, population size)
- Experiment with different reward functions
- Modify CNN architecture (add/remove layers, change filters)

### Intermediate Level

- Implement better parent selection strategies (roulette wheel, rank-based)
- Add diversity maintenance in population
- Create hybrid fitness functions
- Implement board state augmentation (rotations, reflections)

### Advanced Level

- Combine GA with gradient-based fine-tuning
- Implement multi-objective optimization (score + efficiency)
- Add memory replay buffer for experience
- Create ensemble of models with voting

## File Implementation Order

1. `config.py` - Define all parameters
2. `game2048.py` - Core game logic
3. `cnn_model.py` - Neural network model
4. `genetic_algorithm.py` - GA training logic
5. `utils.py` - Save/load helpers
6. `train.py` - Main training script
7. `replay.py` - Visualization script
8. `requirements.txt` - Dependencies
9. `README.md` - Documentation and student guide

### To-dos

- [x] Create config.py with customizable parameters for board size, rewards, and GA settings
- [x] Implement game2048.py with n×n grid, score tracking, and move validation
- [x] Build cnn_model.py with simple sequential CNN architecture
- [x] Implement genetic_algorithm.py with population management, selection, crossover, and mutation
- [x] Create utils.py for saving/loading JSON, pickle, and CSV data
- [x] Build train.py to orchestrate GA training with data logging
- [x] Implement replay.py for text-based game visualization
- [x] Create requirements.txt and README.md with setup instructions and improvement suggestions

- [x] Add early stop in evaluation.
- [x] keep parent
continue train on population
custom config/reward/fitness function pack
negative reward on invalid move
版面大小固定象限