# AI 2048 Game with CNN + Genetic Algorithm

An educational AI project that trains a Convolutional Neural Network (CNN) to play the 2048 game using a Genetic Algorithm (GA). This project is designed for students learning AI concepts including neural networks, genetic algorithms, and reinforcement learning.

## 🎯 Project Overview

This project implements an AI that learns to play 2048 through evolutionary computation. The AI uses a simple CNN to evaluate game states and a genetic algorithm to evolve better playing strategies over generations.

### Fixed in this fork (branch `fix/score-config-and-experiments`)

- **Scores were about 4.7× too high.** Checking which moves are legal ran the real merge code, which added every *possible* merge to the score. Over 1,000 seeded random games the old engine reported 5,265 on average; the true score was 1,137. Moves are now simulated by a pure `_slide()` that never changes the game (`tests/test_game_mechanics.py`).
- **`--fitness-config` / `--reward-config` were ignored on the CPU multiprocessing path.** Workers are started with `spawn`, re-import `config.py`, and only saw the defaults. Fitness is now computed in the main process, and workers replay the chosen config files (`tests/test_worker_config.py`).
- **Generation-level early stopping never fired** (its history list was never filled), and `--reward-type` did nothing (removed).
- **New:** `--seed` for reproducible runs, `--mutation-strength`, `benchmark.py`, `plot_training.py`, and measured results in [EXPERIMENTS.md](EXPERIMENTS.md).

### Key Features

- **Customizable Game Environment**: Play on any n×n grid size (default 4×4)
- **CNN Architecture**: Simple sequential model with convolutional and dense layers
- **Genetic Algorithm Training**: Population-based evolution with selection, crossover, and mutation
- **Comprehensive Logging**: Saves training data in JSON, Pickle, and CSV formats
- **Text-based Replay System**: Visualize and analyze AI gameplay
- **Educational Focus**: Includes TODO comments and improvement suggestions for students

## 📁 Project Structure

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
├── pyproject.toml       # Modern Python project configuration
├── .gitignore           # Git ignore file
├── ai-2048-game.plan.md # Implementation plan
└── README.md            # Instructions and improvement suggestions
```

## 🚀 Quick Start

### Why uv?

[uv](https://github.com/astral-sh/uv) is a modern, fast Python package manager that offers:

- **🚀 Speed**: 10-100x faster than pip for package installation
- **🔒 Reliability**: Better dependency resolution and lock files
- **🛠️ Developer Experience**: Built-in virtual environment management
- **📦 Modern**: Uses modern Python packaging standards (pyproject.toml)
- **🎯 Simplicity**: Single tool for environment and package management

For students learning Python and AI, uv provides a more reliable and faster development experience.

### Installation

#### Option 1: Using uv (Recommended - Fast & Modern)

1. **Install uv** (if not already installed):
   ```bash
   # On Windows
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   # On macOS/Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone or download the project files**

3. **Create virtual environment and install dependencies:**
   ```bash
   # Create environment and install dependencies
   uv venv --python 3.11
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   uv pip install -r requirements.txt

   # Or install with optional dependencies
   uv pip install -e ".[all]"  # Install everything including dev tools
   uv pip install -e ".[viz]"  # Install with visualization tools
   ```

#### Option 2: Using pip (Traditional)

1. **Clone or download the project files**
2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Basic Usage

1. **Train the AI:**
   ```bash
   # Using uv (recommended)
   uv run python train.py

   # Or traditional Python
   python train.py
   ```

2. **Replay saved games:**
   ```bash
   # Using uv (recommended)
   uv run python replay.py --latest

   # Or traditional Python
   python replay.py --latest
   ```

3. **Customize training:**
   ```bash
   uv run python train.py --generations 100 --population 50 --board-size 4
   uv run python train.py --ga-config light.py --mutation-strength 0.02 --seed 0
   ```
   `--seed` makes a run reproducible (same seed → same metrics), with or without multiprocessing.

4. **Measure a player on fixed, seeded games** (every policy gets the same tiles):
   ```bash
   uv run python benchmark.py --policy random corner greedy --games 1000
   uv run python benchmark.py --policy model --model training_data/<experiment>/generation_0100_model.pkl
   ```

5. **Plot learning curves** (one to three runs):
   ```bash
   uv run python plot_training.py training_data/<experiment> --out curve.png
   ```

## ⚙️ Configuration

Edit `config.py` to customize:

### Game Settings
- **Board Size**: Change `board_size` for different grid sizes (3×3, 5×5, etc.)
- **Reward System**: a reward function in `configs/reward/` (load with `--reward-config`). It is computed every move and saved with replays; the genetic algorithm itself selects on **fitness**, not on this reward
- **Fitness**: a fitness function in `configs/fitness/` (load with `--fitness-config`)
- **Max Moves**: Set maximum moves per game

### Genetic Algorithm Settings
- **Population Size**: Number of AI agents (default: 30)
- **Generations**: Training iterations (default: 80)
- **Mutation Rate**: Probability of weight mutations (default: 0.1)
- **Games per Agent**: Evaluation games per generation (default: 5)

### Model Architecture
- **CNN Layers**: Modify convolutional and dense layers
- **Dropout Rate**: Regularization strength
- **Activation Functions**: Change activation types

## 🎮 Game Environment

The `Game2048` class provides:
- Customizable n×n board size
- Score tracking and move validation
- Multiple reward functions
- Game state representation for CNN input

### Example Usage:
```python
from game2048 import Game2048

game = Game2048(board_size=4)
state = game.reset()
state, reward, done, info = game.step(action)  # action: 0-3 (up,down,left,right)
```

## 🧠 CNN Model

The `CNN2048` class implements:
- Simple sequential architecture
- Input: n×n×1 (log-transformed board values)
- Output: 4 action probabilities (up, down, left, right)
- Weight mutation and crossover for GA operations

### Architecture:
```
Input (n×n×1) → Conv2D → Conv2D → Flatten → Dense → Dense → Output (4)
```

## 🧬 Genetic Algorithm

The `GeneticTrainer` class manages:
- Population initialization and evaluation
- Tournament selection for parent selection
- Weight crossover and mutation operations
- Fitness-based evolution over generations

### Fitness Function:
```
Fitness = avg_score × 0.7 + max_tile × 100 × 0.2 + avg_moves × 0.1
```

## 📊 Training and Data

### Training Process:
1. Initialize random population of CNN models
2. Evaluate each model by playing games
3. Select best performers as parents
4. Create offspring through crossover and mutation
5. Repeat for specified generations

### Saved Data:
- **JSON**: Best game states and move sequences
- **Pickle**: Model weights for top performers
- **CSV**: Training metrics (scores, fitness, diversity)

### Training Output:
```
=== Generation 10 Summary ===
Best Fitness: 1250.45
Worst Fitness: 890.23
Average Fitness: 1050.67
Best Model - Score: 1250.5, Max Tile: 512, Moves: 245.2
```

## 🔍 Replay System

Analyze AI gameplay with the replay system:

```bash
# Replay latest experiment
python replay.py --latest

# Replay specific file
python replay.py --file training_data/experiment_20240101_120000/generation_0050_games_20240101_120000.json

# Analyze game statistics
python replay.py --latest --analyze
```

## 🎓 Educational Improvements

### Beginner Level (Easy)
- **Tune hyperparameters**: Adjust mutation rate, population size, learning rate
- **Experiment with rewards**: Try different reward functions (score, combine, survival)
- **Modify CNN architecture**: Add/remove layers, change filter sizes
- **Board size experiments**: Try 3×3 or 5×5 boards

### Intermediate Level (Moderate)
- **Better selection strategies**: Implement roulette wheel or rank-based selection
- **Population diversity**: Add diversity maintenance mechanisms
- **Hybrid fitness functions**: Combine multiple objectives
- **State augmentation**: Add board rotations/reflections for data augmentation

### Advanced Level (Challenging)
- **Gradient-based fine-tuning**: Combine GA with gradient descent
- **Multi-objective optimization**: Optimize score + efficiency simultaneously
- **Experience replay**: Add memory buffer for learning from past games
- **Ensemble methods**: Create voting systems with multiple models
- **Advanced architectures**: Implement ResNet, attention mechanisms

## 🛠️ Development Workflow with uv

### Setting up Development Environment

```bash
# Clone the project
git clone <repository-url>
cd ai2048

# Create virtual environment with uv
uv venv

# Activate environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install project in development mode with all dependencies
uv pip install -e ".[dev,all]"

# Run tests
uv run pytest

# Format code
uv run black .

# Type checking
uv run mypy .
```

### Adding New Dependencies

```bash
# Add runtime dependency
uv add package-name

# Add development dependency
uv add --dev package-name

# Add optional dependency group
uv add --optional viz package-name

# Update pyproject.toml and requirements.txt will be updated automatically
```

### Environment Management

```bash
# Create new environment with specific Python version
uv venv --python 3.11

# Sync environment from pyproject.toml
uv sync

# Show installed packages
uv pip list

# Export requirements
uv pip freeze > requirements.txt
```

## 🐛 Common Issues

### Installation Problems
- **TensorFlow issues**: Try `uv add tensorflow-cpu` for CPU-only version
- **Version conflicts**: Use virtual environments to isolate dependencies
- **uv not found**: Make sure uv is installed and in your PATH
- **Permission errors**: On Windows, run PowerShell as Administrator for uv installation

### Training Problems
- **Low performance**: Increase population size or generations
- **No improvement**: Adjust mutation rate or reward function
- **Memory issues**: Reduce population size or board size

### Performance Tips
- **GPU acceleration**: Install `uv add tensorflow-gpu` for faster training
- **Parallel evaluation**: Modify code to evaluate models in parallel
- **Early stopping**: generation-level early stopping is in `configs/training/` (`configs/training/ablation.py` turns it off for comparable runs)
- **uv speed**: Use `uv run` for faster script execution
- **Environment caching**: uv caches packages for faster reinstalls

## 📈 Measured Results

The numbers this section used to show were measured with the old scoring, which was about 4.7× too high. Measured on the fixed engine (details and commands in [EXPERIMENTS.md](EXPERIMENTS.md)):

| Player (same 100 seeded games) | Mean score |
|---|---|
| Random legal moves | 991 ± 46 |
| Corner rule (left > up > right > down) | 2,321 ± 114 |
| Greedy (most points this move) | 3,276 ± 181 |
| GA, `light` config, best checkpoint of 100 generations | 2,396 ± 130 |
| GA, `light` config, final network after 100 generations | 805 – 1,372 |

With the `light` configuration the population's fitness does not improve. A new network barely prefers any move, so a 5-game fitness is mostly luck: the same networks evaluated twice correlate at only r = 0.06. EXPERIMENTS.md shows the diagnosis and what would likely help. A good first project for a student.

## 🤝 Contributing

This is an educational project! Feel free to:
- Add new reward functions
- Implement different CNN architectures
- Experiment with GA variants
- Add visualization tools
- Improve the replay system

## 📚 Learning Resources

- **Genetic Algorithms**: [Introduction to Genetic Algorithms](https://www.tutorialspoint.com/genetic_algorithms/)
- **CNN Basics**: [Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/)
- **2048 Game**: [2048 Game Rules](https://en.wikipedia.org/wiki/2048_(video_game))
- **Reinforcement Learning**: [RL Introduction](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)

## 📝 TODO List

### Core Improvements
- [ ] Add look-ahead heuristics for better decision making
- [ ] Implement board symmetry detection for state augmentation
- [ ] Add undo functionality for replay system
- [ ] Create GUI visualization (pygame/tkinter)

### Advanced Features
- [ ] Implement curriculum learning
- [ ] Add dynamic difficulty adjustment
- [ ] Create model ensemble with voting
- [ ] Add real-time training monitoring

### Educational Enhancements
- [ ] Add interactive tutorials
- [ ] Create visualization tools for GA process
- [ ] Implement model comparison utilities
- [ ] Add performance benchmarking tools

---

**Happy Learning!** 🎮🤖

This project is designed to be educational and expandable. Start with the basic functionality and gradually implement the suggested improvements to deepen your understanding of AI and machine learning concepts.
