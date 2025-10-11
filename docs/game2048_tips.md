# Game Environment Implementation Tips

## Overview
The `game2048.py` file contains the core game logic. This guide provides detailed explanations and implementation hints for all TODO items.

## TODO: Add look-ahead heuristics for better AI training

### What it means:
Look-ahead heuristics allow the AI to evaluate multiple moves ahead, not just the immediate next move.

### Why it's important:
- Helps AI make better strategic decisions
- Reduces the need for extensive training
- Mimics how humans play 2048 (thinking ahead)

### How to implement:

#### Method 1: Simple 1-step look-ahead
```python
def get_lookahead_reward(self, action: int, depth: int = 1) -> float:
    """
    Calculate reward considering future moves.

    Args:
        action: Action to evaluate
        depth: How many moves to look ahead

    Returns:
        Combined reward from current and future moves
    """
    if depth <= 0:
        return 0.0

    # Store current state
    original_board = self.board.copy()
    original_score = self.score
    original_max_tile = self.max_tile

    # Make the move
    valid_move = self._make_move(action)
    if not valid_move:
        return -10.0  # Penalty for invalid moves

    # Add random tile
    self._add_random_tile()

    # Calculate immediate reward
    immediate_reward = self.score - original_score

    # Look ahead to best possible next move
    future_reward = 0.0
    if depth > 1:
        best_future_reward = -float('inf')
        for next_action in range(4):
            future_reward = self.get_lookahead_reward(next_action, depth - 1)
            best_future_reward = max(best_future_reward, future_reward)
        future_reward = best_future_reward

    # Restore original state
    self.board = original_board
    self.score = original_score
    self.max_tile = original_max_tile

    # Combine rewards (immediate + discounted future)
    discount_factor = 0.7  # How much to value future rewards
    return immediate_reward + discount_factor * future_reward
```

#### Method 2: Monte Carlo Tree Search (Advanced)
```python
import random
from collections import defaultdict

class MCTSNode:
    def __init__(self, game_state, parent=None, action=None):
        self.game_state = game_state
        self.parent = parent
        self.action = action
        self.children = []
        self.visits = 0
        self.total_reward = 0.0
        self.untried_actions = list(range(4))

    def is_fully_expanded(self):
        return len(self.untried_actions) == 0

    def is_terminal(self):
        return self.game_state.is_game_over()

    def ucb1_score(self, c_param=1.414):
        """Upper Confidence Bound score for node selection."""
        if self.visits == 0:
            return float('inf')

        exploitation = self.total_reward / self.visits
        exploration = c_param * (2 * math.log(self.parent.visits) / self.visits) ** 0.5
        return exploitation + exploration

    def best_child(self, c_param=1.414):
        return max(self.children, key=lambda x: x.ucb1_score(c_param))

def mcts_lookahead(game, iterations=100):
    """
    Monte Carlo Tree Search for move evaluation.

    Args:
        game: Current game state
        iterations: Number of MCTS iterations

    Returns:
        Best action based on MCTS evaluation
    """
    root = MCTSNode(game)

    for _ in range(iterations):
        # Selection: Choose best path to leaf
        node = root
        while not node.is_terminal() and node.is_fully_expanded():
            node = node.best_child()

        # Expansion: Add new child if possible
        if not node.is_terminal() and not node.is_fully_expanded():
            action = random.choice(node.untried_actions)
            node.untried_actions.remove(action)

            # Create new game state
            new_game = Game2048()
            new_game.board = node.game_state.board.copy()
            new_game.score = node.game_state.score
            new_game.max_tile = node.game_state.max_tile

            # Make the move
            if new_game._make_move(action):
                new_game._add_random_tile()
                child = MCTSNode(new_game, parent=node, action=action)
                node.children.append(child)
                node = child

        # Simulation: Play random game to completion
        reward = simulate_random_game(node.game_state)

        # Backpropagation: Update all ancestors
        while node is not None:
            node.visits += 1
            node.total_reward += reward
            node = node.parent

    # Return action with highest average reward
    if root.children:
        best_child = max(root.children, key=lambda x: x.total_reward / x.visits)
        return best_child.action
    else:
        return random.choice(range(4))

def simulate_random_game(game):
    """Simulate random play until game over."""
    temp_game = Game2048()
    temp_game.board = game.board.copy()
    temp_game.score = game.score
    temp_game.max_tile = game.max_tile

    moves = 0
    while not temp_game.is_game_over() and moves < 1000:
        valid_moves = temp_game.get_valid_moves()
        if not valid_moves:
            break

        action = random.choice(valid_moves)
        temp_game.step(action)
        moves += 1

    return temp_game.score
```

### Integration with existing code:
```python
# In Game2048 class
def step_with_lookahead(self, action: int, use_mcts: bool = False) -> Tuple[np.ndarray, float, bool, dict]:
    """Enhanced step function with look-ahead capabilities."""
    if use_mcts:
        # Use MCTS to find best action
        best_action = mcts_lookahead(self, iterations=50)
        return self.step(best_action)
    else:
        # Use simple look-ahead
        lookahead_reward = self.get_lookahead_reward(action, depth=2)
        state, reward, done, info = self.step(action)

        # Combine immediate and look-ahead rewards
        combined_reward = reward + 0.3 * lookahead_reward
        return state, combined_reward, done, info
```

## TODO: Add board symmetry detection for state augmentation

### What it means:
Recognize when board states are rotations or reflections of each other, reducing the effective state space.

### Why it's important:
- Reduces training time by avoiding duplicate states
- Improves generalization by recognizing equivalent positions
- Makes the AI more rotation-invariant

### How to implement:

#### Method 1: Board rotation functions
```python
def get_board_rotations(self, board: np.ndarray) -> List[np.ndarray]:
    """
    Get all 4 rotations of the board.

    Args:
        board: Game board

    Returns:
        List of rotated boards
    """
    rotations = []
    current_board = board.copy()

    for _ in range(4):
        rotations.append(current_board.copy())
        current_board = np.rot90(current_board)

    return rotations

def get_board_reflections(self, board: np.ndarray) -> List[np.ndarray]:
    """
    Get horizontal and vertical reflections of the board.

    Args:
        board: Game board

    Returns:
        List of reflected boards
    """
    return [
        board.copy(),  # Original
        np.fliplr(board),  # Horizontal flip
        np.flipud(board),  # Vertical flip
        np.flipud(np.fliplr(board))  # Both flips
    ]

def get_all_symmetries(self, board: np.ndarray) -> List[np.ndarray]:
    """
    Get all symmetric variations of the board (rotations + reflections).

    Args:
        board: Game board

    Returns:
        List of all symmetric boards
    """
    symmetries = set()

    # Add all rotations
    for rotation in self.get_board_rotations(board):
        symmetries.add(tuple(rotation.flatten()))

    # Add all reflections
    for reflection in self.get_board_reflections(board):
        symmetries.add(tuple(reflection.flatten()))

    # Convert back to board format
    return [np.array(board_tuple).reshape(board.shape) for board_tuple in symmetries]
```

#### Method 2: Canonical board representation
```python
def get_canonical_board(self, board: np.ndarray) -> np.ndarray:
    """
    Get canonical representation of board (smallest lexicographic order).

    Args:
        board: Game board

    Returns:
        Canonical board representation
    """
    all_symmetries = self.get_all_symmetries(board)

    # Find the lexicographically smallest representation
    canonical = all_symmetries[0]
    for symmetry in all_symmetries[1:]:
        if tuple(symmetry.flatten()) < tuple(canonical.flatten()):
            canonical = symmetry

    return canonical

def is_equivalent_state(self, board1: np.ndarray, board2: np.ndarray) -> bool:
    """
    Check if two boards are equivalent under rotation/reflection.

    Args:
        board1: First board
        board2: Second board

    Returns:
        True if boards are equivalent
    """
    canonical1 = self.get_canonical_board(board1)
    canonical2 = self.get_canonical_board(board2)

    return np.array_equal(canonical1, canonical2)
```

#### Method 3: State augmentation for training
```python
def augment_game_state(self, state: np.ndarray, action: int) -> List[Tuple[np.ndarray, int]]:
    """
    Generate augmented states for training.

    Args:
        state: Original game state
        action: Original action

    Returns:
        List of (augmented_state, transformed_action) tuples
    """
    board = state.reshape(self.board_size, self.board_size)
    augmented_states = []

    # Generate all symmetric states
    symmetries = self.get_all_symmetries(board)

    for i, symmetric_board in enumerate(symmetries):
        # Transform action based on rotation/reflection
        transformed_action = self.transform_action(action, i)

        # Convert back to state format
        symmetric_state = symmetric_board.reshape(self.board_size, self.board_size, 1)

        augmented_states.append((symmetric_state, transformed_action))

    return augmented_states

def transform_action(self, action: int, symmetry_index: int) -> int:
    """
    Transform action based on board symmetry.

    Args:
        action: Original action (0=up, 1=down, 2=left, 3=right)
        symmetry_index: Index of symmetry transformation

    Returns:
        Transformed action
    """
    # Action mapping for different transformations
    # 0: original, 1: 90° rotation, 2: 180° rotation, 3: 270° rotation
    # 4: horizontal flip, 5: vertical flip, 6: diagonal flip, 7: anti-diagonal flip

    action_mappings = {
        0: [0, 1, 2, 3],  # original
        1: [2, 3, 1, 0],  # 90° rotation
        2: [1, 0, 3, 2],  # 180° rotation
        3: [3, 2, 0, 1],  # 270° rotation
        4: [0, 1, 3, 2],  # horizontal flip
        5: [1, 0, 2, 3],  # vertical flip
        6: [2, 3, 0, 1],  # diagonal flip
        7: [3, 2, 1, 0],  # anti-diagonal flip
    }

    if symmetry_index < len(action_mappings):
        return action_mappings[symmetry_index][action]
    else:
        return action
```

### Integration with CNN model:
```python
# In CNN model training
def train_with_augmentation(self, states, actions, rewards):
    """Train model with augmented states."""
    augmented_data = []

    for state, action, reward in zip(states, actions, rewards):
        # Get original data
        augmented_data.append((state, action, reward))

        # Add augmented states
        game = Game2048()
        game.board = state.reshape(game.board_size, game.board_size)

        augmented_states = game.augment_game_state(state, action)
        for aug_state, aug_action in augmented_states:
            augmented_data.append((aug_state, aug_action, reward))

    # Train with augmented dataset
    return self.train_on_augmented_data(augmented_data)
```

## TODO: Add undo functionality for replay system

### What it means:
Allow stepping backward through game moves for better analysis and replay.

### Why it's important:
- Better game analysis and debugging
- Interactive replay system
- Helps understand AI decision-making

### How to implement:

#### Method 1: Move history with undo
```python
class Game2048WithUndo(Game2048):
    def __init__(self, board_size: int = None):
        super().__init__(board_size)
        self.move_history = []  # Store complete game states
        self.current_move = 0   # Current position in history

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """Enhanced step with history tracking."""
        # Store complete state before move
        state_snapshot = {
            'board': self.board.copy(),
            'score': self.score,
            'max_tile': self.max_tile,
            'move_count': self.move_count,
            'total_tiles_combined': self.total_tiles_combined,
            'action': action,
            'timestamp': time.time()
        }

        # Make the move
        state, reward, done, info = super().step(action)

        # Add to history
        self.move_history.append(state_snapshot)
        self.current_move = len(self.move_history) - 1

        return state, reward, done, info

    def undo(self, steps: int = 1) -> bool:
        """
        Undo the last move(s).

        Args:
            steps: Number of moves to undo

        Returns:
            True if undo was successful
        """
        if self.current_move < steps:
            return False  # Can't undo that many steps

        # Move back in history
        self.current_move -= steps

        # Restore state
        if self.current_move >= 0:
            snapshot = self.move_history[self.current_move]
            self.board = snapshot['board'].copy()
            self.score = snapshot['score']
            self.max_tile = snapshot['max_tile']
            self.move_count = snapshot['move_count']
            self.total_tiles_combined = snapshot['total_tiles_combined']

            # Update game over status
            self.game_over = self._is_game_over()

            return True
        else:
            # Reset to initial state
            return self.reset()

    def redo(self, steps: int = 1) -> bool:
        """
        Redo the next move(s) from history.

        Args:
            steps: Number of moves to redo

        Returns:
            True if redo was successful
        """
        if self.current_move + steps >= len(self.move_history):
            return False  # Can't redo that many steps

        # Move forward in history
        for _ in range(steps):
            self.current_move += 1
            snapshot = self.move_history[self.current_move]

            # Restore state
            self.board = snapshot['board'].copy()
            self.score = snapshot['score']
            self.max_tile = snapshot['max_tile']
            self.move_count = snapshot['move_count']
            self.total_tiles_combined = snapshot['total_tiles_combined']

            # Update game over status
            self.game_over = self._is_game_over()

        return True

    def jump_to_move(self, move_number: int) -> bool:
        """
        Jump to a specific move in history.

        Args:
            move_number: Move number to jump to

        Returns:
            True if jump was successful
        """
        if 0 <= move_number < len(self.move_history):
            self.current_move = move_number
            snapshot = self.move_history[move_number]

            # Restore state
            self.board = snapshot['board'].copy()
            self.score = snapshot['score']
            self.max_tile = snapshot['max_tile']
            self.move_count = snapshot['move_count']
            self.total_tiles_combined = snapshot['total_tiles_combined']

            # Update game over status
            self.game_over = self._is_game_over()

            return True
        return False

    def get_history_info(self) -> dict:
        """Get information about current history state."""
        return {
            'total_moves': len(self.move_history),
            'current_move': self.current_move,
            'can_undo': self.current_move > 0,
            'can_redo': self.current_move < len(self.move_history) - 1,
            'current_score': self.score,
            'current_max_tile': self.max_tile
        }
```

#### Method 2: Enhanced replay system with undo
```python
class InteractiveReplay:
    def __init__(self, game_data: dict):
        self.game = Game2048WithUndo()
        self.game_data = game_data
        self.move_index = 0

        # Initialize game with first state
        if game_data.get('game_states'):
            first_state = game_data['game_states'][0]
            self.game.board = np.array(first_state['board'])
            self.game.score = first_state['score']
            self.game.max_tile = first_state['max_tile']

    def interactive_replay(self):
        """Interactive replay with undo/redo capabilities."""
        print("Interactive Replay Mode")
        print("Commands: n=next, p=previous, j=jump, u=undo, r=redo, q=quit")

        while True:
            self.display_current_state()

            command = input("Command: ").lower().strip()

            if command == 'q':
                break
            elif command == 'n' or command == 'next':
                self.next_move()
            elif command == 'p' or command == 'previous':
                self.previous_move()
            elif command.startswith('j') or command.startswith('jump'):
                try:
                    move_num = int(command.split()[1])
                    self.jump_to_move(move_num)
                except (IndexError, ValueError):
                    print("Usage: j <move_number>")
            elif command == 'u' or command == 'undo':
                self.undo_move()
            elif command == 'r' or command == 'redo':
                self.redo_move()
            else:
                print("Unknown command")

    def display_current_state(self):
        """Display current game state."""
        print(f"\nMove {self.move_index}/{len(self.game_data.get('game_states', []))}")
        print(self.game.render())

        # Show available commands
        print("\nAvailable actions:")
        if self.move_index < len(self.game_data.get('move_history', [])):
            next_action = self.game_data['move_history'][self.move_index]['action']
            print(f"Next: {['Up', 'Down', 'Left', 'Right'][next_action]}")

    def next_move(self):
        """Move to next step in replay."""
        if self.move_index < len(self.game_data.get('move_history', [])):
            move_data = self.game_data['move_history'][self.move_index]
            action = move_data['action']
            self.game.step(action)
            self.move_index += 1

    def previous_move(self):
        """Move to previous step in replay."""
        if self.move_index > 0:
            self.move_index -= 1
            self.jump_to_move(self.move_index)

    def undo_move(self):
        """Undo last move."""
        if self.game.undo():
            self.move_index = max(0, self.move_index - 1)

    def redo_move(self):
        """Redo next move."""
        if self.game.redo():
            self.move_index = min(len(self.game_data.get('move_history', [])), self.move_index + 1)

    def jump_to_move(self, move_number: int):
        """Jump to specific move."""
        if 0 <= move_number <= len(self.game_data.get('game_states', [])):
            self.move_index = move_number
            if move_number < len(self.game_data['game_states']):
                state_data = self.game_data['game_states'][move_number]
                self.game.board = np.array(state_data['board'])
                self.game.score = state_data['score']
                self.game.max_tile = state_data['max_tile']
                self.game.move_count = state_data['move_count']
```

## TODO: Add utility functions for board analysis

### What it means:
Create helper functions to analyze board states for patterns, strategies, and debugging.

### Why it's important:
- Better understanding of AI decision-making
- Debugging training issues
- Identifying successful strategies

### How to implement:

#### Method 1: Board pattern analysis
```python
def analyze_board_patterns(self, board: np.ndarray = None) -> dict:
    """
    Analyze board for common 2048 patterns.

    Args:
        board: Board to analyze (uses current board if None)

    Returns:
        Dictionary of pattern analysis
    """
    if board is None:
        board = self.board

    analysis = {
        'empty_cells': np.sum(board == 0),
        'largest_tile': np.max(board),
        'tile_distribution': {},
        'monotonicity': self._calculate_monotonicity(board),
        'smoothness': self._calculate_smoothness(board),
        'corner_bonus': self._calculate_corner_bonus(board),
        'edge_tiles': self._count_edge_tiles(board),
        'chain_length': self._find_longest_chain(board)
    }

    # Calculate tile distribution
    unique_tiles, counts = np.unique(board, return_counts=True)
    for tile, count in zip(unique_tiles, counts):
        if tile > 0:
            analysis['tile_distribution'][tile] = count

    return analysis

def _calculate_monotonicity(self, board: np.ndarray) -> float:
    """Calculate monotonicity (prefer increasing/decreasing sequences)."""
    def monotonicity_in_direction(values):
        increases = sum(1 for i in range(len(values)-1) if values[i] < values[i+1])
        decreases = sum(1 for i in range(len(values)-1) if values[i] > values[i+1])
        return abs(increases - decreases) / max(len(values)-1, 1)

    row_monotonicity = sum(monotonicity_in_direction(row) for row in board)
    col_monotonicity = sum(monotonicity_in_direction(col) for col in board.T)

    return (row_monotonicity + col_monotonicity) / (2 * self.board_size)

def _calculate_smoothness(self, board: np.ndarray) -> float:
    """Calculate smoothness (prefer similar adjacent tiles)."""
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

def _calculate_corner_bonus(self, board: np.ndarray) -> float:
    """Calculate bonus for having largest tiles in corners."""
    largest_tile = np.max(board)
    if largest_tile <= 0:
        return 0.0

    corner_positions = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
    corner_bonus = 0.0

    for row, col in corner_positions:
        if board[row, col] == largest_tile:
            corner_bonus += 1.0
        elif board[row, col] > 0:
            corner_bonus += 0.5

    return corner_bonus / 4.0

def _count_edge_tiles(self, board: np.ndarray) -> int:
    """Count tiles on the edges of the board."""
    edge_tiles = 0

    # Top and bottom edges
    edge_tiles += np.sum(board[0, :] > 0)
    edge_tiles += np.sum(board[-1, :] > 0)

    # Left and right edges (excluding corners already counted)
    edge_tiles += np.sum(board[1:-1, 0] > 0)
    edge_tiles += np.sum(board[1:-1, -1] > 0)

    return edge_tiles

def _find_longest_chain(self, board: np.ndarray) -> int:
    """Find the longest chain of consecutive powers of 2."""
    def find_chain_length(values):
        max_length = 0
        current_length = 1

        for i in range(1, len(values)):
            if values[i] > 0 and values[i] == values[i-1] * 2:
                current_length += 1
            else:
                max_length = max(max_length, current_length)
                current_length = 1

        return max(max_length, current_length)

    max_chain = 0

    # Check all rows and columns
    for row in board:
        max_chain = max(max_chain, find_chain_length(row))

    for col in board.T:
        max_chain = max(max_chain, find_chain_length(col))

    return max_chain
```

#### Method 2: Strategic analysis
```python
def analyze_strategic_position(self, board: np.ndarray = None) -> dict:
    """
    Analyze strategic position of the board.

    Args:
        board: Board to analyze

    Returns:
        Strategic analysis dictionary
    """
    if board is None:
        board = self.board

    return {
        'snake_pattern_score': self._calculate_snake_pattern_score(board),
        'corner_strategy_score': self._calculate_corner_strategy_score(board),
        'merge_potential': self._calculate_merge_potential(board),
        'space_efficiency': self._calculate_space_efficiency(board),
        'strategic_actions': self._recommend_strategic_actions(board)
    }

def _calculate_snake_pattern_score(self, board: np.ndarray) -> float:
    """Calculate how well the board follows snake pattern."""
    # Snake pattern: largest tiles in corners, decreasing toward center
    size = board.shape[0]
    expected_positions = []

    # Define snake pattern positions
    for i in range(size):
        for j in range(size):
            expected_positions.append((i, j))

    # Sort by snake pattern priority (corners first, then edges, then center)
    def snake_priority(pos):
        i, j = pos
        center = size // 2
        distance_from_center = abs(i - center) + abs(j - center)

        # Corner bonus
        if (i == 0 or i == size-1) and (j == 0 or j == size-1):
            return -100  # Highest priority
        elif i == 0 or i == size-1 or j == 0 or j == size-1:
            return -50   # Edge priority
        else:
            return -distance_from_center

    expected_positions.sort(key=snake_priority)

    # Get tile values in current board
    tile_values = []
    for row in board:
        for tile in row:
            if tile > 0:
                tile_values.append(tile)

    tile_values.sort(reverse=True)

    # Calculate how well current tiles match expected positions
    score = 0.0
    for i, (row, col) in enumerate(expected_positions[:len(tile_values)]):
        if board[row, col] == tile_values[i]:
            score += 1.0
        elif board[row, col] > 0:
            score += 0.5

    return score / max(len(tile_values), 1)

def _calculate_corner_strategy_score(self, board: np.ndarray) -> float:
    """Calculate score for corner-focused strategy."""
    corners = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
    largest_tiles = sorted([tile for row in board for tile in row if tile > 0], reverse=True)

    corner_score = 0.0
    for i, (row, col) in enumerate(corners):
        if i < len(largest_tiles) and board[row, col] == largest_tiles[i]:
            corner_score += 1.0
        elif board[row, col] > 0:
            corner_score += 0.5

    return corner_score / 4.0

def _calculate_merge_potential(self, board: np.ndarray) -> float:
    """Calculate potential for merging tiles."""
    merge_potential = 0.0

    # Check for adjacent equal tiles
    for row in board:
        for i in range(len(row)-1):
            if row[i] > 0 and row[i] == row[i+1]:
                merge_potential += row[i] * 2  # Bonus for merge potential

    for col in board.T:
        for i in range(len(col)-1):
            if col[i] > 0 and col[i] == col[i+1]:
                merge_potential += col[i] * 2

    return merge_potential

def _calculate_space_efficiency(self, board: np.ndarray) -> float:
    """Calculate how efficiently space is used."""
    total_tiles = np.sum(board > 0)
    total_space = board.size
    largest_tile = np.max(board)

    # Efficiency based on tile count and largest tile
    space_usage = total_tiles / total_space
    tile_efficiency = largest_tile / (total_tiles + 1)

    return (space_usage + tile_efficiency) / 2.0

def _recommend_strategic_actions(self, board: np.ndarray) -> List[int]:
    """Recommend strategic actions based on board analysis."""
    recommendations = []

    # Analyze each possible move
    for action in range(4):
        temp_board = board.copy()

        if action == 0:  # Up
            temp_board = self._move_up(temp_board)
        elif action == 1:  # Down
            temp_board = self._move_down(temp_board)
        elif action == 2:  # Left
            temp_board = self._move_left(temp_board)
        elif action == 3:  # Right
            temp_board = self._move_right(temp_board)

        # Calculate strategic score for this move
        if not np.array_equal(board, temp_board):
            score = self._calculate_strategic_score(temp_board)
            recommendations.append((action, score))

    # Sort by strategic score
    recommendations.sort(key=lambda x: x[1], reverse=True)
    return [action for action, score in recommendations]
```

## Implementation Priority

1. **Start with look-ahead heuristics** - Biggest impact on AI performance
2. **Add board symmetry detection** - Good for reducing state space
3. **Implement undo functionality** - Essential for replay system
4. **Add utility functions** - Helpful for debugging and analysis

## Testing Tips

- Test look-ahead with simple 2x2 boards first
- Verify symmetry detection with known symmetric boards
- Test undo/redo with short game sequences
- Use utility functions to analyze successful vs failed games

## Common Pitfalls

1. **Look-ahead too deep**: Can be computationally expensive
2. **Symmetry detection bugs**: Test with all rotation/reflection combinations
3. **Memory issues with undo**: Limit history size for long games
4. **Utility function complexity**: Start simple, add complexity gradually
