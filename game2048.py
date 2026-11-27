"""
Core 2048 Game Environment
Implements the game logic with customizable n×n board size and scoring system.
"""

import numpy as np
import random
from typing import Tuple, List
from config import GAME_CONFIG, REWARD_CONFIG, GA_CONFIG, get_reward_function


class Game2048:
    """
    2048 Game Environment with customizable board size and reward system.

    TODO: Add look-ahead heuristics for better AI training
    TODO: Add board symmetry detection for state augmentation
    TODO: Add undo functionality for replay system
    """

    def __init__(self, board_size: int = None):
        """
        Initialize the game environment.

        Args:
            board_size: Size of the n×n board (defaults to config value)
        """
        self.board_size = board_size or GAME_CONFIG['board_size']
        self.board = np.zeros((self.board_size, self.board_size), dtype=int)
        self.score = 0
        self.max_tile = 2
        self.move_count = 0
        self.game_over = False
        self.reward_function = get_reward_function()

        # Game statistics
        self.total_tiles_combined = 0
        self.move_history = []

        # Initialize with two random tiles
        self._add_random_tile()
        self._add_random_tile()
        self.max_tile = int(self.board.max())  # a new game can start with a 4

    def reset(self) -> np.ndarray:
        """
        Reset the game to initial state.

        Returns:
            Current board state as numpy array
        """
        self.board = np.zeros((self.board_size, self.board_size), dtype=int)
        self.score = 0
        self.max_tile = 2
        self.move_count = 0
        self.game_over = False
        self.total_tiles_combined = 0
        self.move_history = []

        # Add two initial random tiles
        self._add_random_tile()
        self._add_random_tile()
        self.max_tile = int(self.board.max())  # a new game can start with a 4

        return self.get_state()

    def get_state(self) -> np.ndarray:
        """
        Get current board state for CNN input.

        Returns:
            Board state with log-transformed values (n×n×1)
        """
        # Log-transform tile values to normalize input
        # Add 1 to avoid log(0), then take log2
        one_board = np.where(self.board == 0, 1, self.board)
        log_board = np.log2(one_board)
        return log_board.reshape(self.board_size, self.board_size, 1)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Execute one game step.

        Args:
            action: Action to take (0=up, 1=down, 2=left, 3=right)

        Returns:
            Tuple of (new_state, reward, game_over, info)
        """
        if self.game_over:
            return self.get_state(), 0.0, True, {'message': 'Game already over'}

        # Store state before move
        prev_score = self.score
        prev_total_tiles_combined = self.total_tiles_combined

        # Execute move
        valid_move = self._make_move(action)

        if not valid_move:
            # Invalid move - small penalty
            reward = -0.1
            return self.get_state(), reward, False, {'message': 'Invalid move'}

        # Calculate tiles combined in this move
        tiles_combined = self.total_tiles_combined - prev_total_tiles_combined

        # Add new random tile
        self._add_random_tile()
        self.move_count += 1
        self.max_tile = int(self.board.max())

        # Transform board to canonical representation
        has_rotated = False
        quadrant_scores = None
        if self.board_size == 4 and GA_CONFIG.get('use_board_transform', False):
            self.board, has_rotated, quadrant_scores = self._transform_board(self.board)

        # Calculate reward
        score_diff = self.score - prev_score
        reward_data = {
            'score_diff': score_diff,
            'tiles_combined': tiles_combined,
            'max_tile': self.max_tile,
            'move_count': self.move_count,
            'has_rotated': has_rotated,
            'quadrant_scores': quadrant_scores if quadrant_scores is not None else []
        }
        reward = self.reward_function(reward_data)

        # Check game over
        self.game_over = self._is_game_over()

        # Store move info
        move_info = {
            'action': action,
            'score_diff': score_diff,
            'tiles_combined': tiles_combined,
            'max_tile': self.max_tile,
            'move_count': self.move_count,
            'has_rotated': has_rotated,
            'quadrant_scores': quadrant_scores if quadrant_scores is not None else []
        }
        self.move_history.append(move_info)

        return self.get_state(), reward, self.game_over, move_info

    def _make_move(self, direction: int) -> bool:
        """
        Make a move in the specified direction.

        Args:
            direction: 0=up, 1=down, 2=left, 3=right

        Returns:
            True if move was valid and changed the board
        """
        if direction not in (0, 1, 2, 3):
            return False

        new_board, score_gain, merges = self._slide(self.board, direction)
        if np.array_equal(new_board, self.board):
            return False  # Nothing moved: not a legal move, nothing is scored

        # Only a real move changes the game's state
        self.board = new_board
        self.score += score_gain
        self.total_tiles_combined += merges
        return True

    @staticmethod
    def _slide_left(board: np.ndarray) -> Tuple[np.ndarray, int, int]:
        """
        Slide and merge every row to the left, without touching the game.

        Returns:
            (new_board, score_gain, merges): the board after the move, the points
            the move earns (sum of the merged tiles), and how many merges happened.
        """
        new_board = np.zeros_like(board)
        score_gain = 0
        merges = 0

        for i in range(board.shape[0]):
            row = board[i]
            # Remove zeros
            non_zeros = row[row != 0]

            # Merge adjacent equal tiles; a merged tile cannot merge again this move
            merged = []
            j = 0
            while j < len(non_zeros):
                if j < len(non_zeros) - 1 and non_zeros[j] == non_zeros[j + 1]:
                    merged_value = non_zeros[j] * 2
                    merged.append(merged_value)
                    score_gain += int(merged_value)
                    merges += 1
                    j += 2  # Skip next tile
                else:
                    merged.append(non_zeros[j])
                    j += 1

            new_board[i, :len(merged)] = merged

        return new_board, score_gain, merges

    @staticmethod
    def _slide(board: np.ndarray, direction: int) -> Tuple[np.ndarray, int, int]:
        """
        Simulate a move on `board` (0=up, 1=down, 2=left, 3=right).

        This is a pure function: it never changes the game's score, max tile or
        counters, so it is safe to use for "what if" questions such as
        get_valid_moves() and _is_game_over(). Every direction is turned into a
        left move by flipping or transposing the board, then turned back.
        """
        if direction == 2:  # Left
            return Game2048._slide_left(board)
        if direction == 3:  # Right = mirror, slide left, mirror back
            new_board, gain, merges = Game2048._slide_left(np.fliplr(board))
            return np.fliplr(new_board), gain, merges
        if direction == 0:  # Up = transpose, slide left, transpose back
            new_board, gain, merges = Game2048._slide_left(board.T)
            return new_board.T, gain, merges
        if direction == 1:  # Down = transpose, slide right, transpose back
            new_board, gain, merges = Game2048._slide(board.T, 3)
            return new_board.T, gain, merges
        raise ValueError(f"Invalid direction: {direction}")

    def _add_random_tile(self):
        """Add a random tile (2 or 4) to an empty cell."""
        empty_cells = np.where(self.board == 0)
        if len(empty_cells[0]) > 0:
            # Choose random empty cell
            idx = random.randint(0, len(empty_cells[0]) - 1)
            row, col = empty_cells[0][idx], empty_cells[1][idx]

            # 90% chance for 2, 10% chance for 4
            value = 2 if random.random() < 0.9 else 4
            self.board[row, col] = value

    def _transform_board(self, board: np.ndarray) -> tuple[np.ndarray, bool, list[float]]:
        if self.board_size != 4:
            return board, False, [0.0, 0.0, 0.0, 0.0]

        # The weight mask for a 2x2 quadrant.
        w_np = np.array([[1.5, 1.0], [1.0, 0.5]])

        # Precompute log2 once and orient each quadrant so the board corner is top-left.
        log_board = np.log2(np.where(board == 0, 1, board))
        quadrants = [
            log_board[0:2, 0:2],              # Top-left
            np.fliplr(log_board[0:2, 2:4]),   # Top-right
            np.flipud(log_board[2:4, 0:2]),   # Bottom-left
            np.rot90(log_board[2:4, 2:4], 2)  # Bottom-right
        ]
        calculate_val = log_board.max()  # use max value to calculate score

        scores = [0.0] * 4
        winners = list(range(4))
        while len(winners) > 1 and calculate_val > 0:
            for i, quadrant in enumerate(quadrants):
                # Isolate tiles with the current value we are checking
                quadrant_values = np.where(quadrant != calculate_val, 0, quadrant)
                scores[i] += np.sum(quadrant_values * w_np)
            calculate_val -= 1
            max_score = max(scores)
            winners = [i for i, score in enumerate(scores) if score == max_score]
        best_quadrant_index = winners[0]
        rotations = {1: 1, 2: 3, 3: 2}
        k = rotations.get(best_quadrant_index, 0)
        rotated = np.rot90(board, k=k)
        return rotated, (k != 0), scores

    def _is_game_over(self) -> bool:
        """Check if the game is over: no empty cell and no move changes the board."""
        if np.any(self.board == 0):
            return False
        return not self.get_valid_moves()

    def get_valid_moves(self) -> List[int]:
        """Get list of valid moves (actions that change the board)."""
        return [
            direction for direction in range(4)
            if not np.array_equal(self._slide(self.board, direction)[0], self.board)
        ]

    def render(self) -> str:
        """Render the current board state as a string."""
        lines = []
        lines.append(f"Score: {self.score} | Max Tile: {self.max_tile} | Moves: {self.move_count}")
        lines.append("-" * (self.board_size * 6 + 1))

        for row in self.board:
            line = "|"
            for cell in row:
                if cell == 0:
                    line += "     |"
                else:
                    line += f"{cell:5d}|"
            lines.append(line)
            lines.append("-" * (self.board_size * 6 + 1))

        return "\n".join(lines)

    def get_game_stats(self) -> dict:
        """Get comprehensive game statistics."""
        return {
            'score': self.score,
            'max_tile': self.max_tile,
            'move_count': self.move_count,
            'total_tiles_combined': self.total_tiles_combined,
            'board_size': self.board_size,
            'game_over': self.game_over,
            'final_board': self.board.copy()
        }

    def get_move_history(self) -> List[dict]:
        """Get the complete move history."""
        return self.move_history.copy()


# TODO: Add utility functions for board analysis
# TODO: Add board state augmentation (rotations, reflections)
# TODO: Add look-ahead evaluation function
# TODO: Add heuristic evaluation function for non-AI play

def test_game():
    """Test function to verify game mechanics."""
    game = Game2048(board_size=4)

    print("Initial state:")
    print(game.render())

    # Test a few moves
    actions = [2, 2, 0, 0]  # Left, Left, Up, Up

    for i, action in enumerate(actions):
        print(f"\nMove {i+1}: Action {action}")
        state, reward, done, info = game.step(action)
        print(f"Reward: {reward:.2f}")
        print(game.render())

        if done:
            print("Game Over!")
            break

    print("\nFinal stats:")
    stats = game.get_game_stats()
    for key, value in stats.items():
        if key != 'final_board':
            print(f"{key}: {value}")


if __name__ == "__main__":
    test_game()
