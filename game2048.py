"""
Core 2048 Game Environment
Implements the game logic with customizable n×n board size and scoring system.
"""

from numpy import dtype, ndarray
from numpy._typing._shape import _AnyShape
import numpy as np
import random
from typing import Any, Tuple, Optional, List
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
        prev_max_tile = self.max_tile
        prev_board = self.board.copy()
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

        # Transform board to canonical representation
        has_rotated = False
        quadrant_scores = None
        if self.board_size == 4 and GA_CONFIG.get('use_board_transform', False):
            self.board, has_rotated, quadrant_scores = self._transform_board(self.board)

        # Calculate reward
        score_diff = self.score - prev_score
        reward = self.reward_function(score_diff, self.max_tile, self.game_over, tiles_combined)

        # Check game over
        self.game_over = self._is_game_over()

        # Store move info
        move_info = {
            'action': action,
            'score_diff': score_diff,
            'tiles_combined': tiles_combined,
            'max_tile': self.max_tile,
            'move_count': self.move_count,
            "has_rotated": has_rotated,
            "quadrant_scores": quadrant_scores if quadrant_scores is not None else []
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
        # Store original board to check if move was valid
        original_board = self.board.copy()

        if direction == 0:  # Up
            self.board = self._move_up(self.board)
        elif direction == 1:  # Down
            self.board = self._move_down(self.board)
        elif direction == 2:  # Left
            self.board = self._move_left(self.board)
        elif direction == 3:  # Right
            self.board = self._move_right(self.board)
        else:
            return False

        # Check if board changed (valid move)
        return not np.array_equal(original_board, self.board)

    def _move_left(self, board: np.ndarray) -> np.ndarray:
        """Move and merge tiles to the left."""
        new_board = np.zeros_like(board)

        for i in range(self.board_size):
            row = board[i]
            # Remove zeros
            non_zeros = row[row != 0]
            if len(non_zeros) == 0:
                continue

            # Merge adjacent equal tiles
            merged = []
            j = 0
            while j < len(non_zeros):
                if j < len(non_zeros) - 1 and non_zeros[j] == non_zeros[j + 1]:
                    # Merge tiles
                    merged_value = non_zeros[j] * 2
                    merged.append(merged_value)
                    self.score += merged_value
                    self.max_tile = max(self.max_tile, merged_value)
                    self.total_tiles_combined += 1
                    j += 2  # Skip next tile
                else:
                    merged.append(non_zeros[j])
                    j += 1

            # Place merged tiles
            for k, value in enumerate(merged):
                new_board[i, k] = value

        return new_board

    def _move_right(self, board: np.ndarray) -> np.ndarray:
        """Move and merge tiles to the right."""
        return np.fliplr(self._move_left(np.fliplr(board)))

    def _move_up(self, board: np.ndarray) -> np.ndarray:
        """Move and merge tiles up."""
        return self._move_left(board.T).T

    def _move_down(self, board: np.ndarray) -> np.ndarray:
        """Move and merge tiles down."""
        return self._move_right(board.T).T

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

    def _get_quadrant_scores(self, board: np.ndarray) -> list[float]:
        """Calculates the score for each of the four quadrants."""
        scores = [0.0, 0.0, 0.0, 0.0]
        if self.board_size != 4:
            return scores

        # The weight mask for a 2x2 quadrant.
        w_np = np.array([[1.1, 1.0], [1.0, 0.9]])

        # Precompute log2 once and orient each quadrant so the board corner is top-left.
        log_board = np.log2(np.where(board == 0, 1, board))
        quadrants = [
            log_board[0:2, 0:2],              # Top-left
            np.fliplr(log_board[0:2, 2:4]),   # Top-right
            np.flipud(log_board[2:4, 0:2]),   # Bottom-left
            np.rot90(log_board[2:4, 2:4], 2)  # Bottom-right
        ]

        for i, quad in enumerate(quadrants):
            scores[i] = np.sum(quad * w_np)

        return scores

    def _transform_board(self, board: np.ndarray) -> tuple[np.ndarray, bool, list[float]]:
        if self.board_size != 4:
            return board, False, [0.0, 0.0, 0.0, 0.0]

        quads = [
            board[0:2, 0:2],
            board[0:2, 2:4],
            board[2:4, 0:2],
            board[2:4, 2:4],
        ]

        keys = []
        top_scores = []
        for q in quads:
            vals = q.flatten()
            nz = vals[vals != 0]
            if nz.size == 0:
                sorted_vals = [0, 0, 0]
            else:
                sorted_vals = sorted(nz.tolist(), reverse=True)
                if len(sorted_vals) < 3:
                    sorted_vals += [0] * (3 - len(sorted_vals))
                else:
                    sorted_vals = sorted_vals[:3]
            keys.append(tuple(sorted_vals))
            top_scores.append(float(sorted_vals[0]))

        max_key = max(keys)
        winners = [i for i, k in enumerate(keys) if k == max_key]
        if len(winners) != 1:
            return board, False, top_scores

        best_quadrant_index = winners[0]
        rotations = {1: 3, 2: 1, 3: 2}
        k = rotations.get(best_quadrant_index, 0)
        rotated = np.rot90(board, k=k)
        return rotated, (k != 0), top_scores

    def _is_game_over(self) -> bool:
        """Check if the game is over (no valid moves)."""
        # Check if there are empty cells
        if np.any(self.board == 0):
            return False

        # Check if any moves are possible
        for direction in range(4):
            test_board = self.board.copy()
            if direction == 0:
                test_board = self._move_up(test_board)
            elif direction == 1:
                test_board = self._move_down(test_board)
            elif direction == 2:
                test_board = self._move_left(test_board)
            elif direction == 3:
                test_board = self._move_right(test_board)

            if not np.array_equal(self.board, test_board):
                return False

        return True

    def get_valid_moves(self) -> List[int]:
        """Get list of valid moves (actions that change the board)."""
        valid_moves = []

        for direction in range(4):
            test_board = self.board.copy()
            if direction == 0:
                test_board = self._move_up(test_board)
            elif direction == 1:
                test_board = self._move_down(test_board)
            elif direction == 2:
                test_board = self._move_left(test_board)
            elif direction == 3:
                test_board = self._move_right(test_board)

            if not np.array_equal(self.board, test_board):
                valid_moves.append(direction)

        return valid_moves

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
