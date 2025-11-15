"""
Replay system for AI 2048 games
Loads and displays saved games with text-based visualization.
"""

import os
import time
import argparse
from typing import List, Dict
from utils import load_game_data, list_experiments, get_latest_experiment


class GameReplay:
    """
    Game replay system for visualizing saved 2048 games.

    TODO: Add speed control for playback
    TODO: Add rewind functionality
    TODO: Add move-by-move analysis
    TODO: Add game statistics visualization
    """

    def __init__(self, delay: float = 0.5):
        """
        Initialize replay system.

        Args:
            delay: Delay between moves in seconds
        """
        self.delay = delay
        self.action_names = ['Up', 'Down', 'Left', 'Right']

    def replay_game(self, game_data: Dict, auto_play: bool = True):
        """
        Replay a single game.

        Args:
            game_data: Game data dictionary
            auto_play: Whether to play automatically or step-by-step
        """
        print(f"\n{'='*60}")
        print(f"REPLAYING GAME {game_data.get('game_number', 0)}")
        print(f"Generation: {game_data.get('generation', 'Unknown')}")
        print(f"{'='*60}")

        # Get game states and moves
        game_states = game_data.get('game_states', [])
        move_history = game_data.get('move_history', [])


        if not game_states or not move_history:
            print("No game data available for replay.")
            return

        print(f"Total moves: {len(move_history)}")
        print(f"Final score: {game_data.get('final_stats', {}).get('score', 0)}")
        print(f"Max tile: {game_data.get('final_stats', {}).get('max_tile', 2)}")

        # Replay each move
        for move_idx, (state, move) in enumerate(zip(game_states, move_history)):
            print(f"\n--- Move {move_idx + 1} ---")

            # Display board
            self._display_board(state['board'])

            # Display move information
            action = move.get('action', -1)
            reward = move.get('reward', 0)
            has_rotated = move.get('has_rotated', move.get('info', {}).get('has_rotated', False))
            quadrant_scores = move.get('quadrant_scores', move.get('info', {}).get('quadrant_scores', []))

            print(f"Action: {self.action_names[action] if 0 <= action < 4 else 'Invalid'}")
            print(f"Reward: {reward:.3f}")
            print(f"Score: {state['score']}")
            print(f"Board Rotated: {has_rotated}")
            print(f"Quadrant Scores: {', '.join(f'{s:.3f}' for s in quadrant_scores)}")
            print(f"Max Tile: {state['max_tile']}")

            # Wait for user input or auto-advance
            if not auto_play:
                input("Press Enter for next move...")
            else:
                time.sleep(self.delay)

        # Display final state
        final_stats = game_data.get('final_stats', {})
        if final_stats:
            print(f"\n--- FINAL STATE ---")
            final_board = final_stats.get('final_board', [])
            if final_board:
                self._display_board(final_board)
            print(f"Final Score: {final_stats.get('score', 0)}")
            print(f"Final Max Tile: {final_stats.get('max_tile', 2)}")
            print(f"Total Moves: {final_stats.get('move_count', 0)}")

    def _display_board(self, board: List[List[int]]):
        """Display board state in a formatted way."""
        board_size = len(board)

        # Calculate spacing based on largest number
        max_value = max(max(row) for row in board) if any(any(row) for row in board) else 2
        cell_width = max(len(str(max_value)), 3)

        # Print header
        print("+" + "+".join(["-" * cell_width for _ in range(board_size)]) + "+")

        # Print each row
        for row in board:
            line = "|"
            for cell in row:
                if cell == 0:
                    line += " " * cell_width + "|"
                else:
                    line += f"{cell:^{cell_width}}|"
            print(line)
            print("+" + "+".join(["-" * cell_width for _ in range(board_size)]) + "+")

    def replay_generation(self, games_data: List[Dict], num_games: int = 3):
        """
        Replay multiple games from a generation.

        Args:
            games_data: List of game data dictionaries
            num_games: Number of games to replay
        """
        print(f"Replaying {min(num_games, len(games_data))} games from generation...")

        # Sort games by score (descending)
        sorted_games = sorted(games_data,
                            key=lambda g: g.get('final_stats', {}).get('score', 0),
                            reverse=True)

        for i, game_data in enumerate(sorted_games[:num_games]):
            self.replay_game(game_data, auto_play=False)

            if i < num_games - 1:
                print(f"\n{'='*60}")
                print(f"Next game... (Press Enter to continue)")
                input()

    def analyze_game(self, game_data: Dict):
        """
        Analyze a game and provide insights.

        Args:
            game_data: Game data dictionary
        """
        print(f"\n{'='*60}")
        print("GAME ANALYSIS")
        print(f"{'='*60}")

        final_stats = game_data.get('final_stats', {})
        move_history = game_data.get('move_history', [])

        # Basic statistics
        print(f"Generation: {game_data.get('generation', 'Unknown')}")
        print(f"Final Score: {final_stats.get('score', 0)}")
        print(f"Max Tile Reached: {final_stats.get('max_tile', 2)}")
        print(f"Total Moves: {len(move_history)}")

        # Action distribution
        actions = [move.get('action', -1) for move in move_history]
        action_counts = [actions.count(i) for i in range(4)]

        print(f"\nAction Distribution:")
        for i, count in enumerate(action_counts):
            percentage = (count / len(actions)) * 100 if actions else 0
            print(f"  {self.action_names[i]}: {count} ({percentage:.1f}%)")

        # Reward analysis
        rewards = [move.get('reward', 0) for move in move_history]
        if rewards:
            print(f"\nReward Analysis:")
            print(f"  Total Reward: {sum(rewards):.3f}")
            print(f"  Average Reward: {sum(rewards)/len(rewards):.3f}")
            print(f"  Max Reward: {max(rewards):.3f}")
            print(f"  Min Reward: {min(rewards):.3f}")

        # Score progression
        game_states = game_data.get('game_states', [])
        if len(game_states) > 1:
            scores = [state.get('score', 0) for state in game_states]
            print(f"\nScore Progression:")
            print(f"  Starting Score: {scores[0]}")
            print(f"  Final Score: {scores[-1]}")
            print(f"  Score Increase: {scores[-1] - scores[0]}")

            # Find biggest score jumps
            score_diffs = [scores[i] - scores[i-1] for i in range(1, len(scores))]
            if score_diffs:
                max_jump = max(score_diffs)
                max_jump_move = score_diffs.index(max_jump) + 1
                print(f"  Biggest Score Jump: {max_jump} (move {max_jump_move})")


class ReplayManager:
    """
    Manager for handling multiple replay operations.

    TODO: Add batch replay functionality
    TODO: Add comparison between different generations
    TODO: Add export functionality for replay data
    """

    def __init__(self):
        """Initialize replay manager."""
        self.replay = GameReplay()

    def list_available_games(self, experiment_dir: str) -> List[str]:
        """
        List available game files in experiment directory.

        Args:
            experiment_dir: Path to experiment directory

        Returns:
            List of game file paths
        """
        if not os.path.exists(experiment_dir):
            print(f"Experiment directory not found: {experiment_dir}")
            return []

        game_files = []
        for file in os.listdir(experiment_dir):
            if '_games' in file and file.endswith('.json'):
                game_files.append(os.path.join(experiment_dir, file))

        return sorted(game_files)

    def replay_from_file(self, filepath: str, num_games: int = 1):
        """
        Replay games from a specific file.

        Args:
            filepath: Path to game data file
            num_games: Number of games to replay
        """
        try:
            games_data = load_game_data(filepath)
            print(f"Loaded {len(games_data)} games from {filepath}")

            if num_games == 1:
                # Replay best game
                best_game = max(games_data,
                              key=lambda g: g.get('final_stats', {}).get('score', 0))
                self.replay.replay_game(best_game, auto_play=False)
            else:
                # Replay multiple games
                self.replay.replay_generation(games_data, num_games)

        except Exception as e:
            print(f"Error loading games from {filepath}: {e}")

    def replay_experiment(self, experiment_name: str, num_games: int = 1):
        """
        Replay games from an experiment.

        Args:
            experiment_name: Name of experiment to replay
            num_games: Number of games to replay
        """
        # Find experiment directory
        experiments = list_experiments()

        if experiment_name not in experiments:
            print(f"Experiment '{experiment_name}' not found.")
            print(f"Available experiments: {experiments}")
            return

        experiment_dir = os.path.join("training_data", experiment_name)
        game_files = self.list_available_games(experiment_dir)

        if not game_files:
            print(f"No game files found in experiment '{experiment_name}'")
            return

        # Use latest game file
        latest_file = game_files[-1]
        print(f"Using latest game file: {os.path.basename(latest_file)}")

        self.replay_from_file(latest_file, num_games)

    def replay_latest_experiment(self, num_games: int = 1):
        """Replay games from the latest experiment."""
        latest_experiment = get_latest_experiment()

        if not latest_experiment:
            print("No experiments found.")
            return

        print(f"Using latest experiment: {latest_experiment}")
        self.replay_experiment(latest_experiment, num_games)


def main():
    """Main function for replay script."""
    parser = argparse.ArgumentParser(description='Replay AI 2048 games')

    parser.add_argument('--file', type=str, help='Path to game data file')
    parser.add_argument('--experiment', type=str, help='Experiment name to replay')
    parser.add_argument('--games', type=int, default=1, help='Number of games to replay')
    parser.add_argument('--delay', type=float, default=0.5, help='Delay between moves in seconds')
    parser.add_argument('--auto', action='store_true', help='Auto-play without waiting for input')
    parser.add_argument('--analyze', action='store_true', help='Analyze games instead of replaying')
    parser.add_argument('--latest', action='store_true', help='Replay latest experiment')

    args = parser.parse_args()

    # Create replay manager
    manager = ReplayManager()
    manager.replay.delay = args.delay

    try:
        if args.file:
            # Replay from specific file
            if args.analyze:
                games_data = load_game_data(args.file)
                best_game = max(games_data,
                              key=lambda g: g.get('final_stats', {}).get('score', 0))
                manager.replay.analyze_game(best_game)
            else:
                manager.replay_from_file(args.file, args.games)

        elif args.experiment:
            # Replay from experiment
            if args.analyze:
                print("Analysis not implemented for experiments yet.")
            else:
                manager.replay_experiment(args.experiment, args.games)

        elif args.latest:
            # Replay latest experiment
            if args.analyze:
                print("Analysis not implemented for latest experiment yet.")
            else:
                manager.replay_latest_experiment(args.games)

        else:
            # Interactive mode
            print("AI 2048 Game Replay System")
            print("=" * 40)

            experiments = list_experiments()
            if not experiments:
                print("No experiments found. Train a model first using train.py")
                return

            print("Available experiments:")
            for i, exp in enumerate(experiments):
                print(f"  {i+1}. {exp}")

            try:
                choice = int(input(f"\nSelect experiment (1-{len(experiments)}): ")) - 1
                if 0 <= choice < len(experiments):
                    selected_experiment = experiments[choice]
                    num_games = int(input("Number of games to replay (default 1): ") or "1")

                    if args.analyze:
                        print("Analysis not implemented for interactive mode yet.")
                    else:
                        manager.replay_experiment(selected_experiment, num_games)
                else:
                    print("Invalid choice.")
            except (ValueError, KeyboardInterrupt):
                print("Exiting...")

    except KeyboardInterrupt:
        print("\nReplay interrupted by user.")
    except Exception as e:
        print(f"Error during replay: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
