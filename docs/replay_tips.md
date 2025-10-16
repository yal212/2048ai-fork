# Replay System Implementation Tips

## Overview
The `replay.py` file contains the game replay and visualization system. This guide provides detailed explanations and implementation hints for all TODO items.

## TODO: Add speed control for playback

### What it means:
Allow users to control the playback speed of game replays (fast forward, slow motion, pause).

### Why it's important:
- Better user experience and control
- Allows analysis of specific moves
- Enables efficient review of long games
- Makes replay system more interactive

### How to implement:

#### Method 1: Basic speed control
```python
import time
import threading
from enum import Enum

class PlaybackSpeed(Enum):
    SLOW = 0.5
    NORMAL = 1.0
    FAST = 2.0
    VERY_FAST = 5.0
    INSTANT = 0.0

class SpeedControlledReplay(GameReplay):
    """Enhanced replay with speed control."""

    def __init__(self, delay=0.5, initial_speed=PlaybackSpeed.NORMAL):
        super().__init__(delay)
        self.current_speed = initial_speed
        self.is_paused = False
        self.speed_multiplier = initial_speed.value
        self.playback_controls = {
            '1': PlaybackSpeed.SLOW,
            '2': PlaybackSpeed.NORMAL,
            '3': PlaybackSpeed.FAST,
            '4': PlaybackSpeed.VERY_FAST,
            '0': PlaybackSpeed.INSTANT,
            ' ': 'pause',  # Space for pause/resume
            'p': 'pause',
            'r': 'resume',
            's': 'stop'
        }

    def replay_game_with_speed_control(self, game_data, auto_play=True):
        """Replay game with speed control."""
        print(f"\n{'='*60}")
        print(f"REPLAYING GAME {game_data.get('game_number', 0)} - Speed Control Mode")
        print(f"Generation: {game_data.get('generation', 'Unknown')}")
        print(f"{'='*60}")
        print("Speed Controls:")
        print("  1 = Slow (0.5x), 2 = Normal (1x), 3 = Fast (2x), 4 = Very Fast (5x)")
        print("  0 = Instant, Space/P = Pause/Resume, R = Resume, S = Stop")
        print(f"{'='*60}")

        game_states = game_data.get('game_states', [])
        move_history = game_data.get('move_history', [])

        if not game_states or not move_history:
            print("No game data available for replay.")
            return

        print(f"Total moves: {len(move_history)}")
        print(f"Final score: {game_data.get('final_stats', {}).get('score', 0)}")
        print(f"Max tile: {game_data.get('final_stats', {}).get('max_tile', 2)}")

        # Start input monitoring thread
        if auto_play:
            input_thread = threading.Thread(target=self._monitor_input, daemon=True)
            input_thread.start()

        # Replay each move
        for move_idx, (state, move) in enumerate(zip(game_states, move_history)):
            # Check for stop command
            if hasattr(self, 'should_stop') and self.should_stop:
                print("\nReplay stopped by user.")
                break

            print(f"\n--- Move {move_idx + 1} ---")

            # Display board
            self._display_board(state['board'])

            # Display move information
            action = move.get('action', -1)
            reward = move.get('reward', 0)

            print(f"Action: {self.action_names[action] if 0 <= action < 4 else 'Invalid'}")
            print(f"Reward: {reward:.3f}")
            print(f"Score: {state['score']}")
            print(f"Max Tile: {state['max_tile']}")
            print(f"Speed: {self.current_speed.name} ({self.speed_multiplier}x)")

            # Handle playback speed
            if auto_play:
                self._wait_with_speed_control()
            else:
                input("Press Enter for next move...")

        # Display final state
        self._display_final_state(game_data)

    def _monitor_input(self):
        """Monitor user input for speed control."""
        import sys
        import select

        while True:
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                command = sys.stdin.readline().strip().lower()
                self._handle_speed_command(command)

    def _handle_speed_command(self, command):
        """Handle speed control commands."""
        if command in self.playback_controls:
            control = self.playback_controls[command]

            if control == 'pause':
                self.is_paused = True
                print("\n⏸️  Paused. Press 'r' or 'Space' to resume.")
            elif control == 'resume':
                self.is_paused = False
                print("\n▶️  Resumed.")
            elif control == 'stop':
                self.should_stop = True
                print("\n⏹️  Stopping replay...")
            else:
                # Speed change
                self.current_speed = control
                self.speed_multiplier = control.value
                print(f"\n🏃 Speed changed to: {control.name} ({self.speed_multiplier}x)")

    def _wait_with_speed_control(self):
        """Wait with speed control and pause handling."""
        if self.current_speed == PlaybackSpeed.INSTANT:
            return

        # Calculate actual delay
        actual_delay = self.delay / self.speed_multiplier

        # Handle pause
        start_time = time.time()
        while time.time() - start_time < actual_delay:
            if self.is_paused:
                time.sleep(0.1)  # Small sleep while paused
            else:
                time.sleep(0.01)  # Small sleep to allow input checking
```

#### Method 2: Advanced speed control with frame skipping
```python
class AdvancedSpeedControlReplay(SpeedControlledReplay):
    """Replay with advanced speed control including frame skipping."""

    def __init__(self, delay=0.5, initial_speed=PlaybackSpeed.NORMAL):
        super().__init__(delay, initial_speed)
        self.frame_skip_ratio = 1  # Show every Nth frame
        self.speed_controls.update({
            'f': 'frame_skip',  # Toggle frame skipping
            '+': 'increase_speed',
            '-': 'decrease_speed'
        })

    def _handle_speed_command(self, command):
        """Enhanced command handling with frame skipping."""
        super()._handle_speed_command(command)

        if command == 'f':
            # Toggle frame skipping
            if self.frame_skip_ratio == 1:
                self.frame_skip_ratio = 2
                print("\n⏭️  Frame skipping enabled (every 2nd frame)")
            elif self.frame_skip_ratio == 2:
                self.frame_skip_ratio = 5
                print("\n⏭️  Frame skipping increased (every 5th frame)")
            else:
                self.frame_skip_ratio = 1
                print("\n⏭️  Frame skipping disabled")

        elif command == '+':
            # Increase speed
            if self.current_speed == PlaybackSpeed.SLOW:
                self.current_speed = PlaybackSpeed.NORMAL
            elif self.current_speed == PlaybackSpeed.NORMAL:
                self.current_speed = PlaybackSpeed.FAST
            elif self.current_speed == PlaybackSpeed.FAST:
                self.current_speed = PlaybackSpeed.VERY_FAST
            elif self.current_speed == PlaybackSpeed.VERY_FAST:
                self.current_speed = PlaybackSpeed.INSTANT

            self.speed_multiplier = self.current_speed.value
            print(f"\n🏃 Speed increased to: {self.current_speed.name} ({self.speed_multiplier}x)")

        elif command == '-':
            # Decrease speed
            if self.current_speed == PlaybackSpeed.INSTANT:
                self.current_speed = PlaybackSpeed.VERY_FAST
            elif self.current_speed == PlaybackSpeed.VERY_FAST:
                self.current_speed = PlaybackSpeed.FAST
            elif self.current_speed == PlaybackSpeed.FAST:
                self.current_speed = PlaybackSpeed.NORMAL
            elif self.current_speed == PlaybackSpeed.NORMAL:
                self.current_speed = PlaybackSpeed.SLOW

            self.speed_multiplier = self.current_speed.value
            print(f"\n🐌 Speed decreased to: {self.current_speed.name} ({self.speed_multiplier}x)")

    def replay_game_with_frame_skipping(self, game_data, auto_play=True):
        """Replay with frame skipping for very fast playback."""
        game_states = game_data.get('game_states', [])
        move_history = game_data.get('move_history', [])

        # Apply frame skipping
        if self.frame_skip_ratio > 1:
            game_states = game_states[::self.frame_skip_ratio]
            move_history = move_history[::self.frame_skip_ratio]

        # Regular replay with modified data
        self.replay_game_with_speed_control({
            **game_data,
            'game_states': game_states,
            'move_history': move_history
        }, auto_play)
```

## TODO: Add rewind functionality

### What it means:
Allow users to go backward through the game moves, not just forward.

### Why it's important:
- Better analysis capabilities
- Allows reviewing previous moves
- Improves user control and experience
- Enables step-by-step debugging

### How to implement:

#### Method 1: Bidirectional replay with navigation
```python
class BidirectionalReplay(GameReplay):
    """Replay system with forward and backward navigation."""

    def __init__(self, delay=0.5):
        super().__init__(delay)
        self.current_move_index = 0
        self.total_moves = 0
        self.navigation_controls = {
            'n': 'next',      # Next move
            'p': 'previous',  # Previous move
            'f': 'forward',   # Forward 10 moves
            'b': 'backward',  # Backward 10 moves
            'j': 'jump',      # Jump to specific move
            'h': 'home',      # Go to beginning
            'e': 'end',       # Go to end
            's': 'show_stats' # Show current statistics
        }

    def interactive_replay_with_navigation(self, game_data):
        """Interactive replay with full navigation controls."""
        print(f"\n{'='*60}")
        print(f"INTERACTIVE REPLAY - Navigation Mode")
        print(f"Generation: {game_data.get('generation', 'Unknown')}")
        print(f"{'='*60}")
        print("Navigation Controls:")
        print("  N = Next move, P = Previous move")
        print("  F = Forward 10 moves, B = Backward 10 moves")
        print("  J <number> = Jump to move number")
        print("  H = Home (move 1), E = End (final move)")
        print("  S = Show statistics, Q = Quit")
        print(f"{'='*60}")

        self.game_states = game_data.get('game_states', [])
        self.move_history = game_data.get('move_history', [])
        self.total_moves = len(self.move_history)
        self.current_move_index = 0

        if not self.game_states or not self.move_history:
            print("No game data available for replay.")
            return

        # Display initial state
        self._display_current_state()

        # Main navigation loop
        while True:
            command = input(f"\nMove {self.current_move_index + 1}/{self.total_moves} > ").lower().strip()

            if command == 'q':
                print("Exiting replay...")
                break
            elif command in self.navigation_controls:
                self._handle_navigation_command(command)
            elif command.startswith('j'):
                self._handle_jump_command(command)
            else:
                print("Unknown command. Type 'q' to quit.")

    def _handle_navigation_command(self, command):
        """Handle navigation commands."""
        action = self.navigation_controls[command]

        if action == 'next':
            self._next_move()
        elif action == 'previous':
            self._previous_move()
        elif action == 'forward':
            self._forward_moves(10)
        elif action == 'backward':
            self._backward_moves(10)
        elif action == 'home':
            self._jump_to_move(0)
        elif action == 'end':
            self._jump_to_move(self.total_moves - 1)
        elif action == 'show_stats':
            self._show_current_statistics()

    def _handle_jump_command(self, command):
        """Handle jump to specific move command."""
        try:
            parts = command.split()
            if len(parts) == 2:
                move_number = int(parts[1])
                self._jump_to_move(move_number - 1)  # Convert to 0-based index
            else:
                print("Usage: j <move_number>")
        except (ValueError, IndexError):
            print("Invalid move number. Usage: j <move_number>")

    def _next_move(self):
        """Move to next move."""
        if self.current_move_index < self.total_moves - 1:
            self.current_move_index += 1
            self._display_current_state()
        else:
            print("Already at final move.")

    def _previous_move(self):
        """Move to previous move."""
        if self.current_move_index > 0:
            self.current_move_index -= 1
            self._display_current_state()
        else:
            print("Already at first move.")

    def _forward_moves(self, steps):
        """Move forward by specified number of steps."""
        new_index = min(self.current_move_index + steps, self.total_moves - 1)
        if new_index != self.current_move_index:
            self.current_move_index = new_index
            self._display_current_state()
        else:
            print("Already at final move.")

    def _backward_moves(self, steps):
        """Move backward by specified number of steps."""
        new_index = max(self.current_move_index - steps, 0)
        if new_index != self.current_move_index:
            self.current_move_index = new_index
            self._display_current_state()
        else:
            print("Already at first move.")

    def _jump_to_move(self, move_index):
        """Jump to specific move index."""
        if 0 <= move_index < self.total_moves:
            self.current_move_index = move_index
            self._display_current_state()
        else:
            print(f"Invalid move index. Must be between 0 and {self.total_moves - 1}")

    def _display_current_state(self):
        """Display current game state."""
        if self.current_move_index < len(self.game_states):
            state = self.game_states[self.current_move_index]
            move = self.move_history[self.current_move_index]

            print(f"\n--- Move {self.current_move_index + 1} ---")
            self._display_board(state['board'])

            action = move.get('action', -1)
            reward = move.get('reward', 0)

            print(f"Action: {self.action_names[action] if 0 <= action < 4 else 'Invalid'}")
            print(f"Reward: {reward:.3f}")
            print(f"Score: {state['score']}")
            print(f"Max Tile: {state['max_tile']}")
            print(f"Move Count: {state['move_count']}")

    def _show_current_statistics(self):
        """Show statistics for current position."""
        if self.current_move_index < len(self.game_states):
            current_state = self.game_states[self.current_move_index]

            print(f"\n--- Current Position Statistics ---")
            print(f"Move: {self.current_move_index + 1}/{self.total_moves}")
            print(f"Score: {current_state['score']}")
            print(f"Max Tile: {current_state['max_tile']}")
            print(f"Move Count: {current_state['move_count']}")

            # Calculate progress
            progress = (self.current_move_index + 1) / self.total_moves * 100
            print(f"Progress: {progress:.1f}%")

            # Show upcoming moves
            if self.current_move_index < self.total_moves - 1:
                next_moves = self.move_history[self.current_move_index + 1:self.current_move_index + 4]
                print(f"Next moves: {[self.action_names[m.get('action', -1)] for m in next_moves]}")
```

## TODO: Add move-by-move analysis

### What it means:
Provide detailed analysis of each move including why it was chosen and its consequences.

### Why it's important:
- Helps understand AI decision-making
- Identifies good and bad moves
- Educational for learning strategies
- Debugging tool for training issues

### How to implement:

#### Method 1: Move analysis with AI insights
```python
class MoveAnalysisReplay(BidirectionalReplay):
    """Replay system with detailed move analysis."""

    def __init__(self, delay=0.5):
        super().__init__(delay)
        self.analysis_controls = {
            'a': 'analyze_move',      # Analyze current move
            'v': 'analyze_valid',     # Analyze valid moves
            'b': 'analyze_board',     # Analyze board state
            'h': 'show_heuristics',   # Show heuristic evaluation
            'c': 'compare_moves',     # Compare with other moves
            't': 'show_trends'        # Show move trends
        }
        self.all_controls = {**self.navigation_controls, **self.analysis_controls}

    def _handle_analysis_command(self, command):
        """Handle analysis commands."""
        if command in self.analysis_controls:
            action = self.analysis_controls[command]

            if action == 'analyze_move':
                self._analyze_current_move()
            elif action == 'analyze_valid':
                self._analyze_valid_moves()
            elif action == 'analyze_board':
                self._analyze_board_state()
            elif action == 'show_heuristics':
                self._show_heuristic_evaluation()
            elif action == 'compare_moves':
                self._compare_move_alternatives()
            elif action == 'show_trends':
                self._show_move_trends()

    def _analyze_current_move(self):
        """Analyze the current move in detail."""
        if self.current_move_index >= len(self.move_history):
            print("No move to analyze.")
            return

        move = self.move_history[self.current_move_index]
        state = self.game_states[self.current_move_index]

        print(f"\n--- Move {self.current_move_index + 1} Analysis ---")

        # Basic move info
        action = move.get('action', -1)
        reward = move.get('reward', 0)

        print(f"Action taken: {self.action_names[action] if 0 <= action < 4 else 'Invalid'}")
        print(f"Immediate reward: {reward:.3f}")

        # Move quality assessment
        move_quality = self._assess_move_quality(move, state)
        print(f"Move quality: {move_quality['rating']} ({move_quality['score']:.2f}/10)")
        print(f"Reasoning: {move_quality['reasoning']}")

        # Strategic analysis
        strategy_analysis = self._analyze_strategic_impact(move, state)
        print(f"Strategic impact: {strategy_analysis['impact']}")
        print(f"Long-term effects: {strategy_analysis['effects']}")

        # Compare with alternatives
        alternatives = self._get_move_alternatives(state)
        if alternatives:
            print(f"\nAlternative moves considered:")
            for alt_action, alt_analysis in alternatives.items():
                print(f"  {self.action_names[alt_action]}: {alt_analysis['score']:.2f} - {alt_analysis['reasoning']}")

    def _assess_move_quality(self, move, state):
        """Assess the quality of a move."""
        action = move.get('action', -1)
        reward = move.get('reward', 0)

        score = 0.0
        reasoning_parts = []

        # Reward-based assessment
        if reward > 10:
            score += 3.0
            reasoning_parts.append("high immediate reward")
        elif reward > 0:
            score += 1.5
            reasoning_parts.append("positive reward")
        elif reward < -5:
            score -= 2.0
            reasoning_parts.append("negative reward")

        # Score improvement
        if self.current_move_index > 0:
            prev_state = self.game_states[self.current_move_index - 1]
            score_diff = state['score'] - prev_state['score']
            if score_diff > 100:
                score += 2.0
                reasoning_parts.append("significant score increase")
            elif score_diff > 0:
                score += 1.0
                reasoning_parts.append("score improvement")

        # Max tile achievement
        if self.current_move_index > 0:
            prev_state = self.game_states[self.current_move_index - 1]
            if state['max_tile'] > prev_state['max_tile']:
                score += 2.0
                reasoning_parts.append(f"achieved higher tile ({state['max_tile']})")

        # Board state analysis
        board_analysis = self._analyze_board_quality(state['board'])
        score += board_analysis['score']
        reasoning_parts.append(board_analysis['reasoning'])

        # Determine rating
        if score >= 8:
            rating = "Excellent"
        elif score >= 6:
            rating = "Good"
        elif score >= 4:
            rating = "Average"
        elif score >= 2:
            rating = "Poor"
        else:
            rating = "Very Poor"

        return {
            'score': min(10.0, max(0.0, score)),
            'rating': rating,
            'reasoning': "; ".join(reasoning_parts) if reasoning_parts else "no clear reasoning"
        }

    def _analyze_board_quality(self, board):
        """Analyze the quality of board state."""
        score = 0.0
        reasoning_parts = []

        # Empty cells
        empty_cells = np.sum(board == 0)
        total_cells = board.size
        empty_ratio = empty_cells / total_cells

        if empty_ratio > 0.3:
            score += 2.0
            reasoning_parts.append("good space availability")
        elif empty_ratio < 0.1:
            score -= 2.0
            reasoning_parts.append("very limited space")

        # Largest tile position
        max_tile = np.max(board)
        max_positions = np.where(board == max_tile)

        # Check if largest tile is in corner (good strategy)
        corners = [(0, 0), (0, board.shape[1]-1), (board.shape[0]-1, 0), (board.shape[0]-1, board.shape[1]-1)]
        if any((max_positions[0][i], max_positions[1][i]) in corners for i in range(len(max_positions[0]))):
            score += 1.5
            reasoning_parts.append("largest tile in corner")

        # Monotonicity
        monotonicity = self._calculate_monotonicity(board)
        if monotonicity > 0.7:
            score += 1.0
            reasoning_parts.append("good monotonicity")
        elif monotonicity < 0.3:
            score -= 1.0
            reasoning_parts.append("poor monotonicity")

        return {
            'score': score,
            'reasoning': "; ".join(reasoning_parts) if reasoning_parts else "neutral board state"
        }

    def _analyze_valid_moves(self):
        """Analyze all valid moves from current position."""
        if self.current_move_index >= len(self.game_states):
            print("No position to analyze.")
            return

        state = self.game_states[self.current_move_index]
        board = np.array(state['board'])

        print(f"\n--- Valid Moves Analysis ---")

        # Simulate each move
        valid_moves = self._get_valid_moves_from_board(board)

        if not valid_moves:
            print("No valid moves available (game over position).")
            return

        move_analyses = {}
        for action in valid_moves:
            analysis = self._analyze_move_from_position(board, action)
            move_analyses[action] = analysis

        # Sort by quality
        sorted_moves = sorted(move_analyses.items(), key=lambda x: x[1]['score'], reverse=True)

        print(f"Valid moves ranked by quality:")
        for i, (action, analysis) in enumerate(sorted_moves, 1):
            action_name = self.action_names[action]
            print(f"  {i}. {action_name}: {analysis['score']:.2f}")
            print(f"     Score change: {analysis['score_change']:+.0f}")
            print(f"     Max tile: {analysis['max_tile']}")
            print(f"     Reasoning: {analysis['reasoning']}")
            print()

    def _get_valid_moves_from_board(self, board):
        """Get valid moves from a board position."""
        valid_moves = []

        for action in range(4):
            temp_board = board.copy()

            # Apply move
            if action == 0:  # Up
                temp_board = self._move_up(temp_board)
            elif action == 1:  # Down
                temp_board = self._move_down(temp_board)
            elif action == 2:  # Left
                temp_board = self._move_left(temp_board)
            elif action == 3:  # Right
                temp_board = self._move_right(temp_board)

            # Check if board changed
            if not np.array_equal(board, temp_board):
                valid_moves.append(action)

        return valid_moves

    def _analyze_move_from_position(self, board, action):
        """Analyze a specific move from a board position."""
        temp_board = board.copy()

        # Apply move
        if action == 0:  # Up
            temp_board = self._move_up(temp_board)
        elif action == 1:  # Down
            temp_board = self._move_down(temp_board)
        elif action == 2:  # Left
            temp_board = self._move_left(temp_board)
        elif action == 3:  # Right
            temp_board = self._move_right(temp_board)

        # Calculate metrics
        score_change = np.sum(temp_board) - np.sum(board)
        max_tile = np.max(temp_board)

        # Analyze board quality after move
        board_quality = self._analyze_board_quality(temp_board)

        # Generate reasoning
        reasoning_parts = []
        if score_change > 0:
            reasoning_parts.append(f"increases score by {score_change}")
        if max_tile > np.max(board):
            reasoning_parts.append(f"creates higher tile ({max_tile})")

        reasoning_parts.append(board_quality['reasoning'])

        return {
            'score': board_quality['score'] + (score_change / 100),
            'score_change': score_change,
            'max_tile': max_tile,
            'reasoning': "; ".join(reasoning_parts)
        }
```

## TODO: Add game statistics visualization

### What it means:
Create visual representations of game statistics, trends, and patterns.

### Why it's important:
- Better understanding of game patterns
- Identifies AI strengths and weaknesses
- Visual learning and analysis
- Makes statistics more accessible

### How to implement:

#### Method 1: Text-based statistics visualization
```python
class StatisticsVisualizationReplay(MoveAnalysisReplay):
    """Replay system with statistics visualization."""

    def __init__(self, delay=0.5):
        super().__init__(delay)
        self.viz_controls = {
            'g': 'show_graphs',        # Show various graphs
            's': 'show_score_trend',   # Show score trend
            'm': 'show_move_dist',     # Show move distribution
            't': 'show_tile_progression',  # Show tile progression
            'e': 'show_efficiency',    # Show efficiency metrics
            'p': 'show_performance'    # Show performance summary
        }
        self.all_controls.update(self.viz_controls)

    def _handle_viz_command(self, command):
        """Handle visualization commands."""
        if command in self.viz_controls:
            action = self.viz_controls[command]

            if action == 'show_graphs':
                self._show_all_graphs()
            elif action == 'show_score_trend':
                self._show_score_trend_graph()
            elif action == 'show_move_dist':
                self._show_move_distribution()
            elif action == 'show_tile_progression':
                self._show_tile_progression()
            elif action == 'show_efficiency':
                self._show_efficiency_metrics()
            elif action == 'show_performance':
                self._show_performance_summary()

    def _show_score_trend_graph(self):
        """Show score trend as text graph."""
        if not self.game_states:
            print("No game data available.")
            return

        scores = [state['score'] for state in self.game_states]

        print(f"\n--- Score Trend Graph ---")
        print(f"Final Score: {scores[-1]}")
        print(f"Max Score: {max(scores)}")
        print(f"Score Range: {min(scores)} - {max(scores)}")
        print()

        # Create text-based graph
        max_score = max(scores)
        min_score = min(scores)
        score_range = max_score - min_score

        if score_range == 0:
            print("No score variation.")
            return

        # Graph dimensions
        width = 60
        height = 20

        print("Score Trend:")
        print(" " + "─" * width)

        # Create graph data
        graph_data = []
        for i, score in enumerate(scores):
            x = int((i / len(scores)) * width)
            y = int(((score - min_score) / score_range) * height)
            graph_data.append((x, y))

        # Draw graph
        for row in range(height, -1, -1):
            line = "│"
            for col in range(width):
                # Check if any data point is at this position
                if any(abs(gx - col) <= 1 and abs(gy - row) <= 1 for gx, gy in graph_data):
                    line += "●"
                else:
                    line += " "
            line += "│"
            print(line)

        print("└" + "─" * width + "┘")
        print(f" 0{' ' * (width-20)}{max_score}")

    def _show_move_distribution(self):
        """Show move distribution as bar chart."""
        if not self.move_history:
            print("No move data available.")
            return

        # Count moves
        move_counts = [0, 0, 0, 0]  # Up, Down, Left, Right
        for move in self.move_history:
            action = move.get('action', -1)
            if 0 <= action < 4:
                move_counts[action] += 1

        total_moves = sum(move_counts)

        print(f"\n--- Move Distribution ---")
        print(f"Total Moves: {total_moves}")
        print()

        # Create bar chart
        max_count = max(move_counts)
        if max_count == 0:
            print("No moves recorded.")
            return

        bar_width = 20
        for i, (action_name, count) in enumerate(zip(self.action_names, move_counts)):
            percentage = (count / total_moves) * 100
            bar_length = int((count / max_count) * bar_width)
            bar = "█" * bar_length + "░" * (bar_width - bar_length)

            print(f"{action_name:>6}: {bar} {count:3d} ({percentage:5.1f}%)")

    def _show_tile_progression(self):
        """Show tile progression over time."""
        if not self.game_states:
            print("No game data available.")
            return

        max_tiles = [state['max_tile'] for state in self.game_states]

        print(f"\n--- Tile Progression ---")
        print(f"Starting tile: {max_tiles[0]}")
        print(f"Final tile: {max_tiles[-1]}")
        print(f"Highest tile: {max(max_tiles)}")

        # Find tile milestones
        milestones = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        achieved_milestones = []

        for milestone in milestones:
            if max(max_tiles) >= milestone:
                # Find when milestone was first achieved
                for i, tile in enumerate(max_tiles):
                    if tile >= milestone:
                        achieved_milestones.append((milestone, i + 1))
                        break

        if achieved_milestones:
            print(f"\nMilestones achieved:")
            for milestone, move_num in achieved_milestones:
                print(f"  {milestone:4d}: Move {move_num:3d}")

        # Show progression graph
        self._draw_tile_progression_graph(max_tiles)

    def _draw_tile_progression_graph(self, max_tiles):
        """Draw tile progression as text graph."""
        print(f"\nTile Progression Graph:")

        # Create logarithmic scale
        log_tiles = [np.log2(tile) if tile > 0 else 0 for tile in max_tiles]

        max_log = max(log_tiles)
        min_log = min(log_tiles)

        if max_log == min_log:
            print("No tile progression.")
            return

        width = 60
        height = 15

        print(" " + "─" * width)

        # Draw graph
        for row in range(height, -1, -1):
            line = "│"
            y_value = min_log + (row / height) * (max_log - min_log)

            for col in range(width):
                x_index = int((col / width) * len(max_tiles))
                if x_index < len(max_tiles):
                    tile_log = log_tiles[x_index]
                    if abs(tile_log - y_value) < 0.3:
                        line += "●"
                    else:
                        line += " "
                else:
                    line += " "
            line += "│"
            print(line)

        print("└" + "─" * width + "┘")

    def _show_efficiency_metrics(self):
        """Show efficiency metrics."""
        if not self.game_states or not self.move_history:
            print("No data available for efficiency analysis.")
            return

        final_state = self.game_states[-1]
        total_moves = len(self.move_history)

        # Calculate efficiency metrics
        score_per_move = final_state['score'] / max(total_moves, 1)
        score_per_tile = final_state['score'] / max(final_state['max_tile'], 1)

        # Space efficiency
        board_sizes = [len(state['board']) for state in self.game_states]
        avg_board_size = np.mean(board_sizes)

        print(f"\n--- Efficiency Metrics ---")
        print(f"Score per Move: {score_per_move:.2f}")
        print(f"Score per Max Tile: {score_per_tile:.2f}")
        print(f"Average Board Size: {avg_board_size:.1f}")

        # Move efficiency over time
        print(f"\nMove Efficiency Trend:")
        window_size = max(1, total_moves // 10)

        for i in range(0, total_moves, window_size):
            end_i = min(i + window_size, total_moves)
            window_moves = end_i - i

            if i > 0:
                start_score = self.game_states[i-1]['score']
            else:
                start_score = 0

            end_score = self.game_states[end_i-1]['score']
            window_efficiency = (end_score - start_score) / max(window_moves, 1)

            move_range = f"{i+1:3d}-{end_i:3d}"
            print(f"  Moves {move_range}: {window_efficiency:6.2f} score/move")

    def _show_performance_summary(self):
        """Show comprehensive performance summary."""
        if not self.game_states or not self.move_history:
            print("No data available for performance analysis.")
            return

        final_state = self.game_states[-1]
        total_moves = len(self.move_history)

        print(f"\n{'='*60}")
        print("PERFORMANCE SUMMARY")
        print(f"{'='*60}")

        # Basic statistics
        print(f"Final Score: {final_state['score']:,}")
        print(f"Max Tile: {final_state['max_tile']}")
        print(f"Total Moves: {total_moves}")
        print(f"Score per Move: {final_state['score'] / max(total_moves, 1):.2f}")

        # Score progression
        scores = [state['score'] for state in self.game_states]
        score_increases = [scores[i] - scores[i-1] for i in range(1, len(scores))]

        if score_increases:
            print(f"Average Score Increase: {np.mean(score_increases):.2f}")
            print(f"Max Single Move Score: {max(score_increases)}")

        # Move analysis
        move_counts = [0, 0, 0, 0]
        for move in self.move_history:
            action = move.get('action', -1)
            if 0 <= action < 4:
                move_counts[action] += 1

        print(f"\nMove Distribution:")
        for i, (action_name, count) in enumerate(zip(self.action_names, move_counts)):
            percentage = (count / total_moves) * 100
            print(f"  {action_name:>6}: {count:3d} ({percentage:5.1f}%)")

        # Performance rating
        performance_rating = self._calculate_performance_rating(final_state, total_moves)
        print(f"\nPerformance Rating: {performance_rating['rating']} ({performance_rating['score']:.1f}/10)")
        print(f"Strengths: {performance_rating['strengths']}")
        print(f"Weaknesses: {performance_rating['weaknesses']}")

        print(f"{'='*60}")

    def _calculate_performance_rating(self, final_state, total_moves):
        """Calculate overall performance rating."""
        score = final_state['score']
        max_tile = final_state['max_tile']

        rating_score = 0.0
        strengths = []
        weaknesses = []

        # Score evaluation
        if score >= 10000:
            rating_score += 3.0
            strengths.append("exceptional score")
        elif score >= 5000:
            rating_score += 2.0
            strengths.append("high score")
        elif score >= 2000:
            rating_score += 1.0
            strengths.append("good score")
        else:
            weaknesses.append("low score")

        # Max tile evaluation
        if max_tile >= 2048:
            rating_score += 3.0
            strengths.append("reached 2048")
        elif max_tile >= 1024:
            rating_score += 2.0
            strengths.append("reached 1024")
        elif max_tile >= 512:
            rating_score += 1.0
            strengths.append("reached 512")
        else:
            weaknesses.append("low max tile")

        # Efficiency evaluation
        score_per_move = score / max(total_moves, 1)
        if score_per_move >= 20:
            rating_score += 2.0
            strengths.append("high efficiency")
        elif score_per_move >= 10:
            rating_score += 1.0
            strengths.append("good efficiency")
        else:
            weaknesses.append("low efficiency")

        # Determine rating
        if rating_score >= 8:
            rating = "Excellent"
        elif rating_score >= 6:
            rating = "Good"
        elif rating_score >= 4:
            rating = "Average"
        elif rating_score >= 2:
            rating = "Poor"
        else:
            rating = "Very Poor"

        return {
            'rating': rating,
            'score': min(10.0, rating_score),
            'strengths': ", ".join(strengths) if strengths else "none identified",
            'weaknesses': ", ".join(weaknesses) if weaknesses else "none identified"
        }
```

## Implementation Priority

1. **Start with speed control** - Most requested feature, immediate user benefit
2. **Add rewind functionality** - Essential for analysis and debugging
3. **Implement move analysis** - Educational and debugging value
4. **Add statistics visualization** - Makes data more accessible

## Testing Tips

- Test with games of different lengths
- Verify speed controls work correctly
- Test navigation with edge cases (first/last moves)
- Ensure analysis doesn't break with invalid data
- Test visualization with various game outcomes

## Common Pitfalls

1. **Input handling complexity**: Make sure all commands work reliably
2. **Performance with large games**: Optimize for games with many moves
3. **Analysis accuracy**: Ensure move analysis is mathematically correct
4. **Visualization clarity**: Keep text-based graphs readable
5. **State management**: Properly track current position and game state

