# Utility Functions Implementation Tips

## Overview
The `utils.py` file contains helper functions for saving and loading training data. This guide provides detailed explanations and implementation hints for all TODO items.

## TODO: Add data visualization functions

### What it means:
Create functions to visualize training data, model performance, and game statistics using charts and graphs.

### Why it's important:
- Makes training progress more understandable
- Helps identify trends and patterns
- Provides visual feedback during training
- Enables better analysis of AI performance

### How to implement:

#### Method 1: Training progress visualization
```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import List, Dict, Optional
import numpy as np

class TrainingVisualizer:
    """Visualization tools for training data."""

    def __init__(self, style='seaborn-v0_8'):
        """Initialize visualizer with style."""
        plt.style.use(style)
        sns.set_palette("husl")
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    def plot_training_progress(self, metrics_data: Dict, save_path: Optional[str] = None):
        """Plot training progress over generations."""
        if not metrics_data or 'generation' not in metrics_data:
            print("No training data available for visualization.")
            return

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('AI 2048 Training Progress', fontsize=16, fontweight='bold')

        generations = metrics_data['generation']

        # Plot 1: Fitness over time
        axes[0, 0].plot(generations, metrics_data['best_fitness'],
                       label='Best Fitness', color=self.colors[0], linewidth=2)
        axes[0, 0].plot(generations, metrics_data['avg_fitness'],
                       label='Average Fitness', color=self.colors[1], linewidth=2)
        axes[0, 0].plot(generations, metrics_data['worst_fitness'],
                       label='Worst Fitness', color=self.colors[2], linewidth=2)
        axes[0, 0].set_title('Fitness Evolution')
        axes[0, 0].set_xlabel('Generation')
        axes[0, 0].set_ylabel('Fitness')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Score progression
        axes[0, 1].plot(generations, metrics_data['best_score'],
                       label='Best Score', color=self.colors[0], linewidth=2)
        axes[0, 1].set_title('Best Score Evolution')
        axes[0, 1].set_xlabel('Generation')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Max tile progression
        axes[1, 0].plot(generations, metrics_data['best_max_tile'],
                       label='Best Max Tile', color=self.colors[3], linewidth=2)
        axes[1, 0].set_title('Max Tile Evolution')
        axes[1, 0].set_xlabel('Generation')
        axes[1, 0].set_ylabel('Max Tile')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Population diversity
        axes[1, 1].plot(generations, metrics_data['population_diversity'],
                       label='Population Diversity', color=self.colors[4], linewidth=2)
        axes[1, 1].set_title('Population Diversity')
        axes[1, 1].set_xlabel('Generation')
        axes[1, 1].set_ylabel('Diversity (Std Dev)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training progress plot saved to: {save_path}")

        plt.show()

    def plot_game_analysis(self, game_data: List[Dict], save_path: Optional[str] = None):
        """Plot analysis of individual games."""
        if not game_data:
            print("No game data available for visualization.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Game Analysis', fontsize=16, fontweight='bold')

        # Extract data
        scores = [game.get('final_stats', {}).get('score', 0) for game in game_data]
        max_tiles = [game.get('final_stats', {}).get('max_tile', 2) for game in game_data]
        move_counts = [game.get('total_moves', 0) for game in game_data]

        # Plot 1: Score distribution
        axes[0, 0].hist(scores, bins=20, alpha=0.7, color=self.colors[0], edgecolor='black')
        axes[0, 0].set_title('Score Distribution')
        axes[0, 0].set_xlabel('Final Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Max tile distribution
        axes[0, 1].hist(max_tiles, bins=15, alpha=0.7, color=self.colors[1], edgecolor='black')
        axes[0, 1].set_title('Max Tile Distribution')
        axes[0, 1].set_xlabel('Max Tile Reached')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Score vs Moves
        axes[1, 0].scatter(move_counts, scores, alpha=0.6, color=self.colors[2])
        axes[1, 0].set_title('Score vs Move Count')
        axes[1, 0].set_xlabel('Total Moves')
        axes[1, 0].set_ylabel('Final Score')
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Score vs Max Tile
        axes[1, 1].scatter(max_tiles, scores, alpha=0.6, color=self.colors[3])
        axes[1, 1].set_title('Score vs Max Tile')
        axes[1, 1].set_xlabel('Max Tile Reached')
        axes[1, 1].set_ylabel('Final Score')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Game analysis plot saved to: {save_path}")

        plt.show()

    def plot_model_comparison(self, experiments_data: Dict, save_path: Optional[str] = None):
        """Compare multiple training experiments."""
        if not experiments_data:
            print("No experiment data available for comparison.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')

        # Plot each experiment
        for i, (exp_name, exp_data) in enumerate(experiments_data.items()):
            if 'best_fitness' not in exp_data:
                continue

            generations = exp_data.get('generation', [])
            best_fitness = exp_data['best_fitness']
            best_score = exp_data.get('best_score', [])
            best_max_tile = exp_data.get('best_max_tile', [])

            color = self.colors[i % len(self.colors)]

            # Plot fitness
            axes[0, 0].plot(generations, best_fitness,
                           label=exp_name, color=color, linewidth=2)

            # Plot scores
            axes[0, 1].plot(generations, best_score,
                           label=exp_name, color=color, linewidth=2)

            # Plot max tiles
            axes[1, 0].plot(generations, best_max_tile,
                           label=exp_name, color=color, linewidth=2)

        # Configure plots
        axes[0, 0].set_title('Best Fitness Comparison')
        axes[0, 0].set_xlabel('Generation')
        axes[0, 0].set_ylabel('Fitness')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].set_title('Best Score Comparison')
        axes[0, 1].set_xlabel('Generation')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].set_title('Best Max Tile Comparison')
        axes[1, 0].set_xlabel('Generation')
        axes[1, 0].set_ylabel('Max Tile')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Final performance comparison
        final_performances = []
        exp_names = []
        for exp_name, exp_data in experiments_data.items():
            if 'best_fitness' in exp_data and exp_data['best_fitness']:
                final_performances.append(exp_data['best_fitness'][-1])
                exp_names.append(exp_name)

        if final_performances:
            bars = axes[1, 1].bar(exp_names, final_performances,
                                 color=self.colors[:len(exp_names)])
            axes[1, 1].set_title('Final Performance Comparison')
            axes[1, 1].set_ylabel('Final Best Fitness')
            axes[1, 1].tick_params(axis='x', rotation=45)

            # Add value labels on bars
            for bar, value in zip(bars, final_performances):
                axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                               f'{value:.1f}', ha='center', va='bottom')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Model comparison plot saved to: {save_path}")

        plt.show()

    def create_training_dashboard(self, experiment_dir: str, save_path: Optional[str] = None):
        """Create comprehensive training dashboard."""
        # Load all available data
        metrics_files = glob.glob(os.path.join(experiment_dir, "*_metrics_*.csv"))
        game_files = glob.glob(os.path.join(experiment_dir, "*_games_*.json"))

        if not metrics_files and not game_files:
            print(f"No data files found in {experiment_dir}")
            return

        # Create dashboard
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # Load and plot metrics if available
        if metrics_files:
            latest_metrics = load_training_metrics(metrics_files[-1])
            self._plot_metrics_dashboard(fig, gs, latest_metrics)

        # Load and plot game data if available
        if game_files:
            latest_games = load_game_data(game_files[-1])
            self._plot_games_dashboard(fig, gs, latest_games)

        plt.suptitle('AI 2048 Training Dashboard', fontsize=20, fontweight='bold')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training dashboard saved to: {save_path}")

        plt.show()

    def _plot_metrics_dashboard(self, fig, gs, metrics_data):
        """Plot metrics section of dashboard."""
        # Fitness evolution
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(metrics_data['generation'], metrics_data['best_fitness'],
                label='Best', linewidth=2)
        ax1.plot(metrics_data['generation'], metrics_data['avg_fitness'],
                label='Average', linewidth=2)
        ax1.set_title('Fitness Evolution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Score evolution
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(metrics_data['generation'], metrics_data['best_score'],
                linewidth=2, color='green')
        ax2.set_title('Score Evolution')
        ax2.grid(True, alpha=0.3)

        # Population diversity
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(metrics_data['generation'], metrics_data['population_diversity'],
                linewidth=2, color='purple')
        ax3.set_title('Population Diversity')
        ax3.grid(True, alpha=0.3)

        # Max tile evolution
        ax4 = fig.add_subplot(gs[0, 3])
        ax4.plot(metrics_data['generation'], metrics_data['best_max_tile'],
                linewidth=2, color='orange')
        ax4.set_title('Max Tile Evolution')
        ax4.grid(True, alpha=0.3)

    def _plot_games_dashboard(self, fig, gs, game_data):
        """Plot games section of dashboard."""
        if not game_data:
            return

        # Extract data
        scores = [game.get('final_stats', {}).get('score', 0) for game in game_data]
        max_tiles = [game.get('final_stats', {}).get('max_tile', 2) for game in game_data]

        # Score histogram
        ax5 = fig.add_subplot(gs[1, 0])
        ax5.hist(scores, bins=15, alpha=0.7, color='blue', edgecolor='black')
        ax5.set_title('Score Distribution')
        ax5.set_xlabel('Score')
        ax5.set_ylabel('Frequency')

        # Max tile histogram
        ax6 = fig.add_subplot(gs[1, 1])
        ax6.hist(max_tiles, bins=10, alpha=0.7, color='red', edgecolor='black')
        ax6.set_title('Max Tile Distribution')
        ax6.set_xlabel('Max Tile')
        ax6.set_ylabel('Frequency')

        # Performance scatter
        ax7 = fig.add_subplot(gs[1, 2])
        ax7.scatter(max_tiles, scores, alpha=0.6, color='green')
        ax7.set_title('Score vs Max Tile')
        ax7.set_xlabel('Max Tile')
        ax7.set_ylabel('Score')

        # Performance summary
        ax8 = fig.add_subplot(gs[1, 3])
        ax8.axis('off')
        summary_text = f"""
        Performance Summary:

        Games Analyzed: {len(game_data)}
        Average Score: {np.mean(scores):.0f}
        Best Score: {max(scores):,}
        Average Max Tile: {np.mean(max_tiles):.0f}
        Best Max Tile: {max(max_tiles)}
        Games Reaching 2048: {sum(1 for tile in max_tiles if tile >= 2048)}
        """
        ax8.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
```

#### Method 2: Real-time training visualization
```python
class RealTimeVisualizer:
    """Real-time visualization during training."""

    def __init__(self):
        self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle('Real-time Training Progress')

        # Initialize plots
        self.fitness_line, = self.axes[0, 0].plot([], [], 'b-', linewidth=2)
        self.score_line, = self.axes[0, 1].plot([], [], 'g-', linewidth=2)
        self.diversity_line, = self.axes[1, 0].plot([], [], 'r-', linewidth=2)
        self.max_tile_line, = self.axes[1, 1].plot([], [], 'orange', linewidth=2)

        # Configure axes
        self.axes[0, 0].set_title('Best Fitness')
        self.axes[0, 0].set_xlabel('Generation')
        self.axes[0, 0].set_ylabel('Fitness')
        self.axes[0, 0].grid(True, alpha=0.3)

        self.axes[0, 1].set_title('Best Score')
        self.axes[0, 1].set_xlabel('Generation')
        self.axes[0, 1].set_ylabel('Score')
        self.axes[0, 1].grid(True, alpha=0.3)

        self.axes[1, 0].set_title('Population Diversity')
        self.axes[1, 0].set_xlabel('Generation')
        self.axes[1, 0].set_ylabel('Diversity')
        self.axes[1, 0].grid(True, alpha=0.3)

        self.axes[1, 1].set_title('Max Tile')
        self.axes[1, 1].set_xlabel('Generation')
        self.axes[1, 1].set_ylabel('Max Tile')
        self.axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.ion()  # Turn on interactive mode
        plt.show()

    def update_plots(self, generation, best_fitness, best_score, diversity, max_tile):
        """Update plots with new data."""
        # Update data
        self.fitness_line.set_data(self.fitness_line.get_xdata() + [generation],
                                 self.fitness_line.get_ydata() + [best_fitness])
        self.score_line.set_data(self.score_line.get_xdata() + [generation],
                               self.score_line.get_ydata() + [best_score])
        self.diversity_line.set_data(self.diversity_line.get_xdata() + [generation],
                                   self.diversity_line.get_ydata() + [diversity])
        self.max_tile_line.set_data(self.max_tile_line.get_xdata() + [generation],
                                  self.max_tile_line.get_ydata() + [max_tile])

        # Auto-scale axes
        for ax in self.axes.flat:
            ax.relim()
            ax.autoscale_view()

        # Refresh display
        plt.draw()
        plt.pause(0.01)

    def close(self):
        """Close the visualization window."""
        plt.close(self.fig)
```

## TODO: Add data analysis functions for training insights

### What it means:
Create functions to analyze training data and provide insights about AI performance and training effectiveness.

### Why it's important:
- Identifies training issues early
- Provides actionable insights for improvement
- Helps optimize hyperparameters
- Enables data-driven decisions

### How to implement:

#### Method 1: Training analysis and insights
```python
class TrainingAnalyzer:
    """Analyze training data and provide insights."""

    def __init__(self):
        self.insights = []

    def analyze_training_data(self, metrics_data: Dict) -> Dict:
        """Comprehensive training analysis."""
        analysis = {
            'convergence_analysis': self._analyze_convergence(metrics_data),
            'performance_trends': self._analyze_performance_trends(metrics_data),
            'diversity_analysis': self._analyze_diversity(metrics_data),
            'efficiency_analysis': self._analyze_efficiency(metrics_data),
            'recommendations': []
        }

        # Generate recommendations based on analysis
        analysis['recommendations'] = self._generate_recommendations(analysis)

        return analysis

    def _analyze_convergence(self, metrics_data: Dict) -> Dict:
        """Analyze training convergence."""
        if 'best_fitness' not in metrics_data or len(metrics_data['best_fitness']) < 10:
            return {'status': 'insufficient_data'}

        best_fitness = metrics_data['best_fitness']
        generations = metrics_data['generation']

        # Check for convergence
        recent_window = 10
        if len(best_fitness) >= recent_window:
            recent_improvement = max(best_fitness[-recent_window:]) - min(best_fitness[-recent_window:])
            total_improvement = max(best_fitness) - min(best_fitness)

            convergence_ratio = recent_improvement / max(total_improvement, 1e-8)

            if convergence_ratio < 0.05:
                status = 'converged'
                recommendation = 'Training has converged. Consider stopping or adjusting parameters.'
            elif convergence_ratio < 0.15:
                status = 'near_convergence'
                recommendation = 'Training is near convergence. Monitor for a few more generations.'
            else:
                status = 'not_converged'
                recommendation = 'Training is still improving. Continue training.'
        else:
            status = 'insufficient_data'
            recommendation = 'Need more data to assess convergence.'

        # Find best generation
        best_generation = generations[np.argmax(best_fitness)]
        best_fitness_value = max(best_fitness)

        return {
            'status': status,
            'convergence_ratio': convergence_ratio if 'convergence_ratio' in locals() else None,
            'best_generation': best_generation,
            'best_fitness': best_fitness_value,
            'recommendation': recommendation
        }

    def _analyze_performance_trends(self, metrics_data: Dict) -> Dict:
        """Analyze performance trends."""
        trends = {}

        # Analyze score trends
        if 'best_score' in metrics_data:
            scores = metrics_data['best_score']
            if len(scores) >= 5:
                # Calculate trend using linear regression
                x = np.arange(len(scores))
                slope, intercept = np.polyfit(x, scores, 1)
                trend_direction = 'improving' if slope > 0 else 'declining' if slope < 0 else 'stable'

                trends['score_trend'] = {
                    'direction': trend_direction,
                    'slope': slope,
                    'r_squared': np.corrcoef(x, scores)[0, 1] ** 2
                }

        # Analyze max tile trends
        if 'best_max_tile' in metrics_data:
            max_tiles = metrics_data['best_max_tile']
            if len(max_tiles) >= 5:
                # Check for plateau in max tile
                recent_tiles = max_tiles[-10:]
                tile_variance = np.var(recent_tiles)

                trends['max_tile_trend'] = {
                    'recent_plateau': tile_variance < 10,  # Low variance indicates plateau
                    'best_tile': max(max_tiles),
                    'tile_variance': tile_variance
                }

        return trends

    def _analyze_diversity(self, metrics_data: Dict) -> Dict:
        """Analyze population diversity."""
        if 'population_diversity' not in metrics_data:
            return {'status': 'no_diversity_data'}

        diversity = metrics_data['population_diversity']

        # Analyze diversity trends
        if len(diversity) >= 5:
            recent_diversity = np.mean(diversity[-5:])
            early_diversity = np.mean(diversity[:5])

            diversity_change = (recent_diversity - early_diversity) / max(early_diversity, 1e-8)

            if diversity_change < -0.3:
                status = 'low_diversity'
                recommendation = 'Population diversity is low. Consider increasing mutation rate or population size.'
            elif diversity_change < -0.1:
                status = 'decreasing_diversity'
                recommendation = 'Population diversity is decreasing. Monitor for premature convergence.'
            else:
                status = 'adequate_diversity'
                recommendation = 'Population diversity is adequate.'
        else:
            status = 'insufficient_data'
            recommendation = 'Need more data to assess diversity.'

        return {
            'status': status,
            'current_diversity': diversity[-1] if diversity else 0,
            'diversity_change': diversity_change if 'diversity_change' in locals() else None,
            'recommendation': recommendation
        }

    def _analyze_efficiency(self, metrics_data: Dict) -> Dict:
        """Analyze training efficiency."""
        if 'best_fitness' not in metrics_data or len(metrics_data['best_fitness']) < 10:
            return {'status': 'insufficient_data'}

        best_fitness = metrics_data['best_fitness']
        generations = metrics_data['generation']

        # Calculate improvement rate
        total_improvement = max(best_fitness) - min(best_fitness)
        total_generations = max(generations) - min(generations)

        improvement_rate = total_improvement / max(total_generations, 1)

        # Find most productive period
        window_size = 5
        improvement_periods = []
        for i in range(len(best_fitness) - window_size):
            period_improvement = best_fitness[i + window_size] - best_fitness[i]
            improvement_periods.append(period_improvement)

        if improvement_periods:
            best_period = np.argmax(improvement_periods)
            best_period_improvement = max(improvement_periods)
        else:
            best_period = 0
            best_period_improvement = 0

        # Efficiency rating
        if improvement_rate > 50:
            efficiency_rating = 'high'
        elif improvement_rate > 20:
            efficiency_rating = 'medium'
        else:
            efficiency_rating = 'low'

        return {
            'efficiency_rating': efficiency_rating,
            'improvement_rate': improvement_rate,
            'best_period': best_period,
            'best_period_improvement': best_period_improvement,
            'total_improvement': total_improvement
        }

    def _generate_recommendations(self, analysis: Dict) -> List[str]:
        """Generate actionable recommendations based on analysis."""
        recommendations = []

        # Convergence recommendations
        convergence = analysis.get('convergence_analysis', {})
        if convergence.get('status') == 'converged':
            recommendations.append("Training has converged. Consider stopping or trying different hyperparameters.")
        elif convergence.get('status') == 'not_converged':
            recommendations.append("Training is still improving. Consider continuing for more generations.")

        # Diversity recommendations
        diversity = analysis.get('diversity_analysis', {})
        if diversity.get('status') == 'low_diversity':
            recommendations.append("Increase mutation rate or population size to maintain diversity.")

        # Performance recommendations
        trends = analysis.get('performance_trends', {})
        if 'score_trend' in trends and trends['score_trend']['direction'] == 'declining':
            recommendations.append("Performance is declining. Check for overfitting or parameter issues.")

        # Efficiency recommendations
        efficiency = analysis.get('efficiency_analysis', {})
        if efficiency.get('efficiency_rating') == 'low':
            recommendations.append("Training efficiency is low. Consider adjusting learning parameters.")

        return recommendations

    def generate_training_report(self, experiment_dir: str, save_path: Optional[str] = None) -> str:
        """Generate comprehensive training report."""
        # Load all available data
        metrics_files = glob.glob(os.path.join(experiment_dir, "*_metrics_*.csv"))

        if not metrics_files:
            return "No training data found for analysis."

        # Load latest metrics
        latest_metrics = load_training_metrics(metrics_files[-1])

        # Perform analysis
        analysis = self.analyze_training_data(latest_metrics)

        # Generate report
        report = f"""
AI 2048 Training Analysis Report
{'='*50}

Experiment Directory: {experiment_dir}
Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

CONVERGENCE ANALYSIS
{'-'*20}
Status: {analysis['convergence_analysis'].get('status', 'unknown').upper()}
Best Generation: {analysis['convergence_analysis'].get('best_generation', 'N/A')}
Best Fitness: {analysis['convergence_analysis'].get('best_fitness', 0):.2f}
Recommendation: {analysis['convergence_analysis'].get('recommendation', 'No recommendation')}

PERFORMANCE TRENDS
{'-'*20}
"""

        trends = analysis.get('performance_trends', {})
        if 'score_trend' in trends:
            score_trend = trends['score_trend']
            report += f"Score Trend: {score_trend['direction'].upper()}\n"
            report += f"Trend Strength (R²): {score_trend['r_squared']:.3f}\n"

        if 'max_tile_trend' in trends:
            tile_trend = trends['max_tile_trend']
            report += f"Max Tile Plateau: {'Yes' if tile_trend['recent_plateau'] else 'No'}\n"
            report += f"Best Tile Achieved: {tile_trend['best_tile']}\n"

        report += f"""
DIVERSITY ANALYSIS
{'-'*20}
Status: {analysis['diversity_analysis'].get('status', 'unknown').upper()}
Current Diversity: {analysis['diversity_analysis'].get('current_diversity', 0):.2f}
Recommendation: {analysis['diversity_analysis'].get('recommendation', 'No recommendation')}

EFFICIENCY ANALYSIS
{'-'*20}
Efficiency Rating: {analysis['efficiency_analysis'].get('efficiency_rating', 'unknown').upper()}
Improvement Rate: {analysis['efficiency_analysis'].get('improvement_rate', 0):.2f} fitness/generation
Total Improvement: {analysis['efficiency_analysis'].get('total_improvement', 0):.2f}

RECOMMENDATIONS
{'-'*20}
"""

        for i, rec in enumerate(analysis['recommendations'], 1):
            report += f"{i}. {rec}\n"

        if not analysis['recommendations']:
            report += "No specific recommendations at this time.\n"

        report += f"\n{'='*50}\n"

        # Save report if requested
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            print(f"Training report saved to: {save_path}")

        return report
```

## TODO: Add model comparison utilities

### What it means:
Create utilities to compare different models, experiments, and configurations.

### Why it's important:
- Helps identify best performing configurations
- Enables A/B testing of different approaches
- Provides objective model evaluation
- Supports hyperparameter optimization

### How to implement:

#### Method 1: Model comparison framework
```python
class ModelComparator:
    """Compare different models and experiments."""

    def __init__(self):
        self.comparison_data = {}

    def add_experiment(self, name: str, experiment_dir: str):
        """Add experiment for comparison."""
        # Load experiment data
        metrics_files = glob.glob(os.path.join(experiment_dir, "*_metrics_*.csv"))
        game_files = glob.glob(os.path.join(experiment_dir, "*_games_*.json"))

        if not metrics_files:
            print(f"No metrics data found for experiment: {name}")
            return False

        # Load data
        metrics_data = load_training_metrics(metrics_files[-1])

        game_data = []
        if game_files:
            game_data = load_game_data(game_files[-1])

        # Store experiment data
        self.comparison_data[name] = {
            'metrics': metrics_data,
            'games': game_data,
            'experiment_dir': experiment_dir
        }

        print(f"Added experiment: {name}")
        return True

    def compare_experiments(self, metric: str = 'best_fitness') -> Dict:
        """Compare experiments based on specified metric."""
        if not self.comparison_data:
            print("No experiments to compare.")
            return {}

        comparison_results = {}

        for exp_name, exp_data in self.comparison_data.items():
            metrics = exp_data['metrics']

            if metric not in metrics:
                print(f"Metric '{metric}' not found in experiment: {exp_name}")
                continue

            metric_values = metrics[metric]

            if not metric_values:
                continue

            # Calculate statistics
            final_value = metric_values[-1]
            max_value = max(metric_values)
            avg_value = np.mean(metric_values)

            # Find generation of best performance
            best_gen = metrics['generation'][np.argmax(metric_values)]

            comparison_results[exp_name] = {
                'final_value': final_value,
                'max_value': max_value,
                'avg_value': avg_value,
                'best_generation': best_gen,
                'total_generations': len(metric_values)
            }

        # Sort by final performance
        sorted_results = sorted(comparison_results.items(),
                              key=lambda x: x[1]['final_value'],
                              reverse=True)

        return dict(sorted_results)

    def generate_comparison_report(self, save_path: Optional[str] = None) -> str:
        """Generate detailed comparison report."""
        if not self.comparison_data:
            return "No experiments to compare."

        report = f"""
AI 2048 Model Comparison Report
{'='*50}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Experiments Compared: {len(self.comparison_data)}
"""

        # Compare different metrics
        metrics_to_compare = ['best_fitness', 'best_score', 'best_max_tile']

        for metric in metrics_to_compare:
            comparison = self.compare_experiments(metric)

            if not comparison:
                continue

            report += f"\n{metric.upper().replace('_', ' ')} COMPARISON\n"
            report += "-" * 30 + "\n"

            for i, (exp_name, results) in enumerate(comparison.items(), 1):
                report += f"{i}. {exp_name}:\n"
                report += f"   Final: {results['final_value']:.2f}\n"
                report += f"   Best:  {results['max_value']:.2f}\n"
                report += f"   Avg:   {results['avg_value']:.2f}\n"
                report += f"   Best Gen: {results['best_generation']}\n\n"

        # Statistical analysis
        report += "STATISTICAL ANALYSIS\n"
        report += "-" * 20 + "\n"

        # Best overall performer
        fitness_comparison = self.compare_experiments('best_fitness')
        if fitness_comparison:
            best_experiment = list(fitness_comparison.keys())[0]
            report += f"Best Overall Performer: {best_experiment}\n"

        # Most consistent performer
        consistency_scores = {}
        for exp_name, exp_data in self.comparison_data.items():
            metrics = exp_data['metrics']
            if 'best_fitness' in metrics:
                fitness_values = metrics['best_fitness']
                if len(fitness_values) > 5:
                    # Calculate consistency as inverse of coefficient of variation
                    mean_fitness = np.mean(fitness_values)
                    std_fitness = np.std(fitness_values)
                    consistency = mean_fitness / max(std_fitness, 1e-8)
                    consistency_scores[exp_name] = consistency

        if consistency_scores:
            most_consistent = max(consistency_scores, key=consistency_scores.get)
            report += f"Most Consistent: {most_consistent}\n"

        # Fastest to converge
        convergence_times = {}
        for exp_name, exp_data in self.comparison_data.items():
            metrics = exp_data['metrics']
            if 'best_fitness' in metrics:
                fitness_values = metrics['best_fitness']
                if len(fitness_values) > 10:
                    # Find when 90% of best performance was reached
                    best_fitness = max(fitness_values)
                    target_fitness = best_fitness * 0.9

                    for i, fitness in enumerate(fitness_values):
                        if fitness >= target_fitness:
                            convergence_times[exp_name] = metrics['generation'][i]
                            break

        if convergence_times:
            fastest_convergence = min(convergence_times, key=convergence_times.get)
            report += f"Fastest Convergence: {fastest_convergence}\n"

        report += "\n" + "=" * 50 + "\n"

        # Save report if requested
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            print(f"Comparison report saved to: {save_path}")

        return report

    def plot_comparison(self, metric: str = 'best_fitness', save_path: Optional[str] = None):
        """Plot comparison of experiments."""
        if not self.comparison_data:
            print("No experiments to compare.")
            return

        plt.figure(figsize=(12, 8))

        for exp_name, exp_data in self.comparison_data.items():
            metrics = exp_data['metrics']

            if metric not in metrics:
                continue

            generations = metrics['generation']
            values = metrics[metric]

            plt.plot(generations, values, label=exp_name, linewidth=2)

        plt.title(f'{metric.replace("_", " ").title()} Comparison')
        plt.xlabel('Generation')
        plt.ylabel(metric.replace('_', ' ').title())
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to: {save_path}")

        plt.show()
```

## TODO: Add export functions for different formats

### What it means:
Create functions to export data in various formats for external analysis and sharing.

### Why it's important:
- Enables data sharing and collaboration
- Supports external analysis tools
- Provides data portability
- Facilitates reporting and documentation

### How to implement:

#### Method 1: Multi-format export functions
```python
class DataExporter:
    """Export training data in various formats."""

    def __init__(self):
        self.supported_formats = ['csv', 'json', 'excel', 'pickle', 'hdf5', 'parquet']

    def export_training_metrics(self, metrics_data: Dict, format: str, filepath: str):
        """Export training metrics in specified format."""
        if format not in self.supported_formats:
            raise ValueError(f"Unsupported format: {format}. Supported: {self.supported_formats}")

        if format == 'csv':
            self._export_to_csv(metrics_data, filepath)
        elif format == 'json':
            self._export_to_json(metrics_data, filepath)
        elif format == 'excel':
            self._export_to_excel(metrics_data, filepath)
        elif format == 'pickle':
            self._export_to_pickle(metrics_data, filepath)
        elif format == 'hdf5':
            self._export_to_hdf5(metrics_data, filepath)
        elif format == 'parquet':
            self._export_to_parquet(metrics_data, filepath)

        print(f"Training metrics exported to: {filepath}")

    def _export_to_csv(self, data: Dict, filepath: str):
        """Export to CSV format."""
        import pandas as pd

        # Convert to DataFrame
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)

    def _export_to_json(self, data: Dict, filepath: str):
        """Export to JSON format."""
        # Convert numpy arrays to lists for JSON serialization
        json_data = self._make_json_serializable(data)

        with open(filepath, 'w') as f:
            json.dump(json_data, f, indent=2)

    def _export_to_excel(self, data: Dict, filepath: str):
        """Export to Excel format."""
        import pandas as pd

        df = pd.DataFrame(data)

        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Training_Metrics', index=False)

            # Add summary sheet
            summary_data = self._create_summary_data(data)
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Summary', index=False)

    def _export_to_pickle(self, data: Dict, filepath: str):
        """Export to pickle format."""
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def _export_to_hdf5(self, data: Dict, filepath: str):
        """Export to HDF5 format."""
        import h5py

        with h5py.File(filepath, 'w') as f:
            for key, value in data.items():
                if isinstance(value, list):
                    f.create_dataset(key, data=np.array(value))
                else:
                    f.create_dataset(key, data=value)

    def _export_to_parquet(self, data: Dict, filepath: str):
        """Export to Parquet format."""
        import pandas as pd

        df = pd.DataFrame(data)
        df.to_parquet(filepath, index=False)

    def export_complete_experiment(self, experiment_dir: str, output_dir: str,
                                 formats: List[str] = None):
        """Export complete experiment in multiple formats."""
        if formats is None:
            formats = ['csv', 'json', 'excel']

        # Create output directory
        ensure_dir(output_dir)

        # Load all data
        metrics_files = glob.glob(os.path.join(experiment_dir, "*_metrics_*.csv"))
        game_files = glob.glob(os.path.join(experiment_dir, "*_games_*.json"))

        # Export metrics
        if metrics_files:
            metrics_data = load_training_metrics(metrics_files[-1])

            for format in formats:
                filename = f"training_metrics.{format}"
                filepath = os.path.join(output_dir, filename)
                self.export_training_metrics(metrics_data, format, filepath)

        # Export games
        if game_files:
            games_data = load_game_data(game_files[-1])

            for format in formats:
                filename = f"games_data.{format}"
                filepath = os.path.join(output_dir, filename)

                if format == 'json':
                    with open(filepath, 'w') as f:
                        json.dump(games_data, f, indent=2)
                elif format == 'csv':
                    self._export_games_to_csv(games_data, filepath)
                elif format == 'excel':
                    self._export_games_to_excel(games_data, filepath)

        # Generate summary report
        self._generate_export_summary(experiment_dir, output_dir)

        print(f"Complete experiment exported to: {output_dir}")

    def _export_games_to_csv(self, games_data: List[Dict], filepath: str):
        """Export games data to CSV."""
        import pandas as pd

        # Flatten games data
        flattened_data = []
        for game in games_data:
            final_stats = game.get('final_stats', {})
            game_record = {
                'game_number': game.get('game_number', 0),
                'generation': game.get('generation', 0),
                'final_score': final_stats.get('score', 0),
                'max_tile': final_stats.get('max_tile', 2),
                'total_moves': game.get('total_moves', 0),
                'board_size': final_stats.get('board_size', 4)
            }
            flattened_data.append(game_record)

        df = pd.DataFrame(flattened_data)
        df.to_csv(filepath, index=False)

    def _export_games_to_excel(self, games_data: List[Dict], filepath: str):
        """Export games data to Excel."""
        import pandas as pd

        # Create summary data
        summary_data = self._create_games_summary(games_data)

        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            # Summary sheet
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Summary', index=False)

            # Individual games sheet
            games_df = self._create_games_dataframe(games_data)
            games_df.to_excel(writer, sheet_name='Games', index=False)

    def _create_games_summary(self, games_data: List[Dict]) -> Dict:
        """Create summary statistics for games data."""
        if not games_data:
            return {}

        scores = [game.get('final_stats', {}).get('score', 0) for game in games_data]
        max_tiles = [game.get('final_stats', {}).get('max_tile', 2) for game in games_data]
        move_counts = [game.get('total_moves', 0) for game in games_data]

        return {
            'Metric': [
                'Total Games',
                'Average Score',
                'Best Score',
                'Average Max Tile',
                'Best Max Tile',
                'Average Moves',
                'Games Reaching 2048',
                'Games Reaching 1024',
                'Games Reaching 512'
            ],
            'Value': [
                len(games_data),
                np.mean(scores),
                max(scores),
                np.mean(max_tiles),
                max(max_tiles),
                np.mean(move_counts),
                sum(1 for tile in max_tiles if tile >= 2048),
                sum(1 for tile in max_tiles if tile >= 1024),
                sum(1 for tile in max_tiles if tile >= 512)
            ]
        }

    def _generate_export_summary(self, experiment_dir: str, output_dir: str):
        """Generate export summary document."""
        summary_content = f"""
AI 2048 Experiment Export Summary
{'='*50}

Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Source Directory: {experiment_dir}
Export Directory: {output_dir}

Files Exported:
"""

        # List exported files
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            if os.path.isfile(file_path):
                file_size = os.path.getsize(file_path)
                summary_content += f"- {file} ({file_size} bytes)\n"

        summary_content += f"""
Export completed successfully.

For questions about this data, refer to the original experiment directory:
{experiment_dir}
"""

        summary_path = os.path.join(output_dir, 'export_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(summary_content)
```

## Implementation Priority

1. **Start with data visualization** - Most immediate benefit for understanding training
2. **Add data analysis functions** - Provides actionable insights
3. **Implement model comparison utilities** - Essential for optimization
4. **Add export functions** - Enables data sharing and external analysis

## Testing Tips

- Test with different data sizes and formats
- Verify visualization accuracy with known data
- Test export/import round-trips
- Ensure compatibility with external tools
- Test performance with large datasets

## Common Pitfalls

1. **Memory issues with large datasets**: Use chunking or sampling for visualization
2. **Format compatibility**: Ensure exported data can be read by target applications
3. **Visualization clarity**: Keep plots readable and informative
4. **Export completeness**: Make sure all relevant data is included
5. **Performance**: Optimize for large datasets and multiple experiments
6.