def fitness(fitness_data):
    """
    Default fitness function for 2048 game model evaluation.
    
    Args:
        fitness_data: Dictionary containing:
            - avg_score: Average score across all games
            - max_tile: Maximum tile reached across all games
            - avg_moves: Average number of moves per game
            - games_completed: Number of games that ended (game over)
            - total_games: Total number of games played
    
    Returns:
        float: Fitness value for the model
    """
    # Default implementation: multi-objective fitness function
    avg_score = fitness_data.get('avg_score', 0.0)
    max_tile = fitness_data.get('max_tile', 2)
    avg_moves = fitness_data.get('avg_moves', 0.0)
    
    # Multi-objective fitness: weighted combination of score, max tile, and survival
    fitness_value = (
        avg_score * 0.7 +  # Primary: average score
        max_tile * 100 * 0.2 +  # Secondary: max tile reached
        avg_moves * 0.1  # Tertiary: survival (more moves = better)
    )
    
    return float(fitness_value)

FITNESS_CONFIG = {
    'fitness_type': 'multi_objective',
    'fitness_function': fitness
}

