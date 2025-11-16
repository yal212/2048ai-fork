def reward(reward_data):
    """
    Default reward function for 2048 game.
    
    Args:
        reward_data: Dictionary containing:
            - score_diff: Score difference from the move
            - tiles_combined: Number of tiles combined
            - max_tile: Current maximum tile value
            - move_count: Current move count
            - has_rotated: Whether board was rotated
            - quadrant_scores: Quadrant scores (if applicable)
    
    Returns:
        float: Reward value for the move
    """
    # Default implementation: reward based on score difference
    return float(reward_data.get('score_diff', 0.0))

REWARD_CONFIG = {
    'reward_type': 'score',
    'reward_function': reward
}
