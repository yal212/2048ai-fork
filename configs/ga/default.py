from configs.multiprocessing.default import MULTIPROCESSING_CONFIG

GA_CONFIG = {
    'population_size': 30,
    'generations': 80,
    'mutation_rate': 0.1,
    'mutation_strength': 0.2,
    'crossover_rate': 0.8,
    'elite_size': 3,
    'tournament_size': 5,
    'games_per_agent': 5,
    'max_moves_per_game': 1000,
    'early_stop_moves': 10,
    'multiprocessing': MULTIPROCESSING_CONFIG,
    'use_board_transform': True,
}
