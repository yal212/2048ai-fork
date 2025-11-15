from configs.multiprocessing.default import MULTIPROCESSING_CONFIG

GA_CONFIG = {
    'population_size': 150,
    'generations': 100,
    'mutation_rate': 0.2,
    'mutation_strength': 0.2,
    'crossover_rate': 0.8,
    'elite_size': 20,
    'tournament_size': 10,
    'games_per_agent': 10,
    'max_moves_per_game': 1000,
    'early_stop_moves': 10,
    'multiprocessing': MULTIPROCESSING_CONFIG,
    'use_board_transform': True,
}