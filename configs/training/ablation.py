# For comparing runs: every run trains for the full number of generations
# (no generation-level early stopping) and saves the best model every 10 generations.
TRAINING_CONFIG = {
    'save_interval': 10,
    'log_interval': 1,
    'early_stopping': {
        'enabled': False,
        'patience': 20,
        'min_improvement': 50,
    }
}
