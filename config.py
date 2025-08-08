# Configuration settings for digital circuit evolution

# Circuit generation parameters
COMPONENT_RANGE_MIN = 2
COMPONENT_RANGE_MAX = 12
BATCH_SIZE = 100
GENERATIONS = 200000

# Evolution parameters
MATCH_THRESHOLD = 0.5  # 50% match required to add to tech pool
UNFOUND_WEIGHT_MULTIPLIER = 5.0  # Extra weight for I/O configs of unfound functions
LAZY_EVAL_SAMPLES = 20  # Number of random truth table entries to evaluate before discarding

# Genetic Algorithm parameters
ENABLE_MUTATION = True  # Enable mutation of existing circuits
MUTATION_CONNECTIONS = 1  # Number of connections to mutate per circuit

# Output parameters
TERMINAL_PRINT_INTERVAL = 10000  # Print status every N generations
LOG_INTERVAL = 1000  # Log circuit data every N generations (default)

# Initial primitive functions
# 0 = NAND gate (default primitive)
PRIMITIVES = {
    0: {
        'name': 'NAND',
        'inputs': 2,
        'outputs': 1,
        'cost': 1,
        'truth_table': {
            (0, 0): (1,),
            (0, 1): (1,),
            (1, 0): (1,),
            (1, 1): (0,)
        }
    }
}
