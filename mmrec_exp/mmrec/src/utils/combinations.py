def get_combinations(config, s=100):
    import random
    from itertools import product

    hyper_ls = []
    for i in config['hyper_parameters']:
        hyper_ls.append(config[i] or [None])

    combinations = list(product(*hyper_ls))    
    combinations = random.sample(combinations, min(s, len(combinations)))
    return combinations

    