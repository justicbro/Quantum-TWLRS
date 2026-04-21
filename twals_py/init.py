import numpy as np


def initialize_wheels(sz, ranks, ranks_l, init_zero=False):
    n = len(sz)
    wheels = []
    for k in range(n):
        r1 = ranks[k]
        r2 = ranks[0] if k == n - 1 else ranks[k + 1]
        shape = (r1, sz[k], ranks_l[k], r2)
        if init_zero:
            wheels.append(np.zeros(shape, dtype=np.float64))
        else:
            wheels.append(np.random.randn(*shape))
    return wheels


def initialize_core(ranks_l, init_zero=False):
    if init_zero:
        return [np.zeros(tuple(ranks_l), dtype=np.float64)]
    return [np.random.randn(*tuple(ranks_l))]
