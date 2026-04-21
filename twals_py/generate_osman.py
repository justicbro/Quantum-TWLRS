import numpy as np

from .reconstruct import tensor_core_tensor


def generate_osman(sz, ranks, ranks_l, noise, large_elem=0):
    n = len(sz)
    wheels = []
    core = [np.random.randn(*tuple(ranks_l))]

    for i in range(n):
        r0 = ranks[(i - 1) % n]
        r1 = ranks[i]
        wi = np.random.randn(r0, sz[i], ranks_l[i], r1)
        if large_elem > 0:
            a = np.random.randint(0, r0)
            b = np.random.randint(0, sz[i])
            c = np.random.randint(0, ranks_l[i])
            d = np.random.randint(0, r1)
            wi[a, b, c, d] = large_elem
        wheels.append(wi)

    x = tensor_core_tensor(wheels, core, ranks_l)
    y = np.random.randn(*tuple(sz))
    x = x + noise * (np.linalg.norm(x.ravel()) / (np.linalg.norm(y.ravel()) + 1e-12)) * y
    return x, wheels, core
