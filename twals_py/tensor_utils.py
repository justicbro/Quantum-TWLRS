import numpy as np


def _to_axes(mode):
    if isinstance(mode, (list, tuple, np.ndarray)):
        return [int(m) - 1 for m in mode]
    return [int(mode) - 1]


def tensorprod(a, b, modes_a, modes_b):
    axes_a = _to_axes(modes_a)
    axes_b = _to_axes(modes_b)
    return np.tensordot(a, b, axes=(axes_a, axes_b))


def mode_unfolding_1(x, n):
    n0 = n - 1
    sz = x.shape
    perm_vec = [n0] + list(range(n0 + 1, len(sz))) + list(range(n0))
    return np.transpose(x, perm_vec).reshape(sz[n0], -1)


def mode_unfolding_2(x):
    return x.reshape(1, -1)


def classical_mode_folding(xn, sz):
    # Inverse of the fixed unfolding used by TW_ALS.
    return xn.reshape((sz[1], sz[0], sz[2], sz[3])).transpose(1, 0, 2, 3)
