import numpy as np

from .tensor_utils import tensorprod


def subchain_matrix_1(wheels, core, n):
    # n is 1-based to match MATLAB.
    n0 = n - 1
    N = len(wheels)
    idx = list(range(n0 + 1, N)) + list(range(0, n0))
    mm = None
    for j, wheel_idx in enumerate(idx):
        if j == 0:
            mm = wheels[wheel_idx]
        else:
            mm = tensorprod(mm, wheels[wheel_idx], 2 * (j + 1), 1)

    # Contract local rank modes with the core.
    modes_mm = list(range(3, 2 * N + 1, 2))
    modes_core = [i + 1 for i in idx]
    mm = tensorprod(mm, core[0], modes_mm, modes_core)
    m = [N, N + 1] + list(range(N))
    mm = np.transpose(mm, axes=m)
    szz = mm.shape[0] * mm.shape[1] * mm.shape[2]
    return mm.reshape(szz, -1)


def subchain_matrix_2(wheels, ranks_l):
    n = len(wheels)
    nc = None
    for j in range(n - 1):
        if j == 0:
            nc = wheels[0]
        else:
            nc = tensorprod(nc, wheels[j], 2 * (j + 1), 1)

    nc = tensorprod(nc, wheels[n - 1], [1, 2 * n], [4, 1])
    v = list(range(1, 2 * n, 2)) + list(range(0, 2 * n, 2))
    nc = np.transpose(nc, axes=v)
    szzz = int(np.prod(ranks_l))
    return nc.reshape(szzz, -1)
