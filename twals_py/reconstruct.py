import numpy as np

from .subchain import subchain_matrix_2
from .tensor_utils import mode_unfolding_2


def tensor_core_tensor(wheels, core, ranks_l):
    sz = [w.shape[1] for w in wheels]
    nc = subchain_matrix_2(wheels, ranks_l)
    x = mode_unfolding_2(core[0]) @ nc
    return x.reshape(sz)
