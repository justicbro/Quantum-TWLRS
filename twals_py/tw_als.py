import time
import numpy as np

from .init import initialize_core, initialize_wheels
from .reconstruct import tensor_core_tensor
from .subchain import subchain_matrix_1, subchain_matrix_2
from .tensor_utils import classical_mode_folding, mode_unfolding_1, mode_unfolding_2


def tw_als(
    x,
    ranks,
    ranks_l,
    tol=1e-3,
    maxiters=50,
    verbose=True,
    iwheels=None,
    icore=None,
    conv_crit="relative error",
):
    sz = x.shape
    if iwheels is None:
        iwheels = initialize_wheels(sz, ranks, ranks_l)
    if icore is None:
        icore = initialize_core(ranks_l)

    wheels = iwheels
    core = icore
    n = len(sz)
    conv_vec = np.zeros(maxiters, dtype=np.float64)
    iter_time = np.zeros(maxiters + 1, dtype=np.float64)

    t0 = time.time()
    for it in range(maxiters):
        it0 = time.time()
        for mode in range(1, n + 1):
            g = subchain_matrix_1(wheels, core, mode).T
            xnt = mode_unfolding_1(x, mode).T
            # Solve G * Z^T ≈ Xn^T.
            zt, *_ = np.linalg.lstsq(g, xnt, rcond=None)
            z = zt.T
            wheels[mode - 1] = classical_mode_folding(z, wheels[mode - 1].shape)

        c = subchain_matrix_2(wheels, ranks_l).T
        xt = mode_unfolding_2(x).T
        zzt, *_ = np.linalg.lstsq(c, xt, rcond=None)
        zz = zzt.T
        core[0] = zz.reshape(core[0].shape)
        iter_time[it + 1] = iter_time[it] + (time.time() - it0)

        if tol > 0 and conv_crit == "relative error":
            y = tensor_core_tensor(wheels, core, ranks_l)
            er = np.linalg.norm((y - x).ravel()) / (np.linalg.norm(x.ravel()) + 1e-12)
            conv_vec[it] = er
            if verbose:
                print(f"\tRelative error after iteration {it + 1}: {er:.8f}", flush=True)
            if abs(er) < tol:
                if verbose:
                    print("\tRelative error below tol; terminating...", flush=True)
                break
        elif verbose:
            print(f"\tIteration {it + 1} complete", flush=True)

    total_time = time.time() - t0
    y = tensor_core_tensor(wheels, core, ranks_l)
    final_error = np.linalg.norm((y - x).ravel()) / (np.linalg.norm(x.ravel()) + 1e-12)
    used = it + 1
    return core, wheels, total_time, final_error, conv_vec[:used], iter_time[1 : used + 1]
