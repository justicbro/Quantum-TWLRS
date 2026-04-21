import time
import numpy as np

from .init import initialize_core, initialize_wheels
from .reconstruct import tensor_core_tensor
from .subchain import subchain_matrix_1, subchain_matrix_2
from .tensor_utils import classical_mode_folding, mode_unfolding_1, mode_unfolding_2


def _soft_threshold(x, tau):
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def tw_als_l1(
    x,
    ranks,
    ranks_l,
    lam=1e-3,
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
        # G update: exactly same as TWALS
        for mode in range(1, n + 1):
            g = subchain_matrix_1(wheels, core, mode).T
            xnt = mode_unfolding_1(x, mode).T
            zt, *_ = np.linalg.lstsq(g, xnt, rcond=None)
            z = zt.T
            wheels[mode - 1] = classical_mode_folding(z, wheels[mode - 1].shape)

        # C update: LS + element-wise soft-thresholding (prox of L1)
        c = subchain_matrix_2(wheels, ranks_l).T
        xt = mode_unfolding_2(x).T
        zzt, *_ = np.linalg.lstsq(c, xt, rcond=None)
        zz = zzt.T
        core_candidate = zz.reshape(core[0].shape)
        core[0] = _soft_threshold(core_candidate, lam)

        iter_time[it + 1] = iter_time[it] + (time.time() - it0)

        if tol > 0 and conv_crit == "relative error":
            y = tensor_core_tensor(wheels, core, ranks_l)
            er = np.linalg.norm((y - x).ravel()) / (np.linalg.norm(x.ravel()) + 1e-12)
            conv_vec[it] = er
            if verbose:
                nnz_ratio = np.mean(np.abs(core[0]) > 1e-12)
                print(
                    f"\t[L1] iter {it + 1}: rel_err={er:.8f}, core_nnz_ratio={nnz_ratio:.4f}",
                    flush=True,
                )
            if abs(er) < tol:
                if verbose:
                    print("\t[L1] Relative error below tol; terminating...", flush=True)
                break
        elif verbose:
            print(f"\t[L1] Iteration {it + 1} complete", flush=True)

    total_time = time.time() - t0
    y = tensor_core_tensor(wheels, core, ranks_l)
    final_error = np.linalg.norm((y - x).ravel()) / (np.linalg.norm(x.ravel()) + 1e-12)
    used = it + 1
    return core, wheels, total_time, final_error, conv_vec[:used], iter_time[1 : used + 1]
