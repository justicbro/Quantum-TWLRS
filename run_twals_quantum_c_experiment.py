import os
import sys
import time
import numpy as np
import cupy as cp

from twals_py.generate_osman import generate_osman
from twals_py.tw_als_l1 import tw_als_l1
from twals_py.subchain import subchain_matrix_1, subchain_matrix_2
from twals_py.tensor_utils import classical_mode_folding, mode_unfolding_1, mode_unfolding_2
from twals_py.reconstruct import tensor_core_tensor
from twals_py.init import initialize_core, initialize_wheels


def _load_quantum_solver(quantum_repo):
    if quantum_repo not in sys.path:
        sys.path.append(quantum_repo)
        sys.path.append(os.path.join(quantum_repo, "solvers"))
        sys.path.append(os.path.join(quantum_repo, "utils"))
    from solvers.annealer import solve_Lp_qubo  # noqa: WPS433

    return solve_Lp_qubo


def suggest_qubo_params_from_gpu_l1(
    sz,
    ranks,
    ranks_l,
    gpu_id=9,
    lam_l1=1e-3,
    maxiters=100,
    num_bits=2,
):
    # quantum_sparse_coding's fixed-point L0 helper currently supports 1-bit or 2-bit.
    if num_bits > 2:
        num_bits = 2
    cp.cuda.Device(gpu_id).use()
    cp.random.seed(123)
    import run_twals_l1_comparison_xpu as xpu  # local import avoids hard dependency at module load

    x = xpu.generate_osman(cp, sz, ranks, ranks_l, noise=0.1)
    core, _, _, _ = xpu.tw_als_l1(cp, x, ranks, ranks_l, lam=lam_l1, maxiters=maxiters)
    c = cp.asnumpy(core[0]).ravel()
    c_low = float(np.quantile(c, 0.01))
    c_high = float(np.quantile(c, 0.99))
    if c_high <= c_low:
        c_low, c_high = float(c.min()), float(c.max())
    levels = 2 ** num_bits
    d_x0 = (c_high - c_low) / max(levels - 1, 1)
    if d_x0 <= 0:
        d_x0 = 1.0
    # Align quantization grid so zero is exactly representable:
    # c_i = offset + d_x0 * q, q in {0, ..., levels-1}.
    q_zero = int(np.clip(np.round(-c_low / d_x0), 0, levels - 1))
    offset = -q_zero * d_x0
    return {
        "x0_min": 0.0,
        "d_x0": d_x0,
        "num_bits": num_bits,
        "w_fp": 1.0,
        "offset": offset,
        "c_low": c_low,
        "c_high": c_high,
    }


def tw_als_quantum_c(
    x,
    ranks,
    ranks_l,
    quantum_repo,
    lam=1e-2,
    maxiters=30,
    verbose=True,
    qubo_params=None,
):
    solve_lp_qubo = _load_quantum_solver(quantum_repo)
    sz = x.shape
    wheels = initialize_wheels(sz, ranks, ranks_l)
    core = initialize_core(ranks_l)
    n = len(sz)

    # two-bit fixed-point parameters from quantum_sparse_coding
    params = qubo_params if qubo_params is not None else {
        "x0_min": 0.0,
        "d_x0": 0.5,
        "num_bits": 2,
        "w_fp": 1.0,
    }
    offset = float(params.get("offset", 0.0))

    t0 = time.time()
    err_hist = []
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = subchain_matrix_1(wheels, core, mode).T
            xnt = mode_unfolding_1(x, mode).T
            zt, *_ = np.linalg.lstsq(g, xnt, rcond=None)
            z = zt.T
            wheels[mode - 1] = classical_mode_folding(z, wheels[mode - 1].shape)

        c_mat = subchain_matrix_2(wheels, ranks_l).T
        xt = mode_unfolding_2(x).ravel()
        # Quantum sparse coding repository currently supports L0 QUBO.
        # We use two-bit QUBO sparse solver as a lasso-like sparse alternative.
        if abs(offset) > 0:
            # The reference QUBO code assumes x_min=0 for fixed-point L0;
            # we shift c = c' + offset so c' is nonnegative.
            xt_eff = xt - c_mat @ (offset * np.ones(c_mat.shape[1], dtype=np.float64))
        else:
            xt_eff = xt
        c_prime = solve_lp_qubo(c_mat, xt_eff, norm="L0", params=params, w_sparsity=lam)
        c_vec = c_prime + offset
        core[0] = c_vec.reshape(core[0].shape)

        y = tensor_core_tensor(wheels, core, ranks_l)
        er = np.linalg.norm((y - x).ravel()) / (np.linalg.norm(x.ravel()) + 1e-12)
        err_hist.append(er)
        if verbose and (it == 0 or (it + 1) % 5 == 0):
            print(f"[QUBO-C] iter={it + 1:3d}, rel_err={er:.8f}", flush=True)

    total_time = time.time() - t0
    y = tensor_core_tensor(wheels, core, ranks_l)
    final_error = np.linalg.norm((y - x).ravel()) / (np.linalg.norm(x.ravel()) + 1e-12)
    return core, wheels, total_time, final_error, np.array(err_hist)


def main():
    quantum_repo = "/home/peilin/quantum_sparse_coding"
    np.random.seed(7)
    sz = [30, 30, 30]
    ranks = [2, 2, 2]
    ranks_l = [2, 2, 2]
    noise = 0.1
    maxiters = 20
    lam_l1 = 1e-3
    lam_qubo = 1e-2

    x, _, _ = generate_osman(sz, ranks, ranks_l, noise=noise, large_elem=0)
    c1, w1, t1, e1, _, _ = tw_als_l1(
        x, ranks, ranks_l, lam=lam_l1, tol=0, maxiters=maxiters, verbose=False
    )
    suggested = suggest_qubo_params_from_gpu_l1(
        sz=sz,
        ranks=ranks,
        ranks_l=ranks_l,
        gpu_id=9,
        lam_l1=lam_l1,
        maxiters=100,
        num_bits=2,
    )
    qubo_params = {
        "x0_min": suggested["x0_min"],
        "d_x0": suggested["d_x0"],
        "num_bits": suggested["num_bits"],
        "w_fp": 1.0,
        "offset": suggested["offset"],
    }

    c2, w2, t2, e2, hist2 = tw_als_quantum_c(
        x,
        ranks,
        ranks_l,
        quantum_repo=quantum_repo,
        lam=lam_qubo,
        maxiters=maxiters,
        verbose=True,
        qubo_params=qubo_params,
    )

    nnz1 = np.mean(np.abs(c1[0]) > 1e-12)
    nnz2 = np.mean(np.abs(c2[0]) > 1e-12)
    print("\n=== Compare C solver ===")
    print(
        "Suggested QUBO quantization: "
        f"x0_min={qubo_params['x0_min']:.6f}, d_x0={qubo_params['d_x0']:.6f}, "
        f"num_bits={qubo_params['num_bits']}, offset={qubo_params['offset']:.6f} "
        f"(from C q01={suggested['c_low']:.6f}, q99={suggested['c_high']:.6f})"
    )
    print(f"TWALS-L1(soft-threshold): err={e1:.8f}, time={t1:.3f}s, core_nnz={nnz1:.4f}")
    print(f"TWALS-QUBO(two-bit):      err={e2:.8f}, time={t2:.3f}s, core_nnz={nnz2:.4f}")
    print(f"QUBO final iter err: {hist2[-1]:.8f}")
    _ = w1, w2


if __name__ == "__main__":
    main()
