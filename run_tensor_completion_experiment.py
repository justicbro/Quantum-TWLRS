import numpy as np
import time

from twals_py.generate_osman import generate_osman
from twals_py.init import initialize_core, initialize_wheels
from twals_py.reconstruct import tensor_core_tensor
from twals_py.subchain import subchain_matrix_1, subchain_matrix_2
from twals_py.tensor_utils import classical_mode_folding, mode_unfolding_1, mode_unfolding_2
from run_twals_quantum_c_experiment import suggest_qubo_params_from_gpu_l1, _load_quantum_solver


def _soft_threshold(x, tau):
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def _rel_err(a, b):
    return np.linalg.norm((a - b).ravel()) / (np.linalg.norm(b.ravel()) + 1e-12)


def twals_l1_completion(
    x_obs, omega, ranks, ranks_l, lam=1e-3, maxiters=20, c_update_interval=1
):
    x_work = x_obs.copy()
    wheels = initialize_wheels(x_work.shape, ranks, ranks_l)
    core = initialize_core(ranks_l)
    n = x_work.ndim

    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = subchain_matrix_1(wheels, core, mode).T
            xnt = mode_unfolding_1(x_work, mode).T
            zt, *_ = np.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = classical_mode_folding(zt.T, wheels[mode - 1].shape)

        if (it + 1) % c_update_interval == 0:
            c = subchain_matrix_2(wheels, ranks_l).T
            xt = mode_unfolding_2(x_work).T
            zzt, *_ = np.linalg.lstsq(c, xt, rcond=None)
            core[0] = _soft_threshold(zzt.T.reshape(core[0].shape), lam)

        x_hat = tensor_core_tensor(wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]

    return x_work, core


def twals_completion(x_obs, omega, ranks, ranks_l, maxiters=20, c_update_interval=1):
    x_work = x_obs.copy()
    wheels = initialize_wheels(x_work.shape, ranks, ranks_l)
    core = initialize_core(ranks_l)
    n = x_work.ndim

    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = subchain_matrix_1(wheels, core, mode).T
            xnt = mode_unfolding_1(x_work, mode).T
            zt, *_ = np.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = classical_mode_folding(zt.T, wheels[mode - 1].shape)

        if (it + 1) % c_update_interval == 0:
            c = subchain_matrix_2(wheels, ranks_l).T
            xt = mode_unfolding_2(x_work).T
            zzt, *_ = np.linalg.lstsq(c, xt, rcond=None)
            core[0] = zzt.T.reshape(core[0].shape)

        x_hat = tensor_core_tensor(wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]

    return x_work, core


def twals_qubo_completion(
    x_obs,
    omega,
    ranks,
    ranks_l,
    quantum_repo,
    qubo_params,
    lam=5e-3,
    maxiters=20,
    c_update_interval=1,
):
    x_work = x_obs.copy()
    wheels = initialize_wheels(x_work.shape, ranks, ranks_l)
    core = initialize_core(ranks_l)
    n = x_work.ndim
    solve_lp_qubo = _load_quantum_solver(quantum_repo)
    offset = float(qubo_params.get("offset", 0.0))

    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = subchain_matrix_1(wheels, core, mode).T
            xnt = mode_unfolding_1(x_work, mode).T
            zt, *_ = np.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = classical_mode_folding(zt.T, wheels[mode - 1].shape)

        if (it + 1) % c_update_interval == 0:
            c_mat = subchain_matrix_2(wheels, ranks_l).T
            xt = mode_unfolding_2(x_work).ravel()
            if abs(offset) > 0:
                xt_eff = xt - c_mat @ (offset * np.ones(c_mat.shape[1], dtype=np.float64))
            else:
                xt_eff = xt
            c_prime = solve_lp_qubo(c_mat, xt_eff, norm="L0", params=qubo_params, w_sparsity=lam)
            core[0] = (c_prime + offset).reshape(core[0].shape)

        x_hat = tensor_core_tensor(wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]

    return x_work, core


def main():
    np.random.seed(123)
    sz = [30, 30, 30]
    ranks = [2, 2, 2]
    ranks_l = [2, 2, 2]
    sample_ratio = 0.2
    maxiters = 20
    lam_l1 = 1e-3
    lam_qubo = 5e-3
    quantum_repo = "/home/peilin/quantum_sparse_coding"

    x_true, _, _ = generate_osman(sz, ranks, ranks_l, noise=0.05, large_elem=0)
    omega = np.random.rand(*x_true.shape) < sample_ratio
    x_obs = np.zeros_like(x_true)
    x_obs[omega] = x_true[omega]

    suggested = suggest_qubo_params_from_gpu_l1(
        sz=sz, ranks=ranks, ranks_l=ranks_l, gpu_id=9, lam_l1=lam_l1, maxiters=100, num_bits=2
    )
    qubo_params = {
        "x0_min": 0.0,
        "d_x0": suggested["d_x0"],
        "num_bits": 2,
        "w_fp": 1.0,
        "offset": suggested["offset"],
    }

    t0 = time.time()
    x_tw, c_tw = twals_completion(x_obs, omega, ranks, ranks_l, maxiters=maxiters)
    t_tw = time.time() - t0

    t0 = time.time()
    x_l1, c_l1 = twals_l1_completion(
        x_obs, omega, ranks, ranks_l, lam=lam_l1, maxiters=maxiters
    )
    t_l1 = time.time() - t0

    t0 = time.time()
    x_qb, c_qb = twals_qubo_completion(
        x_obs,
        omega,
        ranks,
        ranks_l,
        quantum_repo=quantum_repo,
        qubo_params=qubo_params,
        lam=lam_qubo,
        maxiters=maxiters,
    )
    t_qb = time.time() - t0

    miss = ~omega
    print("=== Tensor Completion Experiment ===")
    print(f"shape={tuple(sz)}, ranks={ranks}, ranks_l={ranks_l}, sample_ratio={sample_ratio}")
    print(f"QUBO params: d_x0={qubo_params['d_x0']:.6f}, offset={qubo_params['offset']:.6f}, bits=2")
    print("method      | full_rel_err | missing_rel_err | core_nnz | core_l1    | time(s)")
    print(
        f"TWALS       | {_rel_err(x_tw, x_true):11.8f} | {_rel_err(x_tw[miss], x_true[miss]):15.8f} | "
        f"{np.mean(np.abs(c_tw[0])>1e-12):8.4f} | {np.sum(np.abs(c_tw[0])):10.5f} | {t_tw:7.3f}"
    )
    print(
        f"TWALS-L1    | {_rel_err(x_l1, x_true):11.8f} | {_rel_err(x_l1[miss], x_true[miss]):15.8f} | "
        f"{np.mean(np.abs(c_l1[0])>1e-12):8.4f} | {np.sum(np.abs(c_l1[0])):10.5f} | {t_l1:7.3f}"
    )
    print(
        f"TWALS-QUBO  | {_rel_err(x_qb, x_true):11.8f} | {_rel_err(x_qb[miss], x_true[miss]):15.8f} | "
        f"{np.mean(np.abs(c_qb[0])>1e-12):8.4f} | {np.sum(np.abs(c_qb[0])):10.5f} | {t_qb:7.3f}"
    )


if __name__ == "__main__":
    main()
