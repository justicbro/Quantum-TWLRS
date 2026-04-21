import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
from matplotlib import image as mpimg
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import resize

import run_twals_l1_comparison_xpu as xpu


def _load_quantum_modules(quantum_repo):
    if quantum_repo not in sys.path:
        sys.path.append(quantum_repo)
        sys.path.append(os.path.join(quantum_repo, "solvers"))
        sys.path.append(os.path.join(quantum_repo, "utils"))
    from solvers import qubo_matrices as QM  # noqa: WPS433
    from utils import helper  # noqa: WPS433

    return QM, helper


def _to_float_image(arr):
    x = arr.astype(np.float64)
    if x.max() > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def _prepare_image(path, downsample_scale=0.2):
    img = mpimg.imread(path)
    img = _to_float_image(img)
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] > 3:
        img = img[:, :, :3]
    h, w = img.shape[:2]
    nh = max(1, int(round(h * downsample_scale)))
    nw = max(1, int(round(w * downsample_scale)))
    img = resize(img, (nh, nw, img.shape[2]), anti_aliasing=True, preserve_range=True)
    return _to_float_image(img)


def _metrics(x_hat, x_true, miss_mask):
    rse_full = np.linalg.norm((x_hat - x_true).ravel()) / (np.linalg.norm(x_true.ravel()) + 1e-12)
    rse_missing = np.linalg.norm((x_hat[miss_mask] - x_true[miss_mask]).ravel()) / (
        np.linalg.norm(x_true[miss_mask].ravel()) + 1e-12
    )
    psnr = peak_signal_noise_ratio(x_true, x_hat, data_range=1.0)
    ssim = structural_similarity(x_true, x_hat, channel_axis=-1, data_range=1.0)
    return rse_full, rse_missing, psnr, ssim


def _clone_init_to_cp(init_wheels_np, init_core_np):
    wheels = [cp.asarray(w).copy() for w in init_wheels_np]
    core = [cp.asarray(init_core_np[0]).copy()]
    return wheels, core


def _soft_threshold(x, tau):
    return cp.sign(x) * cp.maximum(cp.abs(x) - tau, 0.0)


def run_twals_gpu(x_obs, omega, ranks, ranks_l, init_wheels_np, init_core_np, maxiters, c_update_interval):
    x_work = x_obs.copy()
    wheels, core = _clone_init_to_cp(init_wheels_np, init_core_np)
    n = x_work.ndim
    t0 = time.time()
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = xpu.subchain_matrix_1(cp, wheels, core, mode).T
            xnt = xpu.mode_unfolding_1(cp, x_work, mode).T
            zt, *_ = cp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = xpu.classical_mode_folding(cp, zt.T, wheels[mode - 1].shape)
        if (it + 1) % c_update_interval == 0:
            c = xpu.subchain_matrix_2(cp, wheels, ranks_l).T
            xt = xpu.mode_unfolding_2(x_work).T
            zzt, *_ = cp.linalg.lstsq(c, xt, rcond=None)
            core[0] = zzt.T.reshape(core[0].shape)
        x_hat = xpu.tensor_core_tensor(cp, wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
    return x_work, core, time.time() - t0


def run_twals_l1_gpu(
    x_obs, omega, ranks, ranks_l, init_wheels_np, init_core_np, maxiters, c_update_interval, lam_l1
):
    x_work = x_obs.copy()
    wheels, core = _clone_init_to_cp(init_wheels_np, init_core_np)
    n = x_work.ndim
    t0 = time.time()
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = xpu.subchain_matrix_1(cp, wheels, core, mode).T
            xnt = xpu.mode_unfolding_1(cp, x_work, mode).T
            zt, *_ = cp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = xpu.classical_mode_folding(cp, zt.T, wheels[mode - 1].shape)
        if (it + 1) % c_update_interval == 0:
            c = xpu.subchain_matrix_2(cp, wheels, ranks_l).T
            xt = xpu.mode_unfolding_2(x_work).T
            zzt, *_ = cp.linalg.lstsq(c, xt, rcond=None)
            core[0] = _soft_threshold(zzt.T.reshape(core[0].shape), lam_l1)
        x_hat = xpu.tensor_core_tensor(cp, wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
    return x_work, core, time.time() - t0


def solve_lp_qubo_gpu_exhaustive(A, b, params, w_sparsity, qm, helper):
    q, h = qm.generate_QUBO_linear_system_L0_sparsity_fixed_point(
        A, b, params["x0_min"], params["d_x0"], params["num_bits"], w_sparsity, params["w_fp"]
    )
    n = q.shape[0]
    if n > 24:
        raise RuntimeError(f"QUBO spin size too large for exhaustive GPU (n={n}); reduce rank/num_bits.")
    idx = cp.arange(1 << n, dtype=cp.uint32)[:, None]
    bit_pos = cp.arange(n, dtype=cp.uint32)[None, :]
    spins = ((idx >> bit_pos) & 1).astype(cp.float64)
    q_cp = cp.asarray(q, dtype=cp.float64)
    energies = cp.einsum("bi,ij,bj->b", spins, q_cp, spins) + h
    best = int(cp.argmin(energies).get())
    best_spins = cp.asnumpy(spins[best]).astype(int)
    return helper.convert_spins_to_solution(
        best_spins, A.shape[1], params["x0_min"], params["num_bits"], params["d_x0"]
    )


def run_twals_qubo_gpu(
    x_obs,
    omega,
    ranks,
    ranks_l,
    init_wheels_np,
    init_core_np,
    maxiters,
    c_update_interval,
    lam_qubo,
    qubo_params,
    qm,
    helper,
):
    x_work = x_obs.copy()
    wheels, core = _clone_init_to_cp(init_wheels_np, init_core_np)
    n = x_work.ndim
    offset = float(qubo_params.get("offset", 0.0))
    t0 = time.time()
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = xpu.subchain_matrix_1(cp, wheels, core, mode).T
            xnt = xpu.mode_unfolding_1(cp, x_work, mode).T
            zt, *_ = cp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = xpu.classical_mode_folding(cp, zt.T, wheels[mode - 1].shape)
        if (it + 1) % c_update_interval == 0:
            c_mat = cp.asnumpy(xpu.subchain_matrix_2(cp, wheels, ranks_l).T)
            xt = cp.asnumpy(xpu.mode_unfolding_2(x_work).ravel())
            if abs(offset) > 0:
                xt_eff = xt - c_mat @ (offset * np.ones(c_mat.shape[1], dtype=np.float64))
            else:
                xt_eff = xt
            c_prime = solve_lp_qubo_gpu_exhaustive(c_mat, xt_eff, qubo_params, lam_qubo, qm, helper)
            core[0] = cp.asarray((c_prime + offset).reshape(core[0].shape))
        x_hat = xpu.tensor_core_tensor(cp, wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
    return x_work, core, time.time() - t0


def suggest_qubo_params_from_image_gpu(x_obs, omega, ranks, ranks_l, init_wheels_np, init_core_np, maxiters, c_update_interval, lam_l1, num_bits):
    x_l1, c_l1, _ = run_twals_l1_gpu(
        x_obs, omega, ranks, ranks_l, init_wheels_np, init_core_np, maxiters, c_update_interval, lam_l1
    )
    c = cp.asnumpy(c_l1[0]).ravel()
    c_low = float(np.quantile(c, 0.01))
    c_high = float(np.quantile(c, 0.99))
    levels = 2 ** num_bits
    d_x0 = (c_high - c_low) / max(levels - 1, 1)
    if d_x0 <= 0:
        d_x0 = 1.0
    # Align quantization grid so that one representable level is exactly zero:
    # c_i = offset + d_x0 * q, q in {0, ..., levels-1}.
    # Choose q_zero nearest to the data-driven lower bound, then set offset.
    q_zero = int(np.clip(np.round(-c_low / d_x0), 0, levels - 1))
    offset = -q_zero * d_x0
    _ = x_l1
    return {"x0_min": 0.0, "d_x0": d_x0, "num_bits": num_bits, "w_fp": 1.0, "offset": offset}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-id", type=int, default=9)
    parser.add_argument("--image", type=str, default="cat1.jpg")
    parser.add_argument("--downsample", type=float, default=0.2)
    parser.add_argument("--sample-ratio", type=float, default=0.2)
    parser.add_argument("--maxiters", type=int, default=200)
    parser.add_argument("--c-update-interval", type=int, default=5)
    parser.add_argument("--lam-l1", type=float, default=1e-3)
    parser.add_argument("--lam-qubo", type=float, default=5e-3)
    parser.add_argument("--rank-candidates", type=str, default="2,3,4")
    parser.add_argument("--ranks-l", type=str, default="2,2,3")
    parser.add_argument("--num-bits", type=int, default=1)
    parser.add_argument("--include-qubo", action="store_true")
    args = parser.parse_args()

    cp.cuda.Device(args.gpu_id).use()
    np.random.seed(123)
    cp.random.seed(123)

    x_true_np = _prepare_image(args.image, downsample_scale=args.downsample)
    x_true = cp.asarray(x_true_np)
    omega_np = np.random.rand(*x_true_np.shape) < args.sample_ratio
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np

    ranks_l = [int(v) for v in args.ranks_l.split(",")]
    rank_vals = [int(v) for v in args.rank_candidates.split(",")]
    quantum_repo = "/home/peilin/quantum_sparse_coding"
    qm, helper = _load_quantum_modules(quantum_repo) if args.include_qubo else (None, None)

    out_dir = Path("experiments/rank_sweep_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "rank_sweep_results.csv"
    rows = []

    for r in rank_vals:
        ranks = [r, r, r]
        # fixed shared initialization for fair comparison across methods at this rank
        init_wheels_np = []
        n = len(ranks)
        for i in range(n):
            r1 = ranks[i]
            r2 = ranks[(i + 1) % n]
            init_wheels_np.append(np.random.randn(r1, x_true_np.shape[i], ranks_l[i], r2))
        init_core_np = [np.random.randn(*tuple(ranks_l))]

        x_tw, c_tw, t_tw = run_twals_gpu(
            x_obs, omega, ranks, ranks_l, init_wheels_np, init_core_np, args.maxiters, args.c_update_interval
        )
        mtw = _metrics(cp.asnumpy(x_tw), x_true_np, miss_np)
        rows.append(
            {
                "rank": r,
                "method": "TWALS-GPU",
                "rse_full": mtw[0],
                "rse_missing": mtw[1],
                "psnr": mtw[2],
                "ssim": mtw[3],
                "core_nnz": float(cp.mean(cp.abs(c_tw[0]) > 1e-12).get()),
                "core_l1": float(cp.sum(cp.abs(c_tw[0])).get()),
                "time_sec": t_tw,
            }
        )

        x_l1, c_l1, t_l1 = run_twals_l1_gpu(
            x_obs,
            omega,
            ranks,
            ranks_l,
            init_wheels_np,
            init_core_np,
            args.maxiters,
            args.c_update_interval,
            args.lam_l1,
        )
        ml1 = _metrics(cp.asnumpy(x_l1), x_true_np, miss_np)
        rows.append(
            {
                "rank": r,
                "method": "TWALS-L1-GPU",
                "rse_full": ml1[0],
                "rse_missing": ml1[1],
                "psnr": ml1[2],
                "ssim": ml1[3],
                "core_nnz": float(cp.mean(cp.abs(c_l1[0]) > 1e-12).get()),
                "core_l1": float(cp.sum(cp.abs(c_l1[0])).get()),
                "time_sec": t_l1,
            }
        )

        if args.include_qubo:
            qubo_params = suggest_qubo_params_from_image_gpu(
                x_obs,
                omega,
                ranks,
                ranks_l,
                init_wheels_np,
                init_core_np,
                maxiters=min(50, args.maxiters),
                c_update_interval=args.c_update_interval,
                lam_l1=args.lam_l1,
                num_bits=args.num_bits,
            )
            x_qb, c_qb, t_qb = run_twals_qubo_gpu(
                x_obs,
                omega,
                ranks,
                ranks_l,
                init_wheels_np,
                init_core_np,
                args.maxiters,
                args.c_update_interval,
                args.lam_qubo,
                qubo_params,
                qm,
                helper,
            )
            mqb = _metrics(cp.asnumpy(x_qb), x_true_np, miss_np)
            rows.append(
                {
                    "rank": r,
                    "method": "TWALS-QUBO-GPU",
                    "rse_full": mqb[0],
                    "rse_missing": mqb[1],
                    "psnr": mqb[2],
                    "ssim": mqb[3],
                    "core_nnz": float(cp.mean(cp.abs(c_qb[0]) > 1e-12).get()),
                    "core_l1": float(cp.sum(cp.abs(c_qb[0])).get()),
                    "time_sec": t_qb,
                }
            )

        print(f"[done] rank={r}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "method",
                "rse_full",
                "rse_missing",
                "psnr",
                "ssim",
                "core_nnz",
                "core_l1",
                "time_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("=== Rank Sweep Prepared/Completed ===")
    print(f"image={args.image}, shape={x_true_np.shape}, sample_ratio={args.sample_ratio}, gpu={args.gpu_id}")
    print(f"maxiters={args.maxiters}, c_update_interval={args.c_update_interval}, ranks_l={ranks_l}")
    print(f"include_qubo={args.include_qubo}, num_bits={args.num_bits}")
    print(f"results_csv={out_csv.resolve()}")


if __name__ == "__main__":
    main()
