"""Compare QUBO level-selection schemes.

Config: ranks=[2,4,2], ranks_l=[2,2,2], |C|=8, lam=5e-3, kodim19 200x200.
Variants:
  - TWALS baseline
  - TWALS-L1
  - QUBO 2-bit, original (L1-core quantile estimate, fixed for whole run)
  - QUBO 2-bit, adaptive (per-iter MSE-optimal levels)
  - QUBO 3-bit, adaptive (per-iter MSE-optimal levels, 8 levels, 24 spins)
"""

import time
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np

from run_image_completion_experiment_gpu import (
    suggest_qubo_params_from_l1_core_gpu,
    suggest_qubo_params_from_core_optimal_mse,
    twals_qubo_completion_gpu,
    twals_qubo_adaptive_completion_gpu,
)
from run_multi_image_experiment_gpu import (
    _load_image,
    _metrics,
    twals_completion_gpu,
    twals_l1_completion_gpu,
)


def main():
    cp.cuda.Device(9).use()

    image_path = "data/kodak24/kodim19.png"
    target_size = 200
    sample_ratio = 0.2
    ranks = [2, 4, 2]
    ranks_l = [2, 2, 2]
    maxiters = 200
    c_update_interval = 5
    lam = 5e-3
    seed = 123

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio
    x_true = cp.asarray(x_true_np)
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np

    print(
        f"image={image_path}, shape={x_true_np.shape}, ranks={ranks}, "
        f"ranks_l={ranks_l}, |C|={int(np.prod(ranks_l))}, lam={lam}"
    )

    results = []

    def run(name, fn):
        np.random.seed(seed); cp.random.seed(seed)
        t0 = time.time()
        x_hat, core_out = fn()
        t = time.time() - t0
        x_np = cp.asnumpy(x_hat)
        c_np = cp.asnumpy(core_out[0])
        m = _metrics(x_np, x_true_np, miss_np)
        nnz = float(np.mean(np.abs(c_np) > 1e-12))
        l1v = float(np.sum(np.abs(c_np)))
        results.append((name, x_np, c_np, m, t, nnz, l1v))
        return x_hat, core_out

    def print_levels(tag, params):
        L = 2 ** params["num_bits"]
        lv = [params["offset"] + params["d_x0"] * k for k in range(L)]
        print(f"  {tag:28s} levels = {[round(v, 4) for v in lv]}")

    # 1) TWALS.
    _, c_tw_full = run("TWALS", lambda: twals_completion_gpu(
        x_obs, omega, ranks, ranks_l, maxiters, c_update_interval
    ))
    # 2) TWALS-L1.
    _, c_l1_full = run("TWALS-L1", lambda: twals_l1_completion_gpu(
        x_obs, omega, ranks, ranks_l, lam, maxiters, c_update_interval
    ))

    # Pre-computed level schemes (fixed throughout run).
    qp_orig = suggest_qubo_params_from_l1_core_gpu(c_l1_full[0], num_bits=2)
    qp_l1_mse_2 = suggest_qubo_params_from_core_optimal_mse(c_l1_full[0], num_bits=2)
    qp_tw_mse_2 = suggest_qubo_params_from_core_optimal_mse(c_tw_full[0], num_bits=2)
    qp_l1_mse_3 = suggest_qubo_params_from_core_optimal_mse(c_l1_full[0], num_bits=3)
    qp_tw_mse_3 = suggest_qubo_params_from_core_optimal_mse(c_tw_full[0], num_bits=3)

    print("\nQUBO level schemes:")
    print_levels("2-bit orig (L1 quantile)", qp_orig)
    print_levels("2-bit L1-core MSE-optimal", qp_l1_mse_2)
    print_levels("2-bit TWALS-core MSE-optimal", qp_tw_mse_2)
    print_levels("3-bit L1-core MSE-optimal", qp_l1_mse_3)
    print_levels("3-bit TWALS-core MSE-optimal", qp_tw_mse_3)

    run("QUBO-2b-L1quant", lambda: twals_qubo_completion_gpu(
        x_obs, omega, ranks, ranks_l, qubo_params=qp_orig, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    run("QUBO-2b-L1mse",   lambda: twals_qubo_completion_gpu(
        x_obs, omega, ranks, ranks_l, qubo_params=qp_l1_mse_2, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    run("QUBO-2b-TWmse",   lambda: twals_qubo_completion_gpu(
        x_obs, omega, ranks, ranks_l, qubo_params=qp_tw_mse_2, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    run("QUBO-3b-L1mse",   lambda: twals_qubo_completion_gpu(
        x_obs, omega, ranks, ranks_l, qubo_params=qp_l1_mse_3, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    run("QUBO-3b-TWmse",   lambda: twals_qubo_completion_gpu(
        x_obs, omega, ranks, ranks_l, qubo_params=qp_tw_mse_3, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    run("QUBO-2b-adapt", lambda: twals_qubo_adaptive_completion_gpu(
        x_obs, omega, ranks, ranks_l, num_bits=2, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    run("QUBO-3b-adapt", lambda: twals_qubo_adaptive_completion_gpu(
        x_obs, omega, ranks, ranks_l, num_bits=3, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))

    out_dir = Path("experiments/qubo_levels_compare_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        "\nmethod           | PSNR(dB) |  SSIM  |  RSE(full) | RSE(miss) | "
        "core_nnz | core_L1  |  time(s)"
    )
    for name, _x, _c, m, t, nnz, l1v in results:
        print(
            f"{name:16s} | {m[2]:8.4f} | {m[3]:6.4f} | {m[0]:10.6f} | "
            f"{m[1]:9.6f} | {nnz:8.4f} | {l1v:8.4f} | {t:8.3f}"
        )

    # Plot panel: GT + observed + each reconstruction.
    panels = [("GT", x_true_np), ("Observed", cp.asnumpy(x_obs))] + [
        (name, xh) for name, xh, *_ in results
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.6))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"{image_path} | ranks={ranks}, ranks_l={ranks_l} (|C|=8), lam={lam}"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "panel.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\npanel: {(out_dir / 'panel.png').resolve()}")


if __name__ == "__main__":
    main()
