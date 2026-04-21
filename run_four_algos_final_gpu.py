"""Four-algorithm comparison with the final clean level-init scheme.

QUBO uses MSE-optimal uniform levels fitted ONCE to the TWALS core
(no per-iteration adaptation). 3-bit by default for |C|=8 (24 spins,
within exhaustive limit); fall back to 2-bit for larger cores.

Default config: sweet-spot found earlier (ranks=[2,4,2], ranks_l=[2,2,2],
lam=5e-3) on kodim19 200x200. Easily extendable to other images.
"""

import time
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np

from run_image_completion_experiment_gpu import (
    suggest_qubo_params_from_core_optimal_mse,
    twals_qubo_completion_gpu,
    twals_qmask_completion_gpu,
)
from run_multi_image_experiment_gpu import (
    _load_image,
    _metrics,
    twals_completion_gpu,
    twals_l1_completion_gpu,
)


def run_all(x_true_np, omega_np, ranks, ranks_l, maxiters, c_update_interval,
            lam, num_bits, seed=123):
    x_true = cp.asarray(x_true_np)
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np
    results = []

    def _run(name, fn):
        np.random.seed(seed); cp.random.seed(seed)
        t0 = time.time()
        x_hat, core_out = fn()
        t = time.time() - t0
        x_np = cp.asnumpy(x_hat); c_np = cp.asnumpy(core_out[0])
        m = _metrics(x_np, x_true_np, miss_np)
        nnz = float(np.mean(np.abs(c_np) > 1e-12))
        l1v = float(np.sum(np.abs(c_np)))
        results.append({
            "method": name, "x_hat": x_np, "core": c_np,
            "psnr": m[2], "ssim": m[3], "rse": m[0], "rse_miss": m[1],
            "nnz": nnz, "core_l1": l1v, "time": t,
        })
        return x_hat, core_out

    _, c_tw = _run("TWALS", lambda: twals_completion_gpu(
        x_obs, omega, ranks, ranks_l, maxiters, c_update_interval
    ))
    _run("TWALS-L1", lambda: twals_l1_completion_gpu(
        x_obs, omega, ranks, ranks_l, lam, maxiters, c_update_interval
    ))
    # Good init: one-shot MSE-optimal fit on the TWALS core.
    qp = suggest_qubo_params_from_core_optimal_mse(c_tw[0], num_bits=num_bits)
    levels = [qp["offset"] + qp["d_x0"] * k for k in range(2 ** num_bits)]
    _run(f"TWALS-QUBO-{num_bits}b", lambda: twals_qubo_completion_gpu(
        x_obs, omega, ranks, ranks_l, qubo_params=qp, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    _run("TWALS-QMASK", lambda: twals_qmask_completion_gpu(
        x_obs, omega, ranks, ranks_l, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    ))
    return results, cp.asnumpy(x_obs), levels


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
    num_bits = 3  # |C|=8 * 3 = 24 spins, at the exhaustive GPU cap
    seed = 123

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio

    results, x_obs_np, levels = run_all(
        x_true_np, omega_np, ranks, ranks_l,
        maxiters, c_update_interval, lam, num_bits, seed=seed,
    )

    out_dir = Path("experiments/four_algos_final_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"image={image_path}, shape={x_true_np.shape}, ranks={ranks}, "
        f"ranks_l={ranks_l}, |C|={int(np.prod(ranks_l))}, "
        f"sample_ratio={sample_ratio}, maxiters={maxiters}, "
        f"c_update_interval={c_update_interval}, lam={lam}"
    )
    print(f"QUBO {num_bits}-bit levels (MSE-optimal on TWALS core, fixed): "
          f"{[round(v, 4) for v in levels]}")

    print(
        "\nmethod         | PSNR(dB) |  SSIM  | RSE(full) | RSE(miss) | "
        "nnz   | core_L1 | time(s)"
    )
    for r in results:
        print(
            f"{r['method']:14s} | {r['psnr']:8.4f} | {r['ssim']:6.4f} | "
            f"{r['rse']:9.6f} | {r['rse_miss']:9.6f} | {r['nnz']:5.3f} | "
            f"{r['core_l1']:7.4f} | {r['time']:7.2f}"
        )

    panels = [("GT", x_true_np), ("Observed", x_obs_np)] + [
        (r["method"], r["x_hat"]) for r in results
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.6))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=9); ax.axis("off")
    fig.suptitle(
        f"{image_path} | ranks={ranks}, ranks_l={ranks_l} (|C|={int(np.prod(ranks_l))}), "
        f"lam={lam}, QUBO={num_bits}-bit fixed TWALS-MSE levels"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "panel.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\npanel: {(out_dir / 'panel.png').resolve()}")


if __name__ == "__main__":
    main()
