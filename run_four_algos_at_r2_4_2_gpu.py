"""Four-algorithm comparison on the sweet-spot configuration.

ranks=[2,4,2], ranks_l=[2,2,2], lam=5e-3, kodim19, 200x200.
Algorithms: TWALS, TWALS-L1, TWALS-QUBO (2-bit adaptive levels), TWALS-QMASK.
All share the same image, omega, and init seed.
"""

import time
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np

from run_image_completion_experiment_gpu import (
    suggest_qubo_params_from_l1_core_gpu,
    twals_qubo_completion_gpu,
    twals_qmask_completion_gpu,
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
    ranks_l = [2, 2, 2]  # |C|=8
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
        f"ranks_l={ranks_l}, |C|={int(np.prod(ranks_l))}, "
        f"sample_ratio={sample_ratio}, maxiters={maxiters}, "
        f"c_update_interval={c_update_interval}, lam={lam}"
    )

    # 1) TWALS baseline.
    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_tw, c_tw = twals_completion_gpu(
        x_obs, omega, ranks, ranks_l, maxiters, c_update_interval
    )
    t_tw = time.time() - t0

    # 2) TWALS-L1.
    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_l1, c_l1 = twals_l1_completion_gpu(
        x_obs, omega, ranks, ranks_l, lam, maxiters, c_update_interval
    )
    t_l1 = time.time() - t0

    # 3) TWALS-QUBO with 2-bit levels adapted to the L1 core distribution.
    qubo_params = suggest_qubo_params_from_l1_core_gpu(c_l1[0], num_bits=2)
    print(
        f"QUBO 2-bit adaptive levels: x_min={qubo_params['x0_min']:.4f}, "
        f"d={qubo_params['d_x0']:.4f}, offset={qubo_params['offset']:.4f}"
    )
    levels = [qubo_params["x0_min"] + qubo_params["d_x0"] * k + qubo_params["offset"] for k in range(4)]
    print(f"  levels = {[round(v, 4) for v in levels]}")

    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_qb, c_qb = twals_qubo_completion_gpu(
        x_obs, omega, ranks, ranks_l,
        qubo_params=qubo_params, lam=lam,
        maxiters=maxiters, c_update_interval=c_update_interval,
    )
    t_qb = time.time() - t0

    # 4) TWALS-QMASK.
    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_qm, c_qm = twals_qmask_completion_gpu(
        x_obs, omega, ranks, ranks_l,
        lam=lam, maxiters=maxiters, c_update_interval=c_update_interval,
    )
    t_qm = time.time() - t0

    x_tw_np = cp.asnumpy(x_tw); x_l1_np = cp.asnumpy(x_l1)
    x_qb_np = cp.asnumpy(x_qb); x_qm_np = cp.asnumpy(x_qm)
    c_tw_np = cp.asnumpy(c_tw[0]); c_l1_np = cp.asnumpy(c_l1[0])
    c_qb_np = cp.asnumpy(c_qb[0]); c_qm_np = cp.asnumpy(c_qm[0])

    m_tw = _metrics(x_tw_np, x_true_np, miss_np)
    m_l1 = _metrics(x_l1_np, x_true_np, miss_np)
    m_qb = _metrics(x_qb_np, x_true_np, miss_np)
    m_qm = _metrics(x_qm_np, x_true_np, miss_np)

    out_dir = Path("experiments/four_algos_at_r2_4_2_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [
        ("TWALS-GPU",        x_tw_np, c_tw_np, m_tw, t_tw),
        ("TWALS-L1-GPU",     x_l1_np, c_l1_np, m_l1, t_l1),
        ("TWALS-QUBO-GPU",   x_qb_np, c_qb_np, m_qb, t_qb),
        ("TWALS-QMASK-GPU",  x_qm_np, c_qm_np, m_qm, t_qm),
    ]

    print(
        "\nmethod            | RSE(full)  | RSE(missing) | PSNR(dB) | SSIM    | "
        "core_nnz | core_l1    | time(s)"
    )
    for name, _x, c, m, t in results:
        nnz = float(np.mean(np.abs(c) > 1e-12))
        l1v = float(np.sum(np.abs(c)))
        print(
            f"{name:17s} | {m[0]:10.6f} | {m[1]:12.6f} | {m[2]:8.4f} | "
            f"{m[3]:7.4f} | {nnz:8.4f} | {l1v:10.5f} | {t:7.3f}"
        )

    # Compact 6-panel figure: GT + observed + 4 reconstructions.
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.5))
    panels = [("GT", x_true_np), ("Observed", cp.asnumpy(x_obs))] + [
        (name, xh) for name, xh, *_ in results
    ]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(
        f"{image_path} | ranks={ranks}, ranks_l={ranks_l} (|C|=8), lam={lam}"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "panel.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Also save each reconstruction separately.
    plt.imsave(out_dir / "ground_truth.png", np.clip(x_true_np, 0, 1))
    plt.imsave(out_dir / "observed_masked.png", np.clip(cp.asnumpy(x_obs), 0, 1))
    for name, xh, *_ in results:
        plt.imsave(out_dir / f"recon_{name.replace('-', '_').lower()}.png", np.clip(xh, 0, 1))

    print(f"\npanel: {(out_dir / 'panel.png').resolve()}")


if __name__ == "__main__":
    main()
