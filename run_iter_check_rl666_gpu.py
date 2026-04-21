"""Convergence + lambda diagnostic at ranks=[2,2,2], ranks_l=[6,6,6] (|C|=216).

Question: does the TWALS / TWALS-L1 underperformance at large core come from
insufficient iterations rather than from the L1 prox being useless?

Strategy: sweep (maxiters x lam) for TWALS-L1 (lam=0 is TWALS) and report the
full convergence curve. If L1 really provides "rank robustness", at large
enough maxiters with right lam, PSNR at |C|=216 should approach / match the
well-chosen rL=[3,3,3] reference (~23.27 dB).
"""

import time
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np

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
    ranks = [2, 2, 2]
    ranks_l = [6, 6, 6]
    c_update_interval = 5
    seed = 123

    iter_list = [200, 500, 1000, 2000]
    lam_list = [0.0, 7e-4, 1e-3, 2e-3, 3e-3]

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio
    x_true = cp.asarray(x_true_np)
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np

    out_dir = Path("experiments/iter_check_rl666_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = {"rl333_twals": 23.2743}  # TWALS @ r=[2,2,2], rL=[3,3,3] ref.

    print(
        f"image={image_path}, shape={x_true_np.shape}, ranks={ranks}, "
        f"ranks_l={ranks_l}, |C|={int(np.prod(ranks_l))}, "
        f"sample_ratio={sample_ratio}, c_update_interval={c_update_interval}"
    )
    print(f"Reference: TWALS @ rL=[3,3,3] gave PSNR={ref['rl333_twals']:.4f}\n")

    header = f"{'maxit':>6s} {'lam':>8s} | {'PSNR':>8s} {'SSIM':>7s} {'nnz':>6s} {'coreL1':>8s} {'t(s)':>6s}"
    print(header)
    print("-" * len(header))

    psnr_grid = np.zeros((len(iter_list), len(lam_list)))
    nnz_grid = np.zeros_like(psnr_grid)
    time_grid = np.zeros_like(psnr_grid)

    for i, maxit in enumerate(iter_list):
        for j, lam in enumerate(lam_list):
            np.random.seed(seed); cp.random.seed(seed)
            t0 = time.time()
            if lam == 0.0:
                x_hat, core = twals_completion_gpu(
                    x_obs, omega, ranks, ranks_l, maxit, c_update_interval
                )
            else:
                x_hat, core = twals_l1_completion_gpu(
                    x_obs, omega, ranks, ranks_l, lam, maxit, c_update_interval
                )
            t = time.time() - t0
            m = _metrics(cp.asnumpy(x_hat), x_true_np, miss_np)
            c_np = cp.asnumpy(core[0])
            nnz = float(np.mean(np.abs(c_np) > 1e-12))
            l1v = float(np.sum(np.abs(c_np)))
            psnr_grid[i, j] = m[2]
            nnz_grid[i, j] = nnz
            time_grid[i, j] = t
            tag = "  (TWALS)" if lam == 0.0 else ""
            print(
                f"{maxit:>6d} {lam:8.4g} | {m[2]:8.4f} {m[3]:7.4f} {nnz:6.3f} "
                f"{l1v:8.3f} {t:6.1f}{tag}",
                flush=True,
            )
        print("-" * len(header))

    # Visual: PSNR vs iter for each lam.
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    ax = axes[0]
    ax.axhline(ref["rl333_twals"], color="red", linestyle="--",
               label=f"TWALS @ rL=[3,3,3] = {ref['rl333_twals']:.3f}")
    for j, lam in enumerate(lam_list):
        label = "TWALS (lam=0)" if lam == 0.0 else f"L1 lam={lam:g}"
        ax.plot(iter_list, psnr_grid[:, j], "o-", label=label)
    ax.set_xlabel("maxiters"); ax.set_ylabel("PSNR (dB)")
    ax.set_title(f"Convergence at |C|=216 (r={ranks}, rL={ranks_l})")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1]
    im = ax.imshow(psnr_grid, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(lam_list)))
    ax.set_xticklabels([f"{lam:g}" for lam in lam_list], rotation=45)
    ax.set_yticks(range(len(iter_list))); ax.set_yticklabels(iter_list)
    ax.set_xlabel("lam"); ax.set_ylabel("maxiters")
    ax.set_title("PSNR heatmap")
    for i in range(psnr_grid.shape[0]):
        for j in range(psnr_grid.shape[1]):
            ax.text(j, i, f"{psnr_grid[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if psnr_grid[i, j] < psnr_grid.max() - 1.0 else "black",
                    fontsize=8)
    plt.colorbar(im, ax=ax, label="PSNR (dB)")

    fig.suptitle(f"{image_path} | convergence diagnostic for |C|=216")
    fig.tight_layout()
    fig.savefig(out_dir / "iter_check.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print("\n==== Best PSNR over entire (maxit, lam) grid ====")
    i_best, j_best = np.unravel_index(np.argmax(psnr_grid), psnr_grid.shape)
    print(f"  maxit={iter_list[i_best]}, lam={lam_list[j_best]:g}, "
          f"PSNR={psnr_grid[i_best, j_best]:.4f}, nnz={nnz_grid[i_best, j_best]:.3f}, "
          f"time={time_grid[i_best, j_best]:.1f}s")
    print(f"  reference TWALS @ rL=[3,3,3]: {ref['rl333_twals']:.4f}")
    gap = ref["rl333_twals"] - psnr_grid[i_best, j_best]
    print(f"  gap to reference: {gap:+.4f} dB "
          f"({'ROBUST' if gap < 0.3 else 'NOT ROBUST'})")
    print(f"\nPlot: {(out_dir / 'iter_check.png').resolve()}")


if __name__ == "__main__":
    main()
