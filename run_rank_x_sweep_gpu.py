"""Sweep x in ranks=[2, x, 2] with ranks_l=[2,2,2] fixed (GPU).

Image, lam_l1=3e-3, and other config held fixed from the previous lambda
sweep conclusion.
"""

import csv
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np

from run_multi_image_experiment_gpu import _load_image
from run_rank_sweep_l1_vs_twals_gpu import run_one


def main():
    cp.cuda.Device(9).use()

    image_path = "data/kodak24/kodim19.png"
    target_size = 200
    sample_ratio = 0.2
    ranks_l = [2, 2, 2]
    maxiters = 200
    c_update_interval = 5
    lam_l1 = 3e-3
    seed = 123

    x_list = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio

    out_dir = Path("experiments/rank_x_sweep_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"image={image_path}, target={target_size}, sample_ratio={sample_ratio}, "
        f"maxiters={maxiters}, c_update_interval={c_update_interval}, "
        f"lam_l1={lam_l1}, ranks_l={ranks_l}"
    )
    print(
        f"{'x':>4s} |  {'PSNR_TW':>8s} {'PSNR_L1':>8s} {'dPSNR':>7s} | "
        f"{'SSIM_TW':>7s} {'SSIM_L1':>7s} {'dSSIM':>7s} | "
        f"{'nnz_TW':>6s} {'nnz_L1':>6s} | {'L1_TW':>7s} {'L1_L1':>7s}"
    )
    print("-" * 105)

    rows = []
    for x in x_list:
        ranks = [2, x, 2]
        r = run_one(
            x_true_np, omega_np, ranks, ranks_l,
            maxiters, c_update_interval, lam_l1, seed=seed,
        )
        rows.append(r)
        tag = ""
        if r["d_psnr"] > 0.1:
            tag = "  <<<"
        elif r["d_psnr"] > 0.05:
            tag = "  <--"
        print(
            f"{x:>4d} |  {r['psnr_tw']:8.4f} {r['psnr_l1']:8.4f} {r['d_psnr']:+7.4f} | "
            f"{r['ssim_tw']:7.4f} {r['ssim_l1']:7.4f} {r['d_ssim']:+7.4f} | "
            f"{r['nnz_tw']:6.3f} {r['nnz_l1']:6.3f} | "
            f"{r['l1_tw']:7.3f} {r['l1_l1']:7.3f}{tag}",
            flush=True,
        )

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    xs = np.array(x_list)
    psnr_tw = np.array([r["psnr_tw"] for r in rows])
    psnr_l1 = np.array([r["psnr_l1"] for r in rows])
    dpsnr = psnr_l1 - psnr_tw
    nnz_l1 = np.array([r["nnz_l1"] for r in rows])
    l1_tw = np.array([r["l1_tw"] for r in rows])
    l1_l1 = np.array([r["l1_l1"] for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.plot(xs, psnr_tw, "o-", label="TWALS")
    ax.plot(xs, psnr_l1, "s--", label="TWALS-L1 (lam=3e-3)")
    ax.set_xlabel("x (middle mode rank)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR vs ranks=[2,x,2]")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.axhline(0, color="gray", linestyle=":")
    ax.plot(xs, dpsnr, "o-", color="C2")
    ax.set_xlabel("x"); ax.set_ylabel("dPSNR = PSNR_L1 - PSNR_TW")
    ax.set_title("Gain from L1 vs x")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(xs, l1_tw, "o-", label="TWALS core_L1")
    ax.plot(xs, l1_l1, "s--", label="TWALS-L1 core_L1")
    ax.plot(xs, nnz_l1 * 8, "^-", label="nnz_L1 * |C|=8 (count)", color="C3", alpha=0.7)
    ax.set_xlabel("x"); ax.set_ylabel("core L1 / active count")
    ax.set_title("core L1 and active count vs x")
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"{image_path} | ranks=[2,x,2], ranks_l={ranks_l} (|C|=8), lam=3e-3"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "rank_x_sweep.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    best_by_dpsnr = max(rows, key=lambda r: r["d_psnr"])
    best_by_l1 = max(rows, key=lambda r: r["psnr_l1"])

    print("\n==== Summary ====")
    print(
        f"Best dPSNR : x={best_by_dpsnr['ranks'][1]}, "
        f"PSNR {best_by_dpsnr['psnr_tw']:.4f} -> {best_by_dpsnr['psnr_l1']:.4f} "
        f"(dPSNR={best_by_dpsnr['d_psnr']:+.4f}, nnz {best_by_dpsnr['nnz_tw']:.3f}->{best_by_dpsnr['nnz_l1']:.3f})"
    )
    print(
        f"Best PSNR_L1: x={best_by_l1['ranks'][1]}, "
        f"PSNR_L1={best_by_l1['psnr_l1']:.4f} (TWALS={best_by_l1['psnr_tw']:.4f}, "
        f"dPSNR={best_by_l1['d_psnr']:+.4f}, nnz {best_by_l1['nnz_tw']:.3f}->{best_by_l1['nnz_l1']:.3f})"
    )
    print(f"CSV: {csv_path.resolve()}")
    print(f"Plot: {(out_dir / 'rank_x_sweep.png').resolve()}")


if __name__ == "__main__":
    main()
