"""Rank sweep: TWALS vs TWALS-L1 on a single image (GPU).

Fix a single Kodak image, everything else (maxiters, c_update_interval,
sample_ratio, lam_l1) fixed. Sweep (ranks, ranks_l) and report PSNR / SSIM /
core-nnz / core-L1 for each; flag configs where L1 clearly beats TWALS.
"""

import csv
import time
from itertools import product
from pathlib import Path

import cupy as cp
import numpy as np

from run_multi_image_experiment_gpu import (
    _load_image,
    _metrics,
    twals_completion_gpu,
    twals_l1_completion_gpu,
)


def run_one(x_true_np, omega_np, ranks, ranks_l, maxiters, c_update_interval, lam_l1, seed=123):
    x_true = cp.asarray(x_true_np)
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np

    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_tw, c_tw = twals_completion_gpu(
        x_obs, omega, ranks, ranks_l, maxiters, c_update_interval
    )
    t_tw = time.time() - t0
    m_tw = _metrics(cp.asnumpy(x_tw), x_true_np, miss_np)
    c_tw_np = cp.asnumpy(c_tw[0])

    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_l1, c_l1 = twals_l1_completion_gpu(
        x_obs, omega, ranks, ranks_l, lam_l1, maxiters, c_update_interval
    )
    t_l1 = time.time() - t0
    m_l1 = _metrics(cp.asnumpy(x_l1), x_true_np, miss_np)
    c_l1_np = cp.asnumpy(c_l1[0])

    return {
        "ranks": tuple(ranks), "ranks_l": tuple(ranks_l),
        "core_size": int(np.prod(ranks_l)),
        "psnr_tw": m_tw[2], "ssim_tw": m_tw[3], "rse_tw": m_tw[0],
        "nnz_tw": float(np.mean(np.abs(c_tw_np) > 1e-12)),
        "l1_tw": float(np.sum(np.abs(c_tw_np))),
        "time_tw": t_tw,
        "psnr_l1": m_l1[2], "ssim_l1": m_l1[3], "rse_l1": m_l1[0],
        "nnz_l1": float(np.mean(np.abs(c_l1_np) > 1e-12)),
        "l1_l1": float(np.sum(np.abs(c_l1_np))),
        "time_l1": t_l1,
        "d_psnr": m_l1[2] - m_tw[2],
        "d_ssim": m_l1[3] - m_tw[3],
    }


def main():
    cp.cuda.Device(9).use()

    image_path = "data/kodak24/kodim19.png"
    target_size = 200
    sample_ratio = 0.2
    maxiters = 200
    c_update_interval = 5
    lam_l1 = 1e-3
    seed = 123

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio

    # Sweep grid. Keep |C|=prod(ranks_l) <= 36 so core stays sane.
    ranks_grid = [
        [2, 2, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5], [6, 6, 6], [8, 8, 8], [10, 10, 10],
        [2, 5, 2], [4, 8, 4], [3, 6, 3],
    ]
    ranks_l_grid = [
        [2, 2, 2], [2, 2, 3], [2, 3, 3], [3, 3, 3], [2, 3, 4], [3, 3, 4],
    ]

    out_dir = Path("experiments/rank_sweep_l1_vs_twals_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    header = (
        f"{'ranks':>14s} | {'ranks_l':>12s} | {'|C|':>4s} | "
        f"{'PSNR_TW':>8s} {'PSNR_L1':>8s} {'dPSNR':>7s} | "
        f"{'SSIM_TW':>7s} {'SSIM_L1':>7s} | "
        f"{'nnz_TW':>6s} {'nnz_L1':>6s} | "
        f"{'L1_TW':>7s} {'L1_L1':>7s}"
    )
    print(header)
    print("-" * len(header))

    for ranks, ranks_l in product(ranks_grid, ranks_l_grid):
        r = run_one(
            x_true_np, omega_np, ranks, ranks_l,
            maxiters, c_update_interval, lam_l1, seed=seed,
        )
        rows.append(r)
        tag = " <-- L1 better" if r["d_psnr"] > 0.05 else ""
        print(
            f"{str(ranks):>14s} | {str(ranks_l):>12s} | {r['core_size']:>4d} | "
            f"{r['psnr_tw']:8.4f} {r['psnr_l1']:8.4f} {r['d_psnr']:+7.4f} | "
            f"{r['ssim_tw']:7.4f} {r['ssim_l1']:7.4f} | "
            f"{r['nnz_tw']:6.3f} {r['nnz_l1']:6.3f} | "
            f"{r['l1_tw']:7.3f} {r['l1_l1']:7.3f}{tag}",
            flush=True,
        )

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n==== Top configs where L1 improves PSNR over TWALS ====")
    rows_sorted = sorted(rows, key=lambda r: -r["d_psnr"])
    for r in rows_sorted[:10]:
        print(
            f"  ranks={str(r['ranks']):>14s} ranks_l={str(r['ranks_l']):>12s} "
            f"|C|={r['core_size']:>3d}  "
            f"PSNR {r['psnr_tw']:7.4f} -> {r['psnr_l1']:7.4f} (dPSNR={r['d_psnr']:+.4f}, "
            f"dSSIM={r['d_ssim']:+.4f})  nnz {r['nnz_tw']:.3f}->{r['nnz_l1']:.3f}"
        )
    print(f"\nImage: {image_path}, target={target_size}x{target_size}x3, "
          f"sample_ratio={sample_ratio}, maxiters={maxiters}, "
          f"c_update_interval={c_update_interval}, lam_l1={lam_l1}")
    print(f"CSV: {csv_path.resolve()}")


if __name__ == "__main__":
    main()
