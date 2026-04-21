"""Rank sweep at lam_l1=1e-3, c_update_interval=1, maxiters=200 (GPU).

Find rank configs where TWALS-L1 clearly beats TWALS on kodim19, under the
corrected interval=1 setup and the just-found reasonable lam=1e-3.

Filter the output to focus on configs where PSNR_TW >= 17 dB (i.e., TWALS
is not completely broken) so the improvement is practically meaningful.
"""

import csv
from itertools import product
from pathlib import Path

import cupy as cp
import numpy as np

from run_multi_image_experiment_gpu import _load_image
from run_rank_sweep_l1_vs_twals_gpu import run_one


def main():
    cp.cuda.Device(9).use()

    image_path = "data/kodak24/kodim19.png"
    target_size = 200
    sample_ratio = 0.2
    maxiters = 200
    c_update_interval = 1
    lam_l1 = 1e-3
    seed = 123
    psnr_tw_min = 17.0

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio

    # Broad sweep: side-ranks x core-ranks.
    ranks_grid = [
        [2, 2, 2], [2, 3, 2], [2, 4, 2], [2, 5, 2], [2, 6, 2],
        [3, 3, 3], [3, 4, 3], [3, 5, 3],
        [4, 4, 4], [5, 5, 5],
        [2, 4, 3], [3, 4, 2],
    ]
    ranks_l_grid = [
        [2, 2, 2], [2, 2, 3], [2, 3, 3], [3, 3, 3],
        [2, 3, 4], [3, 3, 4], [3, 4, 4], [4, 4, 4],
    ]

    out_dir = Path("experiments/rank_sweep_interval1_lam1e3_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    header = (
        f"{'ranks':>14s} | {'ranks_l':>12s} | {'|C|':>4s} | "
        f"{'PSNR_TW':>8s} {'PSNR_L1':>8s} {'dPSNR':>7s} | "
        f"{'SSIM_TW':>7s} {'SSIM_L1':>7s} {'dSSIM':>7s} | "
        f"{'nnz_TW':>6s} {'nnz_L1':>6s} | {'L1_TW':>7s} {'L1_L1':>7s}"
    )
    print(f"image={image_path}, target={target_size}, sample_ratio={sample_ratio}, "
          f"maxiters={maxiters}, c_update_interval={c_update_interval}, "
          f"lam_l1={lam_l1}")
    print(header)
    print("-" * len(header))

    for ranks, ranks_l in product(ranks_grid, ranks_l_grid):
        r = run_one(
            x_true_np, omega_np, ranks, ranks_l,
            maxiters, c_update_interval, lam_l1, seed=seed,
        )
        rows.append(r)
        tag = ""
        if r["psnr_tw"] < psnr_tw_min:
            tag = "  (skip: TWALS too bad)"
        elif r["d_psnr"] > 0.3:
            tag = "  <<< L1 clearly better"
        elif r["d_psnr"] > 0.1:
            tag = "  <-- L1 better"
        print(
            f"{str(ranks):>14s} | {str(ranks_l):>12s} | {r['core_size']:>4d} | "
            f"{r['psnr_tw']:8.4f} {r['psnr_l1']:8.4f} {r['d_psnr']:+7.4f} | "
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

    useful = [r for r in rows if r["psnr_tw"] >= psnr_tw_min]
    print(f"\n==== Top-10 configs by dPSNR (PSNR_TW >= {psnr_tw_min}) ====")
    for r in sorted(useful, key=lambda r: -r["d_psnr"])[:10]:
        print(
            f"  ranks={str(r['ranks']):>14s} ranks_l={str(r['ranks_l']):>12s} "
            f"|C|={r['core_size']:>3d}  PSNR {r['psnr_tw']:7.4f} -> {r['psnr_l1']:7.4f} "
            f"(dPSNR={r['d_psnr']:+.4f}, dSSIM={r['d_ssim']:+.4f}, "
            f"nnz {r['nnz_tw']:.3f}->{r['nnz_l1']:.3f})"
        )

    print("\n==== Top-5 configs by absolute L1 PSNR (PSNR_TW >= 17) ====")
    for r in sorted(useful, key=lambda r: -r["psnr_l1"])[:5]:
        print(
            f"  ranks={str(r['ranks']):>14s} ranks_l={str(r['ranks_l']):>12s} "
            f"|C|={r['core_size']:>3d}  TW={r['psnr_tw']:.4f} L1={r['psnr_l1']:.4f} "
            f"(dPSNR={r['d_psnr']:+.4f})  nnz {r['nnz_tw']:.3f}->{r['nnz_l1']:.3f}"
        )

    print(f"\nCSV: {csv_path.resolve()}")


if __name__ == "__main__":
    main()
