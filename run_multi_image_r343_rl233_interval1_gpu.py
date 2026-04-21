"""Multi-image 4-algorithm comparison at the new sweet spot.

Config:
  ranks=[3,4,3], ranks_l=[2,3,3], |C|=18
  c_update_interval=1, maxiters=200, lam=1e-3
  8 images from Kodak24

QUBO uses 1-bit (18 spins, within 24-spin exhaustive cap). 2-bit would
require 36 spins > cap.
"""

import csv
import os
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np

from run_four_algos_final_gpu import run_all
from run_multi_image_experiment_gpu import _load_image


def _discover_kodak24(root="data/kodak24"):
    if not os.path.isdir(root):
        return []
    return sorted(
        os.path.join(root, f) for f in os.listdir(root)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )


def main():
    cp.cuda.Device(9).use()

    target_size = 200
    sample_ratio = 0.2
    ranks = [3, 4, 3]
    ranks_l = [2, 3, 3]
    maxiters = 200
    c_update_interval = 1
    lam = 1e-3
    num_bits = 1  # |C|=18 -> 18 spins @ 1-bit OK; 36 spins @ 2-bit exceeds cap.
    seed = 123
    num_images = 8

    all_images = _discover_kodak24("data/kodak24")
    if not all_images:
        raise RuntimeError("No Kodak24 images found in data/kodak24.")
    image_list = all_images[:num_images]

    out_dir = Path("experiments/multi_image_r343_rl233_interval1_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"ranks={ranks}, ranks_l={ranks_l}, |C|={int(np.prod(ranks_l))}, "
        f"lam={lam}, num_bits={num_bits}, sample_ratio={sample_ratio}, "
        f"maxiters={maxiters}, c_update_interval={c_update_interval}, "
        f"N_images={len(image_list)}"
    )

    header = (
        f"{'image':<26s} | {'TWALS':>8s} {'L1':>8s} {'QUBO-1b':>8s} {'QMASK':>8s} | "
        f"{'dL1':>7s} {'dQUBO':>7s} {'dQMASK':>7s}"
    )
    print(header)
    print("-" * len(header))

    all_rows = []
    for path in image_list:
        x_true_np = _load_image(path, target_size=target_size)
        np.random.seed(seed)
        omega_np = np.random.rand(*x_true_np.shape) < sample_ratio
        results, x_obs_np, levels = run_all(
            x_true_np, omega_np, ranks, ranks_l,
            maxiters, c_update_interval, lam, num_bits, seed=seed,
        )
        d = {r["method"]: r for r in results}
        psnr_tw = d["TWALS"]["psnr"]
        psnr_l1 = d["TWALS-L1"]["psnr"]
        psnr_qb = d[f"TWALS-QUBO-{num_bits}b"]["psnr"]
        psnr_qm = d["TWALS-QMASK"]["psnr"]

        row = {
            "image": os.path.basename(path),
            "psnr_tw": psnr_tw, "psnr_l1": psnr_l1,
            "psnr_qb": psnr_qb, "psnr_qm": psnr_qm,
            "d_l1": psnr_l1 - psnr_tw,
            "d_qb": psnr_qb - psnr_tw,
            "d_qm": psnr_qm - psnr_tw,
            "ssim_tw": d["TWALS"]["ssim"], "ssim_l1": d["TWALS-L1"]["ssim"],
            "ssim_qb": d[f"TWALS-QUBO-{num_bits}b"]["ssim"],
            "ssim_qm": d["TWALS-QMASK"]["ssim"],
            "rse_tw": d["TWALS"]["rse"], "rse_l1": d["TWALS-L1"]["rse"],
            "rse_qb": d[f"TWALS-QUBO-{num_bits}b"]["rse"],
            "rse_qm": d["TWALS-QMASK"]["rse"],
            "nnz_tw": d["TWALS"]["nnz"], "nnz_l1": d["TWALS-L1"]["nnz"],
            "nnz_qb": d[f"TWALS-QUBO-{num_bits}b"]["nnz"],
            "nnz_qm": d["TWALS-QMASK"]["nnz"],
            "coreL1_tw": d["TWALS"]["core_l1"], "coreL1_l1": d["TWALS-L1"]["core_l1"],
            "coreL1_qb": d[f"TWALS-QUBO-{num_bits}b"]["core_l1"],
            "coreL1_qm": d["TWALS-QMASK"]["core_l1"],
            "t_tw": d["TWALS"]["time"], "t_l1": d["TWALS-L1"]["time"],
            "t_qb": d[f"TWALS-QUBO-{num_bits}b"]["time"],
            "t_qm": d["TWALS-QMASK"]["time"],
            "qubo_levels": str([round(v, 4) for v in levels]),
        }
        all_rows.append(row)

        print(
            f"{row['image']:<26s} | {psnr_tw:8.4f} {psnr_l1:8.4f} "
            f"{psnr_qb:8.4f} {psnr_qm:8.4f} | "
            f"{row['d_l1']:+7.3f} {row['d_qb']:+7.3f} {row['d_qm']:+7.3f}",
            flush=True,
        )

        panels = [("GT", x_true_np), ("Obs", x_obs_np)] + [
            (r["method"], r["x_hat"]) for r in results
        ]
        fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.0))
        for ax, (title, img) in zip(axes, panels):
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(title, fontsize=9); ax.axis("off")
        fig.suptitle(
            f"{row['image']} | ranks={ranks}, rL={ranks_l}, lam={lam}, interval=1"
        )
        fig.tight_layout()
        safe = row["image"].replace(".", "_")
        fig.savefig(out_dir / f"panel_{safe}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    def agg(k):
        v = [r[k] for r in all_rows]
        return float(np.mean(v)), float(np.std(v))

    print(f"\n========== Summary across {len(all_rows)} images ==========")
    print(f"{'method':14s} | {'PSNR (mean±std)':>18s} | {'SSIM (mean)':>11s} | "
          f"{'RSE (mean)':>10s} | {'nnz (mean)':>10s} | {'time (mean)':>11s}")
    for tag, suffix in [
        ("TWALS", "tw"), ("TWALS-L1", "l1"),
        (f"TWALS-QUBO-{num_bits}b", "qb"), ("TWALS-QMASK", "qm"),
    ]:
        psnr_m, psnr_s = agg(f"psnr_{suffix}")
        ssim_m, _ = agg(f"ssim_{suffix}")
        rse_m, _ = agg(f"rse_{suffix}")
        nnz_m, _ = agg(f"nnz_{suffix}")
        t_m, _ = agg(f"t_{suffix}")
        print(f"{tag:14s} | {psnr_m:8.4f} ± {psnr_s:5.3f}  | "
              f"{ssim_m:10.4f} | {rse_m:10.4f} | {nnz_m:10.4f} | {t_m:10.3f}")

    print("\n=== Deltas vs TWALS ===")
    for tag, key in [("L1", "d_l1"), (f"QUBO-{num_bits}b", "d_qb"), ("QMASK", "d_qm")]:
        vals = np.array([r[key] for r in all_rows])
        wins = int(np.sum(vals > 0.05))
        losses = int(np.sum(vals < -0.05))
        ties = len(vals) - wins - losses
        print(f"{tag:10s}: mean dPSNR={vals.mean():+.4f}  "
              f"median={np.median(vals):+.4f}  "
              f"min={vals.min():+.4f}  max={vals.max():+.4f}  | "
              f"wins(>+0.05)={wins}, losses(<-0.05)={losses}, ties={ties}")

    print(f"\nCSV: {csv_path.resolve()}")
    print(f"Panels dir: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
