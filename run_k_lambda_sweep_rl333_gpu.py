"""Joint (k, lam) sweep at ranks=[2,k,2], ranks_l=[3,3,3] (|C|=27).

Fix the core size at 27 and vary the middle side-rank k to look for
"rescue regions" where TWALS falls into a bad local minimum and TWALS-L1
can lift it up. For each k we also run TWALS alone (lam=0) as baseline.
"""

import csv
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
    ranks_l = [3, 3, 3]
    maxiters = 200
    c_update_interval = 5
    seed = 123

    # Middle side-rank k candidates (|C| kept at 27 since rL is fixed).
    k_list = [2, 3, 4, 5, 6, 8]
    # Compact lam grid focused on the "useful" region + a couple edges.
    lam_grid = [1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 7e-3, 1e-2, 1.5e-2, 2e-2]

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio
    x_true = cp.asarray(x_true_np)
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np

    out_dir = Path("experiments/k_lambda_sweep_rl333_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"image={image_path}, shape={x_true_np.shape}, ranks_l={ranks_l}, "
        f"|C|={int(np.prod(ranks_l))}, sample_ratio={sample_ratio}, "
        f"maxiters={maxiters}, c_update_interval={c_update_interval}"
    )
    header = (
        f"{'k':>3s} {'lam':>8s} | {'PSNR':>8s} {'dPSNR':>7s} | "
        f"{'SSIM':>7s} {'nnz':>5s} | {'coreL1':>7s} | {'t(s)':>5s}"
    )
    print(header)
    print("-" * len(header))

    rows = []
    per_k = {}
    for k in k_list:
        ranks = [2, k, 2]

        np.random.seed(seed); cp.random.seed(seed)
        t0 = time.time()
        x_tw, c_tw = twals_completion_gpu(
            x_obs, omega, ranks, ranks_l, maxiters, c_update_interval
        )
        t_tw = time.time() - t0
        m_tw = _metrics(cp.asnumpy(x_tw), x_true_np, miss_np)
        c_tw_np = cp.asnumpy(c_tw[0])
        nnz_tw = float(np.mean(np.abs(c_tw_np) > 1e-12))
        l1_tw = float(np.sum(np.abs(c_tw_np)))
        base_psnr = m_tw[2]
        per_k[k] = {"base": base_psnr, "psnrs": [], "nnzs": [], "corel1s": []}

        print(
            f"{k:>3d} {'TWALS':>8s} | {base_psnr:8.4f} {0.0:+7.4f} | "
            f"{m_tw[3]:7.4f} {nnz_tw:5.3f} | {l1_tw:7.3f} | {t_tw:5.2f}",
            flush=True,
        )
        rows.append({
            "k": k, "lam": 0.0, "method": "TWALS",
            "psnr": base_psnr, "ssim": m_tw[3], "rse": m_tw[0],
            "nnz": nnz_tw, "core_l1": l1_tw, "time": t_tw,
            "dPSNR": 0.0,
        })

        for lam in lam_grid:
            np.random.seed(seed); cp.random.seed(seed)
            t0 = time.time()
            x_l1, c_l1 = twals_l1_completion_gpu(
                x_obs, omega, ranks, ranks_l, lam, maxiters, c_update_interval
            )
            t_l1 = time.time() - t0
            m_l1 = _metrics(cp.asnumpy(x_l1), x_true_np, miss_np)
            c_l1_np = cp.asnumpy(c_l1[0])
            nnz = float(np.mean(np.abs(c_l1_np) > 1e-12))
            l1v = float(np.sum(np.abs(c_l1_np)))
            d = m_l1[2] - base_psnr
            tag = "  <<< rescue" if d > 0.3 else ("  <-- better" if d > 0.05 else "")
            print(
                f"{k:>3d} {lam:8.4g} | {m_l1[2]:8.4f} {d:+7.4f} | "
                f"{m_l1[3]:7.4f} {nnz:5.3f} | {l1v:7.3f} | {t_l1:5.2f}{tag}",
                flush=True,
            )
            rows.append({
                "k": k, "lam": lam, "method": "TWALS-L1",
                "psnr": m_l1[2], "ssim": m_l1[3], "rse": m_l1[0],
                "nnz": nnz, "core_l1": l1v, "time": t_l1,
                "dPSNR": d,
            })
            per_k[k]["psnrs"].append(m_l1[2])
            per_k[k]["nnzs"].append(nnz)
            per_k[k]["corel1s"].append(l1v)

        print("-" * len(header))

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Heatmap: dPSNR over (k, lam)
    D = np.array([[per_k[k]["psnrs"][j] - per_k[k]["base"] for j in range(len(lam_grid))]
                  for k in k_list])

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    ax = axes[0]
    im = ax.imshow(D, cmap="RdBu_r", aspect="auto",
                   vmin=-max(abs(D.max()), abs(D.min())),
                   vmax=max(abs(D.max()), abs(D.min())))
    ax.set_xticks(range(len(lam_grid)))
    ax.set_xticklabels([f"{lam:g}" for lam in lam_grid], rotation=45)
    ax.set_yticks(range(len(k_list))); ax.set_yticklabels(k_list)
    ax.set_xlabel("lam_l1"); ax.set_ylabel("k (middle side-rank)")
    ax.set_title("dPSNR(L1) vs (k, lam)  |  |C|=27")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            ax.text(j, i, f"{D[i, j]:+.2f}",
                    ha="center", va="center",
                    color="black" if abs(D[i, j]) < 0.5 else "white", fontsize=8)
    plt.colorbar(im, ax=ax, label="dPSNR (dB)")

    ax = axes[1]
    for k in k_list:
        ax.semilogx(lam_grid, per_k[k]["psnrs"], "o-", label=f"k={k}")
        ax.axhline(per_k[k]["base"], color=ax.lines[-1].get_color(),
                   linestyle="--", alpha=0.4)
    ax.set_xlabel("lam_l1"); ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR(L1) curves (dashed = TWALS baseline)")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[2]
    bases = [per_k[k]["base"] for k in k_list]
    best_l1 = [max(per_k[k]["psnrs"]) for k in k_list]
    rescues = [best_l1[i] - bases[i] for i in range(len(k_list))]
    ax.bar([str(k) for k in k_list], bases, color="#a7c7e7", label="TWALS baseline")
    ax.bar([str(k) for k in k_list], rescues, bottom=bases, color="#f4b183",
           label="L1 rescue ↑")
    for i, (b, r) in enumerate(zip(bases, rescues)):
        ax.text(i, b + r + 0.05, f"+{r:.2f}", ha="center", fontsize=9)
    ax.set_xlabel("k"); ax.set_ylabel("PSNR (dB)")
    ax.set_title("Best-L1 rescue over TWALS (|C|=27)")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle(f"{image_path} | ranks=[2,k,2], ranks_l={ranks_l}")
    fig.tight_layout()
    fig.savefig(out_dir / "k_lambda_heatmap.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print("\n==== Per-k summary ====")
    print(f"{'k':>3s} | {'TWALS':>8s} | {'best_lam':>9s} | {'L1':>8s} | {'dPSNR':>7s}")
    for k in k_list:
        idx = int(np.argmax(per_k[k]["psnrs"]))
        bl = lam_grid[idx]
        bp = per_k[k]["psnrs"][idx]
        d = bp - per_k[k]["base"]
        mark = "  <<< rescue!" if d > 0.3 else ""
        print(f"{k:>3d} | {per_k[k]['base']:8.4f} | {bl:9.4g} | {bp:8.4f} | {d:+7.4f}{mark}")

    print(f"\nCSV: {csv_path.resolve()}")
    print(f"Plot: {(out_dir / 'k_lambda_heatmap.png').resolve()}")


if __name__ == "__main__":
    main()
