"""Lambda sweep at ranks=[2,4,2], ranks_l=[2,2,2] on kodim19,
with c_update_interval=1 (update C every iteration).

Previous interval=5 sweep found the best lam~5e-3~7e-3 for L1, but that was
really "L1 only 40 prox hits total". With interval=1 each lam becomes 5x more
aggressive cumulatively, so the "safe" lam should scale down by roughly 5x.
This sweep searches a finer grid in that region to find a reasonable lam.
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
    ranks = [2, 4, 2]
    ranks_l = [2, 2, 2]
    maxiters = 200
    c_update_interval = 1
    seed = 123

    lam_grid = [
        1e-6, 3e-6, 1e-5, 3e-5,
        1e-4, 2e-4, 3e-4, 5e-4, 7e-4,
        1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2,
    ]

    x_true_np = _load_image(image_path, target_size=target_size)
    np.random.seed(seed)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio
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
    nnz_tw = float(np.mean(np.abs(c_tw_np) > 1e-12))
    l1_tw = float(np.sum(np.abs(c_tw_np)))

    out_dir = Path("experiments/lambda_sweep_interval1_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"image={image_path}, shape={x_true_np.shape}, ranks={ranks}, "
        f"ranks_l={ranks_l}, |C|={int(np.prod(ranks_l))}, "
        f"sample_ratio={sample_ratio}, maxiters={maxiters}, "
        f"c_update_interval={c_update_interval}"
    )
    print(
        f"{'lam':>10s} | {'PSNR_L1':>8s} {'dPSNR':>7s} | "
        f"{'SSIM_L1':>7s} {'dSSIM':>7s} | {'nnz_L1':>6s} | "
        f"{'core_L1':>8s} | {'t(s)':>6s}"
    )
    print(f"{'TWALS':>10s} | {m_tw[2]:8.4f} {0.0:+7.4f} | "
          f"{m_tw[3]:7.4f} {0.0:+7.4f} | {nnz_tw:6.3f} | "
          f"{l1_tw:8.3f} | {t_tw:6.2f}")

    rows = [{
        "lam": 0.0, "psnr": m_tw[2], "ssim": m_tw[3],
        "rse": m_tw[0], "rse_miss": m_tw[1],
        "nnz": nnz_tw, "core_l1": l1_tw, "time": t_tw, "method": "TWALS",
    }]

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
        d_psnr = m_l1[2] - m_tw[2]
        d_ssim = m_l1[3] - m_tw[3]
        tag = ""
        if d_psnr > 0.3:
            tag = "  <<< clearly better"
        elif d_psnr > 0.05:
            tag = "  <-- better"
        elif d_psnr < -0.5:
            tag = "  !!! hurting"
        print(
            f"{lam:10.5g} | {m_l1[2]:8.4f} {d_psnr:+7.4f} | "
            f"{m_l1[3]:7.4f} {d_ssim:+7.4f} | {nnz:6.3f} | "
            f"{l1v:8.3f} | {t_l1:6.2f}{tag}",
            flush=True,
        )
        rows.append({
            "lam": lam, "psnr": m_l1[2], "ssim": m_l1[3],
            "rse": m_l1[0], "rse_miss": m_l1[1],
            "nnz": nnz, "core_l1": l1v, "time": t_l1, "method": "TWALS-L1",
        })

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lams = np.array([r["lam"] for r in rows if r["method"] == "TWALS-L1"])
    psnr_l1 = np.array([r["psnr"] for r in rows if r["method"] == "TWALS-L1"])
    nnz_l1 = np.array([r["nnz"] for r in rows if r["method"] == "TWALS-L1"])
    corel1 = np.array([r["core_l1"] for r in rows if r["method"] == "TWALS-L1"])
    base_psnr = m_tw[2]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.axhline(base_psnr, color="gray", linestyle="--", label=f"TWALS ({base_psnr:.3f})")
    ax.semilogx(lams, psnr_l1, "o-", label="TWALS-L1 (interval=1)")
    ax.set_xlabel("lam_l1"); ax.set_ylabel("PSNR (dB)")
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_title("PSNR vs lam")

    ax = axes[1]
    ax.axhline(nnz_tw, color="gray", linestyle="--", label=f"TWALS ({nnz_tw:.3f})")
    ax.semilogx(lams, nnz_l1, "o-", color="C1", label="TWALS-L1")
    ax.set_xlabel("lam_l1"); ax.set_ylabel("core nnz ratio")
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_title("core-nnz vs lam")

    ax = axes[2]
    ax.axhline(l1_tw, color="gray", linestyle="--", label=f"TWALS ({l1_tw:.3f})")
    ax.loglog(lams, corel1, "o-", color="C2", label="TWALS-L1")
    ax.set_xlabel("lam_l1"); ax.set_ylabel("core L1")
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_title("core-L1 vs lam")

    fig.suptitle(
        f"{image_path} | ranks={ranks}, ranks_l={ranks_l}, interval=1"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "lambda_sweep.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    best = max(
        (r for r in rows if r["method"] == "TWALS-L1"),
        key=lambda r: r["psnr"] - base_psnr,
    )
    print("\n==== Best lambda (by dPSNR) ====")
    print(
        f"  lam={best['lam']:.5g}  PSNR {base_psnr:.4f} -> {best['psnr']:.4f}  "
        f"(dPSNR={best['psnr']-base_psnr:+.4f})  nnz {nnz_tw:.3f}->{best['nnz']:.3f}  "
        f"core_L1 {l1_tw:.3f}->{best['core_l1']:.3f}"
    )
    print(f"CSV: {csv_path.resolve()}")
    print(f"Plot: {(out_dir / 'lambda_sweep.png').resolve()}")


if __name__ == "__main__":
    main()
