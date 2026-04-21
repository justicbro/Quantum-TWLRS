"""Multi-image comparison on GPU.

Runs TWALS / TWALS-L1 / TWALS-QUBO (2-bit, fixed levels) / TWALS-QMASK on a
collection of images with a shared configuration and identical init seed.
Prints a per-image table plus a mean summary, and writes a CSV.
"""

import csv
import os
import time
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import image as mpimg
from skimage import data as skdata
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import resize

import run_twals_l1_comparison_xpu as xpu
from run_image_completion_experiment_gpu import (
    _soft_threshold,
    solve_lp_qubo_gpu_exhaustive,
    solve_mask_qubo_gpu_exhaustive,
)


def _to_float_image(arr):
    x = arr.astype(np.float64)
    if x.max() > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def _load_image(source, target_size=None, downsample_scale=None):
    """Load and preprocess an image.

    source: filesystem path or skimage.data name string (prefix 'sk:').
    If target_size=(H,W) is given, perform center square-crop then resize to
    (target_size, target_size, 3). Otherwise fall back to downsample_scale.
    """
    if source.startswith("sk:"):
        img = getattr(skdata, source[3:])()
    else:
        img = mpimg.imread(source)
    img = _to_float_image(img)
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] > 3:
        img = img[:, :, :3]
    h, w = img.shape[:2]
    if target_size is not None:
        side = min(h, w)
        r0 = (h - side) // 2
        c0 = (w - side) // 2
        img = img[r0:r0 + side, c0:c0 + side, :]
        img = resize(
            img, (target_size, target_size, img.shape[2]),
            anti_aliasing=True, preserve_range=True,
        )
    else:
        nh = max(1, int(round(h * downsample_scale)))
        nw = max(1, int(round(w * downsample_scale)))
        img = resize(img, (nh, nw, img.shape[2]), anti_aliasing=True, preserve_range=True)
    return _to_float_image(img)


def _metrics(x_hat, x_true, miss_mask):
    rse_full = np.linalg.norm((x_hat - x_true).ravel()) / (
        np.linalg.norm(x_true.ravel()) + 1e-12
    )
    rse_missing = np.linalg.norm((x_hat[miss_mask] - x_true[miss_mask]).ravel()) / (
        np.linalg.norm(x_true[miss_mask].ravel()) + 1e-12
    )
    psnr = peak_signal_noise_ratio(x_true, x_hat, data_range=1.0)
    ssim = structural_similarity(x_true, x_hat, channel_axis=-1, data_range=1.0)
    return rse_full, rse_missing, psnr, ssim


def _save_panel(name, x_true, x_obs, outs, out_path):
    titles = ["GT", "Observed"] + [k for k, _ in outs]
    imgs = [x_true, x_obs] + [v for _, v in outs]
    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.2))
    for ax, im, t in zip(np.atleast_1d(axes), imgs, titles):
        ax.imshow(np.clip(im, 0, 1))
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def twals_completion_gpu(x_obs, omega, ranks, ranks_l, maxiters, c_update_interval):
    x_work = x_obs.copy()
    wheels = xpu.initialize_wheels(cp, x_work.shape, ranks, ranks_l)
    core = xpu.initialize_core(cp, ranks_l)
    n = x_work.ndim
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = xpu.subchain_matrix_1(cp, wheels, core, mode).T
            xnt = xpu.mode_unfolding_1(cp, x_work, mode).T
            zt, *_ = cp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = xpu.classical_mode_folding(cp, zt.T, wheels[mode - 1].shape)
        if (it + 1) % c_update_interval == 0:
            c = xpu.subchain_matrix_2(cp, wheels, ranks_l).T
            xt = xpu.mode_unfolding_2(x_work).T
            zzt, *_ = cp.linalg.lstsq(c, xt, rcond=None)
            core[0] = zzt.T.reshape(core[0].shape)
        x_hat = xpu.tensor_core_tensor(cp, wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
    return x_work, core


def twals_l1_completion_gpu(
    x_obs, omega, ranks, ranks_l, lam, maxiters, c_update_interval
):
    x_work = x_obs.copy()
    wheels = xpu.initialize_wheels(cp, x_work.shape, ranks, ranks_l)
    core = xpu.initialize_core(cp, ranks_l)
    n = x_work.ndim
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = xpu.subchain_matrix_1(cp, wheels, core, mode).T
            xnt = xpu.mode_unfolding_1(cp, x_work, mode).T
            zt, *_ = cp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = xpu.classical_mode_folding(cp, zt.T, wheels[mode - 1].shape)
        if (it + 1) % c_update_interval == 0:
            c = xpu.subchain_matrix_2(cp, wheels, ranks_l).T
            xt = xpu.mode_unfolding_2(x_work).T
            zzt, *_ = cp.linalg.lstsq(c, xt, rcond=None)
            core[0] = _soft_threshold(zzt.T.reshape(core[0].shape), lam)
        x_hat = xpu.tensor_core_tensor(cp, wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
    return x_work, core


def twals_qubo_fixed_levels_gpu(
    x_obs, omega, ranks, ranks_l, qubo_params, lam, maxiters, c_update_interval
):
    x_work = x_obs.copy()
    wheels = xpu.initialize_wheels(cp, x_work.shape, ranks, ranks_l)
    core = xpu.initialize_core(cp, ranks_l)
    n = x_work.ndim
    offset = float(qubo_params.get("offset", 0.0))
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = xpu.subchain_matrix_1(cp, wheels, core, mode).T
            xnt = xpu.mode_unfolding_1(cp, x_work, mode).T
            zt, *_ = cp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = xpu.classical_mode_folding(cp, zt.T, wheels[mode - 1].shape)
        if (it + 1) % c_update_interval == 0:
            c_mat = xpu.subchain_matrix_2(cp, wheels, ranks_l).T.astype(cp.float64)
            xt = xpu.mode_unfolding_2(x_work).ravel().astype(cp.float64)
            if abs(offset) > 0:
                xt_eff = xt - c_mat @ (offset * cp.ones(c_mat.shape[1], dtype=cp.float64))
            else:
                xt_eff = xt
            c_prime = solve_lp_qubo_gpu_exhaustive(c_mat, xt_eff, qubo_params, lam)
            core[0] = cp.asarray((c_prime + offset).reshape(core[0].shape))
        x_hat = xpu.tensor_core_tensor(cp, wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
    return x_work, core


def twals_qmask_completion_gpu(
    x_obs, omega, ranks, ranks_l, lam, maxiters, c_update_interval
):
    x_work = x_obs.copy()
    wheels = xpu.initialize_wheels(cp, x_work.shape, ranks, ranks_l)
    core = xpu.initialize_core(cp, ranks_l)
    n = x_work.ndim
    for it in range(maxiters):
        for mode in range(1, n + 1):
            g = xpu.subchain_matrix_1(cp, wheels, core, mode).T
            xnt = xpu.mode_unfolding_1(cp, x_work, mode).T
            zt, *_ = cp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = xpu.classical_mode_folding(cp, zt.T, wheels[mode - 1].shape)
        if (it + 1) % c_update_interval == 0:
            c_mat = xpu.subchain_matrix_2(cp, wheels, ranks_l).T.astype(cp.float64)
            xt = xpu.mode_unfolding_2(x_work).T.ravel().astype(cp.float64)
            zzt, *_ = cp.linalg.lstsq(c_mat, xt[:, None], rcond=None)
            c_raw = zzt.ravel()
            q_mask = solve_mask_qubo_gpu_exhaustive(c_mat, xt, c_raw, lam)
            support = q_mask > 0.5
            c_refit = cp.zeros_like(c_raw)
            if bool(cp.any(support).item()):
                a_s = c_mat[:, support]
                z_s, *_ = cp.linalg.lstsq(a_s, xt[:, None], rcond=None)
                c_refit[support] = z_s.ravel()
            core[0] = c_refit.reshape(core[0].shape)
        x_hat = xpu.tensor_core_tensor(cp, wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
    return x_work, core


def run_one_image(
    source, target_size, sample_ratio, ranks, ranks_l,
    maxiters, c_update_interval, lam_l1, lam_qubo, qubo_levels, out_dir, seed=123,
):
    x_true_np = _load_image(source, target_size=target_size)
    np.random.seed(seed)
    cp.random.seed(seed)
    x_true = cp.asarray(x_true_np)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np

    results = {}

    # TWALS baseline.
    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_tw, c_tw = twals_completion_gpu(
        x_obs, omega, ranks, ranks_l, maxiters, c_update_interval
    )
    results["TWALS"] = (cp.asnumpy(x_tw), cp.asnumpy(c_tw[0]), time.time() - t0)

    # TWALS-L1.
    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_l1, c_l1 = twals_l1_completion_gpu(
        x_obs, omega, ranks, ranks_l, lam_l1, maxiters, c_update_interval
    )
    results["TWALS-L1"] = (cp.asnumpy(x_l1), cp.asnumpy(c_l1[0]), time.time() - t0)

    # TWALS-QUBO with fixed 2-bit levels.
    x_min = float(min(qubo_levels))
    x_max = float(max(qubo_levels))
    d_x0 = (x_max - x_min) / (len(qubo_levels) - 1)
    qubo_params = {
        "x0_min": x_min,
        "d_x0": d_x0,
        "num_bits": 2,
        "w_fp": 1.0,
        "offset": 0.0,
    }
    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_qb, c_qb = twals_qubo_fixed_levels_gpu(
        x_obs, omega, ranks, ranks_l, qubo_params, lam_qubo, maxiters, c_update_interval
    )
    results["TWALS-QUBO"] = (cp.asnumpy(x_qb), cp.asnumpy(c_qb[0]), time.time() - t0)

    # TWALS-QMASK.
    np.random.seed(seed); cp.random.seed(seed)
    t0 = time.time()
    x_qm, c_qm = twals_qmask_completion_gpu(
        x_obs, omega, ranks, ranks_l, lam_qubo, maxiters, c_update_interval
    )
    results["TWALS-QMASK"] = (cp.asnumpy(x_qm), cp.asnumpy(c_qm[0]), time.time() - t0)

    rows = []
    for name, (x_hat, c_core, t_run) in results.items():
        m = _metrics(x_hat, x_true_np, miss_np)
        nnz = float(np.mean(np.abs(c_core) > 1e-12))
        l1 = float(np.sum(np.abs(c_core)))
        rows.append({
            "image": source, "method": name,
            "rse_full": m[0], "rse_miss": m[1],
            "psnr": m[2], "ssim": m[3],
            "core_nnz": nnz, "core_l1": l1, "time": t_run,
        })

    outs = [(name, v[0]) for name, v in results.items()]
    safe = source.replace("/", "_").replace(":", "_").replace(".", "_")
    _save_panel(source, x_true_np, cp.asnumpy(x_obs), outs, out_dir / f"panel_{safe}.png")
    return rows, x_true_np.shape


def _discover_kodak24(root="data/kodak24"):
    if not os.path.isdir(root):
        return []
    files = sorted(
        os.path.join(root, f) for f in os.listdir(root)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    return files


def main():
    cp.cuda.Device(9).use()

    image_sources = _discover_kodak24("data/kodak24")
    if not image_sources:
        raise RuntimeError("No Kodak24 images found in data/kodak24. Please download first.")
    target_size = 200
    sample_ratio = 0.2
    ranks = [4, 4, 4]
    ranks_l = [2, 2, 3]
    maxiters = 200
    c_update_interval = 5
    lam_l1 = 1e-3
    lam_qubo = 5e-3
    # Optimized 2-bit levels from previous grid search.
    qubo_levels = [-1.3284, -0.8856, -0.4428, 0.0]

    out_dir = Path("experiments/multi_image_kodak24_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    shapes = {}
    for src in image_sources:
        print(f"\n--- Running {src} ---", flush=True)
        rows, shp = run_one_image(
            src, target_size, sample_ratio, ranks, ranks_l,
            maxiters, c_update_interval, lam_l1, lam_qubo, qubo_levels, out_dir,
        )
        shapes[src] = shp
        for r in rows:
            all_rows.append(r)
            print(
                f"  {r['method']:12s}  PSNR={r['psnr']:7.4f}  SSIM={r['ssim']:.4f}  "
                f"RSE={r['rse_full']:.4f}  nnz={r['core_nnz']:.3f}  "
                f"L1={r['core_l1']:8.4f}  t={r['time']:6.2f}s"
            )

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n========= Summary (means across images) =========")
    methods = ["TWALS", "TWALS-L1", "TWALS-QUBO", "TWALS-QMASK"]
    print(f"{'method':12s} | {'PSNR':>8s} | {'SSIM':>6s} | {'RSE':>7s} | {'nnz':>6s} | {'L1':>8s} | {'time':>7s}")
    for m in methods:
        sub = [r for r in all_rows if r["method"] == m]
        if not sub:
            continue
        psnr = np.mean([r["psnr"] for r in sub])
        ssim = np.mean([r["ssim"] for r in sub])
        rse = np.mean([r["rse_full"] for r in sub])
        nnz = np.mean([r["core_nnz"] for r in sub])
        l1 = np.mean([r["core_l1"] for r in sub])
        t = np.mean([r["time"] for r in sub])
        print(f"{m:12s} | {psnr:8.4f} | {ssim:6.4f} | {rse:7.4f} | {nnz:6.3f} | {l1:8.4f} | {t:7.2f}")

    print(f"\nCSV: {csv_path.resolve()}")
    print(f"Panels dir: {out_dir.resolve()}")
    print("Image shapes:")
    for k, v in shapes.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
