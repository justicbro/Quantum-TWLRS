import time
from pathlib import Path
import numpy as np
from matplotlib import image as mpimg
import matplotlib.pyplot as plt

from run_tensor_completion_experiment import (
    twals_completion,
    twals_l1_completion,
    twals_qubo_completion,
    _rel_err,
)
from run_twals_quantum_c_experiment import suggest_qubo_params_from_gpu_l1

try:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from skimage.transform import resize
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "需要安装 scikit-image 才能计算 PSNR/SSIM: pip install scikit-image"
    ) from exc


def _to_float_image(arr):
    x = arr.astype(np.float64)
    if x.max() > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def _prepare_image(path, downsample_scale=1.0):
    img = mpimg.imread(path)
    img = _to_float_image(img)
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] > 3:
        img = img[:, :, :3]
    if downsample_scale < 1.0:
        h, w = img.shape[:2]
        nh = max(1, int(round(h * downsample_scale)))
        nw = max(1, int(round(w * downsample_scale)))
        img = resize(img, (nh, nw, img.shape[2]), anti_aliasing=True, preserve_range=True)
        img = _to_float_image(img)
    return img


def _metrics(x_hat, x_true, miss_mask):
    rse_full = _rel_err(x_hat, x_true)
    rse_missing = _rel_err(x_hat[miss_mask], x_true[miss_mask])
    psnr = peak_signal_noise_ratio(x_true, x_hat, data_range=1.0)
    ssim = structural_similarity(x_true, x_hat, channel_axis=-1, data_range=1.0)
    return rse_full, rse_missing, psnr, ssim


def _save_image(arr, path):
    arr = np.clip(arr, 0.0, 1.0)
    plt.imsave(path, arr)


def _save_column(x_true, x_obs, x_tw, x_l1, x_qb, path):
    fig, axes = plt.subplots(5, 1, figsize=(6, 18))
    axes = np.atleast_1d(axes)
    imgs = [x_true, x_obs, x_tw, x_l1, x_qb]
    titles = ["Ground Truth", "Observed (Masked)", "TWALS", "TWALS-L1", "TWALS-QUBO"]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(np.clip(img, 0.0, 1.0))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    np.random.seed(123)
    image_path = "cat1.jpg"
    downsample_scale = 0.2
    sample_ratio = 0.2
    ranks = [4, 4, 4]
    ranks_l = [2, 2, 3]
    maxiters = 200
    c_update_interval = 5
    lam_l1 = 1e-3
    lam_qubo = 5e-3
    quantum_repo = "/home/peilin/quantum_sparse_coding"
    out_dir = Path("experiments/image_completion_cat1")
    out_dir.mkdir(parents=True, exist_ok=True)

    x_true = _prepare_image(image_path, downsample_scale=downsample_scale)
    omega = np.random.rand(*x_true.shape) < sample_ratio
    x_obs = np.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss = ~omega

    # Exhaustive QUBO scales as 2^(num_bits * prod(ranks_l)).
    # Keep runtime feasible for image experiment.
    num_bits = 2
    if int(np.prod(ranks_l)) * num_bits > 20:
        num_bits = 1

    suggested = suggest_qubo_params_from_gpu_l1(
        sz=list(x_true.shape),
        ranks=ranks,
        ranks_l=ranks_l,
        gpu_id=9,
        lam_l1=lam_l1,
        maxiters=100,
        num_bits=num_bits,
    )
    qubo_params = {
        "x0_min": 0.0,
        "d_x0": suggested["d_x0"],
        "num_bits": num_bits,
        "w_fp": 1.0,
        "offset": suggested["offset"],
    }

    t0 = time.time()
    x_tw, c_tw = twals_completion(
        x_obs, omega, ranks, ranks_l, maxiters=maxiters, c_update_interval=c_update_interval
    )
    t_tw = time.time() - t0

    t0 = time.time()
    x_l1, c_l1 = twals_l1_completion(
        x_obs,
        omega,
        ranks,
        ranks_l,
        lam=lam_l1,
        maxiters=maxiters,
        c_update_interval=c_update_interval,
    )
    t_l1 = time.time() - t0

    t0 = time.time()
    x_qb, c_qb = twals_qubo_completion(
        x_obs,
        omega,
        ranks,
        ranks_l,
        quantum_repo=quantum_repo,
        qubo_params=qubo_params,
        lam=lam_qubo,
        maxiters=maxiters,
        c_update_interval=c_update_interval,
    )
    t_qb = time.time() - t0

    mtw = _metrics(x_tw, x_true, miss)
    ml1 = _metrics(x_l1, x_true, miss)
    mqb = _metrics(x_qb, x_true, miss)

    _save_image(x_true, out_dir / "ground_truth.png")
    _save_image(x_obs, out_dir / "observed_masked.png")
    _save_image(x_tw, out_dir / "recon_twals.png")
    _save_image(x_l1, out_dir / "recon_twals_l1.png")
    _save_image(x_qb, out_dir / "recon_twals_qubo.png")
    _save_column(x_true, x_obs, x_tw, x_l1, x_qb, out_dir / "comparison_5x1.png")

    print("=== Image Completion Experiment ===")
    print(
        f"image={image_path}, shape={x_true.shape}, downsample_scale={downsample_scale}, "
        f"sample_ratio={sample_ratio}"
    )
    print(
        f"QUBO params: d_x0={qubo_params['d_x0']:.6f}, offset={qubo_params['offset']:.6f}, bits={num_bits}"
    )
    print(f"maxiters={maxiters}, c_update_interval={c_update_interval}, device=CPU")
    print(
        "method      | RSE(full)  | RSE(missing) | PSNR(dB) | SSIM    | core_nnz | core_l1    | time(s)"
    )
    print(
        f"TWALS       | {mtw[0]:10.8f} | {mtw[1]:12.8f} | {mtw[2]:8.4f} | {mtw[3]:7.4f} | "
        f"{np.mean(np.abs(c_tw[0])>1e-12):8.4f} | {np.sum(np.abs(c_tw[0])):10.5f} | {t_tw:7.3f}"
    )
    print(
        f"TWALS-L1    | {ml1[0]:10.8f} | {ml1[1]:12.8f} | {ml1[2]:8.4f} | {ml1[3]:7.4f} | "
        f"{np.mean(np.abs(c_l1[0])>1e-12):8.4f} | {np.sum(np.abs(c_l1[0])):10.5f} | {t_l1:7.3f}"
    )
    print(
        f"TWALS-QUBO  | {mqb[0]:10.8f} | {mqb[1]:12.8f} | {mqb[2]:8.4f} | {mqb[3]:7.4f} | "
        f"{np.mean(np.abs(c_qb[0])>1e-12):8.4f} | {np.sum(np.abs(c_qb[0])):10.5f} | {t_qb:7.3f}"
    )
    print(f"saved_dir={out_dir.resolve()}")


if __name__ == "__main__":
    main()
