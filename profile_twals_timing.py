import time
import numpy as np
from matplotlib import image as mpimg
from skimage.transform import resize

from twals_py.init import initialize_core, initialize_wheels
from twals_py.subchain import subchain_matrix_1, subchain_matrix_2
from twals_py.tensor_utils import classical_mode_folding, mode_unfolding_1, mode_unfolding_2
from twals_py.reconstruct import tensor_core_tensor


def _to_float_image(arr):
    x = arr.astype(np.float64)
    if x.max() > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def _prepare_image(path, downsample_scale=0.2):
    img = mpimg.imread(path)
    img = _to_float_image(img)
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] > 3:
        img = img[:, :, :3]
    h, w = img.shape[:2]
    nh = max(1, int(round(h * downsample_scale)))
    nw = max(1, int(round(w * downsample_scale)))
    img = resize(img, (nh, nw, img.shape[2]), anti_aliasing=True, preserve_range=True)
    return _to_float_image(img)


def main():
    np.random.seed(123)
    image_path = "cat1.jpg"
    x_true = _prepare_image(image_path, downsample_scale=0.2)
    omega = np.random.rand(*x_true.shape) < 0.2
    x_obs = np.zeros_like(x_true)
    x_obs[omega] = x_true[omega]

    ranks = [4, 4, 4]
    ranks_l = [2, 2, 3]
    maxiters = 5
    c_update_interval = 5

    x_work = x_obs.copy()
    wheels = initialize_wheels(x_work.shape, ranks, ranks_l)
    core = initialize_core(ranks_l)
    n = x_work.ndim

    t_g = 0.0
    t_c = 0.0
    t_recon = 0.0
    t_total_start = time.time()

    for it in range(maxiters):
        tg0 = time.time()
        for mode in range(1, n + 1):
            g = subchain_matrix_1(wheels, core, mode).T
            xnt = mode_unfolding_1(x_work, mode).T
            zt, *_ = np.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = classical_mode_folding(zt.T, wheels[mode - 1].shape)
        t_g += time.time() - tg0

        if (it + 1) % c_update_interval == 0:
            tc0 = time.time()
            c = subchain_matrix_2(wheels, ranks_l).T
            xt = mode_unfolding_2(x_work).T
            zzt, *_ = np.linalg.lstsq(c, xt, rcond=None)
            core[0] = zzt.T.reshape(core[0].shape)
            t_c += time.time() - tc0

        tr0 = time.time()
        x_hat = tensor_core_tensor(wheels, core, ranks_l)
        x_work = x_hat
        x_work[omega] = x_obs[omega]
        t_recon += time.time() - tr0

    t_total = time.time() - t_total_start
    other = max(0.0, t_total - t_g - t_c - t_recon)

    print("=== TWALS 5-iter timing profile ===")
    print(f"shape={x_true.shape}, ranks={ranks}, ranks_l={ranks_l}, c_update_interval={c_update_interval}")
    print(f"total:          {t_total:.4f}s  (100.00%)")
    print(f"G update:       {t_g:.4f}s  ({100*t_g/t_total:.2f}%)")
    print(f"C update:       {t_c:.4f}s  ({100*t_c/t_total:.2f}%)")
    print(f"recon+project:  {t_recon:.4f}s  ({100*t_recon/t_total:.2f}%)")
    print(f"other:          {other:.4f}s  ({100*other/t_total:.2f}%)")


if __name__ == "__main__":
    main()
