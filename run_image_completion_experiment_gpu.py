import time
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import image as mpimg
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import resize

import run_twals_l1_comparison_xpu as xpu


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


def _metrics(x_hat, x_true, miss_mask):
    rse_full = np.linalg.norm((x_hat - x_true).ravel()) / (np.linalg.norm(x_true.ravel()) + 1e-12)
    rse_missing = np.linalg.norm((x_hat[miss_mask] - x_true[miss_mask]).ravel()) / (
        np.linalg.norm(x_true[miss_mask].ravel()) + 1e-12
    )
    psnr = peak_signal_noise_ratio(x_true, x_hat, data_range=1.0)
    ssim = structural_similarity(x_true, x_hat, channel_axis=-1, data_range=1.0)
    return rse_full, rse_missing, psnr, ssim


def _save_image(arr, path):
    plt.imsave(path, np.clip(arr, 0.0, 1.0))


def _save_column(x_true, x_obs, x_tw, x_l1, x_qb, path):
    fig, axes = plt.subplots(5, 1, figsize=(6, 18))
    imgs = [x_true, x_obs, x_tw, x_l1, x_qb]
    titles = ["Ground Truth", "Observed (Masked)", "TWALS-GPU", "TWALS-L1-GPU", "TWALS-QUBO-GPU"]
    for ax, img, title in zip(np.atleast_1d(axes), imgs, titles):
        ax.imshow(np.clip(img, 0.0, 1.0))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _soft_threshold(x, tau):
    return cp.sign(x) * cp.maximum(cp.abs(x) - tau, 0.0)


def twals_completion_gpu(x_obs, omega, ranks, ranks_l, maxiters=200, c_update_interval=5):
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
    x_obs, omega, ranks, ranks_l, lam=1e-3, maxiters=200, c_update_interval=5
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


def suggest_qubo_params_from_l1_core_gpu(core_cp, num_bits):
    c = cp.asnumpy(core_cp).ravel()
    c_low = float(np.quantile(c, 0.01))
    c_high = float(np.quantile(c, 0.99))
    if c_high <= c_low:
        c_low, c_high = float(c.min()), float(c.max())
    levels = 2 ** num_bits
    d_x0 = (c_high - c_low) / max(levels - 1, 1)
    if d_x0 <= 0:
        d_x0 = 1.0
    # Force 0 to be exactly representable: c_i = offset + d_x0 * q.
    q_zero = int(np.clip(np.round(-c_low / d_x0), 0, levels - 1))
    offset = -q_zero * d_x0
    return {
        "x0_min": 0.0,
        "d_x0": d_x0,
        "num_bits": num_bits,
        "w_fp": 1.0,
        "offset": offset,
    }


def suggest_qubo_params_from_core_optimal_mse(core_cp, num_bits, n_d=60):
    """MSE-optimal uniform quantizer fitted once on a pre-computed core tensor
    (e.g., TWALS core or L1 core). Levels are fixed for the whole QUBO run.
    """
    c = cp.asnumpy(core_cp).ravel().astype(np.float64) if hasattr(core_cp, "device") \
        else np.asarray(core_cp).ravel().astype(np.float64)
    return _search_optimal_mse_params(c, num_bits, n_d)


def _search_optimal_mse_params(c, num_bits, n_d):
    levels = 2 ** int(num_bits)
    c_min = float(c.min())
    c_max = float(c.max())
    c_span = max(c_max - c_min, 1e-12)
    # d candidates: from "tight" (span fits within (L-1)*d) to "loose" (3x span).
    d_upper = 3.0 * c_span / max(levels - 1, 1)
    d_lower = 0.25 * c_span / max(levels - 1, 1)
    d_candidates = np.geomspace(d_lower, d_upper, n_d)

    best = None
    for d in d_candidates:
        for k in range(levels):
            offset = -k * d
            q = np.clip(np.round((c - offset) / d), 0, levels - 1)
            quantized = offset + q * d
            mse = float(np.mean((c - quantized) ** 2))
            if best is None or mse < best[0]:
                best = (mse, float(d), float(offset))
    _, d_best, offset_best = best
    return {
        "x0_min": 0.0,
        "d_x0": d_best,
        "num_bits": int(num_bits),
        "w_fp": 1.0,
        "offset": offset_best,
    }


def suggest_qubo_params_optimal_mse(c_vec, num_bits, n_d=40):
    """Find (d, offset) that minimize uniform-quantization MSE on c_vec,
    subject to 0 being exactly on the grid.

    c_vec: 1-D array (numpy or cupy) of current continuous core values.
    Returns a qubo_params dict compatible with the existing solver.
    """
    if hasattr(c_vec, "device"):
        c = cp.asnumpy(c_vec).ravel().astype(np.float64)
    else:
        c = np.asarray(c_vec).ravel().astype(np.float64)
    return _search_optimal_mse_params(c, num_bits, n_d)


def twals_qubo_adaptive_completion_gpu(
    x_obs,
    omega,
    ranks,
    ranks_l,
    num_bits=2,
    lam=5e-3,
    maxiters=200,
    c_update_interval=5,
):
    """TWALS-QUBO with per-iteration adaptive MSE-optimal levels."""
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
            xt = xpu.mode_unfolding_2(x_work).ravel().astype(cp.float64)
            # 1) Continuous LS solution on current c_mat/xt.
            zzt, *_ = cp.linalg.lstsq(c_mat, xt[:, None], rcond=None)
            c_raw = zzt.ravel()
            # 2) Fit MSE-optimal uniform quantizer (0 forced on grid) to c_raw.
            qubo_params = suggest_qubo_params_optimal_mse(c_raw, num_bits=num_bits)
            offset = float(qubo_params["offset"])
            # 3) Solve QUBO over the adapted grid.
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


def _generate_qubo_gpu(A, b, params, w_sparsity):
    x_min = float(params["x0_min"])
    d = float(params["d_x0"])
    num_bits = int(params["num_bits"])
    if num_bits < 1:
        raise RuntimeError(f"num_bits must be >=1, got {num_bits}")

    # Linear-system term H = ||A x - b||_2^2 with fixed-point x.
    # x_i = x_min + d * sum_p s_{i,p} * 2^p, s_{i,p} in {0,1}
    a = A.astype(cp.float64, copy=False)
    bb = b.astype(cp.float64, copy=False)
    g = a.T @ a  # (N,N)
    v = a.T @ bb  # (N,)
    n_vars = int(a.shape[1])
    n_spins = n_vars * num_bits
    q = cp.zeros((n_spins, n_spins), dtype=cp.float64)

    # Bit weights for each variable.
    bit_w = d * (2.0 ** cp.arange(num_bits, dtype=cp.float64))
    # Kronecker structure for quadratic term.
    q_ls = cp.kron(g, cp.outer(bit_w, bit_w))
    q[:n_spins, :n_spins] = q_ls

    # Diagonal linear contributions from -2(A^T b) and x_min shift.
    g_row_sum = cp.sum(g, axis=1)
    diag_base = (-2.0 * v) + (2.0 * x_min * g_row_sum)
    diag_rep = cp.repeat(diag_base, num_bits)
    bit_rep = cp.tile(bit_w, n_vars)
    idx = cp.arange(n_spins)
    q[idx, idx] += diag_rep * bit_rep

    # Sparsity term:
    # - 1/2 bit: keep the original fixed-point L0 design.
    # - >=3 bit (engineering mode): use a diagonal bit-penalty surrogate to
    #   encourage sparsity while keeping a pure QUBO form.
    if num_bits == 1:
        q[idx, idx] += w_sparsity
    elif num_bits == 2:
        # For each variable: s0 + s1 - s0*s1.
        for i in range(n_vars):
            i0 = i * 2
            i1 = i0 + 1
            q[i0, i0] += w_sparsity
            q[i1, i1] += w_sparsity
            q[i0, i1] += -0.5 * w_sparsity
            q[i1, i0] += -0.5 * w_sparsity
    else:
        # Engineering approximation for 3+ bits.
        # Penalize all bit activations equally; this is closer to an L1-style
        # surrogate in bit space, not the strict original L0 construction.
        q[idx, idx] += w_sparsity

    # Constant offset of linear-system term.
    h = float(bb @ bb)
    if x_min != 0:
        s1 = float(cp.sum(g))
        s2 = float(cp.sum(diag_base * bit_w[0])) if num_bits == 1 else 0.0
        h += s1 * (x_min ** 2) + s2 * x_min
    return q, h


def _spins_to_solution(best_spins, n_vars, x_min, num_bits, d):
    bits = best_spins.reshape(n_vars, num_bits).astype(np.float64)
    weights = (2.0 ** np.arange(num_bits, dtype=np.float64)) * d
    return x_min + bits @ weights


def solve_lp_qubo_gpu_exhaustive(A, b, params, w_sparsity):
    q, h = _generate_qubo_gpu(A, b, params, w_sparsity)
    n = q.shape[0]
    if n > 24:
        raise RuntimeError(f"QUBO spin size too large for exhaustive GPU: n={n}")
    idx = cp.arange(1 << n, dtype=cp.uint32)[:, None]
    bit_pos = cp.arange(n, dtype=cp.uint32)[None, :]
    spins = ((idx >> bit_pos) & 1).astype(cp.float64)
    energies = cp.einsum("bi,ij,bj->b", spins, q, spins) + h
    best = int(cp.argmin(energies).get())
    best_spins = cp.asnumpy(spins[best]).astype(int)
    x = _spins_to_solution(
        best_spins, int(A.shape[1]), float(params["x0_min"]), int(params["num_bits"]), float(params["d_x0"])
    )
    return x


def solve_mask_qubo_gpu_exhaustive(A, b, x_cont, w_sparsity):
    # Binary mask q in {0,1}^N:
    # min_q ||A(diag(x_cont)q)-b||_2^2 + w_sparsity * sum(q)
    # Let A_tilde = A * x_cont (column-wise scaling), then
    # objective = q^T (A_tilde^T A_tilde) q + diag(-2 b^T A_tilde + w_sparsity) + const
    a = A.astype(cp.float64, copy=False)
    bb = b.astype(cp.float64, copy=False)
    xx = x_cont.astype(cp.float64, copy=False)
    a_tilde = a * xx[None, :]
    qmat = a_tilde.T @ a_tilde
    lin = (-2.0) * (bb @ a_tilde) + w_sparsity
    idx = cp.arange(qmat.shape[0])
    qmat[idx, idx] += lin
    h = float(bb @ bb)

    n = int(qmat.shape[0])
    if n > 24:
        raise RuntimeError(f"Mask-QUBO spin size too large for exhaustive GPU: n={n}")
    states = cp.arange(1 << n, dtype=cp.uint32)[:, None]
    bit_pos = cp.arange(n, dtype=cp.uint32)[None, :]
    spins = ((states >> bit_pos) & 1).astype(cp.float64)
    energies = cp.einsum("bi,ij,bj->b", spins, qmat, spins) + h
    best = int(cp.argmin(energies).get())
    q_best = spins[best]
    return q_best


def twals_qubo_completion_gpu(
    x_obs,
    omega,
    ranks,
    ranks_l,
    qubo_params,
    lam=5e-3,
    maxiters=200,
    c_update_interval=5,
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
    x_obs,
    omega,
    ranks,
    ranks_l,
    lam=5e-3,
    maxiters=200,
    c_update_interval=5,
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
            # Classical value step (continuous coefficients).
            zzt, *_ = cp.linalg.lstsq(c_mat, xt[:, None], rcond=None)
            c_raw = zzt.ravel()
            # Quantum structure step (binary selection mask).
            q_mask = solve_mask_qubo_gpu_exhaustive(c_mat, xt, c_raw, lam)
            # Debias step on selected support:
            # keep structure from q_mask, then refit amplitudes by LS on support.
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


def main():
    cp.cuda.Device(9).use()
    np.random.seed(123)
    cp.random.seed(123)

    image_path = "cat1.jpg"
    downsample_scale = 0.2
    sample_ratio = 0.2
    ranks = [4, 4, 4]
    ranks_l = [2, 2, 3]
    maxiters = 200
    c_update_interval = 5
    lam_l1 = 1e-3
    lam_qubo = 5e-3

    x_true_np = _prepare_image(image_path, downsample_scale=downsample_scale)
    x_true = cp.asarray(x_true_np)
    omega_np = np.random.rand(*x_true_np.shape) < sample_ratio
    omega = cp.asarray(omega_np)
    x_obs = cp.zeros_like(x_true)
    x_obs[omega] = x_true[omega]
    miss_np = ~omega_np

    num_bits = 1
    t0 = time.time()
    x_tw, c_tw = twals_completion_gpu(
        x_obs, omega, ranks, ranks_l, maxiters=maxiters, c_update_interval=c_update_interval
    )
    t_tw = time.time() - t0

    t0 = time.time()
    x_l1, c_l1 = twals_l1_completion_gpu(
        x_obs,
        omega,
        ranks,
        ranks_l,
        lam=lam_l1,
        maxiters=maxiters,
        c_update_interval=c_update_interval,
    )
    t_l1 = time.time() - t0

    # Estimate QUBO quantization from the full 200-iter L1 core on the same image/task.
    qubo_params = suggest_qubo_params_from_l1_core_gpu(c_l1[0], num_bits=num_bits)

    t0 = time.time()
    x_qb, c_qb = twals_qubo_completion_gpu(
        x_obs,
        omega,
        ranks,
        ranks_l,
        qubo_params=qubo_params,
        lam=lam_qubo,
        maxiters=maxiters,
        c_update_interval=c_update_interval,
    )
    t_qb = time.time() - t0

    t0 = time.time()
    x_qm, c_qm = twals_qmask_completion_gpu(
        x_obs,
        omega,
        ranks,
        ranks_l,
        lam=lam_qubo,
        maxiters=maxiters,
        c_update_interval=c_update_interval,
    )
    t_qm = time.time() - t0

    x_tw_np = cp.asnumpy(x_tw)
    x_l1_np = cp.asnumpy(x_l1)
    x_qb_np = cp.asnumpy(x_qb)
    x_qm_np = cp.asnumpy(x_qm)
    c_tw_np = cp.asnumpy(c_tw[0])
    c_l1_np = cp.asnumpy(c_l1[0])
    c_qb_np = cp.asnumpy(c_qb[0])
    c_qm_np = cp.asnumpy(c_qm[0])

    mtw = _metrics(x_tw_np, x_true_np, miss_np)
    ml1 = _metrics(x_l1_np, x_true_np, miss_np)
    mqb = _metrics(x_qb_np, x_true_np, miss_np)
    mqm = _metrics(x_qm_np, x_true_np, miss_np)

    out_dir = Path("experiments/image_completion_cat1_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_image(x_true_np, out_dir / "ground_truth.png")
    _save_image(cp.asnumpy(x_obs), out_dir / "observed_masked.png")
    _save_image(x_tw_np, out_dir / "recon_twals_gpu.png")
    _save_image(x_l1_np, out_dir / "recon_twals_l1_gpu.png")
    _save_image(x_qb_np, out_dir / "recon_twals_qubo_gpu.png")
    _save_image(x_qm_np, out_dir / "recon_twals_qmask_gpu.png")
    _save_column(x_true_np, cp.asnumpy(x_obs), x_tw_np, x_l1_np, x_qb_np, out_dir / "comparison_5x1.png")

    print("=== Image Completion Experiment (GPU) ===")
    print(
        f"image={image_path}, shape={x_true_np.shape}, downsample_scale={downsample_scale}, "
        f"sample_ratio={sample_ratio}, device=GPU:9"
    )
    print(
        f"maxiters={maxiters}, c_update_interval={c_update_interval}, "
        f"QUBO bits={num_bits}, d_x0={qubo_params['d_x0']:.6f}, offset={qubo_params['offset']:.6f}"
    )
    print(
        "method          | RSE(full)  | RSE(missing) | PSNR(dB) | SSIM    | core_nnz | core_l1    | time(s)"
    )
    print(
        f"TWALS-GPU       | {mtw[0]:10.8f} | {mtw[1]:12.8f} | {mtw[2]:8.4f} | {mtw[3]:7.4f} | "
        f"{np.mean(np.abs(c_tw_np)>1e-12):8.4f} | {np.sum(np.abs(c_tw_np)):10.5f} | {t_tw:7.3f}"
    )
    print(
        f"TWALS-L1-GPU    | {ml1[0]:10.8f} | {ml1[1]:12.8f} | {ml1[2]:8.4f} | {ml1[3]:7.4f} | "
        f"{np.mean(np.abs(c_l1_np)>1e-12):8.4f} | {np.sum(np.abs(c_l1_np)):10.5f} | {t_l1:7.3f}"
    )
    print(
        f"TWALS-QUBO-GPU  | {mqb[0]:10.8f} | {mqb[1]:12.8f} | {mqb[2]:8.4f} | {mqb[3]:7.4f} | "
        f"{np.mean(np.abs(c_qb_np)>1e-12):8.4f} | {np.sum(np.abs(c_qb_np)):10.5f} | {t_qb:7.3f}"
    )
    print(
        f"TWALS-QMASK-GPU | {mqm[0]:10.8f} | {mqm[1]:12.8f} | {mqm[2]:8.4f} | {mqm[3]:7.4f} | "
        f"{np.mean(np.abs(c_qm_np)>1e-12):8.4f} | {np.sum(np.abs(c_qm_np)):10.5f} | {t_qm:7.3f}"
    )
    print(f"saved_dir={out_dir.resolve()}")


if __name__ == "__main__":
    main()
