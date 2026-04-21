import numpy as np

from twals_py.generate_osman import generate_osman
from twals_py.tw_als import tw_als
from twals_py.tw_als_l1 import tw_als_l1


def _print_result(name, final_error, total_time, core):
    nnz_ratio = np.mean(np.abs(core[0]) > 1e-12)
    l1_norm = np.sum(np.abs(core[0]))
    print(
        f"{name:10s} | final_err={final_error:.8f} | time={total_time:7.3f}s | "
        f"core_l1={l1_norm:10.5f} | core_nnz_ratio={nnz_ratio:.4f}"
    )


def main():
    np.random.seed(7)
    sz = [50, 50, 50]
    ranks = [5, 5, 5]
    ranks_l = [5, 5, 5]
    noise = 0.10

    # Same synthetic tensor for fair comparison.
    x_clean, _, _ = generate_osman(sz, ranks, ranks_l, noise=0.0, large_elem=0)
    x_noise = x_clean + noise * np.std(x_clean) * np.random.randn(*x_clean.shape)

    maxiters = 2
    tol = 1e-8
    lambda_list = [5e-4, 1e-2]

    print("=== TWALS vs TWALS-L1 (L1 only on core C) ===")
    print(f"shape={tuple(sz)}, ranks={ranks}, ranks_l={ranks_l}, noise={noise}")

    core0, wheels0, t0, e0, _, _ = tw_als(
        x_noise, ranks, ranks_l, tol=tol, maxiters=maxiters, verbose=False
    )
    print("\n--- Baseline on noisy tensor reconstruction ---")
    _print_result("TWALS", e0, t0, core0)

    # Compare against clean target as denoising perspective.
    from twals_py.reconstruct import tensor_core_tensor

    y0 = tensor_core_tensor(wheels0, core0, ranks_l)
    clean_err0 = np.linalg.norm((y0 - x_clean).ravel()) / (np.linalg.norm(x_clean.ravel()) + 1e-12)
    print("\n--- Baseline error to clean target (denoising view) ---")
    print(f"TWALS     clean_relative_error: {clean_err0:.8f}")

    print("\n--- TWALS-L1 lambda sweep ---")
    print("lambda     | noisy_fit_err | clean_err   | time(s) | core_l1    | core_nnz_ratio")
    for lam in lambda_list:
        core1, wheels1, t1, e1, _, _ = tw_als_l1(
            x_noise, ranks, ranks_l, lam=lam, tol=tol, maxiters=maxiters, verbose=False
        )
        y1 = tensor_core_tensor(wheels1, core1, ranks_l)
        clean_err1 = np.linalg.norm((y1 - x_clean).ravel()) / (
            np.linalg.norm(x_clean.ravel()) + 1e-12
        )
        nnz_ratio = np.mean(np.abs(core1[0]) > 1e-12)
        l1_norm = np.sum(np.abs(core1[0]))
        print(
            f"{lam:<10.4g} | {e1:12.8f} | {clean_err1:10.8f} | {t1:7.3f} | "
            f"{l1_norm:10.5f} | {nnz_ratio:0.4f}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
