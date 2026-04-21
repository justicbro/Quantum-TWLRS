import numpy as np

from twals_py.generate_osman import generate_osman
from twals_py.tw_als import tw_als


def main():
    np.random.seed(1)
    sz = [30, 30, 30]
    ranks = [2, 2, 2]
    ranks_l = [2, 2, 2]
    noise = 0.0

    x, _, _ = generate_osman(sz, ranks, ranks_l, noise, large_elem=0)
    core, wheels, total_time, final_error, er_list, tm_list = tw_als(
        x,
        ranks,
        ranks_l,
        tol=1e-10,
        maxiters=20,
        verbose=True,
    )

    print("\n=== TWALS Demo Finished ===")
    print(f"Tensor shape: {tuple(sz)}")
    print(f"Iterations: {len(er_list)}")
    print(f"Final relative error: {final_error:.10f}")
    print(f"Total time: {total_time:.4f}s")
    print(f"Last iter time: {tm_list[-1] - (tm_list[-2] if len(tm_list) > 1 else 0):.4f}s")
    _ = core, wheels


if __name__ == "__main__":
    main()
