import numpy as np
import cupy as cp

from twals_py.generate_osman import generate_osman
from twals_py.tw_als import tw_als as tw_als_cpu
from twals_py.tw_als_l1 import tw_als_l1 as tw_als_l1_cpu
import run_twals_l1_comparison_xpu as xpu


def main():
    sz = [30, 30, 30]
    ranks = [2, 2, 2]
    ranks_l = [2, 2, 2]
    maxiters = 100
    lam = 1e-3
    seed = 42
    gpu_id = 9

    np.random.seed(seed)
    x_np, _, _ = generate_osman(sz, ranks, ranks_l, noise=0.1, large_elem=0)
    init_wheels = [np.random.randn(ranks[i], sz[i], ranks_l[i], ranks[(i + 1) % 3]) for i in range(3)]
    init_core = [np.random.randn(*ranks_l)]

    # CPU: same input and same init
    c_cpu, w_cpu, t_cpu, e_cpu, _, _ = tw_als_cpu(
        x_np, ranks, ranks_l, maxiters=maxiters, tol=0, verbose=False, iwheels=init_wheels, icore=init_core
    )
    c_l1_cpu, w_l1_cpu, t_l1_cpu, e_l1_cpu, _, _ = tw_als_l1_cpu(
        x_np,
        ranks,
        ranks_l,
        lam=lam,
        maxiters=maxiters,
        tol=0,
        verbose=False,
        iwheels=init_wheels,
        icore=init_core,
    )

    # GPU: same input and same init
    cp.cuda.Device(gpu_id).use()
    x_cp = cp.asarray(x_np)
    c_gpu, w_gpu, t_gpu, e_gpu = xpu.tw_als(
        cp, x_cp, ranks, ranks_l, maxiters=maxiters, init_wheels=init_wheels, init_core=init_core
    )
    c_l1_gpu, w_l1_gpu, t_l1_gpu, e_l1_gpu = xpu.tw_als_l1(
        cp,
        x_cp,
        ranks,
        ranks_l,
        lam=lam,
        maxiters=maxiters,
        init_wheels=init_wheels,
        init_core=init_core,
    )

    c_gpu_np = cp.asnumpy(c_gpu[0])
    c_l1_gpu_np = cp.asnumpy(c_l1_gpu[0])
    core_diff = np.linalg.norm(c_cpu[0] - c_gpu_np) / (np.linalg.norm(c_cpu[0]) + 1e-12)
    core_l1_diff = np.linalg.norm(c_l1_cpu[0] - c_l1_gpu_np) / (np.linalg.norm(c_l1_cpu[0]) + 1e-12)

    print(f"config: sz={sz}, ranks={ranks}, ranks_l={ranks_l}, maxiters={maxiters}, lam={lam}, gpu={gpu_id}")
    print(f"TWALS     CPU err={e_cpu:.8f}, GPU err={e_gpu:.8f}, |diff|={abs(e_cpu-e_gpu):.8f}")
    print(f"TWALS     CPU time={t_cpu:.3f}s, GPU time={t_gpu:.3f}s, core_rel_diff={core_diff:.8f}")
    print(f"TWALS-L1  CPU err={e_l1_cpu:.8f}, GPU err={e_l1_gpu:.8f}, |diff|={abs(e_l1_cpu-e_l1_gpu):.8f}")
    print(f"TWALS-L1  CPU time={t_l1_cpu:.3f}s, GPU time={t_l1_gpu:.3f}s, core_rel_diff={core_l1_diff:.8f}")
    _ = w_cpu, w_gpu, w_l1_cpu, w_l1_gpu


if __name__ == "__main__":
    main()
