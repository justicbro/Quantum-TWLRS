import argparse
import time

import numpy as np


def _get_xp(device: str, gpu_id: int):
    if device == "gpu":
        import cupy as cp

        cp.cuda.Device(gpu_id).use()
        return cp
    return np


def _to_numpy(xp, x):
    if xp.__name__ == "cupy":
        return xp.asnumpy(x)
    return x


def _to_float(xp, x):
    if xp.__name__ == "cupy":
        return float(xp.asnumpy(x))
    return float(x)


def _to_axes(mode):
    if isinstance(mode, (list, tuple)):
        return [int(m) - 1 for m in mode]
    return [int(mode) - 1]


def tensorprod(xp, a, b, modes_a, modes_b):
    return xp.tensordot(a, b, axes=(_to_axes(modes_a), _to_axes(modes_b)))


def mode_unfolding_1(xp, x, n):
    n0 = n - 1
    sz = x.shape
    perm_vec = [n0] + list(range(n0 + 1, len(sz))) + list(range(n0))
    return xp.transpose(x, perm_vec).reshape(sz[n0], -1)


def mode_unfolding_2(x):
    return x.reshape(1, -1)


def classical_mode_folding(xp, xn, sz):
    return xn.reshape((sz[1], sz[0], sz[2], sz[3])).transpose(1, 0, 2, 3)


def initialize_wheels(xp, sz, ranks, ranks_l):
    wheels = []
    n = len(sz)
    for k in range(n):
        r1 = ranks[k]
        r2 = ranks[0] if k == n - 1 else ranks[k + 1]
        wheels.append(xp.random.randn(r1, sz[k], ranks_l[k], r2))
    return wheels


def initialize_core(xp, ranks_l):
    return [xp.random.randn(*tuple(ranks_l))]


def subchain_matrix_1(xp, wheels, core, n):
    n0 = n - 1
    N = len(wheels)
    idx = list(range(n0 + 1, N)) + list(range(0, n0))
    mm = None
    for j, wheel_idx in enumerate(idx):
        if j == 0:
            mm = wheels[wheel_idx]
        else:
            mm = tensorprod(xp, mm, wheels[wheel_idx], 2 * (j + 1), 1)
    modes_mm = list(range(3, 2 * N + 1, 2))
    modes_core = [i + 1 for i in idx]
    mm = tensorprod(xp, mm, core[0], modes_mm, modes_core)
    m = [N, N + 1] + list(range(N))
    mm = xp.transpose(mm, m)
    szz = mm.shape[0] * mm.shape[1] * mm.shape[2]
    return mm.reshape(szz, -1)


def subchain_matrix_2(xp, wheels, ranks_l):
    n = len(wheels)
    nc = None
    for j in range(n - 1):
        if j == 0:
            nc = wheels[0]
        else:
            nc = tensorprod(xp, nc, wheels[j], 2 * (j + 1), 1)
    nc = tensorprod(xp, nc, wheels[n - 1], [1, 2 * n], [4, 1])
    v = list(range(1, 2 * n, 2)) + list(range(0, 2 * n, 2))
    nc = xp.transpose(nc, v)
    return nc.reshape(int(np.prod(ranks_l)), -1)


def tensor_core_tensor(xp, wheels, core, ranks_l):
    sz = [w.shape[1] for w in wheels]
    nc = subchain_matrix_2(xp, wheels, ranks_l)
    x = mode_unfolding_2(core[0]) @ nc
    return x.reshape(sz)


def generate_osman(xp, sz, ranks, ranks_l, noise=0.0):
    wheels = []
    n = len(sz)
    core = [xp.random.randn(*tuple(ranks_l))]
    for i in range(n):
        r0 = ranks[(i - 1) % n]
        r1 = ranks[i]
        wheels.append(xp.random.randn(r0, sz[i], ranks_l[i], r1))
    x = tensor_core_tensor(xp, wheels, core, ranks_l)
    if noise > 0:
        y = xp.random.randn(*tuple(sz))
        x = x + noise * (xp.linalg.norm(x.ravel()) / (xp.linalg.norm(y.ravel()) + 1e-12)) * y
    return x


def _soft_threshold(xp, x, tau):
    return xp.sign(x) * xp.maximum(xp.abs(x) - tau, 0.0)


def _clone_init(xp, init_wheels, init_core):
    wheels = [xp.asarray(w).copy() for w in init_wheels]
    core = [xp.asarray(init_core[0]).copy()]
    return wheels, core


def tw_als(xp, x, ranks, ranks_l, maxiters=2, init_wheels=None, init_core=None):
    if init_wheels is None or init_core is None:
        wheels = initialize_wheels(xp, x.shape, ranks, ranks_l)
        core = initialize_core(xp, ranks_l)
    else:
        wheels, core = _clone_init(xp, init_wheels, init_core)
    t0 = time.time()
    for _ in range(maxiters):
        for mode in range(1, len(x.shape) + 1):
            g = subchain_matrix_1(xp, wheels, core, mode).T
            xnt = mode_unfolding_1(xp, x, mode).T
            zt, *_ = xp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = classical_mode_folding(xp, zt.T, wheels[mode - 1].shape)
        c = subchain_matrix_2(xp, wheels, ranks_l).T
        xt = mode_unfolding_2(x).T
        zzt, *_ = xp.linalg.lstsq(c, xt, rcond=None)
        core[0] = zzt.T.reshape(core[0].shape)
    total_time = time.time() - t0
    y = tensor_core_tensor(xp, wheels, core, ranks_l)
    err = xp.linalg.norm((y - x).ravel()) / (xp.linalg.norm(x.ravel()) + 1e-12)
    return core, wheels, total_time, _to_float(xp, err)


def tw_als_l1(
    xp, x, ranks, ranks_l, lam=1e-2, maxiters=2, init_wheels=None, init_core=None
):
    if init_wheels is None or init_core is None:
        wheels = initialize_wheels(xp, x.shape, ranks, ranks_l)
        core = initialize_core(xp, ranks_l)
    else:
        wheels, core = _clone_init(xp, init_wheels, init_core)
    t0 = time.time()
    for _ in range(maxiters):
        for mode in range(1, len(x.shape) + 1):
            g = subchain_matrix_1(xp, wheels, core, mode).T
            xnt = mode_unfolding_1(xp, x, mode).T
            zt, *_ = xp.linalg.lstsq(g, xnt, rcond=None)
            wheels[mode - 1] = classical_mode_folding(xp, zt.T, wheels[mode - 1].shape)
        c = subchain_matrix_2(xp, wheels, ranks_l).T
        xt = mode_unfolding_2(x).T
        zzt, *_ = xp.linalg.lstsq(c, xt, rcond=None)
        core_raw = zzt.T.reshape(core[0].shape)
        core[0] = _soft_threshold(xp, core_raw, lam)
    total_time = time.time() - t0
    y = tensor_core_tensor(xp, wheels, core, ranks_l)
    err = xp.linalg.norm((y - x).ravel()) / (xp.linalg.norm(x.ravel()) + 1e-12)
    return core, wheels, total_time, _to_float(xp, err)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--maxiters", type=int, default=2)
    parser.add_argument("--lambdas", type=str, default="5e-4,1e-3,5e-3,1e-2")
    args = parser.parse_args()

    xp = _get_xp(args.device, args.gpu_id)
    xp.random.seed(7)
    sz = [50, 50, 50]
    ranks = [5, 5, 5]
    ranks_l = [5, 5, 5]
    lambda_list = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]

    x = generate_osman(xp, sz, ranks, ranks_l, noise=0.1)
    core0, _, t0, e0 = tw_als(xp, x, ranks, ranks_l, maxiters=args.maxiters)

    core0_np = _to_numpy(xp, core0[0])
    nnz0 = float(np.mean(np.abs(core0_np) > 1e-12))
    print(
        f"device={args.device}, gpu_id={args.gpu_id}, shape={tuple(sz)}, "
        f"ranks={ranks}, rl={ranks_l}, maxiters={args.maxiters}"
    )
    print(f"TWALS baseline: err={e0:.8f}, time={t0:.3f}s, core_nnz_ratio={nnz0:.4f}")
    print("TWALS-L1 sweep:")
    for lam in lambda_list:
        core1, _, t1, e1 = tw_als_l1(xp, x, ranks, ranks_l, lam=lam, maxiters=args.maxiters)
        core1_np = _to_numpy(xp, core1[0])
        nnz1 = float(np.mean(np.abs(core1_np) > 1e-12))
        print(f"  lam={lam:<8g} err={e1:.8f}, time={t1:.3f}s, core_nnz_ratio={nnz1:.4f}")


if __name__ == "__main__":
    main()
