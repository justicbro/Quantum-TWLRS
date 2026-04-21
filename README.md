# Quantum-TWLRS

Quantum-inspired extensions of **Tensor Wheel (TW) Decomposition** for tensor
completion. Built on top of the accelerated-ALS TW decomposition
([TWALS](https://github.com/kang99999/Accelerated-Alternating-Least-Squares-for-Tensor-Wheel-Decomposition-with-Applications)),
this repository adds sparsity-promoting and quantum-inspired solvers for the
core tensor `C`, benchmarked on image completion.

## What's in this fork

This repository is an **extension** of the original TWALS code. The upstream
history is preserved intact — please see
[Upstream credit](#upstream-credit) below.

### Algorithms

| Method | Core update | File / entry |
|---|---|---|
| **TWALS** | Plain ALS | `twals_completion_gpu` in `run_image_completion_experiment_gpu.py` |
| **TWALS-L1** | ALS + soft-thresholding on `C` | `twals_l1_completion_gpu` |
| **TWALS-QUBO** | Exhaustive QUBO (GPU) on `C` with *b*-bit quantization | `twals_qubo_completion_gpu` |
| **TWALS-QMASK** | Binary mask QUBO (GPU) on `C` | `twals_qmask_completion_gpu` |

All four share the same rank / sampling / reconstruction code path; only the
`C` update differs.

### Key experimental scripts

| Script | Purpose |
|---|---|
| `run_four_algos_final_gpu.py` | Single-image 4-algorithm comparison |
| `run_multi_image_r343_rl233_interval1_gpu.py` | 8-image 4-algorithm comparison at the identified sweet spot |
| `run_lambda_sweep_*_gpu.py` | L1 / QUBO regularization-strength sweeps |
| `run_rank_sweep_*_gpu.py` | Rank sweeps over (`ranks`, `ranks_l`) |
| `run_iter_check_rl666_gpu.py` | Convergence check at large core sizes |

Reproducible artifacts (figures, CSVs, logs) are written under `experiments/`
and are **not tracked** in git. Re-run the scripts to regenerate them.

## Quick start

```bash
# 1. Dependencies (GPU)
pip install numpy scipy cupy-cuda12x scikit-image matplotlib pillow

# 2. Run the 8-image 4-algorithm benchmark
python run_multi_image_r343_rl233_interval1_gpu.py

# 3. Single-image lambda sweep for TWALS-L1
python run_lambda_sweep_r343_rl233_interval1_gpu.py
```

Default configuration used in the current experiments:

```
ranks   = [3, 4, 3]
ranks_l = [2, 3, 3]        # |C| = 18
lam_l1  = 1e-3
num_bits (QUBO) = 1        # |C|·num_bits must be <= 24 for exhaustive GPU solver
c_update_interval = 1
maxiters = 200
sample_ratio = 0.2         # 20% observed entries
```

## Current findings (summary)

On 8 Kodak24 images at the sweet-spot config above:

| Method | Mean PSNR | ΔPSNR vs TWALS | Notes |
|---|---|---|---|
| TWALS | 17.81 ± 2.21 | — | baseline |
| TWALS-L1 | 17.66 ± 2.32 | −0.15 | positive on 5/8, catastrophic on 3/8 |
| **TWALS-QUBO-1b** | **18.31 ± 2.05** | **+0.51** | positive on 7/8, never worse |
| TWALS-QMASK | 17.81 ± 2.21 | 0.00 | inactive at `lam=1e-3`; needs larger λ |

See `experiments/multi_image_r343_rl233_interval1_gpu/` for per-image results.

## Repository structure

```
.
├── run_*.py                        # experiment drivers (this work)
├── run_image_completion_experiment_gpu.py   # core GPU algorithm impls
├── twals_py/                       # Python port of TW decomposition (upstream)
├── decomposition_code/             # MATLAB TW implementation (upstream)
├── exp*.m                          # MATLAB experiment scripts (upstream)
├── data/kodak24/                   # Kodak24 benchmark images (24 PNGs)
├── help_functions/                 # MATLAB helpers (upstream)
└── experiments/                    # run outputs (gitignored)
```

## Upstream credit

The base TW decomposition code (all files under `twals_py/`,
`decomposition_code/`, `help_functions/`, the `exp*.m` MATLAB scripts,
`Indian_pines.mat`, etc.) comes from the paper

> **Accelerated Alternating Least Squares for Tensor Wheel Decomposition
> with Applications**

and its public implementation originally at
[`kang99999/Accelerated-Alternating-Least-Squares-for-Tensor-Wheel-Decomposition-with-Applications`](https://github.com/kang99999/Accelerated-Alternating-Least-Squares-for-Tensor-Wheel-Decomposition-with-Applications).
All 26 upstream commits are preserved in this repository's git history.
Please cite the upstream paper if you use the TW decomposition itself.

## This fork's contributions

- GPU (CuPy) re-implementation of TWALS for image completion.
- L1-regularized TWALS variant (`TWALS-L1`).
- QUBO-based discrete `C` update with configurable bit precision and an
  exhaustive GPU solver up to 24 spins (`TWALS-QUBO`).
- Binary-mask QUBO variant (`TWALS-QMASK`).
- Experimental infrastructure: multi-image benchmarks, λ / rank sweeps,
  convergence diagnostics.

## License

Inherits from upstream. Check the upstream repository for licensing terms.
