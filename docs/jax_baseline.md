# JAX `ferminet` CPU Baseline Benchmarks & Float64 Golden Reference Suite

This document records the clean, reproducible wall-clock performance baseline of `/data2/lyl/VMC/ferminet` (strictly unmodified) on our target CPU server, together with the specification of the deterministic IEEE-754 `float64` golden reference dataset in `/data2/lyl/VMC/ferminet_cpp/tests/golden/data/`.

---

## 1. Hardware & Software Environment

### 1.1 Hardware Topology
- **CPU**: Dual-socket **Intel(R) Xeon(R) Platinum 8176 CPU @ 2.10 GHz** (max turbo 3.80 GHz)
- **Cores / Threads**: 2 sockets $\times$ 28 physical cores/socket = **56 physical cores**, **112 logical CPUs** (2-way SMT)
  - NUMA node 0: physical cores `0–27`, SMT siblings `56–83` (191.6 GiB RAM)
  - NUMA node 1: physical cores `28–55`, SMT siblings `84–111` (193.5 GiB RAM)
  - NUMA distance matrix: `10` (local), `21` (cross-socket)
- **SIMD**: `AVX-512` (`avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512cd`), `AVX2`, `FMA`
- **Cache Hierarchy**:
  - L1d / L1i: 32 KiB / core (1.8 MiB total across 56 cores)
  - L2: 1.0 MiB / core (56 MiB total across 56 cores)
  - L3: 38.5 MiB / socket (77 MiB total across 2 sockets)
- **Accelerators**: None (`nvidia-smi` absent; JAX executes strictly on CPU backend `TFRT_CPU_0`)

### 1.2 Python & JAX Stack
- **Conda Environment Note**:
  - Base `/home/lyl/anaconda3/bin/python3` (Python 3.11, `jax 0.4.23`, CPU-only) does not have `optax`, `folx`, or `kfac_jax` installed.
  - The repository's dedicated environment `/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3` (invoked with `JAX_PLATFORMS=cpu`) provides the complete `ferminet` dependency stack on CPU:
    - **Python**: `3.12.16`
    - **JAX / jaxlib**: `0.9.2` / `0.9.2` (`jax.default_backend() == 'cpu'`, device `TFRT_CPU_0`)
    - **folx**: `0.2.31` (forward-Laplacian engine)
    - **optax**: `0.2.9`
    - **kfac-jax**: `0.0.8`
    - **PySCF**: `2.15.1`
- **Floating-Point Precision**:
  - JAX default has `jax_enable_x64 = False` (`float32`).
  - Because `ferminet_cpp` uses `double` (`float64`) as its primary precision, **all primary benchmarks below run with `jax_enable_x64 = True` (`float64`)**, supplemented by a direct `float32` vs `float64` comparison in Section 2.5.

> [!WARNING]
> **Threading correction (found after the first report, #22).** The `XLA_FLAGS` string used for every Section 2.1–2.5 run contained `intra_op_parallelism_threads=56` without a `--` prefix. XLA silently ignores that token (and `--intra_op_parallelism_threads` is not a valid XLA flag: it aborts with `Unknown flag in XLA_FLAGS`). So **Sections 2.1–2.5 ran on JAX's default thread pool over all 112 logical CPUs, with no CPU pinning**, not on 56 physical cores as first reported.
> The server was also shared during these runs: load average was ~11–13 at the start and 46–67 shortly after. Other users' JAX pytest and optimizer jobs were running.
> Consequence: Sections 2.1–2.5 are **pessimistic and noisy** for JAX. Example: C (6e) FermiNet, B=256, `local_energy_folx` takes 463.65 ms in Table 2.1, but 179.44 ms when pinned with `taskset -c 0-55` (Section 2.6). Speedups computed against Tables 2.1–2.5 (e.g. in board post #25) are inflated by up to ~2.6×. Only Section 2.6 used explicit CPU pinning. Use pinned `taskset -c 0-55` re-measurements for final C++ vs JAX comparisons.

### 1.3 Benchmark Methodology & Reproducibility
All benchmarks are produced by `/data2/lyl/VMC/ferminet_cpp/tests/golden/benchmark_jax_baseline.py` and saved in `/data2/lyl/VMC/ferminet_cpp/tests/golden/data/jax_bench_f64.json` and `jax_bench_f32_compare.json`:
```bash
# NOTE: the 2nd XLA_FLAGS token below is silently ignored by XLA (see warning above);
# effective threading = JAX default (all 112 logical CPUs, unpinned).
JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=56" \
  /home/lyl/anaconda3/envs/ferminet-gpu/bin/python3 \
  /data2/lyl/VMC/ferminet_cpp/tests/golden/benchmark_jax_baseline.py \
  --dtype float64 --mode full \
  --out /data2/lyl/VMC/ferminet_cpp/tests/golden/data/jax_bench_f64.json
```
- **JIT Separation**: Every benchmarked stage is wrapped in `jax.jit` with explicit `.block_until_ready()` on all output PyTree leaves:
  1. Call 1 measures `first_call_ms` (`jit_compile_ms = max(0, first_call_ms - median_ms)`).
  2. Call 2 warms CPU caches and allocator arenas.
  3. Calls $3 \dots N+2$ ($N \in [3, 12]$ scaled by latency) measure steady-state `median_ms`, `std_ms`, and `walkers_per_sec = B / (median_ms * 1e-3)`.
- **Production Network Architectures** (matching `base_config.py` defaults):
  - **FermiNet**: `hidden_dims = ((256, 32), (256, 32), (256, 32), (256, 32))`, `determinants = 16`, `full_det = True`, `isotropic` envelope, `simple_ee` Jastrow (`663,906` to `766,946` parameters).
  - **Psiformer**: `num_layers = 4`, `num_heads = 4`, `heads_dim = 64` (`attn_dim = 256`), `mlp_hidden_dims = (256,)`, `use_layer_norm = True`, `determinants = 16`, `full_det = True`, `rescale_inputs = True`, `isotropic` envelope, `simple_ee` Jastrow (`1,596,802` to `1,697,794` parameters).

---

## 2. JAX CPU Wall-Clock Benchmark Results (`float64`)

### 2.1 Wavefunction Forward, Spatial Gradient & Local Energy (`folx` vs `default` JVP)

| System ($N_e$, $N_a$) | Network ($P$) | Batch $B$ | Forward `sign,logpsi` (ms / w/s) | Spatial `grad_r` (ms / w/s) | Local Energy `folx` (ms / w/s) | Local Energy `default` JVP (ms / w/s) | `folx` JIT (s) | `default / folx` Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **He** ($2e$, 1) | FermiNet (664k) | 64 | 4.05 / 15,786 | 6.76 / 9,461 | 17.05 / 3,753 | 83.56 / 766 | 2.32 s | 4.90$\times$ |
| **He** ($2e$, 1) | FermiNet (664k) | 256 | 7.58 / 33,751 | 19.77 / 12,951 | 52.03 / 4,921 | 117.17 / 2,185 | 1.87 s | 2.25$\times$ |
| **He** ($2e$, 1) | Psiformer (1.60M) | 64 | 9.97 / 6,419 | 18.36 / 3,487 | 42.38 / 1,510 | 183.09 / 350 | 3.86 s | 4.32$\times$ |
| **He** ($2e$, 1) | Psiformer (1.60M) | 256 | 25.46 / 10,056 | 65.89 / 3,886 | 131.97 / 1,940 | 337.73 / 758 | 4.92 s | 2.56$\times$ |
| **Li** ($3e$, 1) | FermiNet (672k) | 64 | 4.20 / 15,241 | 9.60 / 6,669 | 44.79 / 1,429 | 88.44 / 724 | 28.76 s | 1.97$\times$ |
| **Li** ($3e$, 1) | FermiNet (672k) | 256 | 11.19 / 22,885 | 22.69 / 11,282 | 277.33 / 923 | 313.96 / 815 | 5.07 s | 1.13$\times$ |
| **Li** ($3e$, 1) | Psiformer (1.61M) | 64 | 12.91 / 4,956 | 53.63 / 1,193 | 150.49 / 425 | 874.94 / 73 | 20.43 s | 5.81$\times$ |
| **Li** ($3e$, 1) | Psiformer (1.61M) | 256 | 31.90 / 8,025 | 193.23 / 1,325 | 573.57 / 446 | 1,547.41 / 165 | 12.82 s | 2.70$\times$ |
| **Be** ($4e$, 1) | FermiNet (680k) | 64 | 5.97 / 10,723 | 21.21 / 3,018 | 97.22 / 658 | 234.79 / 273 | 24.56 s | 2.42$\times$ |
| **Be** ($4e$, 1) | FermiNet (680k) | 256 | 20.79 / 12,312 | 40.19 / 6,371 | 212.48 / 1,205 | 508.55 / 503 | 7.62 s | 2.39$\times$ |
| **Be** ($4e$, 1) | Psiformer (1.61M) | 64 | 18.86 / 3,394 | 42.00 / 1,524 | 134.92 / 474 | — | 14.00 s | — |
| **C** ($6e$, 1) | FermiNet (697k) | 64 | 16.78 / 3,814 | 18.89 / 3,389 | 104.55 / 612 | 391.37 / 164 | 37.58 s | 3.74$\times$ |
| **C** ($6e$, 1) | FermiNet (697k) | 256 | 21.81 / 11,738 | 75.81 / 3,377 | 463.65 / 552 | — | 6.88 s | — |
| **C** ($6e$, 1) | Psiformer (1.63M) | 64 | 22.85 / 2,801 | 51.16 / 1,251 | 254.83 / 251 | 1,825.64 / 35 | 17.31 s | 7.16$\times$ |
| **C** ($6e$, 1) | Psiformer (1.63M) | 256 | 34.02 / 7,525 | 149.43 / 1,713 | 751.70 / 341 | — | 8.13 s | — |
| **$\text{CH}_4$** ($10e$, 5) | FermiNet (745k) | 64 | 17.38 / 3,683 | 33.69 / 1,900 | 174.24 / 367 | 1,245.81 / 51 | 31.03 s | **7.15$\times$** |
| **$\text{CH}_4$** ($10e$, 5) | FermiNet (745k) | 256 | 36.69 / 6,978 | 92.77 / 2,759 | 564.90 / 453 | — | 6.12 s | — |
| **$\text{CH}_4$** ($10e$, 5) | Psiformer (1.67M) | 64 | 32.37 / 1,977 | 64.78 / 988 | 437.28 / 146 | 2,184.88 / 29 | 14.14 s | **5.00$\times$** |
| **$\text{CH}_4$** ($10e$, 5) | Psiformer (1.67M) | 256 | 63.89 / 4,007 | 148.62 / 1,723 | 1,518.85 / 169 | — | 6.31 s | — |
| **$\text{N}_2$** ($14e$, 2) | FermiNet (767k) | 64 | 19.92 / 3,213 | 40.94 / 1,563 | 284.43 / 225 | 1,581.17 / 41 | 23.95 s | **5.56$\times$** |
| **$\text{N}_2$** ($14e$, 2) | FermiNet (767k) | 256 | 63.81 / 4,012 | 137.53 / 1,861 | 1,164.50 / 220 | — | 5.85 s | — |
| **$\text{N}_2$** ($14e$, 2) | Psiformer (1.70M) | 64 | 34.16 / 1,874 | 91.06 / 703 | 863.49 / 74 | 4,177.31 / 15 | 12.93 s | **4.84$\times$** |
| **$\text{N}_2$** ($14e$, 2) | Psiformer (1.70M) | 256 | 95.23 / 2,688 | 302.21 / 847 | 4,017.80 / 64 | — | 8.42 s | — |

### 2.2 Nonlocal Pseudopotential (`ccECP`, `icosahedron-12` Quadrature, `batch_while` Compaction)

Tested on Carbon (`Z = 6`, `ccECP` removes $2$ He-core electrons $\implies Z_{\text{eff}} = 4$, $N_e = 4$ valence electrons `nspins = (3, 1)`), comparing full wavefunction re-evaluation (`fast_se = False`) against `single_electron.py` (`SingleElectronRatioFn`, `fast_se = True`):

| System | Network | Batch $B$ | Nonlocal ECP Only (`fast_se=False`) | Nonlocal ECP Only (`fast_se=True`) | `fast_se` Speedup | Full `local_energy` (`folx` + ECP, `fast_se=False`) | Full `local_energy` (`folx` + ECP, `fast_se=True`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **C (`ccECP`, $4e$)** | FermiNet | 64 | 164.95 ms (388.0 w/s) | 135.67 ms (471.7 w/s) | **1.22$\times$** | 195.97 ms (326.6 w/s) | 180.70 ms (354.2 w/s) |
| **C (`ccECP`, $4e$)** | FermiNet | 256 | 555.05 ms (461.2 w/s) | 318.98 ms (802.6 w/s) | **1.74$\times$** | 754.20 ms (339.4 w/s) | 625.95 ms (409.0 w/s) |
| **C (`ccECP`, $4e$)** | Psiformer | 64 | 243.33 ms (263.0 w/s) | 248.44 ms (257.6 w/s) | 0.98$\times$ | 339.62 ms (188.4 w/s) | 370.76 ms (172.6 w/s) |
| **C (`ccECP`, $4e$)** | Psiformer | 256 | 649.86 ms (393.9 w/s) | 849.20 ms (301.5 w/s) | **0.77$\times$** (slower) | 1,319.45 ms (194.0 w/s) | 1,668.91 ms (153.4 w/s) |

### 2.3 MCMC Sampling Kernels (`float64`)

Comparing:
1. **All-Electron RWMH (`10 steps`, `blocks = 1`)**: 1 initial + 10 proposal batched forward evaluations.
2. **Block Single-Electron RWMH (`1 sweep = N_e moves`, `blocks = N_e`)**: $N_e$ full forward evaluations per sweep.
3. **Incremental Single-Electron MTM (`1 sweep`, `K = 4` forward + `3` reverse shadow trials/move via `SingleElectronRatioFn`)**: $7 N_e$ candidate ratio evaluations + $N_e$ cache updates per sweep.

| System ($N_e$) | Network | Batch $B$ | All-Electron RWMH (`10 steps`) (ms / w/s) | Per-Step All-Electron MH (ms) | Block Single-Elec (`1 sweep`) (ms / w/s) | Incremental MTM-4 Single-Elec (`1 sweep`) (ms / w/s) |
|---|---|---:|---:|---:|---:|---:|
| **He** ($2e$) | FermiNet | 64 / 256 | 51.70 / 70.05 ms (1,238 / 3,655 w/s) | 5.17 / 7.01 ms | — | — |
| **He** ($2e$) | Psiformer | 64 / 256 | 98.18 / 273.19 ms (652 / 937 w/s) | 9.82 / 27.32 ms | — | — |
| **Be** ($4e$) | FermiNet | 64 | 88.80 ms (720.7 w/s) | 8.88 ms | 44.66 ms (1,433.2 w/s) | 124.24 ms (515.1 w/s) |
| **Be** ($4e$) | FermiNet | 256 | 142.81 ms (1,792.7 w/s) | 14.28 ms | 66.50 ms (3,849.8 w/s) | 361.08 ms (709.0 w/s) |
| **C** ($6e$) | FermiNet | 64 | 110.95 ms (576.9 w/s) | 11.10 ms | 58.78 ms (1,088.8 w/s) | 217.84 ms (293.8 w/s) |
| **C** ($6e$) | FermiNet | 256 | 200.27 ms (1,278.3 w/s) | 20.03 ms | 171.43 ms (1,493.3 w/s) | 642.45 ms (398.5 w/s) |
| **C** ($6e$) | Psiformer | 64 | 325.43 ms (196.7 w/s) | 32.54 ms | 150.60 ms (425.0 w/s) | 1,158.50 ms (55.2 w/s) |
| **C** ($6e$) | Psiformer | 256 | 412.02 ms (621.3 w/s) | 41.20 ms | 249.02 ms (1,028.0 w/s) | 1,240.86 ms (206.3 w/s) |
| **$\text{CH}_4$** ($10e$) | FermiNet | 64 / 256 | 220.50 / 414.48 ms (290 / 618 w/s) | 22.05 / 41.45 ms | — | — |
| **$\text{CH}_4$** ($10e$) | Psiformer | 64 / 256 | 286.09 / 701.41 ms (224 / 365 w/s) | 28.61 / 70.14 ms | — | — |
| **$\text{N}_2$** ($14e$) | FermiNet | 64 / 256 | 187.28 / 637.53 ms (342 / 402 w/s) | 18.73 / 63.75 ms | — | — |
| **$\text{N}_2$** ($14e$) | Psiformer | 64 / 256 | 399.03 / 908.64 ms (160 / 282 w/s) | 39.90 / 90.86 ms | — | — |

### 2.4 Full VMC Training Step (`mcmc.steps = 10` + `folx` Local Energy + Parameter Update: Adam vs SPRING)

| System ($N_e$) | Network | Batch $B$ | Full Step **Adam** (ms / w/s) | Full Step **SPRING** (ms / w/s) | `SPRING / Adam` Ratio | Adam JIT (s) | SPRING JIT (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **He** ($2e$) | FermiNet | 64 | 76.64 ms (835.1 w/s) | 609.43 ms (105.0 w/s) | 7.95$\times$ | 3.62 s | 4.81 s |
| **He** ($2e$) | FermiNet | 256 | 127.87 ms (2,002.0 w/s) | 1,760.92 ms (145.4 w/s) | **13.77$\times$** | 2.80 s | 3.37 s |
| **He** ($2e$) | Psiformer | 64 | 176.77 ms (362.0 w/s) | 1,364.71 ms (46.9 w/s) | 7.72$\times$ | 7.69 s | 8.26 s |
| **He** ($2e$) | Psiformer | 256 | 359.76 ms (711.6 w/s) | 4,125.19 ms (62.1 w/s) | **11.47$\times$** | 6.92 s | 12.23 s |
| **Be** ($4e$) | FermiNet | 64 | 208.13 ms (307.5 w/s) | 945.33 ms (67.7 w/s) | 4.54$\times$ | 13.55 s | 16.00 s |
| **Be** ($4e$) | FermiNet | 256 | 362.94 ms (705.4 w/s) | 1,916.04 ms (133.6 w/s) | **5.28$\times$** | 8.39 s | 10.79 s |
| **C** ($6e$) | FermiNet | 64 | 209.95 ms (304.8 w/s) | 989.02 ms (64.7 w/s) | 4.71$\times$ | 10.03 s | 10.21 s |
| **C** ($6e$) | FermiNet | 256 | 776.58 ms (329.6 w/s) | 2,740.52 ms (93.4 w/s) | **3.53$\times$** | 10.45 s | 14.23 s |
| **C** ($6e$) | Psiformer | 64 | 726.74 ms (88.1 w/s) | 2,298.65 ms (27.8 w/s) | 3.16$\times$ | 18.34 s | 18.02 s |
| **C** ($6e$) | Psiformer | 256 | 1,575.15 ms (162.5 w/s) | 6,604.59 ms (38.8 w/s) | **4.19$\times$** | 15.38 s | 18.97 s |
| **$\text{CH}_4$** ($10e$) | FermiNet | 64 | 473.50 ms (135.2 w/s) | 676.50 ms (94.6 w/s) | 1.43$\times$ | 10.88 s | 10.58 s |
| **$\text{CH}_4$** ($10e$) | FermiNet | 256 | 1,127.31 ms (227.1 w/s) | 1,671.62 ms (153.1 w/s) | 1.48$\times$ | 7.57 s | 10.48 s |
| **$\text{CH}_4$** ($10e$) | Psiformer | 64 | 728.10 ms (87.9 w/s) | 1,477.31 ms (43.3 w/s) | 2.03$\times$ | 11.22 s | 12.17 s |
| **$\text{CH}_4$** ($10e$) | Psiformer | 256 | 2,561.10 ms (100.0 w/s) | 4,967.27 ms (51.5 w/s) | **1.94$\times$** | 10.87 s | 14.35 s |
| **$\text{N}_2$** ($14e$) | FermiNet | 64 | 472.35 ms (135.5 w/s) | 860.46 ms (74.4 w/s) | 1.82$\times$ | 6.94 s | 6.99 s |
| **$\text{N}_2$** ($14e$) | FermiNet | 256 | 1,831.05 ms (139.8 w/s) | — | — | 6.90 s | — |
| **$\text{N}_2$** ($14e$) | Psiformer | 64 | 1,422.63 ms (45.0 w/s) | 2,254.30 ms (28.4 w/s) | 1.58$\times$ | 13.05 s | 14.89 s |

### 2.5 `float32` vs `float64` Precision Comparison (`B = 256`)

| System | Network | Stage | `float32` (ms / w/s) | `float64` (ms / w/s) | `f64 / f32` Cost |
|---|---|---|---|---|---:|
| **Be** ($4e$) | FermiNet | `forward_sign_logpsi` | 8.95 ms (28,606 w/s) | 20.79 ms (12,312 w/s) | 2.32$\times$ |
| **Be** ($4e$) | FermiNet | `local_energy_folx` | 67.10 ms (3,815 w/s) | 212.48 ms (1,205 w/s) | 3.17$\times$ |
| **Be** ($4e$) | FermiNet | `train_step_adam_folx` | 206.79 ms (1,238 w/s) | 362.94 ms (705 w/s) | 1.76$\times$ |
| **Be** ($4e$) | Psiformer | `forward_sign_logpsi` (`B=64/256`) | 11.10 / 23.71 ms | 18.86 ms (`B=64`) | 1.70$\times$ |
| **Be** ($4e$) | Psiformer | `local_energy_folx` (`B=64/256`) | 87.51 / 509.43 ms | 134.92 ms (`B=64`) | 1.54$\times$ |
| **C** ($6e$) | FermiNet | `local_energy_folx` | 161.13 ms (1,589 w/s) | 463.65 ms (552 w/s) | 2.88$\times$ |
| **C** ($6e$) | FermiNet | `train_step_adam_folx` | 337.85 ms (758 w/s) | 776.58 ms (330 w/s) | 2.30$\times$ |
| **C** ($6e$) | Psiformer | `local_energy_folx` | 571.73 ms (448 w/s) | 751.70 ms (341 w/s) | 1.31$\times$ |
| **C** ($6e$) | Psiformer | `train_step_adam_folx` | 1,301.74 ms (197 w/s) | 1,575.15 ms (163 w/s) | 1.21$\times$ |
| **$\text{CH}_4$** ($10e$) | FermiNet | `local_energy_folx` | 572.48 ms (447 w/s) | 564.90 ms (453 w/s) | 0.99$\times$ (BW-bound) |
| **$\text{CH}_4$** ($10e$) | Psiformer | `local_energy_folx` | 1,319.07 ms (194 w/s) | 1,518.85 ms (169 w/s) | 1.15$\times$ |
| **$\text{CH}_4$** ($10e$) | Psiformer | `train_step_adam_folx` | 2,144.45 ms (119 w/s) | 2,561.10 ms (100 w/s) | 1.19$\times$ |

> **Key Takeaway**: For small atoms (`Be`, `C` FermiNet) whose tensors fit in L2/L3 cache, `float64` costs ~2–3$\times$ over `float32` (matching AVX-512 8-lane `f64` vs 16-lane `f32` SIMD width). By $N_e = 10$ ($\text{CH}_4$), JAX XLA CPU becomes **memory-bandwidth and XLA buffer-copy bound**, shrinking the `f64 / f32` gap to only **1.00$\times$–1.19$\times$**!

### 2.6 CPU Core, NUMA & SMT Scaling (`taskset` Affinity Sweep on C $6e$, FermiNet, $B=256$, `float64`)

| OS CPU Affinity (`taskset -c`) | Hardware Domain | `forward_sign_logpsi` | Speedup vs 1c | `local_energy_folx` | Speedup vs 1c | Parallel Efficiency |
|---|---|---:|---:|---:|---:|---:|
| `0` (1 core) | Single physical core | 80.88 ms (3,165 w/s) | 1.00$\times$ | 2,149.45 ms (119.1 w/s) | 1.00$\times$ | 100.0% |
| `0-27` (28 cores) | 1 NUMA socket (physical) | 17.72 ms (14,444 w/s) | 4.56$\times$ | 196.21 ms (1,304.7 w/s) | 10.95$\times$ | 39.1% |
| `0-55` (56 cores) | 2 NUMA sockets (physical) | 18.82 ms (13,603 w/s) | 4.30$\times$ | **179.44 ms (1,426.7 w/s)** | **11.98$\times$** | 21.4% |
| `0-111` (112 threads) | 2 sockets + SMT (JAX default) | 14.80 ms (17,293 w/s) | 5.46$\times$ | **273.06 ms (937.5 w/s)** | **7.87$\times$** (regresses!) | 7.0% |

---

## 3. Bottleneck Breakdown & C++ Acceleration Opportunities

1. **Kinetic Energy Laplacian Dominates Training (`50%–70%` of Adam Step, `15x–42x` Forward Cost)**:
   - Even with `folx.forward_laplacian`, `local_energy_folx / forward` is **15.4$\times$** on $\text{CH}_4$ FermiNet ($564.9 / 36.7\text{ ms}$) and **42.2$\times$** on $\text{N}_2$ Psiformer ($4017.8 / 95.2\text{ ms}$), while `default` JVP is another **5.0$\times$–7.2$\times$** slower still!
   - **C++ Fix**: `ferminet_core`'s stacked `[(D+2)*T, C_in] x [C_in, C_out]` single MKL `dgemm` `linear_jet` + 5-plane relative 2e stream (`D_rel = 3`) + $O(N_e)$ local 5-plane envelope jet eliminates Python/XLA per-op dispatch and intermediate heap allocations.
2. **SPRING Per-Walker Jacobian Materialization (`vmap(grad)`) Hits a CPU Memory Wall**:
   - In `He` ($B=256$, FermiNet): standalone `opt_only_adam` (`local_energy + 1 batched VJP`) takes **48.00 ms**, whereas `opt_only_spring` takes **1,750.83 ms** (**36.5$\times$ slower**)! Even on $\text{CH}_4$ Psiformer ($B=256$), SPRING adds **+2,406 ms** on top of Adam (`4,967 ms` vs `2,561 ms`). The likely cause, **not profiled**, is that `jax.vmap(jax.grad)` materializes batched reverse-mode activations for all 256 walkers at once (`256 * 1.67M * 4B` plus the tape is larger than L3).
   - **C++ Fix**: Each OpenMP thread evaluates walker $b$'s backward pass sequentially inside its L2-hot thread-local bump `Arena`, writing directly into row $b$ of contiguous `O_raw`, followed by one MKL Gram `dgemm` + Cholesky solve (`91.5 ms` in `test_opt`).
3. **Poor XLA Intra-Op Multi-Socket Scaling & SMT Regression**:
   - Adding Socket 1 (`28 -> 56` cores) yields only **1.09$\times$** speedup (`196.21 -> 179.44 ms`) because XLA shards individual Eigen tensor ops across NUMA node boundaries (`distance = 21`), and enabling all 112 SMT threads **slows `local_energy` down by 1.52$\times$** (`179.44 -> 273.06 ms`).
   - **C++ Fix**: Outer walker-level OpenMP parallelism (`parallel_for_walkers` + `MKL_SEQUENTIAL` inside each walker) has **zero cross-walker communication** during MCMC, Local Energy, and VJP!
4. **Nonlocal ECP Padding & Small-$N_e$ Gather/Scatter Overhead**:
   - On `C_ccecp` ($N_e = 4$, $B = 256$), `SingleElectronRatioFn` speeds up FermiNet nonlocal ECP by **1.74$\times$**, but **slows down** 4-layer Psiformer by **1.31$\times$** due to XLA `batch_while` gather/scatter copies when Layers 1–3 still run dense $N_e \times N_e$ attention.
   - **C++ Fix**: Zero-padding per-walker active-pair lists in `Arena` + $O(N_e^2)$ Sherman-Morrison determinant ratios.
5. **Two Upstream JAX Pitfalls Documented for C++ Parity**:
   - `networks.py:542` (`make_ferminet_features` with `rescale_inputs=True`): computes `ee * log_r_ee / r_ee` where `r_ee[i, i, 0] == 0`, producing `0/0 = NaN` on the diagonal when consumed by FermiNet's 2e stream (Psiformer discards `ee_features`, masking the bug). C++ must mask the $i = j$ diagonal cleanly (as done in `apply_single_electron`).
   - `envelopes.py:221` (`make_full_envelope()`): calls `curvature_tags_and_blocks.register_qmc` (`kfac_jax` `layer_tag`), which is unregistered in `folx` and triggers a slow dense-Hessian fallback warning in JAX. C++ `jet.hpp` differentiates the $3 \times 3$ covariance norm analytically with zero overhead.

---

## 4. Float64 Golden Reference Dataset (`tests/golden/data/`)

Generated deterministically via:
```bash
JAX_PLATFORMS=cpu /home/lyl/anaconda3/envs/ferminet-gpu/bin/python3 \
  /data2/lyl/VMC/ferminet_cpp/tests/golden/generate_goldens.py
```
with `jax_enable_x64 = True` (`float64` throughout). Self-check tolerances: 1e-10 (most checks hit 1e-13–1e-11), the SPRING KKT checks are relative, and the fp64-vs-fp32-Jacobian SpringOptimizer comparison is 1e-2. To ensure no indexing, transpose, or spin-channel bugs can hide behind symmetric `0`/`1` initializations, all golden network weights have deterministic `float64` perturbations breaking symmetries in `envelope` (`pi`, `sigma`), `jastrow` (`ee_par = 0.825 != ee_anti = 1.375`), biases, and `LayerNorm` (`scale`, `offset`), and cover both spin-balanced (`LiH`, $n_\alpha = 2, n_\beta = 2$) and spin-polarized (`BeH`, $n_\alpha = 3, n_\beta = 2$; `C` `ccECP`, $n_\alpha = 3, n_\beta = 1$) multi-atom 3D geometries.

### 4.1 Generated Golden Test Suites (Indexed in `manifest.json`)

| Suite Name (`<case>`) | System ($N_e$, `nspins`) | Coverage | Tensors | Binary Size | Max Internal Check Error |
|---|---|---|---:|---:|---:|
| `ferminet_iso_jastrow` | LiH ($4e$, `(2,2)`, $B=4$) | FermiNet (`((16,8),(16,8)), det=4`), `isotropic` env, `simple_ee` Jastrow, `full_det=True`, `bias_orbitals=True`: weights, `orbitals`, `sign`, `log_psi`, `grad_r`, `lap_r`, `grad_params` | 43 | 130,896 B | `1.14e-13` (Hessian vs `folx`) |
| `ferminet_full_env_jastrow` | BeH ($5e$, `(3,2)`, $B=4$) | FermiNet, `full` $3\times 3$ anisotropic env, `simple_ee` Jastrow, `use_last_layer=True`: weights, `orbitals`, `sign`, `log_psi`, `grad_r`, `lap_r`, `grad_params` | 43 | 286,832 B | `5.68e-13` (Hessian vs `folx`) |
| `ferminet_block_det` | BeH ($5e$, `(3,2)`, $B=4$) | FermiNet, `full_det=False` (spin-block $3\times 3$ $\alpha$ & $2\times 2$ $\beta$ determinants), `separate_spin_channels=True`: weights, `orbitals_0/1`, `sign`, `log_psi`, `grad_r`, `lap_r`, `grad_params` | 44 | 117,744 B | `9.66e-13` (Hessian vs `folx`) |
| `psiformer_ln_jastrow` | BeH ($5e$, `(3,2)`, $B=4$) | Psiformer (`L=2, H=2, d=8, MLP=(16,), det=4`), `use_layer_norm=True`, `rescale_inputs=True`, `isotropic` env, `simple_ee` Jastrow: weights, `orbitals`, `sign`, `log_psi`, `grad_r`, `lap_r`, `grad_params` | 77 | 240,240 B | `3.80e-13` (Hessian vs `folx`) |
| `psiformer_noln_full_env` | LiH ($4e$, `(2,2)`, $B=4$) | Psiformer, `use_layer_norm=False`, `full` $3\times 3$ env, `simple_ee` Jastrow, `bias_orbitals=True`: weights, `orbitals`, `sign`, `log_psi`, `grad_r`, `lap_r`, `grad_params` | 65 | 253,200 B | `1.76e-13` (Hessian vs `folx`) |
| `local_energy_all_electron` | LiH ($B=8$) & BeH ($B=4$) | FermiNet & Psiformer exact $T$, $V_{ee}$, $V_{eI}$, $V_{II}$, $E_L$, mean/median TV clipping (`scale=5.0, 1.5`), and custom-JVP VMC parameter gradient $\nabla_\theta \mathcal{L}$ | 32 | 158,384 B | `9.10e-12` (`default` vs `folx` & VJP) |
| `local_energy_ccecp_carbon` | C (`ccECP`, $4e$ `(3,1)`, $B=4$) | Exact PySCF `ccECP` Gaussian spec, `icosahedron-12` nodes/weights, exact per-(walker, electron) $\mathrm{SO}(3)$ rotation matrices, $T$, $V_{ee}$, $V_{\text{loc}}+V_{eI}$, $V_{\text{nl}}$, $E_L$ | 28 | 34,152 B | `1.53e-13` (dense vs `fast_se`) |
| `single_electron_ratios` | BeH ($5e$, `(3,2)`, $B=2$) | FermiNet (`full` env) & Psiformer (`LN`) single-electron `(sign_ratio, delta_log_psi)` across all 5 electrons $\times$ 4 candidate moves, plus explicit $5\times 5$ Sherman-Morrison ratio & $A'^{-1}$ update | 15 | 3,280 B | `2.56e-13` (incremental vs full) |
| `spring_step_update` | LiH ($4e$, `(2,2)`, $B=8$) | 2 consecutive steps (`0 -> 1 -> 2`) of (A) pure `float64` Vanilla SPRING, (B) pure `float64` P-SPRING (`diag_fisher_ema`, SMW gauge lock, `max(FS, D)` trust region), and (C) `SpringOptimizer` | 48 | 605,008 B | KKT **relative** residual `<= 9.5e-13` (absolute up to `3.3e-9`); fp64 mirror vs JAX `SpringOptimizer` (fp32 Jacobian) differs by `2.54e-3` by design, so use (A)/(B) for `< 1e-10` parity, not (C) |

### 4.2 Zero-Dependency C++ File Format (`.bin` + `.idx` + `.json`)

Each golden suite `<case>` provides three synchronized files in `/data2/lyl/VMC/ferminet_cpp/tests/golden/data/`:
1. `<case>.bin`: Raw contiguous little-endian IEEE-754 `double` (`<f8`) array containing all tensors back-to-back.
2. `<case>.idx`: Plain-ASCII index with one line per tensor:
   ```text
   <tensor_name> <offset_in_doubles> <count_in_doubles> <ndim> [dim0 dim1 ...]
   ```
3. `<case>.json`: Full JSON metadata (`config`, `param_layout` in exact `ParamFlattener` leaf order, `checks`, tensor shapes/offsets/norms, and inline `values` for small tensors).

Minimal zero-dependency C++17 loader for `<case>.bin` + `<case>.idx`:
```cpp
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct GoldenTensor {
  std::size_t offset = 0, count = 0;
  std::vector<std::size_t> shape;
  const double* data = nullptr;
};

struct GoldenSuite {
  std::vector<double> blob;
  std::unordered_map<std::string, GoldenTensor> tensors;

  static GoldenSuite load(const std::string& base_path) {
    GoldenSuite s;
    std::ifstream bin(base_path + ".bin", std::ios::binary | std::ios::ate);
    std::size_t nbytes = static_cast<std::size_t>(bin.tellg());
    bin.seekg(0);
    s.blob.resize(nbytes / sizeof(double));
    bin.read(reinterpret_cast<char*>(s.blob.data()), static_cast<std::streamsize>(nbytes));

    std::ifstream idx(base_path + ".idx");
    std::string line;
    while (std::getline(idx, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string name;
      GoldenTensor t;
      std::size_t ndim = 0;
      iss >> name >> t.offset >> t.count >> ndim;
      t.shape.resize(ndim);
      for (std::size_t i = 0; i < ndim; ++i) iss >> t.shape[i];
      t.data = s.blob.data() + t.offset;
      s.tensors.emplace(std::move(name), std::move(t));
    }
    return s;
  }
};
```
