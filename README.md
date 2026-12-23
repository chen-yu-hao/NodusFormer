# NodusFormer (ferminet_cpp) — High-Performance C++17 & CUDA NN-VMC Engine

**NodusFormer** (`ferminet_cpp`) is a native C++17 (AVX-512 + Intel MKL + OpenMP) and CUDA (`sm_89` / `cuBLAS` / `cuSOLVER` / Warp-Slater) neural-network Variational Monte Carlo engine implementing **NodusFormer** (sub-quartic $O(N^3)$ architecture), **FermiNet**, and **Psiformer** wavefunctions with **zero JIT startup overhead**:

- **Machine-Precision Parity**: `0` nodal-sign mismatches across all 28 (`FP64` + `FP32`) production benchmarks (`664k–1.72M` params, `He` through `C2H4` $16e$); `FP64` relative `E_L` agreement of `2.1e-15 – 1.5e-11`, and **`FP64`-promoted Warp-Slater** in `FP32` mode (`9× – 600×` closer to exact `FP64` than JAX `FP32` near multi-electron nodal surfaces).
- **CUDA GPU Speedups & 24 GB VRAM Resilience**: **`1.24× – 2.53×`** faster steady-state `P-SPRING` training than JAX CUDA (`B = 1024, 4096`), **`10× – 153×`** higher walker throughput than dual-socket `56`-core Xeon CPUs (`101.9×` on `C` Psiformer `P-SPRING`), **`2.18× – 7.42×`** faster end-to-end wall-clock time-to-convergence, and **zero-OOM `B = 4096` execution** on `N2` ($14e$) & `C2H4` ($16e$, `1.72M` params) inside `24 GB` VRAM where JAX `folx`/SPRING crashes with `RESOURCE_EXHAUSTED`.
- **Multi-Core CPU Speedups**: **`1.7× – 4.1×`** faster Forward-Laplacian `E_L` than JAX `folx` (**`6.3× – 15.2×`** vs nested JVP) and **`2.0× – 3.9×`** faster wall-clock VMC convergence across `28`–`56` AVX-512 cores.

---

## Key Capabilities

- **LapNet (C++ CPU FP64 and native CUDA FP32/FP64)** uses the two-stream molecular [JAQMC LapNet](https://github.com/bytedance/jaqmc/tree/55bcc03c47969297fd69761350883c1814dc1d82/src/jaqmc/wavefunction/backbone/lapnet), sparse Q/K attention derivatives, and full spin-projected orbital matrices. Select it with `--network=lapnet --device=cpu` or construct `ferminet_cpp.LapNetWavefunction(system)`. For native GPU training select `--network=lapnet --device=cuda --precision=fp32` or `fp64`. Both trainers support KFAC and EK-SPRING. The Python GPU constructors `GpuLapNetF32(cpu_wf)` and `GpuLapNetF64(cpu_wf)` preserve the CPU parameter layout. The reference parity test is `ctest -R test_lapnet_jaqmc`.
- **Wavefunctions (`ferminet_net`, `ferminet_cuda_net`, `python/nodusformer`)**: **`NodusFormer`** (5-plane 1e-sparse Loop Transformer + 8-plane pair-sparse smooth RBF & bounded short-range neural pair Jastrow + factored pair-biased attention + $O(N^3)$ low-rank backflow determinant, see [`docs/nodusformer.md`](docs/nodusformer.md)), `FermiNet` (full/block determinants, SchNet $e$-$e$ & $e$-$I$ convolutions, separate spin channels), and `Psiformer` (self-attention + LayerNorm + GeLU/tanh MLP), isotropic/diagonal/full/STO/PBC-multiwave envelopes, `simple_ee` Jastrow, complex wavefunctions ($\ln|\Psi| + i\varphi$), and CPU/GPU $C_3 / D_{6h}$ / mirror / inversion hard point-group symmetry projection (`ST-VMC`).
- **Forward-Laplacian AD & VJP (`ferminet_core`, `ferminet_cuda_core`)**: Stacked `(3N_e + 2)` Forward-Laplacian `Jet` (plus `5`-plane relative $e$-$e$ stream propagation), CUDA Warp-Slater (`__shfl_sync` for $N \le 32$ with `FP64` internal LU/trace promotion) + cuSOLVER fallback, analytical reverse-mode parameter VJP, and auto-chunked persistent `256 MiB` `DeviceArena`.
- **Hamiltonians, Relativistic Physics, FDE & Native SCF (`ferminet_ham`, `ferminet_cuda_ham`, `python/nodusformer_fde`, `python/nodusformer_relativistic`)**: All-electron OBC Coulomb, 3D periodic Ewald summation, native CPU/CUDA **Frozen Density Embedding (`FDE`)** with zero-JAX PySCF GGA/Pipek-Mezey front-end (`nodusformer_fde`), nonlocal pseudopotentials (`ccECP` & `bfd` tables + 10-element built-in `Gen-PH`/`GenECP` registry `C, N, O, F, Si, P, S, Cl, Fe, Cu` + dedicated hypervalent `SF6` presets `gen_ph_sf6`/`gen_ph_sf6_pure`, randomized spherical quadrature with fast single-electron updates), Pseudo-Hamiltonians, **all-electron scalar ZORA & Scaled ZORA** (`nuclear`, Molière `screened`, 92-element Salvat 3-Yukawa `atomic` $L_8$-MAPA & `atomic_sapa`), **two-component ZORA + Spin-Orbit (`zora_so` + Boettger SNSO)**, **two-component relativistic `SO-ECP` (`AREP + SOREP`)**, **explicit 2e Breit–Pauli `SSO + SOO` (`bp_so_2e`)**, and built-in STO-3G RHF/ROHF/GHF + arbitrary PySCF `AOBasis` solver (`ScfWavefunction`, `GpuScfTarget<T>`, `nodusformer_relativistic`).
- **Two-Component Spinor Networks & Symmetry Projectors (`ferminet_net`, `ferminet_cuda_net`)**: `SpinorPsiformer` & `SpinorFermiNet` (`discrete` & `continuous` spin, `simple_ee` & $SO(3)\times SU(2)$-invariant `spatial_ee` Jastrow, `(r/(r+\rho))^s` nuclear singularity, hyperboloid $s_{1/2}$ + Padé–Thomson $p_{1/2}$ cusps, `zora_features`), cyclic $C_K$ $M_J$ projection, chiral `T`/`O`/`D4_A2` $J$-projection, spatial parity projection, $2^N$ spin-marginalized & $2\times 2$ Woodbury GPU MCMC, and complex Wirtinger `KFAC` + `P-SPRING`.
- **Samplers, Symmetry & Excited-State Objectives (`ferminet_vmc`, `ferminet_cuda_ham`, `ferminet_cuda_train`)**: Legacy & modern RWMH, multiscale RWMH, UNR-MALA (Barker / TULA / Fokker-Planck `metric_drift`), persistent-momentum **UNR-GHMC**, MTM single-electron sweeps, hybrid kernels, adaptive SMC, VMC energy loss (mean/median TV clipping), **ST-VMC** Hermitian conjugacy-class & random $SO(3)$ symmetry penalties, auto-built `C2v`/`D2h`/`D_inf_h`/`C3v`/`Cs` point-group symmetry constraints, $\langle \hat{S}^2 \rangle$ spin-contamination penalty & observable, WQMC, VRAM-resident multi-state **NES-VMC** & `vmc_overlap`, two-stage GPU GTO/CASCI/Frozen-NN **`BasisAnchor`** & Stiefel **`MaxMinAnchor`** excited-state VMC, and Stage-3 `fp32 -> fp64` post-convergence promotion diagnostics.
- **Optimizers & Checkpointing (`ferminet_opt`, `ferminet_cuda_opt`)**: `Adam`, `LAMB`, native block-Kronecker `KFAC` (`FP64`-damped Cholesky inverse), `P-SPRING` (dense cuBLAS/MKL Gram, memory-bounded streaming/column-sharded `step_column_sharded` for $>12\text{ GiB}$ Jacobians, Nyström + RNC), CPU/GPU **`RES`** (`RNC-EKFAC-SPRING`: centered Kronecker-marginal `CK-EKFAC`, tunable cross-layer rank `r`, geodesic BF16/FP64 streaming Fisher ring `H`, and polarized 2nd-order RNC geodesic `K = 2`, see [`docs/res.md`](docs/res.md)), **`K-SPRING`**, **`EK-SPRING v2`**, CSV telemetry, and **bidirectional CPU ↔ GPU `.npz` checkpoint interchangeability**.
- **Interfaces**: Standalone `ferminet_cli` (`--device=cpu|cuda --precision=fp32|tf32|fp64`), C++17 `Trainer` / `GpuTrainer`, and GIL-releasing `pybind11` module `ferminet_cpp`.

---

## Repository Architecture

```text
NodusFormer/
├── CMakeLists.txt              # Root CMake (CPU AVX-512/MKL/OpenBLAS + optional CUDA via CUDAToolkit)
├── cmake/                      # Modular CPU & CUDA target definitions + pybind11 bindings
├── include/ferminet/           # Public C++17 & CUDA headers (core, net, ham, vmc, opt, train, cuda)
├── src/                        # CPU & CUDA (.cu) implementations, ferminet_cli, pybind11 module
├── tests/                      # 14 CPU/Python + 21–22 CUDA CTest suites + Python/PySCF/JAX suites & golden harnesses
│   ├── golden/                 # generate_goldens.py, generate_nodusformer_goldens.py, h2h_{,gpu_}bench.py, data/
│   └── python/                 # PySCF FDE, Relativistic SCF/SO-ECP, and cross-module integration pytest suites
├── python/
│   ├── nodusformer/            # Standalone JAX + folx reference implementation & float64 unit tests
│   ├── nodusformer_fde/        # Zero-JAX NumPy + PySCF Frozen Density Embedding front-end & runner
│   └── nodusformer_relativistic/ # Zero-JAX PySCF relativistic SCF / SO-ECP / 2c-GHF bridge
└── docs/                       # Subsystem specs, nodusformer.md, relativistic.md, CPU & GPU benchmark reports
```

| Target | Backend | Description |
|---|---|---|
| `ferminet_{core,net,ham,vmc,opt,train}` | CPU (C++17) | Aligned `Tensor`/`Arena`, MKL/BLAS Forward-Laplacian `Jet` & VJP, networks, Hamiltonians, samplers, optimizers, `Trainer` |
| `ferminet_cuda_{core,net,ham,opt,train}` | CUDA (`fp32/tf32/fp64`) | `CudaContext`/`DeviceArena`, Warp-Slater, GPU `NodusFormer`/`FermiNet`/`Psiformer`, GPU `E_L`/`ccECP`/`SCF`/`Sampler`, VRAM optimizers, `GpuTrainer` |
| `ferminet_cli` | CPU & CUDA | Unified CLI executable for VMC training, checkpointing, and stage benchmarking |
| `ferminet_cpp` (`python/`) | Python (`pybind11`) | Unified Python module exposing both CPU and GPU wavefunctions, samplers, optimizers, and trainers |

---

## Build & Test

### 1. CUDA GPU + CPU Build (Recommended on NVIDIA GPUs)

```bash
# Configure & build with CUDA enabled (override -DCMAKE_CUDA_ARCHITECTURES=80/89/90 for A100/RTX 4090/H100)
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release \
  -DFERMINET_ENABLE_CUDA=ON
cmake --build build_cuda -j$(nproc)

# Run all CTest suites (14 CPU/Python + 21–22 CUDA suites = 35–36 total)
ctest --test-dir build_cuda --output-on-failure
```

### 2. Pure CPU Build (AVX-512 + OpenMP + Intel MKL / OpenBLAS)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
# Run all 14 CPU/Python CTest suites
ctest --test-dir build --output-on-failure
```

---

## Run one walker with the native NodusFormer

Build the `ferminet_cpp_py` target for your Python interpreter, then run this from the repository root.

```bash
python python/example_native.py
```

The public `nodusformer` factories use CUDA FP32 when the extension sees a GPU and C++ FP64 otherwise. The example prints the backend and the lithium walker's local energy. The JAX and folx reference factories are available in `nodusformer.jax_reference`. [Python API](docs/nodusformer.md#python-local-energy)

## CLI Usage (`ferminet_cli`)

```bash
# 1. GPU VMC training: Lithium with built-in GPU STO-3G ROHF pretrain + P-SPRING (reaches -7.4778 Ha in ~14.5 s!)
./build_cuda/ferminet_cli --preset=li --device=cuda --precision=fp32 \
  --config.batch_size=1024 --config.pretrain.iterations=400 \
  --config.optim.optimizer=spring --steps=650

# 2. GPU Carbon valence VMC with nonlocal ccECP pseudopotential
./build_cuda/ferminet_cli --preset=c_ccecp --device=cuda --precision=fp32 \
  --config.batch_size=1024 --config.optim.optimizer=spring --steps=750

# 3. GPU stage-by-stage throughput benchmark (fp32 IEEE FMA, pedantic_fp32, tf32 Tensor Core, or fp64)
./build_cuda/ferminet_cli --preset=ch4 --device=cuda --precision=fp32 --config.batch_size=4096 --benchmark
./build_cuda/ferminet_cli --preset=ch4 --device=cuda --precision=tf32 --config.batch_size=4096 --benchmark

# 4. Multi-core CPU training with NUMA physical-core pinning
taskset -c 0-27 env OMP_NUM_THREADS=28 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
  ./build/ferminet_cli --preset=he --device=cpu --config.batch_size=512 --config.optim.optimizer=kfac --steps=300
```

---

## Python API Quickstart (`ferminet_cpp`)

```python
import sys
sys.path.insert(0, "build_cuda/python")  # or "build/python" for CPU-only builds
import numpy as np
import ferminet_cpp as fc

print("CUDA support:", fc.has_cuda_support())

# 1. High-level GPU Trainer (VRAM-resident STO-3G HF pretrain + burn-in + P-SPRING / KFAC / Adam)
cfg = fc.FermiNetConfig.preset("be")
cfg.set("batch_size", 1024)
cfg.set("pretrain.iterations", 300)
cfg.set("mcmc.burn_in", 200)
cfg.set("mcmc.move_width", 0.25)
cfg.set("optim.optimizer", "spring")
cfg.set("optim.lr.rate", 0.05)

gpu_trainer = fc.GpuTrainer(cfg, precision="fp32", device_id=0, seed=42, verbose=True, write_outputs=False)
gpu_trainer.initialize()
gpu_trainer.pretrain(300)
gpu_trainer.burn_in(200)
hist = gpu_trainer.run(550)
print("Be ground-state E (last 100 steps):", hist["energy"][-100:].mean(), "Ha")

# 2. Direct GPU Wavefunction & Forward-Laplacian Local Energy (F32 or F64)
ctx = fc.CudaContext(device_id=0, arena_mb=256, precision="fp32")
mol = fc.SystemSpec([fc.Atom("C", 6, [0.0, 0.0, 0.0])], [4, 2])
wf_gpu = fc.GpuFermiNetF32(ctx, mol, hidden_dims=[(256, 32)] * 4, determinants=16, jastrow="simple_ee")
ham_gpu = fc.GpuLocalEnergyF32(mol)

pos = np.random.randn(1024, mol.coord_dim()).astype(np.float32)
sign, log_psi = wf_gpu.log_psi(pos)
e_local = ham_gpu.local_energy(wf_gpu, pos)

# 3. CPU Trainer / Wavefunction API (identical FermiNetConfig & .npz checkpoints)
cpu_trainer = fc.Trainer(cfg, seed=42, verbose=False, write_outputs=False)
```

---

## Headline 3-Way Verification & Speedup Summary

Complete methodology, `FP64`/`FP32` parity across all 14 `(system, arch)` combinations, `B = 256, 1024, 4096` kernel & optimizer tables, and convergence traces are documented in [`docs/gpu_benchmark_report.md`](docs/gpu_benchmark_report.md) (RTX 4090 GPU) and [`docs/benchmark_report.md`](docs/benchmark_report.md) (`56`-core Xeon CPU).

### 1. Production Throughput (`56c` Xeon CPU vs JAX `0.9.2` RTX 4090 vs NodusFormer RTX 4090)

| Workload (`664k–1.72M` params) | `56c` Xeon CPU (C++ `fp64`) | JAX + `folx` RTX 4090 [XLA JIT] | **NodusFormer RTX 4090 (`0 s` JIT)** | **Result / Speedup** |
|---|---:|---:|---:|---|
| **`FP64` & `FP32` Parity (`He..C2H4`, `14 × 2` suites)** | `rel \|ΔE_L\| ≤ 5e-12` | Reference | **`0 / 256` sign diff** (`2.1e-15 – 1.5e-11` `FP64`) | **`FP32` `E_L` up to `600×` closer to `FP64`** than JAX `FP32` |
| **Psiformer `N2` ($14e$) & `C2H4` ($16e$) `FP64` `E_L` (`B=256`)** | `756.5 ms` (`N2`) | **Triton Crash** (`131 KB > 101 KB` shmem) | **`550.8 ms` (`N2`) / `706.2 ms` (`C2H4`)** | **Runs cleanly where JAX Triton fails** |
| **FermiNet `He` ($2e$) `P-SPRING` Step (`B=4096`, `FP32`)** | `756 w/s` *(28c)* | `2684.7 ms` [+ `34.2 s` JIT] | **`1061.0 ms`** (`3,860 w/s`) | **`2.53×` vs JAX GPU**, **`5.1×` vs CPU** |
| **FermiNet `CH4` ($10e$) `P-SPRING` Step (`B=1024`, `FP32`)** | `99 w/s` (`2587 ms @ B=256`) | `259.0 ms` [+ `69.1 s` JIT] | **`208.2 ms`** (`4,920 w/s`) | **`1.24×` vs JAX GPU**, **`49.7×` vs `56c` CPU** |
| **FermiNet `CH4` ($10e$) `P-SPRING` Step (`B=4096`, `FP32`)** | `99 w/s` | `3150.2 ms` [+ `70.9 s` JIT] | **`1483.9 ms`** (`2,760 w/s`) | **`2.12×` vs JAX GPU**, **`27.9×` vs `56c` CPU** |
| **Psiformer `C` ($6e$, `1.63M`) `P-SPRING` (`B=256`, `FP32`)** | `5870.2 ms` (`44 w/s`) | `102.7 ms` [+ `136.2 s` JIT] | **`57.6 ms`** (`4,443 w/s`) | **`1.78×` vs JAX GPU**, **`101.9×` vs `56c` CPU** |
| **Psiformer `C` ($6e$, `1.63M`) `P-SPRING` (`B=1024`, `FP32`)** | `44 w/s` | `678.1 ms` [+ `150.6 s` JIT] | **`295.5 ms`** (`3,465 w/s`) | **`2.29×` vs JAX GPU**, **`79.5×` vs `56c` CPU** |
| **Psiformer `CH4` ($10e$) `P-SPRING` (`B=1024`, `FP32`)** | — | `626.5 ms` [+ `210.3 s` JIT] | **`408.1 ms`** (`2,509 w/s`) | **`1.54×` vs JAX GPU** (+ `210 s` JIT saved) |
| **Psiformer `N2` ($14e$) & `C2H4` ($16e$) `P-SPRING` (`B=1024`)** | — | `757.1 ms` / `832.2 ms` [+ `227 s` JIT] | **`544.4 ms` / `642.9 ms`** | **`1.39×` / `1.29×` vs JAX GPU** |
| **Large-Batch `C2H4` ($16e$, `1.72M`) `B=4096` (`24 GB` VRAM)** | — | **OOM** (`folx` `E_L`, `Adam`, `P-SPRING`) | **`1.19 s` `E_L` / `2.09 s` `KFAC` / `8.88 s` `SPRING`** | **100% Zero-OOM in `24 GB` VRAM** |

### 2. End-to-End GPU Energy Convergence vs Wall-Clock Time (`RTX 4090`, `B = 1024`)

| System (Exact $E_0$) | Setup (`FP32` unless noted) | JAX CUDA Wall Time ($\langle E\rangle$) | **NodusFormer CUDA Wall Time ($\langle E\rangle$)** | **Wall-Clock Speedup** |
|---|---|---:|---:|---:|
| **`He` ($2e$, `-2.903724 Ha`)** | `Native KFAC` (`450` steps) | `40.86 s` (`-2.90266 Ha`) | **`5.51 s` (`-2.90313 Ha`)** | **`7.42×`** (`2.91×` steady) |
| **`He` ($2e$, `-2.903724 Ha`)** | `P-SPRING` (`450` steps) | `38.59 s` (`-2.90373 Ha`) | **`7.24 s` (`-2.90378 Ha`, `-0.05 mHa`)** | **`5.33×`** (`2.33×` steady) |
| **`Li` ($3e$, `-7.478060 Ha`)** | `400` STO-3G HF + `650` `P-SPRING` | `71.62 s` (`-7.47779 Ha`) | **`14.50 s` (`-7.47782 Ha`, `+0.24 mHa`)** | **`4.94×`** (`10.3×` faster pretrain) |
| **`Be` ($4e$, `-14.66736 Ha`)** | `300` STO-3G HF + `550` `P-SPRING` | `55.59 s` (`-14.66604 Ha`) | **`12.23 s` (`-14.66680 Ha`, `+0.56 mHa`)** | **`4.55×`** |
| **`C_ccecp` ($4e$, `-5.41751 Ha`)** | `750` `P-SPRING` (icosahedron-12 ECP) | `76.16 s` (`-5.41202 Ha`) | **`18.94 s` (`-5.41413 Ha`)** | **`4.02×`** (`1.60×` steady) |
| **`CH4` ($10e$, `-40.5140 Ha`)** | `300` STO-3G HF + `350` `P-SPRING`¹ | `69.40 s` (`-40.3160 Ha`) | **`31.81 s` (`-39.9904 Ha`)** | **`2.18×`** *(fixed-step wall)* |

*(¹ Fixed `300` pretrain + `350` VMC step wall-clock comparison including XLA JIT compilation; at `350` steps on `10e` `CH4`, the two independent stochastic trajectories have not yet reached identical energy accuracy — see [`docs/gpu_benchmark_report.md`](docs/gpu_benchmark_report.md) §4 for steady-state step times and error bars.)*

### 3. Relativistic & Two-Component Spinor GPU Speedups (`NVIDIA H200` vs `28c` Xeon CPU)

| Relativistic Workload (`1.66M–1.91M` params, `0 s` JIT) | `28c` Xeon CPU (`w/s`) | **H200 `FP64` (`w/s`)** | **H200 `FP32` (`w/s`)** | **H200 Speedup vs `28c` CPU** |
|---|---:|---:|---:|---:|
| **`Ne` Scalar ZORA + Scaled ZORA `P-SPRING` (`ne_zora`, $10e$)** | `207` (`E_L`: `1,075`) | **`2,221`** (`E_L`: **`8,285`**) | **`2,089`** (`E_L`: **`10,728`**) | **`10.7×` step / `26.6×` `log_psi` / `10.0×` `E_L`** |
| **`B` 2c `ZORA+SOC` ($2^5$ Spin-Marginalized `P-SPRING`, $5e$)** | `67` (`VJP`: `555`) | **`285`** (`VJP`: **`2,581`**) | **`249`** (`VJP`: **`4,633`**) | **`4.3×` step / `28.1×` `log_psi` / `8.3×` `VJP`** |
| **`Ne` 2c `ZORA+SOC` (Woodbury Spin-MCMC + `P-SPRING`, $10e$)** | `66` (`E_L`: `451`) | **`639`** (`E_L`: **`6,446`**) | **`418`** (`E_L`: **`7,460`**) | **`9.7×` step / `91.8×` `log_psi` / `16.5×` `E_L`** |
| **`Pb` 2c `SO-ECP` (`crenbl` 26-pt Lebedev + `P-SPRING`, $14e$ val)** | `14.7` (`E_L`: `24.5`) | **`237.9`** (`E_L`: **`368.4`**) | **`219.5`** (`E_L`: **`425.2`**) | **`16.2×` step / `59.7×` `log_psi` / `17.4×` `E_L`** |

---

## Documentation & Subsystem Specifications

- [`docs/nodusformer.md`](docs/nodusformer.md) — Sub-quartic $O(N^3)$ **NodusFormer** architecture, C++/CUDA/JAX parity verification, and single-RTX-4090 Fig. 2 benchmark results
- [`docs/relativistic.md`](docs/relativistic.md) — Scalar ZORA, Scaled ZORA, 2c `zora_so`, `SO-ECP`, 2c spinor networks, symmetry projectors, `bp_so_2e`, and CUDA GPU acceleration
- [`docs/gpu_benchmark_report.md`](docs/gpu_benchmark_report.md) — RTX 4090 CUDA verification, `FP64`/`FP32` parity, 3-way throughput (`B = 256, 1024, 4096`), and GPU convergence report
- [`docs/benchmark_report.md`](docs/benchmark_report.md) — `28`-core & `56`-core Xeon CPU verification, `float64` parity, and CPU convergence report
- [`docs/jax_baseline.md`](docs/jax_baseline.md) — Reference JAX `0.9.2` + `folx` baseline profiling and bottleneck breakdown
- [`docs/toolchain_and_core.md`](docs/toolchain_and_core.md) — Core memory/`Arena`, RNG, BLAS/LAPACK, Forward-Laplacian `Jet` & VJP
- [`docs/spec_networks.md`](docs/spec_networks.md) — `FermiNet`, `Psiformer`, envelopes, Jastrow, symmetry, and complex $\Psi$
- [`docs/spec_hamiltonian.md`](docs/spec_hamiltonian.md) — OBC/PBC potentials, `ccECP`/`bfd`/`GenECP`, Pseudo-Hamiltonians, STO-3G HF
- [`docs/spec_vmc_samplers.md`](docs/spec_vmc_samplers.md) — MCMC/MALA/MTM/SMC samplers, losses, multi-state & excited-state anchors
- [`docs/spec_opt_train.md`](docs/spec_opt_train.md) — Optimizers (`Adam`, `LAMB`, `KFAC`, `SPRING` family), config, and `.npz` checkpointing

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
