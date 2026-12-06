# Toolchain Discovery & `ferminet_core` Architecture

## 1. Hardware & System Toolchain Audit

### 1.1 CPU & NUMA Topology
- **OS**: Rocky Linux 9.2 (Blue Onyx), Linux `5.14.0-611.49.1.el9_7.x86_64`
- **CPU**: Dual-Socket **Intel(R) Xeon(R) Platinum 8176 @ 2.10 GHz** (Max Turbo **3.80 GHz**, Skylake-SP)
  - **Sockets**: 2 NUMA nodes (`node0`: CPUs `0-27, 56-83`; `node1`: CPUs `28-55, 84-111`; NUMA distance `10 / 21`)
  - **Physical Cores**: **56** (28 physical cores/socket)
  - **Hardware Threads**: **112** (2 SMT threads/core)
  - **Caches**: 32 KiB L1d/core (1.8 MiB total), 1 MiB L2/core (56 MiB total), 38.5 MiB L3/socket (77 MiB total)
  - **RAM**: ~385 GiB DDR4 across 2 NUMA nodes (~192 GiB/socket)
  - **SIMD ISA**: Full **AVX-512** (`avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512cd`), `fma` (dual 512-bit FMA units/core = 32 FP64 FLOPs/cycle/core), `avx2`, `bmi1`, `bmi2`
- **GPU**: None attached (`lspci` shows ASPEED BMC VGA only; no NVIDIA GPU hardware, though an NFS `nvcc` 11.8 binary exists at `/home/xdy/software/cuda-11.8/bin/nvcc`). All production compute targets the 56-core / 112-thread AVX-512 CPU engine.

### 1.2 Compilers, Build Tools & Libraries

| Component | Selected / Primary Path | Version / Notes | Fallback / Alternatives |
|---|---|---|---|
| **C++ Compiler** | `/opt/rh/gcc-toolset-12/root/usr/bin/g++` | **GCC 12.2.1** (auto-selected in `CMakeLists.txt`, C++17, `-O3 -march=native -fopenmp`) | `/usr/bin/g++` (**GCC 11.3.1**), `/opt/rh/gcc-toolset-12/.../libgomp.so` |
| **Build System** | `/usr/bin/cmake` + `/usr/bin/make` | **CMake 3.20.2** | `CMAKE_EXPORT_COMPILE_COMMANDS=ON` |
| **BLAS / LAPACK** | `/home/lyl/anaconda3/lib/libmkl_*.so` | **Intel oneMKL 2025.0.3** (`INTEL_MKL_VERSION = 20250300`, `libmkl_avx512.so.2` kernel dispatch) | System Netlib `/usr/lib64/libblas.so.3.9.0` + `liblapack.so.3.9.0` |
| **MKL Headers** | `/home/lyl/anaconda3/envs/pyscf/include` | `mkl.h`, `mkl_cblas.h`, `mkl_service.h` (also portable `extern "C"` CBLAS/LAPACK declarations when headers are absent) | `/home/lyl/anaconda3/envs/pyscf-new/include` |
| **OpenMP** | GCC `libgomp` (`OpenMP::OpenMP_CXX`) | Paired with `libmkl_gnu_thread.so` (`-DFERMINET_MKL_SEQUENTIAL=ON` also supported) — **zero `libgomp`/`libiomp5` runtime conflict** | Single-thread fallback if `-DFERMINET_ENABLE_OPENMP=OFF` |
| **pybind11** | `/home/lyl/anaconda3/pkgs/pybind11-global-2.13.6-pyh217bc35_3/include` | **pybind11 2.13.6** (also in `envs/skala-cpu/include` and `envs/pyscf-new/.../pybind11/include`) | Auto-discovered in `CMakeLists.txt` (`FERMINET_PYBIND11_INCLUDE_DIR`) |
| **Eigen3** | `/home/lyl/anaconda3/pkgs/eigen-3.4.0-h54a6638_2/include/eigen3` | **Eigen 3.4.0** (optional; `ferminet_core` has zero external header dependency) | `eigen-5.0.1` in conda `pkgs/` |

### 1.3 Critical Build & Threading Choices
1. **IEEE-Safe Fast Optimization**: `CMakeLists.txt` compiles Release builds with `-O3 -DNDEBUG -march=native -fopenmp -fno-math-errno -fno-trapping-math -funroll-loops` (deliberately avoiding `-ffinite-math-only` / `-ffast-math` so `slogdet` nodal `log(0) = -inf`, `logsumexp`, and VMC NaN-recovery checks remain exact).
2. **Zero Nested Thread Oversubscription**: Linking `libmkl_intel_lp64.so + libmkl_gnu_thread.so + libmkl_core.so` uses GNU `libgomp` everywhere. Inside `parallel_for_walkers`, `linalg::ScopedBlasSingleThread` calls `mkl_set_num_threads_local(1)` so each OpenMP walker thread runs uncontended single-core AVX-512 MKL kernels, while outside walker loops (e.g., global SPRING `N_walkers x N_walkers` Gram Cholesky solve), MKL uses full multi-core parallelism automatically.
3. **Built-in RPATH**: `CMAKE_BUILD_RPATH` embeds `/home/lyl/anaconda3/lib` so binaries run directly without `LD_LIBRARY_PATH` wrappers.

---

## 2. `ferminet_core` Module Reference

All headers live under `include/ferminet/core/` inside namespace `ferminet::core` (with sub-namespaces `linalg` and `jet`).

### 2.1 `arena.hpp` & `tensor.hpp` — 64B Aligned Memory & Views
- **`Arena` & `ArenaScope`**: 64-byte aligned bump-pointer allocator (`alloc<T>(n)`, `alloc_zero<T>(n)`). Dynamically adds geometric slabs if exceeded and rewinds in $O(1)$ via `ArenaScope` RAII checkpoints — **zero `malloc`/`free` inside hot MCMC / ECP / Forward-Laplacian loops**.
- **`Tensor<T>` / `TensorView<T>` / `MatrixView<T>`**: 64-byte aligned (`posix_memalign(..., 64, ...)`) row-major containers (`double` primary, `float` supported), supporting zero-copy submatrix slicing (`submatrix`, `row_slice`) and Arena factories (`make_arena_matrix`, `make_arena_tensor`).

### 2.2 `linalg.hpp` (`src/core/linalg.cpp`) — MKL CBLAS & LAPACK Wrappers
- **BLAS L1/L2/L3**: `dot`, `axpy`, `scal`, `nrm2`, `gemv`, `ger`, `gemm` (`double` & `float`, row-major `CblasRowMajor`).
- **LU `slogdet` & `slogdet_and_inv`**:
  - Register-resident partial-pivoted fast paths for $N = 1, 2$ (overflow/underflow-safe down to $|A_{ij}| \sim 10^{-300}$), stack-buffered LAPACK `dgetrf` + `dgetri` for $N \le 32$, and `Arena`-backed workspace for $N > 32$.
  - Exploits $\det(A^\top) = \det(A)$ and $((A^\top)^{-1})^\top = A^{-1}$ so row-major `A` is inverted in-place via Fortran `dgetrf_` + `dgetri_` with **zero matrix transposes**.
- **Sherman-Morrison Rank-1 Determinant Ratio & $O(N^2)$ Inverse Updates**:
  - `sherman_morrison_row_ratio` ($O(N)$) & `sherman_morrison_row_update` ($O(N^2)$ via `dgemv` + `dger`, requiring only `A_inv` and `new_row`!) for single-electron MCMC & nonlocal ECP ratios.
  - `sherman_morrison_col_ratio` / `sherman_morrison_col_update` and general `sherman_morrison_ratio` / `sherman_morrison_update` ($A + u v^\top$).
- **Solvers & Decompositions**:
  - `cholesky_solve_vec` & multi-RHS `cholesky_solve` (`dpotrf_` + `dpotrs_` / `cblas_dtrsm`) with built-in diagonal `damping` $(G + \lambda I) X = B$ for SPRING / minSR.
  - `eigh_symmetric` (`dsyevd_` divide-and-conquer, ascending eigenvalues, orthonormal eigenvector columns $A V = V \operatorname{diag}(w)$).
  - `svd_thin` (`dgesvd_` zero-transpose row-major thin SVD $A = U \operatorname{diag}(S) V^\top$).

### 2.3 `jet.hpp` (`src/core/jet.cpp`) — Analytical Forward-Laplacian Jet Engine
For electron coordinate dimension $D = 3 N_e$, `JetView<double>` / `Jet<double>` stores a token-batched feature tensor of shape `[(D + 2), T, C]` (`M = T * C` flat features):
- Plane `0`: primal value $X \in \mathbb{R}^{T \times C}$
- Planes `1 .. D`: Jacobian $\partial_{r_d} X \in \mathbb{R}^{T \times C}$
- Plane `D + 1`: Laplacian $\Delta_r X = \sum_{d=0}^{D-1} \partial_{r_d}^2 X \in \mathbb{R}^{T \times C}$

**Key Design Breakthrough — Dual Zero-Copy Geometry**:
In row-major memory, `[(D + 2), T, C]` has element `(p, t, c)` at `(p * T + t) * C + c`, which is **simultaneously**:
1. A `(D + 2) x (T * C)` matrix with contiguous flat feature rows (ideal for L1d-tiled 8-wide AVX-512 elementwise kernels), **AND**
2. A `((D + 2) * T) x C` matrix with row stride `C` — meaning `linear_jet(in, W, b, out)` computes the primal, full $D$-dimensional Jacobian, and exact Laplacian across **all $T$ electrons** in **ONE SINGLE MKL `cblas_dgemm` call**!

**Implemented & Finite-Difference Verified Operators**:
- **Seeding & Structural**: `seed_coordinates_jet`, `seed_metric_coordinates_jet` (enables single-pass Cholesky Pseudo-Hamiltonian $-\operatorname{Tr}(M_i H_i)$), `copy_jet`, `add_jet`, `axpy_jet`, `scale_jet`, `add_bias_jet`, `concat_channels_jet`, `mean_tokens_jet`, `l2_norm_3d_jet`.
- **Linear & Bilinear**: `linear_jet` (1-call GEMM), `matmul_jet` (general bilinear matrix product $C = \alpha A \operatorname{op}(B)$ packing cross-gradients into a single inner-$D K$ GEMM).
- **AVX-512 L1d-Tiled Nonlinearities**: `tanh_jet`, `silu_jet`, `gelu_jet`, `softplus_jet`, `exp_jet`, `log_jet`, `mul_jet` (`_mm512_fmadd_pd` over `TILE = 64` doubles = 512 B/plane).
- **Psiformer Normalization & Attention**:
  - `layernorm_jet`: exact $O(D \cdot C)$ forward-Laplacian of LayerNorm with learnable `gamma`, `beta`, `eps`.
  - `softmax_jet`: cancellation-free cumulant identity $\partial_d p_k = p_k u_{d,k}$, $\Delta p_k = p_k (q_k - \sum_j p_j q_j)$ where $u_{d,k} = \partial_d s_k - \mathbb{E}_p[\partial_d s]$ and $q_k = \Delta s_k + \sum_d u_{d,k}^2$.
  - `scaled_dot_product_attention_jet` & `attention_jet`: exact multi-head QKV self-attention forward-Laplacian matching `ferminet/psiformer.py`.
- **Slater Determinants**:
  - `slater_slogdet_jet`: computes `(sign, log|det A|, grad, lap)` via single-GEMM $H^{(d)} = (\partial_d A) A^{-1}$ (`[D*N, N] x [N, N]`) using $\Delta \ln|\det A| = \langle A^{-T}, \Delta A \rangle - \sum_d \operatorname{tr}((H^{(d)})^2)$, plus reverse-mode sensitivity `grad_A_bar = A^{-T}` for parameter VJP.
  - `logdet_matmul_jet`: log-sum-exp signed multi-determinant combiner with cancellation-free $\Delta \ln|\Psi| = \sum_k \alpha_k (\Delta \ell_k + \|\nabla \ell_k - \nabla \ln|\Psi|\|^2)$ and reverse sensitivity $\alpha_k$.

### 2.4 `rng.hpp` & `parallel.hpp` — Deterministic Per-Walker RNG & OpenMP Executor
- **`SplitMix64` & `PCG64`**: 128-bit state PCG-XSL-RR-128/64 (`PCG64::for_walker(seed, step, walker_id)`), Marsaglia polar `normal()`, Lemire unbiased `bounded_u64()`, and exact Haar-measure `random_so3(R)` $3 \times 3$ rotation generator for nonlocal ECP quadrature.
- **`ThreadArenaPool` & `parallel_for_walkers` / `parallel_reduce_walkers`**: First-touch NUMA-local per-thread `Arena` pool, automatic `ScopedBlasSingleThread`, safe exception propagation, and strict index-ordered deterministic reduction (`1T == 8T == 56T` bit-identical).

---

## 3. Verification & Microbenchmark Results (`build_core/test_core`)

### 3.1 Central Finite-Difference Verification (`5-pt O(h^4)` grad / `7-pt O(h^6)` Laplacian)

All 20 `jet.hpp` operator tests (evaluated on curved nonlinear coordinate maps with $\nabla x \neq 0$ and $\Delta x \neq 0$) plus `linalg.hpp` (`slogdet_and_inv` $N=1..36$, $10^{-200}$ underflow guard, Sherman-Morrison row/col/general updates, Cholesky `dpotrf`+`dtrsm`, `dsyevd`, `dgesvd`), `Arena`/`Tensor` 64B alignment, and `1T == 8T == 56T` deterministic OpenMP reduction pass with **0 failures** and **0 compiler warnings** (`-Wall -Wextra -Wpedantic`):

| Operator / Test | `max_grad_err` | `max_lap_err` | Status |
|---|---|---|---|
| `linear_jet` (`[T=5, 12->9]`) | `1.36e-12` | `3.49e-10` | PASS (`< 1e-9`) |
| `tanh_jet` (in-place AVX-512) | `4.04e-13` | `1.25e-10` | PASS (`< 1e-9`) |
| `silu_jet` (in-place AVX-512) | `1.05e-12` | `2.42e-10` | PASS (`< 1e-9`) |
| `gelu_jet` (AVX-512) | `7.80e-13` | `3.33e-10` | PASS (`< 1e-9`) |
| `softplus_jet` (AVX-512) | `5.13e-13` | `2.11e-10` | PASS (`< 1e-9`) |
| `exp_jet` / `log_jet` | `2.57e-12` / `7.55e-13` | `2.23e-10` / `2.69e-10` | PASS (`< 1e-9`) |
| `mul_jet` / `matmul_jet` (`A * B^T`) | `1.12e-12` / `2.23e-12` | `2.79e-10` / `3.37e-10` | PASS (`< 1e-9`) |
| `l2_norm_3d_jet` | `2.34e-12` | `3.86e-10` | PASS (`< 1e-9`) |
| `layernorm_jet` (`[T=5, C=12]`) | `1.60e-12` | `1.62e-10` | PASS (`< 1e-9`) |
| `softmax_jet` (`[T=5, K=12]`) | `1.99e-13` | `8.78e-11` | PASS (`< 1e-9`) |
| `attention_jet` (`[T=5, H=3, d=4]`) | `2.24e-12` | `1.92e-10` | PASS (`< 1e-9`) |
| `slater_slogdet_jet` (`N=1,2,4,7` + VJP `A^{-T}`) | `<= 3.60e-12` | `<= 3.85e-10` | PASS (`< 1e-10` VJP) |
| `logdet_matmul_jet` (`K=4` signed dets) | `1.49e-12` | `4.37e-10` | PASS (`< 1e-9`) |
| **End-to-End Mini-Psiformer `log|Psi|`** | **`3.22e-12`** | **`2.37e-10`** | **PASS (`< 1e-9`)** |

### 3.2 Measured Throughput on Dual Xeon Platinum 8176 (AVX-512 + Intel MKL)

| Workload | Threads | Latency | Throughput |
|---|---|---|---|
| `linear_jet` (`CH4 10e: D=30, T=10, 256->256`) | 1 core | `483 - 630 us` | **`66.6 - 86.8 GFLOP/s` (1 core!)** |
| `silu_jet` (`D=30, M=2560`, L1d-tiled AVX-512) | 1 core | `36.8 - 44.5 us` | `~58M` jet-features/sec/core |
| `attention_jet` (`Psiformer 4x64, D=30, T=10`) | 1 core | `2.60 - 3.03 ms` | Full QKV + softmax + out forward-Laplacian |
| `slater_slogdet_jet` (`N2: D=42, N=7` + VJP) | 1 core | **`3.57 - 4.95 us`** | `~240,000` dets/sec/core |
| **256-Walker `CH4 (10e)` 2-Layer Psiformer + Slater Forward-Laplacian** | **56 cores** | **`120.6 - 135.9 ms/batch`** | **`1,883 - 2,122 walkers/sec` (`~0.47 - 0.53 ms/walker`)** |

### 3.3 Build & Test Commands
```bash
cd /data2/lyl/VMC/ferminet_cpp/build_core
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j 16
ctest --output-on-failure -V
```
