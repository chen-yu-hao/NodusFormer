#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"

namespace ferminet::cuda::nf_slater {

namespace detail {

constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr double kLn2 = 0.693147180559945309417232121458176568;

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(kFullWarpMask, v, offset);
  }
  return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(kFullWarpMask, v, offset);
  }
  return v;
}

template <typename T>
__device__ __forceinline__ T sl_fma(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>) {
    return fmaf(a, b, c);
  } else {
    return fma(a, b, c);
  }
}

inline void cublas_getrf_batched(CudaContext& ctx,
                                 int n,
                                 float* const* d_a_ptrs,
                                 int lda,
                                 int* d_pivots,
                                 int* d_infos,
                                 int batch_size) {
  FERMINET_CUBLAS_CHECK(
      cublasSgetrfBatched(ctx.cublas(), n, const_cast<float**>(d_a_ptrs), lda, d_pivots, d_infos, batch_size));
}

inline void cublas_getrf_batched(CudaContext& ctx,
                                 int n,
                                 double* const* d_a_ptrs,
                                 int lda,
                                 int* d_pivots,
                                 int* d_infos,
                                 int batch_size) {
  FERMINET_CUBLAS_CHECK(
      cublasDgetrfBatched(ctx.cublas(), n, const_cast<double**>(d_a_ptrs), lda, d_pivots, d_infos, batch_size));
}

inline void cublas_getri_batched(CudaContext& ctx,
                                 int n,
                                 const float* const* d_a_ptrs,
                                 int lda,
                                 const int* d_pivots,
                                 float* const* d_c_ptrs,
                                 int ldc,
                                 int* d_infos,
                                 int batch_size) {
  FERMINET_CUBLAS_CHECK(cublasSgetriBatched(ctx.cublas(), n, d_a_ptrs, lda, d_pivots,
                                            const_cast<float**>(d_c_ptrs), ldc, d_infos, batch_size));
}

inline void cublas_getri_batched(CudaContext& ctx,
                                 int n,
                                 const double* const* d_a_ptrs,
                                 int lda,
                                 const int* d_pivots,
                                 double* const* d_c_ptrs,
                                 int ldc,
                                 int* d_infos,
                                 int batch_size) {
  FERMINET_CUBLAS_CHECK(cublasDgetriBatched(ctx.cublas(), n, d_a_ptrs, lda, d_pivots,
                                            const_cast<double**>(d_c_ptrs), ldc, d_infos, batch_size));
}

inline void cublas_gemm_batched_tt(CudaContext& ctx,
                                   int m,
                                   int n,
                                   int k,
                                   const float* const* d_a_ptrs,
                                   int lda,
                                   const float* const* d_b_ptrs,
                                   int ldb,
                                   float* const* d_c_ptrs,
                                   int ldc,
                                   int batch_size) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  FERMINET_CUBLAS_CHECK(cublasSgemmBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha,
                                           d_a_ptrs, lda, d_b_ptrs, ldb, &beta,
                                           const_cast<float**>(d_c_ptrs), ldc, batch_size));
}

inline void cublas_gemm_batched_tt(CudaContext& ctx,
                                   int m,
                                   int n,
                                   int k,
                                   const double* const* d_a_ptrs,
                                   int lda,
                                   const double* const* d_b_ptrs,
                                   int ldb,
                                   double* const* d_c_ptrs,
                                   int ldc,
                                   int batch_size) {
  const double alpha = 1.0;
  const double beta = 0.0;
  FERMINET_CUBLAS_CHECK(cublasDgemmBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha,
                                           d_a_ptrs, lda, d_b_ptrs, ldb, &beta,
                                           const_cast<double**>(d_c_ptrs), ldc, batch_size));
}

inline void cublas_gemm_strided_batched_nt(CudaContext& ctx,
                                           int m,
                                           int n,
                                           int k,
                                           const float* d_a,
                                           int lda,
                                           long long stride_a,
                                           const float* d_b,
                                           int ldb,
                                           long long stride_b,
                                           float* d_c,
                                           int ldc,
                                           long long stride_c,
                                           int batch_size) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  FERMINET_CUBLAS_CHECK(cublasSgemmStridedBatched(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, m, n, k,
                                                  &alpha, d_a, lda, stride_a, d_b, ldb, stride_b,
                                                  &beta, d_c, ldc, stride_c, batch_size));
}

inline void cublas_gemm_strided_batched_nt(CudaContext& ctx,
                                           int m,
                                           int n,
                                           int k,
                                           const double* d_a,
                                           int lda,
                                           long long stride_a,
                                           const double* d_b,
                                           int ldb,
                                           long long stride_b,
                                           double* d_c,
                                           int ldc,
                                           long long stride_c,
                                           int batch_size) {
  const double alpha = 1.0;
  const double beta = 0.0;
  FERMINET_CUBLAS_CHECK(cublasDgemmStridedBatched(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, m, n, k,
                                                  &alpha, d_a, lda, stride_a, d_b, ldb, stride_b,
                                                  &beta, d_c, ldc, stride_c, batch_size));
}

inline void cublas_gemm_strided_batched_nn(CudaContext& ctx,
                                           int m,
                                           int n,
                                           int k,
                                           const float* d_a,
                                           int lda,
                                           long long stride_a,
                                           const float* d_b,
                                           int ldb,
                                           long long stride_b,
                                           float* d_c,
                                           int ldc,
                                           long long stride_c,
                                           int batch_size,
                                           float alpha = 1.0f,
                                           float beta = 0.0f) {
  FERMINET_CUBLAS_CHECK(cublasSgemmStridedBatched(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                                  &alpha, d_a, lda, stride_a, d_b, ldb, stride_b,
                                                  &beta, d_c, ldc, stride_c, batch_size));
}

inline void cublas_gemm_strided_batched_nn(CudaContext& ctx,
                                           int m,
                                           int n,
                                           int k,
                                           const double* d_a,
                                           int lda,
                                           long long stride_a,
                                           const double* d_b,
                                           int ldb,
                                           long long stride_b,
                                           double* d_c,
                                           int ldc,
                                           long long stride_c,
                                           int batch_size,
                                           double alpha = 1.0,
                                           double beta = 0.0) {
  FERMINET_CUBLAS_CHECK(cublasDgemmStridedBatched(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                                  &alpha, d_a, lda, stride_a, d_b, ldb, stride_b,
                                                  &beta, d_c, ldc, stride_c, batch_size));
}

// Matrix state codes in `d_state[m]`:
//   0 : normal equilibrated matrix
//   1 : flagged for cooperative FP64 near-node rescue
//   2 : exact singular / non-finite detected at input (sign = 0, logdet = -inf, ainv = 0)
template <typename T>
__global__ __launch_bounds__(256) void equilibrate_and_prepare_lu_kernel(std::size_t M_mats,
                                                                         std::size_t N,
                                                                         const T* __restrict__ full_A,
                                                                         T* __restrict__ lu_out,
                                                                         T** __restrict__ lu_ptrs,
                                                                         T* __restrict__ inv_out,
                                                                         T** __restrict__ inv_ptrs,
                                                                         int* __restrict__ pivots_init,
                                                                         int* __restrict__ flips_init,
                                                                         int* __restrict__ sing_init,
                                                                         int* __restrict__ e_row_out,
                                                                         int* __restrict__ e_col_out,
                                                                         int* __restrict__ log2_sum_out,
                                                                         int* __restrict__ state_out,
                                                                         int* __restrict__ fp64_count_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;

  if (m == 0 && tid == 0) {
    *fp64_count_out = 0;
  }

  T* lu = lu_out + m * nn;
  const T* src = full_A + m * nn;
  if (tid == 0) {
    if (lu_ptrs != nullptr) lu_ptrs[m] = lu;
    if (inv_ptrs != nullptr) inv_ptrs[m] = inv_out + m * nn;
    if (flips_init != nullptr) flips_init[m] = 0;
    if (sing_init != nullptr) sing_init[m] = 0;
  }
  if (pivots_init != nullptr) {
    int* piv_m = pivots_init + m * N;
    for (std::size_t i = static_cast<std::size_t>(tid); i < N; i += 256) {
      piv_m[i] = static_cast<int>(i);
    }
  }

  __shared__ int s_bad;
  __shared__ int s_warp_exp[8];
  if (tid == 0) s_bad = 0;
  __syncthreads();

  if constexpr (std::is_same_v<T, float>) {
    int* er_m = e_row_out + m * N;
    int* ec_m = e_col_out + m * N;
    int exp_acc = 0;

    // Pass 1: exact power-of-2 row equilibration (`ldexpf`, 0 mantissa ULP error).
    for (std::size_t i = static_cast<std::size_t>(warp_id); i < N; i += 8) {
      float rmax = 0.0f;
      bool bad = false;
      for (std::size_t j = static_cast<std::size_t>(lane); j < N; j += 32) {
        const float v = src[i * N + j];
        if (!isfinite(v)) {
          bad = true;
        } else {
          rmax = fmaxf(rmax, fabsf(v));
        }
      }
      const unsigned int bad_mask = __ballot_sync(kFullWarpMask, bad);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(kFullWarpMask, rmax, off));
      }
      int er = 0;
      if (bad_mask != 0u || !(rmax > 0.0f)) {
        if (lane == 0) atomicOr(&s_bad, 1);
      } else {
        frexpf(rmax, &er);
        er = max(-110, min(110, er));
      }
      if (lane == 0) {
        er_m[i] = er;
        exp_acc += er;
      }
      for (std::size_t j = static_cast<std::size_t>(lane); j < N; j += 32) {
        lu[i * N + j] = (bad_mask == 0u && rmax > 0.0f) ? ldexpf(src[i * N + j], -er) : 0.0f;
      }
    }
    __syncthreads();

    if (s_bad != 0) {
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        lu[idx] = ((idx / N) == (idx % N)) ? 1.0f : 0.0f;
      }
      if (tid == 0) {
        log2_sum_out[m] = 0;
        state_out[m] = 2;
      }
      return;
    }

    // Pass 2: exact power-of-2 column equilibration (`j = tid` is stride-1 coalesced across warps!).
    for (std::size_t j = static_cast<std::size_t>(tid); j < N; j += 256) {
      float cmax = 0.0f;
      for (std::size_t i = 0; i < N; ++i) {
        cmax = fmaxf(cmax, fabsf(lu[i * N + j]));
      }
      int ec = 0;
      if (!(cmax > 0.0f)) {
        atomicOr(&s_bad, 1);
      } else {
        frexpf(cmax, &ec);
        ec = max(-110, min(110, ec));
        for (std::size_t i = 0; i < N; ++i) {
          lu[i * N + j] = ldexpf(lu[i * N + j], -ec);
        }
      }
      ec_m[j] = ec;
      exp_acc += ec;
    }

    exp_acc = warp_sum_i32(exp_acc);
    if (lane == 0) s_warp_exp[warp_id] = exp_acc;
    __syncthreads();

    if (s_bad != 0) {
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        lu[idx] = ((idx / N) == (idx % N)) ? 1.0f : 0.0f;
      }
      if (tid == 0) {
        log2_sum_out[m] = 0;
        state_out[m] = 2;
      }
      return;
    }

    if (tid == 0) {
      int total_exp = 0;
      for (int w = 0; w < 8; ++w) total_exp += s_warp_exp[w];
      log2_sum_out[m] = total_exp;
      state_out[m] = 0;
    }
  } else {
    bool bad_loc = false;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      const double v = src[idx];
      if (!isfinite(v)) bad_loc = true;
      lu[idx] = v;
    }
    if (__syncthreads_or(bad_loc)) {
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        lu[idx] = ((idx / N) == (idx % N)) ? 1.0 : 0.0;
      }
      if (tid == 0) {
        state_out[m] = 2;
      }
      return;
    }
    if (tid == 0) {
      state_out[m] = 0;
    }
  }
}

// =============================================================================
// High-Throughput Panel-Blocked (`NB=32` FP32, `NB=16` FP64) Row-Major Batched LU
// + Blocked `SGEMM`/`DGEMM` Triangular Solve (`L U X = P`)
// =============================================================================
// Factors the tall-skinny `[N - k0, nb]` panel in bank-conflict-free shared memory with exact
// row partial pivoting on `A`, applies the `nb` row interchanges to all off-panel columns coalesced,
// and solves `L_11 U_12 = A_12` in registers so the trailing `A_22 -= L_21 * U_12` runs as ONE
// full-throughput `cublas<S|D>gemmStridedBatched` call per panel!

template <typename T, int NB>
__global__ __launch_bounds__(256) void panel_lu_and_u12_smem_kernel(std::size_t M_mats,
                                                                    std::size_t N,
                                                                    std::size_t k0,
                                                                    std::size_t nb,
                                                                    T* __restrict__ lu_all,
                                                                    int* __restrict__ pivots_all,
                                                                    int* __restrict__ flips_inout,
                                                                    int* __restrict__ sing_inout,
                                                                    const int* __restrict__ state_in) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;
  if (state_in[m] == 2) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;
  const std::size_t rem_rows = N - k0;

  T* lu = lu_all + m * nn;
  int* piv = pivots_all + m * N;

  extern __shared__ unsigned char smem_raw[];
  T* s_panel = reinterpret_cast<T*>(smem_raw);  // `[rem_rows, NB + 1]`

  __shared__ double s_max[8];
  __shared__ int s_idx[8];
  __shared__ int s_rel_piv[NB];
  __shared__ int s_sing;
  __shared__ int s_flips;

  if (tid == 0) {
    s_sing = sing_inout[m];
    s_flips = 0;
  }
  __syncthreads();

  // If an earlier panel hit an exact singular pivot, sanitize this panel + row block to identity.
  if (s_sing != 0) {
    for (std::size_t r = static_cast<std::size_t>(warp_id); r < rem_rows; r += 8) {
      for (std::size_t c = static_cast<std::size_t>(lane); c < nb; c += 32) {
        lu[(k0 + r) * N + (k0 + c)] = (r == c) ? T(1) : T(0);
      }
    }
    for (std::size_t col = k0 + nb + static_cast<std::size_t>(tid); col < N; col += 256) {
      for (std::size_t i = 0; i < nb; ++i) {
        lu[(k0 + i) * N + col] = T(0);
      }
    }
    return;
  }

  // 1. Coalesced load of `[rem_rows, nb]` panel into bank-conflict-free `s_panel[rem_rows][NB + 1]`.
  const std::size_t panel_elems = rem_rows * nb;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < panel_elems; idx += 256) {
    const std::size_t r = idx / nb;
    const std::size_t c = idx % nb;
    s_panel[r * (NB + 1) + c] = lu[(k0 + r) * N + (k0 + c)];
  }
  __syncthreads();

  constexpr double kAbsThresh = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;

  // 2. In-SMEM panel LU factorization with exact row partial pivoting (`j = 0..nb-1`).
  for (std::size_t j = 0; j < nb; ++j) {
    double best_v = -1.0;
    int best_r = static_cast<int>(j);
    for (std::size_t r = j + static_cast<std::size_t>(tid); r < rem_rows; r += 256) {
      const double v = fabs(static_cast<double>(s_panel[r * (NB + 1) + j]));
      if (v > best_v || (v == best_v && static_cast<int>(r) < best_r)) {
        best_v = v;
        best_r = static_cast<int>(r);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const double ov = __shfl_xor_sync(kFullWarpMask, best_v, off);
      const int orow = __shfl_xor_sync(kFullWarpMask, best_r, off);
      if (ov > best_v || (ov == best_v && orow < best_r)) {
        best_v = ov;
        best_r = orow;
      }
    }
    if (lane == 0) {
      s_max[warp_id] = best_v;
      s_idx[warp_id] = best_r;
    }
    __syncthreads();

    if (tid == 0) {
      double gmax = s_max[0];
      int grow = s_idx[0];
      for (int w = 1; w < 8; ++w) {
        if (s_max[w] > gmax || (s_max[w] == gmax && s_idx[w] < grow)) {
          gmax = s_max[w];
          grow = s_idx[w];
        }
      }
      if (!(gmax >= kAbsThresh)) {
        s_sing = 1;
        sing_inout[m] = 1;
        s_rel_piv[j] = static_cast<int>(j);
      } else {
        s_rel_piv[j] = grow;
        if (grow != static_cast<int>(j)) {
          s_flips ^= 1;
          const int tp = piv[k0 + j];
          piv[k0 + j] = piv[k0 + static_cast<std::size_t>(grow)];
          piv[k0 + static_cast<std::size_t>(grow)] = tp;
        }
      }
    }
    __syncthreads();

    if (s_sing != 0) {
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < panel_elems; idx += 256) {
        const std::size_t r = idx / nb;
        const std::size_t c = idx % nb;
        if (c >= j) {
          s_panel[r * (NB + 1) + c] = (r == c) ? T(1) : T(0);
        }
      }
      for (std::size_t jj = j + static_cast<std::size_t>(tid); jj < nb; jj += 256) {
        s_rel_piv[jj] = static_cast<int>(jj);
      }
      __syncthreads();
      break;
    }

    const std::size_t p_rel = static_cast<std::size_t>(s_rel_piv[j]);
    if (p_rel != j) {
      if (static_cast<std::size_t>(tid) < nb) {
        const T tmp = s_panel[j * (NB + 1) + tid];
        s_panel[j * (NB + 1) + tid] = s_panel[p_rel * (NB + 1) + tid];
        s_panel[p_rel * (NB + 1) + tid] = tmp;
      }
      __syncthreads();
    }

    const T diag = s_panel[j * (NB + 1) + j];
    if (tid == 0 && diag < T(0)) s_flips ^= 1;
    for (std::size_t r = j + 1 + static_cast<std::size_t>(tid); r < rem_rows; r += 256) {
      s_panel[r * (NB + 1) + j] /= diag;
    }
    __syncthreads();

    if (j + 1 < nb) {
      const std::size_t c = j + 1 + static_cast<std::size_t>(lane);
      if (c < nb) {
        const T u_jc = s_panel[j * (NB + 1) + c];
        for (std::size_t r = j + 1 + static_cast<std::size_t>(warp_id); r < rem_rows; r += 8) {
          s_panel[r * (NB + 1) + c] =
              sl_fma(-s_panel[r * (NB + 1) + j], u_jc, s_panel[r * (NB + 1) + c]);
        }
      }
      __syncthreads();
    }
  }

  // 3. Write factored panel back to global memory & update sign parity.
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < panel_elems; idx += 256) {
    const std::size_t r = idx / nb;
    const std::size_t c = idx % nb;
    lu[(k0 + r) * N + (k0 + c)] = s_panel[r * (NB + 1) + c];
  }
  if (tid == 0 && s_flips != 0) {
    flips_inout[m] ^= 1;
  }

  // 4. Coalesced off-panel row interchanges (`0..k0-1` and `k0+nb..N-1`) + register solve `L_11 U_12 = A_12`!
  for (std::size_t col = static_cast<std::size_t>(tid); col < N; col += 256) {
    if (col >= k0 && col < k0 + nb) continue;

    for (std::size_t j = 0; j < nb; ++j) {
      const std::size_t r1 = k0 + j;
      const std::size_t r2 = k0 + static_cast<std::size_t>(s_rel_piv[j]);
      if (r2 != r1) {
        const T tmp = lu[r1 * N + col];
        lu[r1 * N + col] = lu[r2 * N + col];
        lu[r2 * N + col] = tmp;
      }
    }

    if (col >= k0 + nb) {
      if (s_sing != 0) {
        for (std::size_t i = 0; i < nb; ++i) {
          lu[(k0 + i) * N + col] = T(0);
        }
      } else {
        T u_reg[NB];
#pragma unroll
        for (int i = 0; i < NB; ++i) {
          if (static_cast<std::size_t>(i) < nb) {
            T sum = lu[(k0 + static_cast<std::size_t>(i)) * N + col];
#pragma unroll
            for (int k = 0; k < i; ++k) {
              sum = sl_fma(-s_panel[i * (NB + 1) + k], u_reg[k], sum);
            }
            u_reg[i] = sum;
            lu[(k0 + static_cast<std::size_t>(i)) * N + col] = sum;
          }
        }
      }
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void extract_blocked_slogdet_and_flag_kernel(
    std::size_t M_mats,
    std::size_t N,
    const T* __restrict__ lu_all,
    const int* __restrict__ flips_in,
    const int* __restrict__ sing_in,
    const int* __restrict__ log2_sum,
    int* __restrict__ state_inout,
    int* __restrict__ fp64_count,
    int* __restrict__ fp64_list,
    double* __restrict__ signs_out,
    double* __restrict__ logdets_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;

  if (state_inout[m] == 2) {
    if (tid == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    return;
  }

  const T* lu = lu_all + m * nn;
  double ld_loc = 0.0;
  double u_max = 0.0;
  double u_min = INFINITY;

  for (std::size_t k = static_cast<std::size_t>(tid); k < N; k += 256) {
    const double abs_u = fabs(static_cast<double>(lu[k * N + k]));
    u_max = fmax(u_max, abs_u);
    u_min = fmin(u_min, abs_u);
    ld_loc += log(abs_u);
  }

  ld_loc = warp_sum_f64(ld_loc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    u_max = fmax(u_max, __shfl_down_sync(kFullWarpMask, u_max, off));
    u_min = fmin(u_min, __shfl_down_sync(kFullWarpMask, u_min, off));
  }

  __shared__ double s_ld[8];
  __shared__ double s_umax[8];
  __shared__ double s_umin[8];

  if (lane == 0) {
    s_ld[warp_id] = ld_loc;
    s_umax[warp_id] = u_max;
    s_umin[warp_id] = u_min;
  }
  __syncthreads();

  if (tid == 0) {
    double ld_tot = 0.0;
    double g_max = 0.0;
    double g_min = INFINITY;
    for (int w = 0; w < 8; ++w) {
      ld_tot += s_ld[w];
      g_max = fmax(g_max, s_umax[w]);
      g_min = fmin(g_min, s_umin[w]);
    }
    if constexpr (std::is_same_v<T, float>) {
      ld_tot += static_cast<double>(log2_sum[m]) * kLn2;
    }
    // After exact 0-ULP two-sided `ldexpf` row+col equilibration, localized multi-atom chains
    // (e.g. 30xNe 72.5-Bohr chains) naturally reach `g_min / g_max ~ 1e-6` with clean mantissa bits;
    // trigger FP64 rescue only on true near-nodal mantissa exhaustion (`< 5e-7` in FP32, `< 1e-13` in FP64).
    constexpr double kRelThresh = std::is_same_v<T, float> ? 5.0e-7 : 1.0e-13;
    constexpr double kAbsThresh = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
    const bool need_fp64 = (sing_in[m] != 0) || !isfinite(ld_tot) ||
                           !(g_min >= kRelThresh * g_max) || !(g_min >= kAbsThresh);
    if (need_fp64) {
      state_inout[m] = 1;
      const int slot = atomicAdd(fp64_count, 1);
      fp64_list[slot] = static_cast<int>(m);
    } else {
      signs_out[m] = (flips_in[m] & 1) ? -1.0 : 1.0;
      logdets_out[m] = ld_tot;
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void init_perm_rhs_kernel(std::size_t M_mats,
                                                            std::size_t N,
                                                            const int* __restrict__ pivots_all,
                                                            const int* __restrict__ state_in,
                                                            T* __restrict__ inv_all) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;
  T* inv = inv_all + m * nn;

  if (state_in[m] != 0) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      inv[idx] = T(0);
    }
    return;
  }

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
    inv[idx] = T(0);
  }
  __syncthreads();

  const int* piv = pivots_all + m * N;
  for (std::size_t r = static_cast<std::size_t>(tid); r < N; r += 256) {
    inv[r * N + static_cast<std::size_t>(piv[r])] = T(1);
  }
}

template <typename T, int NB, bool IsUnitLower>
__global__ __launch_bounds__(128, 2) void trsm_diag_block_smem_kernel(std::size_t M_mats,
                                                                      std::size_t N,
                                                                      std::size_t k0,
                                                                      std::size_t nb,
                                                                      const T* __restrict__ lu_all,
                                                                      const int* __restrict__ state_in,
                                                                      T* __restrict__ inv_all) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;
  if (state_in[m] != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;
  const T* lu = lu_all + m * nn;
  T* inv = inv_all + m * nn;

  __shared__ T s_tri[NB][NB + 1];
  __shared__ T s_x[NB][128];

  const std::size_t blk_elems = nb * nb;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < blk_elems; idx += 128) {
    const std::size_t r = idx / nb;
    const std::size_t c = idx % nb;
    s_tri[r][c] = lu[(k0 + r) * N + (k0 + c)];
  }
  __syncthreads();

  for (std::size_t col = static_cast<std::size_t>(tid); col < N; col += 128) {
    if constexpr (IsUnitLower) {
      for (std::size_t i = 0; i < nb; ++i) {
        T sum = inv[(k0 + i) * N + col];
        for (std::size_t k = 0; k < i; ++k) {
          sum = sl_fma(-s_tri[i][k], s_x[k][tid], sum);
        }
        s_x[i][tid] = sum;
        inv[(k0 + i) * N + col] = sum;
      }
    } else {
      for (std::size_t ii = nb; ii-- > 0;) {
        T sum = inv[(k0 + ii) * N + col];
        for (std::size_t k = ii + 1; k < nb; ++k) {
          sum = sl_fma(-s_tri[ii][k], s_x[k][tid], sum);
        }
        sum /= s_tri[ii][ii];
        s_x[ii][tid] = sum;
        inv[(k0 + ii) * N + col] = sum;
      }
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void extract_slogdet_and_flag_kernel(std::size_t M_mats,
                                                                       std::size_t N,
                                                                       T* __restrict__ lu_all,
                                                                       const int* __restrict__ pivots_all,
                                                                       const int* __restrict__ infos,
                                                                       const int* __restrict__ log2_sum,
                                                                       int* __restrict__ state_inout,
                                                                       int* __restrict__ fp64_count,
                                                                       int* __restrict__ fp64_list,
                                                                       double* __restrict__ signs_out,
                                                                       double* __restrict__ logdets_out,
                                                                       bool sanitize_for_getri) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;

  const int st = state_inout[m];
  if (st == 2) {
    if (tid == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    return;
  }

  T* lu = lu_all + m * nn;
  const int* ipiv = pivots_all + m * N;

  double ld_loc = 0.0;
  int flips_loc = 0;
  double u_max = 0.0;
  double u_min = INFINITY;

  for (std::size_t k = static_cast<std::size_t>(tid); k < N; k += 256) {
    const double u_kk = static_cast<double>(lu[k * N + k]);
    const double abs_u = fabs(u_kk);
    u_max = fmax(u_max, abs_u);
    u_min = fmin(u_min, abs_u);
    ld_loc += log(abs_u);
    int flip = (ipiv[k] != static_cast<int>(k + 1)) ? 1 : 0;
    if (u_kk < 0.0) flip ^= 1;
    flips_loc += flip;
  }

  ld_loc = warp_sum_f64(ld_loc);
  flips_loc = warp_sum_i32(flips_loc);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    u_max = fmax(u_max, __shfl_down_sync(kFullWarpMask, u_max, off));
    u_min = fmin(u_min, __shfl_down_sync(kFullWarpMask, u_min, off));
  }

  __shared__ double s_ld[8];
  __shared__ double s_umax[8];
  __shared__ double s_umin[8];
  __shared__ int s_flips[8];
  __shared__ int s_need_rescue;

  if (lane == 0) {
    s_ld[warp_id] = ld_loc;
    s_umax[warp_id] = u_max;
    s_umin[warp_id] = u_min;
    s_flips[warp_id] = flips_loc;
  }
  __syncthreads();

  if (tid == 0) {
    double ld_tot = 0.0;
    double g_max = 0.0;
    double g_min = INFINITY;
    int flips_tot = 0;
    for (int w = 0; w < 8; ++w) {
      ld_tot += s_ld[w];
      g_max = fmax(g_max, s_umax[w]);
      g_min = fmin(g_min, s_umin[w]);
      flips_tot += s_flips[w];
    }
    const int info = infos[m];
    if constexpr (std::is_same_v<T, float>) {
      ld_tot += static_cast<double>(log2_sum[m]) * kLn2;
    }
    constexpr double kRelThresh = std::is_same_v<T, float> ? 5.0e-7 : 1.0e-13;
    constexpr double kAbsThresh = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
    const bool need_fp64 =
        (info != 0) || !isfinite(ld_tot) || !(g_min >= kRelThresh * g_max) || !(g_min >= kAbsThresh);
    s_need_rescue = need_fp64 ? 1 : 0;
    if (need_fp64) {
      state_inout[m] = 1;
      const int slot = atomicAdd(fp64_count, 1);
      fp64_list[slot] = static_cast<int>(m);
    } else {
      signs_out[m] = (flips_tot & 1) ? -1.0 : 1.0;
      logdets_out[m] = ld_tot;
    }
  }
  __syncthreads();

  if (sanitize_for_getri && s_need_rescue != 0) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      lu[idx] = ((idx / N) == (idx % N)) ? T(1) : T(0);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void finalize_inv_and_flag_kernel(std::size_t M_mats,
                                                                    std::size_t N,
                                                                    T* __restrict__ inv_all,
                                                                    const int* __restrict__ inv_infos,
                                                                    const int* __restrict__ e_row,
                                                                    const int* __restrict__ e_col,
                                                                    int* __restrict__ state_inout,
                                                                    int* __restrict__ fp64_count,
                                                                    int* __restrict__ fp64_list,
                                                                    double* __restrict__ signs_out,
                                                                    double* __restrict__ logdets_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;
  T* inv = inv_all + m * nn;

  const int st = state_inout[m];
  if (st == 2) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      inv[idx] = T(0);
    }
    return;
  }
  if (st == 1) {
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    const int* er_m = e_row + m * N;
    const int* ec_m = e_col + m * N;
    bool nonfinite_loc = (inv_infos != nullptr && inv_infos[m] != 0);
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      const std::size_t i = idx / N;
      const std::size_t j = idx % N;
      const float v = ldexpf(inv[idx], -(ec_m[i] + er_m[j]));
      if (!isfinite(v)) nonfinite_loc = true;
      inv[idx] = v;
    }
    if (__syncthreads_or(nonfinite_loc)) {
      if (tid == 0) {
        state_inout[m] = 1;
        const int slot = atomicAdd(fp64_count, 1);
        fp64_list[slot] = static_cast<int>(m);
      }
    }
  } else {
    (void)signs_out;
    (void)logdets_out;
    bool nonfinite_loc = (inv_infos != nullptr && inv_infos[m] != 0);
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      if (!isfinite(inv[idx])) nonfinite_loc = true;
    }
    if (__syncthreads_or(nonfinite_loc)) {
      if (tid == 0) {
        state_inout[m] = 1;
        const int slot = atomicAdd(fp64_count, 1);
        fp64_list[slot] = static_cast<int>(m);
      }
    }
  }
}

// High-occupancy 256-thread (8-warp) cooperative FP64 LU (+ optional FP64 triangular inverse)
// executed ONLY on near-node / ill-conditioned matrices queued in `fp64_list[0..*fp64_count-1]`.
template <typename T>
__global__ __launch_bounds__(256) void cooperative_fp64_rescue_kernel(std::size_t N,
                                                                      const T* __restrict__ full_A,
                                                                      const int* __restrict__ fp64_count,
                                                                      const int* __restrict__ fp64_list,
                                                                      double* __restrict__ rescue_lu_pool,
                                                                      double* __restrict__ rescue_work_pool,
                                                                      int* __restrict__ rescue_piv_pool,
                                                                      double* __restrict__ signs_out,
                                                                      double* __restrict__ logdets_out,
                                                                      T* __restrict__ ainv_out) {
  const int total_flagged = *fp64_count;
  if (static_cast<int>(blockIdx.x) >= total_flagged) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;

  double* lu = rescue_lu_pool + static_cast<std::size_t>(blockIdx.x) * nn;
  double* work = (ainv_out != nullptr) ? (rescue_work_pool + static_cast<std::size_t>(blockIdx.x) * nn) : nullptr;
  int* piv = rescue_piv_pool + static_cast<std::size_t>(blockIdx.x) * N;

  __shared__ double s_max[8];
  __shared__ int s_idx[8];
  __shared__ int s_sign;
  __shared__ int s_sing;

  constexpr double kMinPivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;

  for (int q = static_cast<int>(blockIdx.x); q < total_flagged; q += static_cast<int>(gridDim.x)) {
    const std::size_t m = static_cast<std::size_t>(fp64_list[q]);
    const T* src = full_A + m * nn;

    bool nonfinite_loc = false;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      const double v = static_cast<double>(src[idx]);
      if (!isfinite(v)) nonfinite_loc = true;
      lu[idx] = v;
    }
    for (std::size_t i = static_cast<std::size_t>(tid); i < N; i += 256) {
      piv[i] = static_cast<int>(i);
    }
    if (tid == 0) {
      s_sign = 1;
      s_sing = 0;
    }
    if (__syncthreads_or(nonfinite_loc)) {
      if (tid == 0) {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
      }
      if (ainv_out != nullptr) {
        T* inv = ainv_out + m * nn;
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) inv[idx] = T(0);
      }
      __syncthreads();
      continue;
    }

    for (std::size_t k = 0; k < N; ++k) {
      double best_v = -1.0;
      int best_r = static_cast<int>(k);
      for (std::size_t r = k + static_cast<std::size_t>(tid); r < N; r += 256) {
        const double v = fabs(lu[r * N + k]);
        if (v > best_v || (v == best_v && static_cast<int>(r) < best_r)) {
          best_v = v;
          best_r = static_cast<int>(r);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const double ov = __shfl_xor_sync(kFullWarpMask, best_v, off);
        const int orow = __shfl_xor_sync(kFullWarpMask, best_r, off);
        if (ov > best_v || (ov == best_v && orow < best_r)) {
          best_v = ov;
          best_r = orow;
        }
      }
      if (lane == 0) {
        s_max[warp_id] = best_v;
        s_idx[warp_id] = best_r;
      }
      __syncthreads();

      if (tid == 0) {
        double gmax = s_max[0];
        int grow = s_idx[0];
        for (int w = 1; w < 8; ++w) {
          if (s_max[w] > gmax || (s_max[w] == gmax && s_idx[w] < grow)) {
            gmax = s_max[w];
            grow = s_idx[w];
          }
        }
        if (!(gmax >= kMinPivot)) {
          s_sing = 1;
        } else {
          s_idx[0] = grow;
          if (grow != static_cast<int>(k)) {
            s_sign = -s_sign;
            const int tp = piv[k];
            piv[k] = piv[grow];
            piv[grow] = tp;
          }
        }
      }
      __syncthreads();

      if (s_sing != 0) break;

      const std::size_t p_row = static_cast<std::size_t>(s_idx[0]);
      if (p_row != k) {
        for (std::size_t c = static_cast<std::size_t>(tid); c < N; c += 256) {
          const double tmp = lu[k * N + c];
          lu[k * N + c] = lu[p_row * N + c];
          lu[p_row * N + c] = tmp;
        }
        __syncthreads();
      }

      const double diag = lu[k * N + k];
      if (tid == 0 && diag < 0.0) s_sign = -s_sign;
      for (std::size_t r = k + 1 + static_cast<std::size_t>(tid); r < N; r += 256) {
        lu[r * N + k] /= diag;
      }
      __syncthreads();

      for (std::size_t r = k + 1 + static_cast<std::size_t>(warp_id); r < N; r += 8) {
        const double f = lu[r * N + k];
        for (std::size_t c = k + 1 + static_cast<std::size_t>(lane); c < N; c += 32) {
          lu[r * N + c] = fma(-f, lu[k * N + c], lu[r * N + c]);
        }
      }
      __syncthreads();
    }

    if (s_sing != 0) {
      if (tid == 0) {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
      }
      if (ainv_out != nullptr) {
        T* inv = ainv_out + m * nn;
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) inv[idx] = T(0);
      }
      __syncthreads();
      continue;
    }

    double ld_loc = 0.0;
    for (std::size_t k = static_cast<std::size_t>(tid); k < N; k += 256) {
      ld_loc += log(fabs(lu[k * N + k]));
    }
    ld_loc = warp_sum_f64(ld_loc);
    if (lane == 0) s_max[warp_id] = ld_loc;
    __syncthreads();
    if (tid == 0) {
      double ld_tot = 0.0;
      for (int w = 0; w < 8; ++w) ld_tot += s_max[w];
      signs_out[m] = static_cast<double>(s_sign);
      logdets_out[m] = ld_tot;
    }

    if (ainv_out != nullptr) {
      for (std::size_t col = static_cast<std::size_t>(tid); col < N; col += 256) {
        const std::size_t first = col - (col & 31u);
        for (std::size_t r = first; r < N; ++r) {
          double y = (r == col) ? 1.0 : 0.0;
          for (std::size_t k = first; k < r; ++k) {
            y = fma(-lu[r * N + k], work[k * N + col], y);
          }
          work[r * N + col] = y;
        }
        for (std::size_t r = N; r-- > 0;) {
          double x = (r < first) ? 0.0 : work[r * N + col];
          for (std::size_t k = r + 1; k < N; ++k) {
            x = fma(-lu[r * N + k], work[k * N + col], x);
          }
          work[r * N + col] = x / lu[r * N + r];
        }
      }
      __syncthreads();
      T* inv = ainv_out + m * nn;
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        inv[(idx / N) * N + static_cast<std::size_t>(piv[idx % N])] = static_cast<T>(work[idx]);
      }
    }
    __syncthreads();
  }
}

template <typename T>
bool can_use_panel_blocked_lu(CudaContext& ctx, std::size_t ne) {
  constexpr int kNB = std::is_same_v<T, float> ? 32 : 16;
  const std::size_t smem_need = ne * static_cast<std::size_t>(kNB + 1) * sizeof(T);
  ctx.bind_device();

  static std::mutex s_mu;
  static std::vector<int> s_configured_per_dev;
  static std::vector<std::size_t> s_static_smem_per_dev;
  static std::vector<bool> s_probed_per_dev;

  const std::size_t dev = static_cast<std::size_t>(std::max(ctx.device_id(), 0));
  std::size_t static_smem = 1024;  // Safe conservative bound if already capturing before first probe
  bool probed = false;
  int configured_dyn = 0;
  {
    std::lock_guard<std::mutex> lk(s_mu);
    if (dev < s_probed_per_dev.size() && s_probed_per_dev[dev]) {
      probed = true;
      static_smem = s_static_smem_per_dev[dev];
      configured_dyn = s_configured_per_dev[dev];
    }
  }

  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));

  if (!probed && cap_st == cudaStreamCaptureStatusNone) {
    cudaFuncAttributes attr{};
    FERMINET_CUDA_CHECK(cudaFuncGetAttributes(&attr, panel_lu_and_u12_smem_kernel<T, kNB>));
    std::lock_guard<std::mutex> lk(s_mu);
    if (dev >= s_probed_per_dev.size()) {
      s_probed_per_dev.resize(dev + 1, false);
      s_static_smem_per_dev.resize(dev + 1, 0);
      s_configured_per_dev.resize(dev + 1, 0);
    }
    s_static_smem_per_dev[dev] = attr.sharedSizeBytes;
    s_probed_per_dev[dev] = true;
    static_smem = attr.sharedSizeBytes;
    configured_dyn = s_configured_per_dev[dev];
  }

  const std::size_t def_total = ctx.props().shared_mem_per_block;
  const std::size_t max_total = std::max(def_total, ctx.props().shared_mem_per_block_optin);
  const std::size_t def_dyn = (def_total > static_smem) ? (def_total - static_smem) : 0;
  const std::size_t max_dyn = (max_total > static_smem) ? (max_total - static_smem) : 0;

  if (smem_need <= def_dyn) return true;
  if (smem_need > max_dyn) return false;
  if (static_cast<int>(smem_need) <= configured_dyn) return true;
  if (cap_st != cudaStreamCaptureStatusNone) return false;

  std::lock_guard<std::mutex> lk(s_mu);
  if (static_cast<int>(smem_need) > s_configured_per_dev[dev]) {
    FERMINET_CUDA_CHECK(cudaFuncSetAttribute(panel_lu_and_u12_smem_kernel<T, kNB>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem_need)));
    s_configured_per_dev[dev] = static_cast<int>(smem_need);
  }
  return true;
}

template <typename T>
void run_panel_blocked_lu(CudaContext& ctx,
                          std::size_t cur_m,
                          std::size_t ne,
                          T* d_lu,
                          int* d_pivots,
                          int* d_flips,
                          int* d_sing,
                          const int* d_state) {
  constexpr int kNB = std::is_same_v<T, float> ? 32 : 16;
  const std::size_t nn = ne * ne;

  for (std::size_t k0 = 0; k0 < ne; k0 += static_cast<std::size_t>(kNB)) {
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);
    const std::size_t rem_rows = ne - k0;
    const std::size_t n_rem = ne - (k0 + nb);
    const std::size_t smem_panel = rem_rows * static_cast<std::size_t>(kNB + 1) * sizeof(T);

    panel_lu_and_u12_smem_kernel<T, kNB>
        <<<static_cast<unsigned int>(cur_m), 256, smem_panel, ctx.stream()>>>(
            cur_m, ne, k0, nb, d_lu, d_pivots, d_flips, d_sing, d_state);

    if (n_rem > 0) {
      // Row-major `A_22 -= L_21 * U_12` (`[n_rem, n_rem] -= [n_rem, nb] * [nb, n_rem]`).
      cublas_gemm_strided_batched_nn(
          ctx, static_cast<int>(n_rem), static_cast<int>(n_rem), static_cast<int>(nb),
          d_lu + k0 * ne + (k0 + nb), static_cast<int>(ne), static_cast<long long>(nn),
          d_lu + (k0 + nb) * ne + k0, static_cast<int>(ne), static_cast<long long>(nn),
          d_lu + (k0 + nb) * ne + (k0 + nb), static_cast<int>(ne), static_cast<long long>(nn),
          static_cast<int>(cur_m), T(-1), T(1));
    }
  }
}

template <typename T>
void run_panel_blocked_lu_invert(CudaContext& ctx,
                                 std::size_t cur_m,
                                 std::size_t ne,
                                 const T* d_lu,
                                 const int* d_pivots,
                                 const int* d_state,
                                 T* d_inv) {
  constexpr int kNB = std::is_same_v<T, float> ? 32 : 16;
  const std::size_t nn = ne * ne;

  init_perm_rhs_kernel<T>
      <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, d_pivots, d_state, d_inv);

  // 1. Blocked forward substitution `L Y = P` (`IsUnitLower = true`).
  for (std::size_t k0 = 0; k0 < ne; k0 += static_cast<std::size_t>(kNB)) {
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);
    const std::size_t n_rem = ne - (k0 + nb);

    trsm_diag_block_smem_kernel<T, kNB, true>
        <<<static_cast<unsigned int>(cur_m), 128, 0, ctx.stream()>>>(
            cur_m, ne, k0, nb, d_lu, d_state, d_inv);

    if (n_rem > 0) {
      // Row-major `Y_2[n_rem, ne] -= L_21[n_rem, nb] * Y_1[nb, ne]`.
      cublas_gemm_strided_batched_nn(
          ctx, static_cast<int>(ne), static_cast<int>(n_rem), static_cast<int>(nb),
          d_inv + k0 * ne, static_cast<int>(ne), static_cast<long long>(nn),
          d_lu + (k0 + nb) * ne + k0, static_cast<int>(ne), static_cast<long long>(nn),
          d_inv + (k0 + nb) * ne, static_cast<int>(ne), static_cast<long long>(nn),
          static_cast<int>(cur_m), T(-1), T(1));
    }
  }

  // 2. Blocked backward substitution `U X = Y` (`IsUnitLower = false`).
  const std::size_t num_panels = (ne + static_cast<std::size_t>(kNB) - 1) / static_cast<std::size_t>(kNB);
  for (std::size_t p = num_panels; p-- > 0;) {
    const std::size_t k0 = p * static_cast<std::size_t>(kNB);
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);

    trsm_diag_block_smem_kernel<T, kNB, false>
        <<<static_cast<unsigned int>(cur_m), 128, 0, ctx.stream()>>>(
            cur_m, ne, k0, nb, d_lu, d_state, d_inv);

    if (k0 > 0) {
      // Row-major `Y_0[k0, ne] -= U_01[k0, nb] * X_1[nb, ne]`.
      cublas_gemm_strided_batched_nn(
          ctx, static_cast<int>(ne), static_cast<int>(k0), static_cast<int>(nb),
          d_inv + k0 * ne, static_cast<int>(ne), static_cast<long long>(nn),
          d_lu + k0, static_cast<int>(ne), static_cast<long long>(nn),
          d_inv, static_cast<int>(ne), static_cast<long long>(nn),
          static_cast<int>(cur_m), T(-1), T(1));
    }
  }
}

// =============================================================================
// Fused Low-Rank Jet Helper Kernels (`A = A_1e + P V`, Pack `G` & `dP`, Traces)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(256) void assemble_lowrank_a_tiled_kernel(std::size_t bk0,
                                                                       std::size_t M_wtile,
                                                                       std::size_t k_tot,
                                                                       std::size_t ne,
                                                                       std::size_t rank,
                                                                       const T* __restrict__ a1e_val,
                                                                       const T* __restrict__ plr_val,
                                                                       const T* __restrict__ v_mat,
                                                                       T* __restrict__ full_a_out,
                                                                       const T** __restrict__ ainv_ptrs,
                                                                       const T* __restrict__ ainv_base,
                                                                       const T** __restrict__ v_ptrs,
                                                                       T** __restrict__ b_ptrs,
                                                                       T* __restrict__ b_base) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.z);
  if (m >= M_wtile) return;

  const std::size_t bk = bk0 + m;
  const std::size_t k = bk % k_tot;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;

  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && ainv_ptrs != nullptr) {
    ainv_ptrs[m] = ainv_base + m * nn;
    v_ptrs[m] = v_mat + k * nr;
    b_ptrs[m] = b_base + m * nr;
  }

  const std::size_t i0 = static_cast<std::size_t>(blockIdx.y) * 32;
  const std::size_t j0 = static_cast<std::size_t>(blockIdx.x) * 32;
  if (i0 >= ne || j0 >= ne) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 5;
  const int tx = tid & 31;

  __shared__ T s_p[32][17];
  __shared__ T s_v[16][33];

  T acc[4] = {T(0), T(0), T(0), T(0)};
  const T* p_bk = plr_val + bk * nr;
  const T* v_k = v_mat + k * nr;

  for (std::size_t r0 = 0; r0 < rank; r0 += 16) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int flat = tid + step * 256;
      const int pr = flat >> 4;
      const int pc = flat & 15;
      s_p[pr][pc] =
          (i0 + static_cast<std::size_t>(pr) < ne && r0 + static_cast<std::size_t>(pc) < rank)
              ? p_bk[(i0 + static_cast<std::size_t>(pr)) * rank + (r0 + static_cast<std::size_t>(pc))]
              : T(0);
    }
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int vr = ty + step * 8;
      s_v[vr][tx] =
          (r0 + static_cast<std::size_t>(vr) < rank && j0 + static_cast<std::size_t>(tx) < ne)
              ? v_k[(r0 + static_cast<std::size_t>(vr)) * ne + (j0 + static_cast<std::size_t>(tx))]
              : T(0);
    }
    __syncthreads();

    const int r_lim = ((rank - r0) < 16) ? static_cast<int>(rank - r0) : 16;
    for (int r = 0; r < r_lim; ++r) {
      const T vrj = s_v[r][tx];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        acc[u] = sl_fma(s_p[ty + u * 8][r], vrj, acc[u]);
      }
    }
    __syncthreads();
  }

  const std::size_t j = j0 + static_cast<std::size_t>(tx);
  if (j < ne) {
    const T* a0 = a1e_val + bk * nn;
    T* dst = full_a_out + m * nn;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const std::size_t i = i0 + static_cast<std::size_t>(ty + u * 8);
      if (i < ne) {
        dst[i * ne + j] = a0[i * ne + j] + acc[u];
      }
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void pack_a1e_grad_wtile_kernel(std::size_t w0,
                                                                  std::size_t W_tile,
                                                                  std::size_t k_tot,
                                                                  std::size_t ne,
                                                                  const T* __restrict__ a1e_grad,
                                                                  T* __restrict__ g_wtile_out) {
  const std::size_t D = 3 * ne;
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.y);
  if (m_loc >= W_tile * k_tot) return;

  const std::size_t b = w0 + (m_loc / k_tot);
  const std::size_t k = m_loc % k_tot;

  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t ec = static_cast<std::size_t>(blockIdx.x) * 8 + static_cast<std::size_t>(warp_in_blk);
  if (ec >= D) return;

  const std::size_t e = ec / 3;
  const std::size_t c = ec % 3;
  const T* src = a1e_grad + (((b * 3 + c) * k_tot + k) * ne + e) * ne;
  T* dst = g_wtile_out + (m_loc * D + ec) * ne;

  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    dst[j] = src[j];
  }
}

template <typename T>
__global__ __launch_bounds__(256) void pack_plr_grad_ectile_kernel(std::size_t w0,
                                                                   std::size_t W_tile,
                                                                   std::size_t k_tot,
                                                                   std::size_t ne,
                                                                   std::size_t rank,
                                                                   std::size_t ec0,
                                                                   std::size_t cur_ec,
                                                                   const T* __restrict__ plr_grad,
                                                                   T* __restrict__ dp_tile_out) {
  const std::size_t D = 3 * ne;
  const std::size_t nr = ne * rank;
  const std::size_t M_c = cur_ec * rank;
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.z);
  if (m_loc >= W_tile * k_tot) return;

  const std::size_t b = w0 + (m_loc / k_tot);
  const std::size_t k = m_loc % k_tot;

  const std::size_t i = static_cast<std::size_t>(blockIdx.y);
  if (i >= ne) return;

  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * 256 + static_cast<std::size_t>(threadIdx.x);
  if (col >= M_c) return;

  const std::size_t ec_loc = col / rank;
  const std::size_t r = col % rank;
  const std::size_t ec = ec0 + ec_loc;

  const T* src = plr_grad + ((b * D + ec) * k_tot + k) * nr;
  dp_tile_out[(m_loc * ne + i) * M_c + col] = src[i * rank + r];
}

template <typename T>
__global__ __launch_bounds__(256) void init_lowrank_lap_trace_kernel(std::size_t bk0,
                                                                     std::size_t M_wtile,
                                                                     std::size_t ne,
                                                                     std::size_t rank,
                                                                     const double* __restrict__ signs_all,
                                                                     const T* __restrict__ ainv_wtile,
                                                                     const T* __restrict__ bt_wtile,
                                                                     const T* __restrict__ a1e_lap,
                                                                     const T* __restrict__ plr_lap,
                                                                     double* __restrict__ dlog_all,
                                                                     double* __restrict__ llog_all) {
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.x);
  if (m_loc >= M_wtile) return;

  const std::size_t bk = bk0 + m_loc;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (signs_all[bk] == 0.0) {
    for (std::size_t ec = static_cast<std::size_t>(tid); ec < D; ec += 256) {
      dlog_all[bk * D + ec] = 0.0;
    }
    if (tid == 0) llog_all[bk] = 0.0;
    return;
  }

  const T* minv = ainv_wtile + m_loc * nn;
  const T* l0 = a1e_lap + bk * nn;

  __shared__ T s_minv_t[32][33];
  __shared__ double s_wsum[8];

  const int ty = tid >> 5;
  const int tx = tid & 31;
  double tr_loc = 0.0;

  for (std::size_t i0 = 0; i0 < ne; i0 += 32) {
    for (std::size_t j0 = 0; j0 < ne; j0 += 32) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const std::size_t r = j0 + static_cast<std::size_t>(ty + u * 8);
        const std::size_t c = i0 + static_cast<std::size_t>(tx);
        s_minv_t[ty + u * 8][tx] = (r < ne && c < ne) ? minv[r * ne + c] : T(0);
      }
      __syncthreads();

#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const std::size_t i = i0 + static_cast<std::size_t>(ty + u * 8);
        const std::size_t j = j0 + static_cast<std::size_t>(tx);
        if (i < ne && j < ne) {
          tr_loc = fma(static_cast<double>(s_minv_t[tx][ty + u * 8]),
                       static_cast<double>(l0[i * ne + j]), tr_loc);
        }
      }
      __syncthreads();
    }
  }

  if (rank > 0) {
    const T* bt_mat = bt_wtile + m_loc * nr;
    const T* lp = plr_lap + bk * nr;
    for (std::size_t ir = static_cast<std::size_t>(tid); ir < nr; ir += 256) {
      tr_loc = fma(static_cast<double>(bt_mat[ir]), static_cast<double>(lp[ir]), tr_loc);
    }
  }

  tr_loc = warp_sum_f64(tr_loc);
  if (lane == 0) s_wsum[warp_id] = tr_loc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w) tot += s_wsum[w];
    llog_all[bk] = tot;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void fused_bt_smem_lowrank_traces_r16_kernel(
    std::size_t w0,
    std::size_t bk0,
    std::size_t M_wtile,
    std::size_t k_tot,
    std::size_t ne,
    const double* __restrict__ signs_all,
    const T* __restrict__ h_wtile,
    const T* __restrict__ bt_wtile,
    const T* __restrict__ plr_grad,
    double* __restrict__ dlog_all,
    double* __restrict__ q_partials_out) {
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.y);
  if (m_loc >= M_wtile) return;

  const std::size_t bk = bk0 + m_loc;
  const std::size_t num_ec_blks = static_cast<std::size_t>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (signs_all[bk] == 0.0) {
    if (tid == 0) {
      q_partials_out[m_loc * num_ec_blks + static_cast<std::size_t>(blockIdx.x)] = 0.0;
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_bt = reinterpret_cast<T*>(smem_raw);
  T* s_cw = s_bt + ne * 16;
  __shared__ double s_q_warp[8];

  const std::size_t nr = ne * 16;
  const T* bt_src = bt_wtile + m_loc * nr;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nr; idx += 256) {
    s_bt[idx] = bt_src[idx];
  }
  __syncthreads();

  const std::size_t D = 3 * ne;
  const std::size_t b = w0 + (m_loc / k_tot);
  const std::size_t k = m_loc % k_tot;
  const int half = lane >> 4;
  const int s_lane = lane & 15;
  T* c_w = s_cw + warp_id * 256;

  double q_warp = 0.0;
  for (int step = 0; step < 4; ++step) {
    const std::size_t ec =
        (static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(step)) * 8 +
        static_cast<std::size_t>(warp_id);
    if (ec >= D) break;

    const std::size_t e = ec / 3;
    const T* h_ec = h_wtile + (m_loc * D + ec) * ne;
    const T* dp_ec = plr_grad + ((b * D + ec) * k_tot + k) * nr;
    const double t1 = static_cast<double>(h_ec[e]);

    T c_reg[8] = {T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0)};
    T hp_reg = T(0);

    for (std::size_t i = 0; i < ne; ++i) {
      const T dp_is = dp_ec[i * 16 + static_cast<std::size_t>(s_lane)];
      if (half == 0) {
        hp_reg = sl_fma(h_ec[i], dp_is, hp_reg);
      }
      const T* bi = s_bt + i * 16 + half;
#pragma unroll
      for (int rr0 = 0; rr0 < 8; ++rr0) {
        c_reg[rr0] = sl_fma(bi[2 * rr0], dp_is, c_reg[rr0]);
      }
    }

#pragma unroll
    for (int rr0 = 0; rr0 < 8; ++rr0) {
      const int r = half + 2 * rr0;
      c_w[16 * r + (r ^ s_lane)] = c_reg[rr0];
    }
    __syncwarp();

    const double t2_loc =
        (half == (s_lane >> 3)) ? static_cast<double>(c_w[16 * s_lane]) : 0.0;
    const double t2 = warp_sum_f64(t2_loc);

    const double cross_loc =
        (half == 0)
            ? (static_cast<double>(hp_reg) *
               static_cast<double>(s_bt[e * 16 + static_cast<std::size_t>(s_lane)]))
            : 0.0;
    const double cross = warp_sum_f64(cross_loc);

    double q22_loc = 0.0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = 2 * j + half;
      q22_loc = fma(static_cast<double>(c_reg[j]),
                    static_cast<double>(c_w[16 * s_lane + (s_lane ^ r)]), q22_loc);
    }
    const double q22 = warp_sum_f64(q22_loc);
    __syncwarp();

    if (lane == 0) {
      dlog_all[bk * D + ec] = t1 + t2;
      q_warp += fma(t1, t1, q22 + 2.0 * cross);
    }
  }

  if (lane == 0) {
    s_q_warp[warp_id] = q_warp;
  }
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w) tot += s_q_warp[w];
    q_partials_out[m_loc * num_ec_blks + static_cast<std::size_t>(blockIdx.x)] = tot;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void lowrank_jet_ectile_traces_kernel(std::size_t w0,
                                                                        std::size_t bk0,
                                                                        std::size_t M_wtile,
                                                                        std::size_t k_tot,
                                                                        std::size_t ne,
                                                                        std::size_t rank,
                                                                        std::size_t ec0,
                                                                        std::size_t cur_ec,
                                                                        const double* __restrict__ signs_all,
                                                                        const T* __restrict__ h_wtile,
                                                                        const T* __restrict__ bt_wtile,
                                                                        const T* __restrict__ c_tile,
                                                                        const T* __restrict__ plr_grad,
                                                                        double* __restrict__ dlog_all,
                                                                        double* __restrict__ q_partials_out) {
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.y);
  if (m_loc >= M_wtile) return;

  const std::size_t bk = bk0 + m_loc;
  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t num_ec_blks = static_cast<std::size_t>(gridDim.x);

  __shared__ double s_q_warp[4];
  __shared__ T s_c_mat[4][16][17];

  if (signs_all[bk] == 0.0) {
    if (threadIdx.x == 0) {
      q_partials_out[m_loc * num_ec_blks + static_cast<std::size_t>(blockIdx.x)] = 0.0;
    }
    return;
  }

  const std::size_t ec_loc = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(warp_in_blk);
  double q_ec = 0.0;

  if (ec_loc < cur_ec) {
    const std::size_t D = 3 * ne;
    const std::size_t nr = ne * rank;
    const std::size_t M_c = cur_ec * rank;
    const std::size_t ec = ec0 + ec_loc;
    const std::size_t e = ec / 3;

    const T* h_ec = h_wtile + (m_loc * D + ec) * ne;
    const double t1 = static_cast<double>(h_ec[e]);

    double t2 = 0.0;
    double q22 = 0.0;
    double cross = 0.0;

    if (rank > 0) {
      const std::size_t b = w0 + (m_loc / k_tot);
      const std::size_t k = m_loc % k_tot;
      const T* dp_ec = plr_grad + ((b * D + ec) * k_tot + k) * nr;
      const T* bt_e = bt_wtile + m_loc * nr + e * rank;
      const T* c_base = c_tile + m_loc * (rank * M_c) + ec_loc * rank;

      if (rank <= 16) {
        const std::size_t rr = rank * rank;
        double cross_loc = 0.0;
        for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
          double dp_b = 0.0;
          for (std::size_t r = 0; r < rank; ++r) {
            dp_b = fma(static_cast<double>(dp_ec[i * rank + r]),
                       static_cast<double>(bt_e[r]), dp_b);
          }
          cross_loc = fma(static_cast<double>(h_ec[i]), dp_b, cross_loc);
        }
        cross = warp_sum_f64(cross_loc);

        for (std::size_t rs = static_cast<std::size_t>(lane); rs < rr; rs += 32) {
          const std::size_t r = rs / rank;
          const std::size_t s = rs % rank;
          s_c_mat[warp_in_blk][r][s] = c_base[r * M_c + s];
        }
        __syncwarp();

        const double t2_loc =
            (static_cast<std::size_t>(lane) < rank)
                ? static_cast<double>(s_c_mat[warp_in_blk][lane][lane])
                : 0.0;
        t2 = warp_sum_f64(t2_loc);

        double q22_loc = 0.0;
        for (std::size_t rs = static_cast<std::size_t>(lane); rs < rr; rs += 32) {
          const std::size_t r = rs / rank;
          const std::size_t s = rs % rank;
          q22_loc = fma(static_cast<double>(s_c_mat[warp_in_blk][r][s]),
                        static_cast<double>(s_c_mat[warp_in_blk][s][r]), q22_loc);
        }
        q22 = warp_sum_f64(q22_loc);
      } else {
        const std::size_t rr = rank * rank;
        double cross_loc = 0.0;
        for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
          double dp_b = 0.0;
          for (std::size_t r = 0; r < rank; ++r) {
            dp_b = fma(static_cast<double>(dp_ec[i * rank + r]),
                       static_cast<double>(bt_e[r]), dp_b);
          }
          cross_loc = fma(static_cast<double>(h_ec[i]), dp_b, cross_loc);
        }
        cross = warp_sum_f64(cross_loc);

        double t2_loc = 0.0;
        for (std::size_t r = static_cast<std::size_t>(lane); r < rank; r += 32) {
          t2_loc += static_cast<double>(c_base[r * M_c + r]);
        }
        t2 = warp_sum_f64(t2_loc);

        double q22_loc = 0.0;
        for (std::size_t rs = static_cast<std::size_t>(lane); rs < rr; rs += 32) {
          const std::size_t r = rs / rank;
          const std::size_t s = rs % rank;
          q22_loc = fma(static_cast<double>(c_base[r * M_c + s]),
                        static_cast<double>(c_base[s * M_c + r]), q22_loc);
        }
        q22 = warp_sum_f64(q22_loc);
      }
    }

    if (lane == 0) {
      dlog_all[bk * D + ec] = t1 + t2;
      q_ec = fma(t1, t1, q22 + 2.0 * cross);
    }
  }

  if (lane == 0) {
    s_q_warp[warp_in_blk] = q_ec;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    q_partials_out[m_loc * num_ec_blks + static_cast<std::size_t>(blockIdx.x)] =
        (s_q_warp[0] + s_q_warp[1]) + (s_q_warp[2] + s_q_warp[3]);
  }
}

__global__ __launch_bounds__(128) void subtract_q_partials_kernel(std::size_t bk0,
                                                                  std::size_t M_wtile,
                                                                  std::size_t num_ec_blks,
                                                                  const double* __restrict__ signs_all,
                                                                  const double* __restrict__ q_partials,
                                                                  double* __restrict__ llog_all) {
  const std::size_t m_loc =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (m_loc >= M_wtile) return;
  const std::size_t bk = bk0 + m_loc;
  if (signs_all[bk] == 0.0) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const double* row = q_partials + m_loc * num_ec_blks;
  double acc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < num_ec_blks; idx += 32) {
    acc += row[idx];
  }
  acc = warp_sum_f64(acc);
  if (lane == 0) {
    llog_all[bk] -= acc;
  }
}

}  // namespace detail

// =============================================================================
// Public API (`ferminet::cuda::nf_slater`)
// =============================================================================

template <typename T>
void launch_slogdet_only_large(CudaContext& ctx,
                               DeviceArena& arena,
                               std::size_t M_mats,
                               std::size_t ne,
                               const T* full_A,
                               double* signs_k,
                               double* logdets_k) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  if (M_mats == 0 || ne == 0) return;

  ScopedHighPrecisionMatmul high_prec(ctx);

  const std::size_t nn = ne * ne;
  const std::size_t max_batch =
      (ne >= 240) ? 64 : ((ne >= 140) ? 96 : ((ne >= 96) ? 128 : 32768));
  const bool use_blocked = (ne > 48) && detail::can_use_panel_blocked_lu<T>(ctx, ne);

  for (std::size_t m0 = 0; m0 < M_mats; m0 += max_batch) {
    const std::size_t cur_m = std::min(max_batch, M_mats - m0);
    DeviceArenaScope scope(arena);

    T* d_lu = arena.alloc<T>(cur_m * nn);
    int* d_pivots = arena.alloc<int>(cur_m * ne);
    int* d_state = arena.alloc<int>(cur_m);
    int* d_fp64_count = arena.alloc<int>(1);
    int* d_fp64_list = arena.alloc<int>(cur_m);

    int* d_e_row = nullptr;
    int* d_e_col = nullptr;
    int* d_log2_sum = nullptr;
    if constexpr (std::is_same_v<T, float>) {
      d_e_row = arena.alloc<int>(cur_m * ne);
      d_e_col = arena.alloc<int>(cur_m * ne);
      d_log2_sum = arena.alloc<int>(cur_m);
    }

    if (use_blocked) {
      int* d_flips = arena.alloc<int>(cur_m);
      int* d_sing = arena.alloc<int>(cur_m);

      detail::equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, nullptr, nullptr, nullptr, d_pivots, d_flips,
              d_sing, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);

      detail::run_panel_blocked_lu<T>(ctx, cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_state);

      detail::extract_blocked_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_flips, d_sing, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0);
    } else {
      T** d_lu_ptrs = arena.alloc<T*>(cur_m);
      int* d_infos = arena.alloc<int>(cur_m);

      detail::equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, d_lu_ptrs, nullptr, nullptr, nullptr, nullptr,
              nullptr, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);

      detail::cublas_getrf_batched(ctx, static_cast<int>(ne), d_lu_ptrs, static_cast<int>(ne),
                                   d_pivots, d_infos, static_cast<int>(cur_m));

      detail::extract_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_pivots, d_infos, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0, /*sanitize_for_getri=*/false);
    }

    const std::size_t k_rescue = std::min<std::size_t>(cur_m, std::max<std::size_t>(4, cur_m / 4));
    const std::size_t rescue_blocks = std::min<std::size_t>(k_rescue, 32);
    double* d_rescue_lu = arena.alloc<double>(rescue_blocks * nn);
    int* d_rescue_piv = arena.alloc<int>(rescue_blocks * ne);
    detail::cooperative_fp64_rescue_kernel<T>
        <<<static_cast<unsigned int>(rescue_blocks), 256, 0, ctx.stream()>>>(
            ne, full_A + m0 * nn, d_fp64_count, d_fp64_list, d_rescue_lu, nullptr, d_rescue_piv,
            signs_k + m0, logdets_k + m0, nullptr);
  }
}

template <typename T>
void launch_slogdet_and_inv_large(CudaContext& ctx,
                                  DeviceArena& arena,
                                  std::size_t M_mats,
                                  std::size_t ne,
                                  const T* full_A,
                                  double* signs_k,
                                  double* logdets_k,
                                  T* ainv_typed_out) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  if (M_mats == 0 || ne == 0) return;
  if (ainv_typed_out == nullptr) {
    launch_slogdet_only_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k);
    return;
  }

  ScopedHighPrecisionMatmul high_prec(ctx);

  const std::size_t nn = ne * ne;
  const std::size_t max_batch =
      (ne >= 240) ? 64 : ((ne >= 140) ? 96 : ((ne >= 96) ? 128 : 32768));
  const bool use_blocked = (ne > 48) && detail::can_use_panel_blocked_lu<T>(ctx, ne);

  for (std::size_t m0 = 0; m0 < M_mats; m0 += max_batch) {
    const std::size_t cur_m = std::min(max_batch, M_mats - m0);
    DeviceArenaScope scope(arena);

    T* d_lu = arena.alloc<T>(cur_m * nn);
    int* d_pivots = arena.alloc<int>(cur_m * ne);
    int* d_state = arena.alloc<int>(cur_m);
    int* d_fp64_count = arena.alloc<int>(1);
    int* d_fp64_list = arena.alloc<int>(cur_m);

    int* d_e_row = nullptr;
    int* d_e_col = nullptr;
    int* d_log2_sum = nullptr;
    if constexpr (std::is_same_v<T, float>) {
      d_e_row = arena.alloc<int>(cur_m * ne);
      d_e_col = arena.alloc<int>(cur_m * ne);
      d_log2_sum = arena.alloc<int>(cur_m);
    }

    if (use_blocked) {
      int* d_flips = arena.alloc<int>(cur_m);
      int* d_sing = arena.alloc<int>(cur_m);

      detail::equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, nullptr, nullptr, nullptr, d_pivots, d_flips,
              d_sing, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);

      detail::run_panel_blocked_lu<T>(ctx, cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_state);

      detail::extract_blocked_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_flips, d_sing, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0);

      detail::run_panel_blocked_lu_invert<T>(ctx, cur_m, ne, d_lu, d_pivots, d_state,
                                             ainv_typed_out + m0 * nn);

      detail::finalize_inv_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, ainv_typed_out + m0 * nn, nullptr, d_e_row, d_e_col, d_state,
              d_fp64_count, d_fp64_list, signs_k + m0, logdets_k + m0);
    } else {
      T** d_lu_ptrs = arena.alloc<T*>(cur_m);
      T** d_inv_ptrs = arena.alloc<T*>(cur_m);
      int* d_infos = arena.alloc<int>(cur_m);
      int* d_inv_infos = arena.alloc<int>(cur_m);

      detail::equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, d_lu_ptrs, ainv_typed_out + m0 * nn, d_inv_ptrs,
              nullptr, nullptr, nullptr, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);

      detail::cublas_getrf_batched(ctx, static_cast<int>(ne), d_lu_ptrs, static_cast<int>(ne),
                                   d_pivots, d_infos, static_cast<int>(cur_m));

      detail::extract_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_pivots, d_infos, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0, /*sanitize_for_getri=*/true);

      detail::cublas_getri_batched(ctx, static_cast<int>(ne),
                                   const_cast<const T* const*>(d_lu_ptrs), static_cast<int>(ne),
                                   d_pivots, d_inv_ptrs, static_cast<int>(ne), d_inv_infos,
                                   static_cast<int>(cur_m));

      detail::finalize_inv_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, ainv_typed_out + m0 * nn, d_inv_infos, d_e_row, d_e_col, d_state,
              d_fp64_count, d_fp64_list, signs_k + m0, logdets_k + m0);
    }

    const std::size_t k_rescue = std::min<std::size_t>(cur_m, std::max<std::size_t>(4, cur_m / 4));
    const std::size_t rescue_blocks = std::min<std::size_t>(k_rescue, 32);
    double* d_rescue_lu = arena.alloc<double>(rescue_blocks * nn);
    double* d_rescue_work = arena.alloc<double>(rescue_blocks * nn);
    int* d_rescue_piv = arena.alloc<int>(rescue_blocks * ne);
    detail::cooperative_fp64_rescue_kernel<T>
        <<<static_cast<unsigned int>(rescue_blocks), 256, 0, ctx.stream()>>>(
            ne, full_A + m0 * nn, d_fp64_count, d_fp64_list, d_rescue_lu, d_rescue_work,
            d_rescue_piv, signs_k + m0, logdets_k + m0, ainv_typed_out + m0 * nn);
  }
}

template <typename T>
inline bool prefer_gemm_lowrank_jet(std::size_t ne, std::size_t rank) {
  return (ne >= 64) || (rank > 16 && ne > 32);
}

template <typename T>
void launch_lowrank_slogdet_jet_gemm(CudaContext& ctx,
                                     DeviceArena& arena,
                                     std::size_t B_c,
                                     std::size_t k_tot,
                                     std::size_t ne,
                                     std::size_t rank,
                                     const T* a1e_val,
                                     const T* a1e_grad,
                                     const T* a1e_lap,
                                     const T* plr_val,
                                     const T* plr_grad,
                                     const T* plr_lap,
                                     const T* v_mat,
                                     double* signs_out,
                                     double* logdets_out,
                                     double* dlog_out,
                                     double* llog_out) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  if (B_c == 0 || k_tot == 0 || ne == 0) return;

  ScopedHighPrecisionMatmul high_prec(ctx);

  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;

  // Keep peak sub-batch arena scratch bounded (~70-160 MB) while saturating GPU SMs
  // even when caller tiles `k_tot` (e.g. `k_len = 4`).
  const std::size_t target_mats = (ne >= 240) ? 64 : ((ne >= 140) ? 96 : 128);
  const std::size_t max_w_tile =
      std::max<std::size_t>(1, (target_mats + k_tot - 1) / std::max<std::size_t>(1, k_tot));
  const std::size_t ec_tile_cap = (ne >= 240) ? 64 : ((ne >= 140) ? 128 : 256);

  for (std::size_t w0 = 0; w0 < B_c; w0 += max_w_tile) {
    const std::size_t W_tile = std::min(max_w_tile, B_c - w0);
    const std::size_t bk0 = w0 * k_tot;
    const std::size_t M_wtile = W_tile * k_tot;

    DeviceArenaScope w_scope(arena);

    T* d_ainv = arena.alloc<T>(M_wtile * nn);
    T* d_bt_wtile = (rank > 0) ? arena.alloc<T>(M_wtile * nr) : nullptr;
    const T** d_ainv_ptrs = (rank > 0) ? arena.alloc<const T*>(M_wtile) : nullptr;
    const T** d_v_ptrs = (rank > 0) ? arena.alloc<const T*>(M_wtile) : nullptr;
    T** d_bt_ptrs = (rank > 0) ? arena.alloc<T*>(M_wtile) : nullptr;

    // 1. Assemble `full_A = A_1e + P @ V` and compute `slogdet` + `A^{-1}`, then free `full_A`.
    {
      DeviceArenaScope lu_scope(arena);
      T* d_full_a = arena.alloc<T>(M_wtile * nn);
      const dim3 grid_a(static_cast<unsigned int>((ne + 31) / 32),
                        static_cast<unsigned int>((ne + 31) / 32),
                        static_cast<unsigned int>(M_wtile));
      detail::assemble_lowrank_a_tiled_kernel<T><<<grid_a, 256, 0, ctx.stream()>>>(
          bk0, M_wtile, k_tot, ne, rank, a1e_val, plr_val, v_mat, d_full_a, d_ainv_ptrs, d_ainv,
          d_v_ptrs, d_bt_ptrs, d_bt_wtile);

      launch_slogdet_and_inv_large<T>(ctx, arena, M_wtile, ne, d_full_a, signs_out + bk0,
                                      logdets_out + bk0, d_ainv);
    }

    // 2. `B_T_wtile[m] = (V_k @ A_m^{-1})^T` (`[ne, rank]` row-major).
    if (rank > 0) {
      detail::cublas_gemm_batched_tt(ctx, static_cast<int>(rank), static_cast<int>(ne),
                                     static_cast<int>(ne), d_v_ptrs, static_cast<int>(ne),
                                     d_ainv_ptrs, static_cast<int>(ne), d_bt_ptrs,
                                     static_cast<int>(rank), static_cast<int>(M_wtile));
    }

    // 3. Base Laplacian trace `Tr(A^{-1} lap(A_1e)) + Tr(B lap(P))` into `llog_out[bk0..]`.
    detail::init_lowrank_lap_trace_kernel<T>
        <<<static_cast<unsigned int>(M_wtile), 256, 0, ctx.stream()>>>(
            bk0, M_wtile, ne, rank, signs_out, d_ainv, d_bt_wtile, a1e_lap, plr_lap, dlog_out,
            llog_out);

    // 4. `H_wtile[m] = G_wtile[m] @ A_m^{-1}` (`[3*ne, ne] = [3*ne, ne] x [ne, ne]` row-major).
    //    Reads `A_m^{-1}` ONCE across all `3*ne` coordinates instead of `3*ne` times!
    T* d_h_wtile = arena.alloc<T>(M_wtile * D * ne);
    {
      DeviceArenaScope g_scope(arena);
      T* d_g_wtile = arena.alloc<T>(M_wtile * D * ne);
      const dim3 grid_g(static_cast<unsigned int>((D + 7) / 8),
                        static_cast<unsigned int>(M_wtile));
      detail::pack_a1e_grad_wtile_kernel<T><<<grid_g, 256, 0, ctx.stream()>>>(
          w0, W_tile, k_tot, ne, a1e_grad, d_g_wtile);

      detail::cublas_gemm_strided_batched_nn(
          ctx, static_cast<int>(ne), static_cast<int>(D), static_cast<int>(ne), d_ainv,
          static_cast<int>(ne), static_cast<long long>(nn), d_g_wtile, static_cast<int>(ne),
          static_cast<long long>(D * ne), d_h_wtile, static_cast<int>(ne),
          static_cast<long long>(D * ne), static_cast<int>(M_wtile));
    }

    // 5. Fast zero-pack SMEM `B_T` + register `C_ec` kernel for `rank == 16`, or tiled GEMM fallback.
    const std::size_t def_smem = ctx.props().shared_mem_per_block;
    const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
    const std::size_t smem_r16 = (ne * 16 + 2048) * sizeof(T);
    auto can_use_r16_smem = [&]() -> bool {
      if (rank != 16 || smem_r16 > max_smem) return false;
      if (smem_r16 <= def_smem) return true;
      static int s_cfg_r16 = 0;
      if (static_cast<int>(smem_r16) <= s_cfg_r16) return true;
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));
      if (cap_st != cudaStreamCaptureStatusNone) return false;
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          detail::fused_bt_smem_lowrank_traces_r16_kernel<T>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_r16)));
      s_cfg_r16 = static_cast<int>(smem_r16);
      return true;
    };
    if (can_use_r16_smem()) {
      const std::size_t num_ec_blks = (D + 31) / 32;
      double* d_q_partials = arena.alloc<double>(M_wtile * num_ec_blks);
      const dim3 grid_r16(static_cast<unsigned int>(num_ec_blks),
                          static_cast<unsigned int>(M_wtile));
      detail::fused_bt_smem_lowrank_traces_r16_kernel<T>
          <<<grid_r16, 256, smem_r16, ctx.stream()>>>(
              w0, bk0, M_wtile, k_tot, ne, signs_out, d_h_wtile, d_bt_wtile, plr_grad, dlog_out,
              d_q_partials);

      detail::subtract_q_partials_kernel
          <<<static_cast<unsigned int>((M_wtile + 3) / 4), 128, 0, ctx.stream()>>>(
              bk0, M_wtile, num_ec_blks, signs_out, d_q_partials, llog_out);
    } else {
      const std::size_t ec_step = std::min(D, ec_tile_cap);
      for (std::size_t ec0 = 0; ec0 < D; ec0 += ec_step) {
        const std::size_t cur_ec = std::min(ec_step, D - ec0);
        DeviceArenaScope ec_scope(arena);

        T* d_c_tile = nullptr;
        if (rank > 0) {
          const std::size_t M_c = cur_ec * rank;
          T* d_dp_tile = arena.alloc<T>(M_wtile * ne * M_c);
          d_c_tile = arena.alloc<T>(M_wtile * rank * M_c);

          const dim3 grid_dp(static_cast<unsigned int>((M_c + 255) / 256),
                             static_cast<unsigned int>(ne),
                             static_cast<unsigned int>(M_wtile));
          detail::pack_plr_grad_ectile_kernel<T><<<grid_dp, 256, 0, ctx.stream()>>>(
              w0, W_tile, k_tot, ne, rank, ec0, cur_ec, plr_grad, d_dp_tile);

          detail::cublas_gemm_strided_batched_nt(
              ctx, static_cast<int>(M_c), static_cast<int>(rank), static_cast<int>(ne), d_dp_tile,
              static_cast<int>(M_c), static_cast<long long>(ne * M_c), d_bt_wtile,
              static_cast<int>(rank), static_cast<long long>(nr), d_c_tile, static_cast<int>(M_c),
              static_cast<long long>(rank * M_c), static_cast<int>(M_wtile));
        }

        const std::size_t num_ec_blks = (cur_ec + 3) / 4;
        double* d_q_partials = arena.alloc<double>(M_wtile * num_ec_blks);
        const dim3 grid_tr(static_cast<unsigned int>(num_ec_blks),
                           static_cast<unsigned int>(M_wtile));
        detail::lowrank_jet_ectile_traces_kernel<T><<<grid_tr, 128, 0, ctx.stream()>>>(
            w0, bk0, M_wtile, k_tot, ne, rank, ec0, cur_ec, signs_out, d_h_wtile, d_bt_wtile,
            d_c_tile, plr_grad, dlog_out, d_q_partials);

        detail::subtract_q_partials_kernel
            <<<static_cast<unsigned int>((M_wtile + 3) / 4), 128, 0, ctx.stream()>>>(
                bk0, M_wtile, num_ec_blks, signs_out, d_q_partials, llog_out);
      }
    }
  }
}

}  // namespace ferminet::cuda::nf_slater
