#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"

namespace ferminet::cuda::slater_lu {

enum class MinPivotPolicy {
  kStrictZero = 0,  ///< Exact singular matrices return `sign = 0`, `logabs = -INFINITY`, `inv = 0`
  kClampFloor = 1,  ///< Clamps near-zero pivots to `>= min_pivot` preserving sign
};

// =============================================================================
// 1. cuBLAS Batched Overloads (`float` & `double`)
// =============================================================================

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
  FERMINET_CUBLAS_CHECK(cublasSgetriBatched(ctx.cublas(), n, d_a_ptrs, lda, d_pivots, const_cast<float**>(d_c_ptrs),
                                            ldc, d_infos, batch_size));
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
  FERMINET_CUBLAS_CHECK(cublasDgetriBatched(ctx.cublas(), n, d_a_ptrs, lda, d_pivots, const_cast<double**>(d_c_ptrs),
                                            ldc, d_infos, batch_size));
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
  FERMINET_CUBLAS_CHECK(cublasSgemmBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha, d_a_ptrs, lda,
                                           d_b_ptrs, ldb, &beta, const_cast<float**>(d_c_ptrs), ldc, batch_size));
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
  FERMINET_CUBLAS_CHECK(cublasDgemmBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha, d_a_ptrs, lda,
                                           d_b_ptrs, ldb, &beta, const_cast<double**>(d_c_ptrs), ldc, batch_size));
}

// =============================================================================
// 2. Device-Side Parameterized Gauss-Jordan LU (`slogdet` + `inv` / `inv^T`)
// =============================================================================

#if defined(__CUDACC__)
template <typename T, bool TransposeOut = true, MinPivotPolicy PivotPolicy = MinPivotPolicy::kStrictZero>
__device__ __forceinline__ void warp_slogdet_and_inv_dev(int N,
                                                         int lane,
                                                         double* __restrict__ s_A,
                                                         double* __restrict__ s_inv,
                                                         double* __restrict__ s_fac,
                                                         double min_pivot,
                                                         double& sign_out,
                                                         double& logabs_out,
                                                         bool& singular_out,
                                                         T* __restrict__ inv_out) {
  constexpr unsigned int kMask = 0xffffffffu;
  const int NN = N * N;
  for (int idx = lane; idx < NN; idx += 32) {
    const int r = idx / N;
    const int c = idx % N;
    s_inv[idx] = (r == c) ? 1.0 : 0.0;
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;

  for (int p = 0; p < N; ++p) {
    double my_abs = (lane >= p && lane < N) ? fabs(s_A[lane * N + p]) : -1.0;
    int my_row = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const double other_abs = __shfl_xor_sync(kMask, my_abs, offset);
      const int other_row = __shfl_xor_sync(kMask, my_row, offset);
      if (other_abs > my_abs || (other_abs == my_abs && other_row < my_row)) {
        my_abs = other_abs;
        my_row = other_row;
      }
    }

    if constexpr (PivotPolicy == MinPivotPolicy::kStrictZero) {
      if (!(my_abs > 0.0) || !isfinite(my_abs)) {
        singular = true;
        sign = 0.0;
        logabs = -INFINITY;
        break;
      }
    } else {
      if (!isfinite(my_abs)) {
        singular = true;
        sign = 0.0;
        logabs = -INFINITY;
        break;
      }
    }

    const int piv_row = my_row;
    if (piv_row != p) {
      sign = -sign;
      if (lane < N) {
        const double ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[piv_row * N + lane];
        s_A[piv_row * N + lane] = ta;
        const double ti = s_inv[p * N + lane];
        s_inv[p * N + lane] = s_inv[piv_row * N + lane];
        s_inv[piv_row * N + lane] = ti;
      }
      __syncwarp();
    }

    double piv = s_A[p * N + p];
    if constexpr (PivotPolicy == MinPivotPolicy::kClampFloor) {
      if (fabs(piv) < min_pivot) {
        piv = (piv < 0.0) ? -min_pivot : min_pivot;
        if (lane == 0)
          s_A[p * N + p] = piv;
        __syncwarp();
      }
    }
    if (piv < 0.0)
      sign = -sign;
    logabs += log(fabs(piv));
    const double inv_piv = 1.0 / piv;
    __syncwarp();

    if (lane < N) {
      s_A[p * N + lane] = (lane == p) ? 1.0 : (s_A[p * N + lane] * inv_piv);
      s_inv[p * N + lane] *= inv_piv;
      s_fac[lane] = (lane == p) ? 0.0 : s_A[lane * N + p];
    }
    __syncwarp();

    for (int idx = lane; idx < NN; idx += 32) {
      const int r = idx / N;
      if (r != p) {
        const int c = idx % N;
        const double f = s_fac[r];
        s_A[idx] = (c == p) ? 0.0 : fma(-f, s_A[p * N + c], s_A[idx]);
        s_inv[idx] = fma(-f, s_inv[p * N + c], s_inv[idx]);
      }
    }
    __syncwarp();
  }

  sign_out = sign;
  logabs_out = logabs;
  singular_out = singular;

  if (inv_out != nullptr) {
    if (singular) {
      for (int idx = lane; idx < NN; idx += 32)
        inv_out[idx] = T(0);
    } else if constexpr (TransposeOut) {
      for (int idx = lane; idx < NN; idx += 32) {
        const int i = idx / N;
        const int j = idx % N;
        inv_out[idx] = static_cast<T>(s_inv[j * N + i]);
      }
    } else {
      for (int idx = lane; idx < NN; idx += 32) {
        inv_out[idx] = static_cast<T>(s_inv[idx]);
      }
    }
  }
}

template <typename T, bool TransposeOut = true, MinPivotPolicy PivotPolicy = MinPivotPolicy::kStrictZero>
__device__ __forceinline__ void block_slogdet_and_inv_dev(int N,
                                                          double* __restrict__ w_A,
                                                          double* __restrict__ w_inv,
                                                          double* __restrict__ w_fac,
                                                          double* __restrict__ smem_red,
                                                          int* __restrict__ smem_idx,
                                                          double min_pivot,
                                                          double& sign_out,
                                                          double& logabs_out,
                                                          bool& singular_out,
                                                          T* __restrict__ inv_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int NN = N * N;

  __shared__ double s_sign;
  __shared__ double s_logabs;
  __shared__ int s_singular;
  __shared__ int s_piv_row;
  __shared__ double s_inv_piv;

  if (tid == 0) {
    s_sign = 1.0;
    s_logabs = 0.0;
    s_singular = 0;
  }
  for (int idx = tid; idx < NN; idx += bdim) {
    const int r = idx / N;
    const int c = idx % N;
    w_inv[idx] = (r == c) ? 1.0 : 0.0;
  }
  __syncthreads();

  for (int p = 0; p < N; ++p) {
    double best_abs = -1.0;
    int best_r = p;
    for (int r = p + tid; r < N; r += bdim) {
      const double a = fabs(w_A[r * N + p]);
      if (a > best_abs || (a == best_abs && r < best_r)) {
        best_abs = a;
        best_r = r;
      }
    }
    smem_red[tid] = best_abs;
    smem_idx[tid] = best_r;
    __syncthreads();

    for (int off = bdim / 2; off > 0; off >>= 1) {
      if (tid < off) {
        const double oa = smem_red[tid + off];
        const int orow = smem_idx[tid + off];
        if (oa > smem_red[tid] || (oa == smem_red[tid] && orow < smem_idx[tid])) {
          smem_red[tid] = oa;
          smem_idx[tid] = orow;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      const bool bad_nan = !isfinite(smem_red[0]);
      const bool zero_piv = !(smem_red[0] > 0.0);
      if (bad_nan || (PivotPolicy == MinPivotPolicy::kStrictZero && zero_piv)) {
        s_singular = 1;
        s_sign = 0.0;
        s_logabs = -INFINITY;
      } else {
        s_piv_row = smem_idx[0];
        if (s_piv_row != p)
          s_sign = -s_sign;
      }
    }
    __syncthreads();
    if (s_singular)
      break;

    const int piv_row = s_piv_row;
    if (piv_row != p) {
      for (int c = tid; c < N; c += bdim) {
        const double ta = w_A[p * N + c];
        w_A[p * N + c] = w_A[piv_row * N + c];
        w_A[piv_row * N + c] = ta;
        const double ti = w_inv[p * N + c];
        w_inv[p * N + c] = w_inv[piv_row * N + c];
        w_inv[piv_row * N + c] = ti;
      }
      __syncthreads();
    }

    if (tid == 0) {
      double piv = w_A[p * N + p];
      if constexpr (PivotPolicy == MinPivotPolicy::kClampFloor) {
        if (fabs(piv) < min_pivot) {
          piv = (piv < 0.0) ? -min_pivot : min_pivot;
          w_A[p * N + p] = piv;
        }
      }
      if (piv < 0.0)
        s_sign = -s_sign;
      s_logabs += log(fabs(piv));
      s_inv_piv = 1.0 / piv;
    }
    __syncthreads();

    const double inv_piv = s_inv_piv;
    for (int i = tid; i < N; i += bdim) {
      w_A[p * N + i] = (i == p) ? 1.0 : (w_A[p * N + i] * inv_piv);
      w_inv[p * N + i] *= inv_piv;
      w_fac[i] = (i == p) ? 0.0 : w_A[i * N + p];
    }
    __syncthreads();

    for (int idx = tid; idx < NN; idx += bdim) {
      const int r = idx / N;
      if (r != p) {
        const int c = idx % N;
        const double f = w_fac[r];
        w_A[idx] = (c == p) ? 0.0 : fma(-f, w_A[p * N + c], w_A[idx]);
        w_inv[idx] = fma(-f, w_inv[p * N + c], w_inv[idx]);
      }
    }
    __syncthreads();
  }

  sign_out = s_sign;
  logabs_out = s_logabs;
  singular_out = (s_singular != 0);

  if (inv_out != nullptr) {
    if (s_singular) {
      for (int idx = tid; idx < NN; idx += bdim)
        inv_out[idx] = T(0);
    } else if constexpr (TransposeOut) {
      for (int idx = tid; idx < NN; idx += bdim) {
        const int i = idx / N;
        const int j = idx % N;
        inv_out[idx] = static_cast<T>(w_inv[j * N + i]);
      }
    } else {
      for (int idx = tid; idx < NN; idx += bdim) {
        inv_out[idx] = static_cast<T>(w_inv[idx]);
      }
    }
  }
}
#endif  // defined(__CUDACC__)

// =============================================================================
// 3. Host-Callable Batched Launchers (Explicitly Instantiated in `slater_lu.cu`)
// =============================================================================

/// Compute `(sign, log|det(A)|)` and `A^{-1}` (or `A^{-T}` when `transpose_out == true`) across
/// `batch_mats` row-major `[N, N]` matrices (`T = float` or `double`).
template <typename T>
void slogdet_and_inv_batched(CudaContext& ctx,
                             std::size_t batch_mats,
                             std::size_t N,
                             const T* d_A,
                             double* d_signs_out,
                             double* d_logabs_out,
                             T* d_A_inv_out,
                             bool transpose_out = true,
                             double min_pivot = 0.0);

}  // namespace ferminet::cuda::slater_lu
