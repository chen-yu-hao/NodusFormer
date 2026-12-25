#pragma once

#include "net_fir_nodusformer_attn.cuh"
#include "src/cuda/slater_lu.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

namespace ferminet::cuda::fir_slater {

// =============================================================================
// 1. Self-Contained Large-N (ne > 32) Equilibrated Panel-Blocked / cuBLAS LU +
//    Inverse + Cooperative FP64 Near-Node Rescue (Zero ODR Overlap with NodusFormer)
// =============================================================================

namespace large_detail {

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

template <typename T>
__device__ __forceinline__ T sl_fabs(T x) {
  if constexpr (std::is_same_v<T, float>) {
    return fabsf(x);
  } else {
    return fabs(x);
  }
}

template <typename T>
__device__ __forceinline__ T sl_ldg(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
  return __ldg(p);
#else
  return *p;
#endif
}

template <int Tag, typename T, typename KernelFn>
inline bool configure_fir_slater_smem(CudaContext& ctx,
                                      KernelFn kernel,
                                      std::size_t smem_bytes,
                                      bool set_max_carveout = true) {
  (void)Tag;
  return configure_kernel_smem(ctx, kernel, smem_bytes, set_max_carveout);
}

using ferminet::cuda::slater_lu::cublas_gemm_batched_tt;
using ferminet::cuda::slater_lu::cublas_getrf_batched;
using ferminet::cuda::slater_lu::cublas_getri_batched;

inline void cublas_gemm_batched_tn(CudaContext& ctx,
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
  FERMINET_CUBLAS_CHECK(cublasSgemmBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, d_a_ptrs, lda,
                                           d_b_ptrs, ldb, &beta, const_cast<float**>(d_c_ptrs), ldc, batch_size));
}

inline void cublas_gemm_batched_tn(CudaContext& ctx,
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
  FERMINET_CUBLAS_CHECK(cublasDgemmBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, d_a_ptrs, lda,
                                           d_b_ptrs, ldb, &beta, const_cast<double**>(d_c_ptrs), ldc, batch_size));
}

inline void cublas_gemm_strided_batched_tn(CudaContext& ctx,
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
  FERMINET_CUBLAS_CHECK(cublasSgemmStridedBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, d_a, lda,
                                                  stride_a, d_b, ldb, stride_b, &beta, d_c, ldc, stride_c, batch_size));
}

inline void cublas_gemm_strided_batched_tn(CudaContext& ctx,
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
  FERMINET_CUBLAS_CHECK(cublasDgemmStridedBatched(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, d_a, lda,
                                                  stride_a, d_b, ldb, stride_b, &beta, d_c, ldc, stride_c, batch_size));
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
  FERMINET_CUBLAS_CHECK(cublasSgemmStridedBatched(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, d_a, lda,
                                                  stride_a, d_b, ldb, stride_b, &beta, d_c, ldc, stride_c, batch_size));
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
  FERMINET_CUBLAS_CHECK(cublasDgemmStridedBatched(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, d_a, lda,
                                                  stride_a, d_b, ldb, stride_b, &beta, d_c, ldc, stride_c, batch_size));
}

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
  if (m >= M_mats)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;

  if (m == 0 && tid == 0)
    *fp64_count_out = 0;

  T* lu = lu_out + m * nn;
  const T* src = full_A + m * nn;
  if (tid == 0) {
    if (lu_ptrs != nullptr)
      lu_ptrs[m] = lu;
    if (inv_ptrs != nullptr)
      inv_ptrs[m] = inv_out + m * nn;
    if (flips_init != nullptr)
      flips_init[m] = 0;
    if (sing_init != nullptr)
      sing_init[m] = 0;
  }
  if (pivots_init != nullptr) {
    int* piv_m = pivots_init + m * N;
    for (std::size_t i = static_cast<std::size_t>(tid); i < N; i += 256) {
      piv_m[i] = static_cast<int>(i);
    }
  }

  __shared__ int s_bad;
  __shared__ int s_warp_exp[8];
  if (tid == 0)
    s_bad = 0;
  __syncthreads();

  if constexpr (std::is_same_v<T, float>) {
    int* er_m = e_row_out + m * N;
    int* ec_m = e_col_out + m * N;
    int exp_acc = 0;

    for (std::size_t i = static_cast<std::size_t>(warp_id); i < N; i += 8) {
      float rmax = 0.0f;
      bool bad = false;
      for (std::size_t j = static_cast<std::size_t>(lane); j < N; j += 32) {
        const float v = src[i * N + j];
        if (!isfinite(v))
          bad = true;
        else
          rmax = fmaxf(rmax, fabsf(v));
      }
      const unsigned int bad_mask = __ballot_sync(kFullWarpMask, bad);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(kFullWarpMask, rmax, off));
      }
      int er = 0;
      if (bad_mask != 0u || !(rmax > 0.0f)) {
        if (lane == 0)
          atomicOr(&s_bad, 1);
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

    for (std::size_t j = static_cast<std::size_t>(tid); j < N; j += 256) {
      float cmax = 0.0f;
      for (std::size_t i = 0; i < N; ++i)
        cmax = fmaxf(cmax, fabsf(lu[i * N + j]));
      int ec = 0;
      if (!(cmax > 0.0f)) {
        atomicOr(&s_bad, 1);
      } else {
        frexpf(cmax, &ec);
        ec = max(-110, min(110, ec));
        for (std::size_t i = 0; i < N; ++i)
          lu[i * N + j] = ldexpf(lu[i * N + j], -ec);
      }
      ec_m[j] = ec;
      exp_acc += ec;
    }

    exp_acc = warp_sum_i32(exp_acc);
    if (lane == 0)
      s_warp_exp[warp_id] = exp_acc;
    __syncthreads();

    if (s_bad != 0) {
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        lu[idx] = ((idx / N) == (idx % N)) ? 1.0f : 0.0f;
      }
      if (tid == 0) {
        log2_sum_out[m] = 0;
        // Row equilibration was finite and non-zero, so a zeroed column may be FP32 underflow;
        // enqueue FP64 rescue instead of hard-failing as singular.
        state_out[m] = 1;
      }
      return;
    }

    if (tid == 0) {
      int total_exp = 0;
      for (int w = 0; w < 8; ++w)
        total_exp += s_warp_exp[w];
      log2_sum_out[m] = total_exp;
      state_out[m] = 0;
    }
  } else {
    bool bad_loc = false;
    if ((nn & 1u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(lu)) & 15u) == 0u) {
      const double2* s2 = reinterpret_cast<const double2*>(src);
      double2* d2 = reinterpret_cast<double2*>(lu);
      const std::size_t n2 = nn >> 1;
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < n2; idx += 256) {
        const double2 v = s2[idx];
        if (!isfinite(v.x) || !isfinite(v.y))
          bad_loc = true;
        d2[idx] = v;
      }
    } else {
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        const double v = src[idx];
        if (!isfinite(v))
          bad_loc = true;
        lu[idx] = v;
      }
    }
    if (__syncthreads_or(bad_loc)) {
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        lu[idx] = ((idx / N) == (idx % N)) ? 1.0 : 0.0;
      }
      if (tid == 0)
        state_out[m] = 2;
      return;
    }
    if (tid == 0)
      state_out[m] = 0;
  }
}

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
  if (m >= M_mats || state_in[m] == 2)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;
  const std::size_t rem_rows = N - k0;

  T* lu = lu_all + m * nn;
  int* piv = pivots_all + m * N;

  extern __shared__ unsigned char smem_raw[];
  T* s_panel = reinterpret_cast<T*>(smem_raw);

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

  if (s_sing != 0) {
    for (std::size_t r = static_cast<std::size_t>(warp_id); r < rem_rows; r += 8) {
      for (std::size_t c = static_cast<std::size_t>(lane); c < nb; c += 32) {
        lu[(k0 + r) * N + (k0 + c)] = (r == c) ? T(1) : T(0);
      }
    }
    for (std::size_t col = k0 + nb + static_cast<std::size_t>(tid); col < N; col += 256) {
      for (std::size_t i = 0; i < nb; ++i)
        lu[(k0 + i) * N + col] = T(0);
    }
    return;
  }

  const std::size_t panel_elems = rem_rows * nb;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < panel_elems; idx += 256) {
    const std::size_t r = idx / nb;
    const std::size_t c = idx % nb;
    s_panel[r * (NB + 1) + c] = lu[(k0 + r) * N + (k0 + c)];
  }
  __syncthreads();

  constexpr double kAbsThresh = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;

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
      if (isnan(ov) || (!isnan(best_v) && (ov > best_v || (ov == best_v && orow < best_r)))) {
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
        if (isnan(s_max[w]) || (!isnan(gmax) && (s_max[w] > gmax || (s_max[w] == gmax && s_idx[w] < grow)))) {
          gmax = s_max[w];
          grow = s_idx[w];
        }
      }
      if (!(gmax >= kAbsThresh) || !isfinite(gmax)) {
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
        if (c >= j)
          s_panel[r * (NB + 1) + c] = (r == c) ? T(1) : T(0);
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
    const T inv_diag = T(1) / diag;
    if (tid == 0 && diag < T(0))
      s_flips ^= 1;
    for (std::size_t r = j + 1 + static_cast<std::size_t>(tid); r < rem_rows; r += 256) {
      s_panel[r * (NB + 1) + j] *= inv_diag;
    }
    __syncthreads();

    if (j + 1 < nb) {
      const std::size_t c = j + 1 + static_cast<std::size_t>(lane);
      if (c < nb) {
        const T u_jc = s_panel[j * (NB + 1) + c];
        for (std::size_t r = j + 1 + static_cast<std::size_t>(warp_id); r < rem_rows; r += 8) {
          s_panel[r * (NB + 1) + c] = sl_fma(-s_panel[r * (NB + 1) + j], u_jc, s_panel[r * (NB + 1) + c]);
        }
      }
      __syncthreads();
    }
  }

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < panel_elems; idx += 256) {
    const std::size_t r = idx / nb;
    const std::size_t c = idx % nb;
    lu[(k0 + r) * N + (k0 + c)] = s_panel[r * (NB + 1) + c];
  }
  if (tid == 0 && s_flips != 0)
    flips_inout[m] ^= 1;
  __syncthreads();

  // Reuse `s_panel[nb*(NB+1) ..]` for zero-spill SMEM `U_12` solve (keeps `L_11` in top `nb` rows!).
  const std::size_t n_rem = N - (k0 + nb);
  const std::size_t u_ld = n_rem | std::size_t{1};
  T* s_u = s_panel + nb * static_cast<std::size_t>(NB + 1);

  for (std::size_t col = static_cast<std::size_t>(tid); col < N; col += 256) {
    if (col >= k0 && col < k0 + nb)
      continue;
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
        for (std::size_t i = 0; i < nb; ++i)
          lu[(k0 + i) * N + col] = T(0);
      } else {
        const std::size_t c_loc = col - (k0 + nb);
        for (std::size_t i = 0; i < nb; ++i) {
          T sum = lu[(k0 + i) * N + col];
          const T* l_row = s_panel + i * static_cast<std::size_t>(NB + 1);
          for (std::size_t k = 0; k < i; ++k) {
            sum = sl_fma(-l_row[k], s_u[k * u_ld + c_loc], sum);
          }
          s_u[i * u_ld + c_loc] = sum;
          lu[(k0 + i) * N + col] = sum;
        }
      }
    }
  }
}

// Fused blocked-LU slogdet extraction + rescue flagging + optional permutation RHS initialization
// (`inv_out = P` when `inv_out != nullptr`), eliminating separate `init_perm_rhs_kernel` launch!
template <typename T>
__global__ __launch_bounds__(256) void extract_blocked_slogdet_and_init_perm_rhs_kernel(
    std::size_t M_mats,
    std::size_t N,
    const T* __restrict__ lu_all,
    const int* __restrict__ pivots_all,
    const int* __restrict__ flips_in,
    const int* __restrict__ sing_in,
    const int* __restrict__ log2_sum,
    int* __restrict__ state_inout,
    int* __restrict__ fp64_count,
    int* __restrict__ fp64_list,
    double* __restrict__ signs_out,
    double* __restrict__ logdets_out,
    T* __restrict__ inv_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;

  __shared__ int s_st;
  if (tid == 0)
    s_st = state_inout[m];
  __syncthreads();

  if (s_st == 2) {
    if (tid == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    if (inv_out != nullptr) {
      T* inv = inv_out + m * nn;
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
        inv[idx] = T(0);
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
    double ld_tot = 0.0, g_max = 0.0, g_min = INFINITY;
    for (int w = 0; w < 8; ++w) {
      ld_tot += s_ld[w];
      g_max = fmax(g_max, s_umax[w]);
      g_min = fmin(g_min, s_umin[w]);
    }
    if constexpr (std::is_same_v<T, float>)
      ld_tot += static_cast<double>(log2_sum[m]) * kLn2;
    constexpr double kRelThresh = std::is_same_v<T, float> ? 5.0e-7 : 1.0e-13;
    constexpr double kAbsThresh = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
    const bool need_fp64 = (s_st == 1) || (sing_in[m] != 0) || !isfinite(ld_tot) || !(g_min >= kRelThresh * g_max) ||
                           !(g_min >= kAbsThresh);
    if (need_fp64) {
      state_inout[m] = 1;
      s_st = 1;
      const int slot = atomicAdd(fp64_count, 1);
      fp64_list[slot] = static_cast<int>(m);
    } else {
      signs_out[m] = (flips_in[m] & 1) ? -1.0 : 1.0;
      logdets_out[m] = ld_tot;
      s_st = 0;
    }
  }
  __syncthreads();

  if (inv_out != nullptr) {
    T* inv = inv_out + m * nn;
    if constexpr (std::is_same_v<T, float>) {
      if ((nn & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(inv) & 15u) == 0u) {
        float4* d4 = reinterpret_cast<float4*>(inv);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const std::size_t n4 = nn >> 2;
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < n4; idx += 256)
          d4[idx] = z4;
      } else {
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
          inv[idx] = 0.0f;
      }
    } else {
      if ((nn & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(inv) & 15u) == 0u) {
        double2* d2 = reinterpret_cast<double2*>(inv);
        const double2 z2 = make_double2(0.0, 0.0);
        const std::size_t n2 = nn >> 1;
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < n2; idx += 256)
          d2[idx] = z2;
      } else {
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
          inv[idx] = 0.0;
      }
    }
    if (s_st == 0) {
      __syncthreads();
      const int* piv = pivots_all + m * N;
      for (std::size_t r = static_cast<std::size_t>(tid); r < N; r += 256) {
        inv[r * N + static_cast<std::size_t>(piv[r])] = T(1);
      }
    }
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
  if (m >= M_mats || state_in[m] != 0)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;
  const T* lu = lu_all + m * nn;
  T* inv = inv_all + m * nn;

  __shared__ T s_tri[NB][NB + 1];
  __shared__ T s_x[NB][128];
  __shared__ T s_inv_diag[NB];

  const std::size_t blk_elems = nb * nb;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < blk_elems; idx += 128) {
    const std::size_t r = idx / nb;
    const std::size_t c = idx - r * nb;
    const T v = lu[(k0 + r) * N + (k0 + c)];
    s_tri[r][c] = v;
    if constexpr (!IsUnitLower) {
      if (r == c)
        s_inv_diag[r] = T(1) / v;
    }
  }
  __syncthreads();

  for (std::size_t col = static_cast<std::size_t>(tid); col < N; col += 128) {
    if constexpr (IsUnitLower) {
      for (std::size_t i = 0; i < nb; ++i) {
        T sum = inv[(k0 + i) * N + col];
        for (std::size_t k = 0; k < i; ++k)
          sum = sl_fma(-s_tri[i][k], s_x[k][tid], sum);
        s_x[i][tid] = sum;
        inv[(k0 + i) * N + col] = sum;
      }
    } else {
      for (std::size_t ii = nb; ii-- > 0;) {
        T sum = inv[(k0 + ii) * N + col];
        for (std::size_t k = ii + 1; k < nb; ++k)
          sum = sl_fma(-s_tri[ii][k], s_x[k][tid], sum);
        sum *= s_inv_diag[ii];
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
  if (m >= M_mats)
    return;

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
    if (u_kk < 0.0)
      flip ^= 1;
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
    double ld_tot = 0.0, g_max = 0.0, g_min = INFINITY;
    int flips_tot = 0;
    for (int w = 0; w < 8; ++w) {
      ld_tot += s_ld[w];
      g_max = fmax(g_max, s_umax[w]);
      g_min = fmin(g_min, s_umin[w]);
      flips_tot += s_flips[w];
    }
    if constexpr (std::is_same_v<T, float>)
      ld_tot += static_cast<double>(log2_sum[m]) * kLn2;
    constexpr double kRelThresh = std::is_same_v<T, float> ? 5.0e-7 : 1.0e-13;
    constexpr double kAbsThresh = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
    const bool need_fp64 =
        (infos[m] != 0) || !isfinite(ld_tot) || !(g_min >= kRelThresh * g_max) || !(g_min >= kAbsThresh);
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

// Fused inverse equilibration unscaling + finiteness check + optional 32x33 SMEM transpose directly
// into `dst_out_all` (eliminating separate `transpose_batch_smem_kernel` and preserving `dst_out`
// intact for flagged `state == 1` / nonfinite matrices so `cooperative_fp64_rescue_kernel` succeeds!).
template <typename T, bool TransposeOut>
__global__ __launch_bounds__(256) void finalize_and_copy_inv_kernel(std::size_t M_mats,
                                                                    std::size_t N,
                                                                    T* src_inv_all,
                                                                    T* dst_out_all,
                                                                    const int* __restrict__ inv_infos,
                                                                    const int* __restrict__ e_row,
                                                                    const int* __restrict__ e_col,
                                                                    int* __restrict__ state_inout,
                                                                    int* __restrict__ fp64_count,
                                                                    int* __restrict__ fp64_list) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;
  T* src = src_inv_all + m * nn;
  T* dst = dst_out_all + m * nn;

  const int st = state_inout[m];
  if (st == 2) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
      dst[idx] = T(0);
    return;
  }
  if (st == 1)
    return;

  bool nonfinite_loc = (inv_infos != nullptr && inv_infos[m] != 0);
  if constexpr (std::is_same_v<T, float>) {
    const int* er_m = e_row + m * N;
    const int* ec_m = e_col + m * N;
    for (std::size_t r = static_cast<std::size_t>(warp_id); r < N; r += 8) {
      const int ec_r = ec_m[r];
      float* sr = src + r * N;
      for (std::size_t c = static_cast<std::size_t>(lane); c < N; c += 32) {
        const float v = ldexpf(sr[c], -(ec_r + er_m[c]));
        if (!isfinite(v))
          nonfinite_loc = true;
        sr[c] = v;
      }
    }
  } else {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      if (!isfinite(src[idx]))
        nonfinite_loc = true;
    }
  }
  if (__syncthreads_or(nonfinite_loc)) {
    if (tid == 0) {
      state_inout[m] = 1;
      const int slot = atomicAdd(fp64_count, 1);
      fp64_list[slot] = static_cast<int>(m);
    }
    return;
  }

  if constexpr (TransposeOut) {
    __shared__ T s_tile[32][33];
    for (std::size_t i0 = 0; i0 < N; i0 += 32) {
      for (std::size_t j0 = 0; j0 < N; j0 += 32) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const std::size_t r = i0 + static_cast<std::size_t>(warp_id + u * 8);
          const std::size_t c = j0 + static_cast<std::size_t>(lane);
          if (r < N && c < N)
            s_tile[warp_id + u * 8][lane] = src[r * N + c];
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const std::size_t r = j0 + static_cast<std::size_t>(warp_id + u * 8);
          const std::size_t c = i0 + static_cast<std::size_t>(lane);
          if (r < N && c < N)
            dst[r * N + c] = s_tile[lane][warp_id + u * 8];
        }
        __syncthreads();
      }
    }
  } else if (dst != src) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
      dst[idx] = src[idx];
  }
}

template <typename T, bool TransposeOut = false>
__global__ __launch_bounds__(256) void cooperative_fp64_rescue_kernel(std::size_t N,
                                                                      const T* full_A,
                                                                      const int* __restrict__ fp64_count,
                                                                      const int* __restrict__ fp64_list,
                                                                      double* __restrict__ rescue_lu_pool,
                                                                      double* __restrict__ rescue_work_pool,
                                                                      int* __restrict__ rescue_piv_pool,
                                                                      double* __restrict__ signs_out,
                                                                      double* __restrict__ logdets_out,
                                                                      T* ainv_out) {
  const int total_flagged = *fp64_count;
  if (static_cast<int>(blockIdx.x) >= total_flagged)
    return;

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

  constexpr double kMinPivot = 1.0e-300;

  for (int q = static_cast<int>(blockIdx.x); q < total_flagged; q += static_cast<int>(gridDim.x)) {
    const std::size_t m = static_cast<std::size_t>(fp64_list[q]);
    const T* src = full_A + m * nn;

    bool nonfinite_loc = false;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      const double v = static_cast<double>(src[idx]);
      if (!isfinite(v))
        nonfinite_loc = true;
      lu[idx] = v;
    }
    for (std::size_t i = static_cast<std::size_t>(tid); i < N; i += 256)
      piv[i] = static_cast<int>(i);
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
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
          inv[idx] = T(0);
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
        if (isnan(ov) || (!isnan(best_v) && (ov > best_v || (ov == best_v && orow < best_r)))) {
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
          if (isnan(s_max[w]) || (!isnan(gmax) && (s_max[w] > gmax || (s_max[w] == gmax && s_idx[w] < grow)))) {
            gmax = s_max[w];
            grow = s_idx[w];
          }
        }
        if (!(gmax >= kMinPivot) || !isfinite(gmax)) {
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
      if (s_sing != 0)
        break;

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
      if (tid == 0 && diag < 0.0)
        s_sign = -s_sign;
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
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
          inv[idx] = T(0);
      }
      __syncthreads();
      continue;
    }

    double ld_loc = 0.0;
    for (std::size_t k = static_cast<std::size_t>(tid); k < N; k += 256) {
      ld_loc += log(fabs(lu[k * N + k]));
    }
    ld_loc = warp_sum_f64(ld_loc);
    if (lane == 0)
      s_max[warp_id] = ld_loc;
    __syncthreads();
    if (tid == 0) {
      double ld_tot = 0.0;
      for (int w = 0; w < 8; ++w)
        ld_tot += s_max[w];
      s_max[0] = ld_tot;
      if (isfinite(ld_tot)) {
        signs_out[m] = static_cast<double>(s_sign);
        logdets_out[m] = ld_tot;
      } else {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
      }
    }
    __syncthreads();

    if (ainv_out != nullptr) {
      bool nonfinite_lu = !isfinite(s_max[0]);
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        if (!isfinite(lu[idx]))
          nonfinite_lu = true;
      }
      const bool dense = __syncthreads_or(nonfinite_lu);
      for (std::size_t col = static_cast<std::size_t>(tid); col < N; col += 256) {
        const std::size_t first = dense ? 0 : (col - (col & 31u));
        for (std::size_t r = first; r < N; ++r) {
          double y = (r == col) ? 1.0 : 0.0;
          for (std::size_t k = first; k < r; ++k)
            y = fma(-lu[r * N + k], work[k * N + col], y);
          work[r * N + col] = y;
        }
        for (std::size_t r = N; r-- > 0;) {
          double x = (r < first) ? 0.0 : work[r * N + col];
          for (std::size_t k = r + 1; k < N; ++k)
            x = fma(-lu[r * N + k], work[k * N + col], x);
          work[r * N + col] = x / lu[r * N + r];
        }
      }
      __syncthreads();
      bool bad_cast = !isfinite(s_max[0]);
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
        if (!isfinite(static_cast<T>(work[idx])))
          bad_cast = true;
      }
      T* inv = ainv_out + m * nn;
      if (__syncthreads_or(bad_cast)) {
        if (tid == 0) {
          signs_out[m] = 0.0;
          logdets_out[m] = -INFINITY;
        }
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256)
          inv[idx] = T(0);
      } else {
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
          const std::size_t r = idx / N;
          const std::size_t c = static_cast<std::size_t>(piv[idx % N]);
          if constexpr (TransposeOut) {
            inv[c * N + r] = static_cast<T>(work[idx]);
          } else {
            inv[r * N + c] = static_cast<T>(work[idx]);
          }
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ __launch_bounds__(256) void transpose_batch_smem_kernel(std::size_t M_mats,
                                                                   std::size_t N,
                                                                   const T* __restrict__ src_all,
                                                                   T* __restrict__ dst_all) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.z);
  if (m >= M_mats)
    return;
  const std::size_t i0 = static_cast<std::size_t>(blockIdx.y) * 32;
  const std::size_t j0 = static_cast<std::size_t>(blockIdx.x) * 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 5;
  const int tx = tid & 31;

  __shared__ T s_tile[32][33];
  const std::size_t nn = N * N;
  const T* src = src_all + m * nn;
  T* dst = dst_all + m * nn;

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const std::size_t r = i0 + static_cast<std::size_t>(ty + u * 8);
    const std::size_t c = j0 + static_cast<std::size_t>(tx);
    if (r < N && c < N)
      s_tile[ty + u * 8][tx] = src[r * N + c];
  }
  __syncthreads();

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const std::size_t r = j0 + static_cast<std::size_t>(ty + u * 8);
    const std::size_t c = i0 + static_cast<std::size_t>(tx);
    if (r < N && c < N)
      dst[r * N + c] = s_tile[tx][ty + u * 8];
  }
}

template <typename T>
inline std::size_t compute_large_max_batch(std::size_t ne) {
  constexpr std::size_t kTargetLuBytes = 256ULL << 20;
  const std::size_t bytes_per_mat = ne * ne * sizeof(T) + 4 * ne * sizeof(int) + 64;
  return std::max<std::size_t>(64,
                               std::min<std::size_t>(4096, kTargetLuBytes / std::max<std::size_t>(1, bytes_per_mat)));
}

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 800) || (__CUDA_ARCH__ >= 900))
#define FIR_SLATER_HAS_DMMA 1
#else
#define FIR_SLATER_HAS_DMMA 0
#endif

#if FIR_SLATER_HAS_DMMA
__device__ __forceinline__ void sl_mma_m8n8k4_f64(double& d0, double& d1, double a0, double b0, double c0, double c1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
      "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
      : "=d"(d0), "=d"(d1)
      : "d"(a0), "d"(b0), "d"(c0), "d"(c1));
}
#endif

template <typename T>
__host__ __device__ constexpr std::size_t fir_block_lu_ld(std::size_t ne) {
  if constexpr (std::is_same_v<T, double>) {
    // Always `>= ne` and `=== 4 (mod 8)` => 0 SMEM bank conflicts on `DMMA.884` `a` & `b` loads!
    return ((ne + std::size_t{3}) & ~std::size_t{7}) + std::size_t{4};
  } else {
    return ne | std::size_t{1};
  }
}

template <typename T>
__host__ __device__ constexpr std::size_t fir_block_panel_ld() {
  // FP64: `20 === 4 (mod 8)` => 0 bank conflicts on `DMMA.884` `b` loads;
  // FP32: `16` => 16B-aligned `float4` `LDS.128` with 0 bank conflicts!
  return std::is_same_v<T, double> ? std::size_t{20} : std::size_t{16};
}

template <typename T>
constexpr std::size_t block_lu_only_smem_bytes(std::size_t ne) {
  const std::size_t ld = fir_block_lu_ld<T>(ne);
  const std::size_t lu_bytes = (ne * ld * sizeof(T) + std::size_t{15}) & ~std::size_t{15};
  return lu_bytes + std::size_t{16} + std::size_t{8} * sizeof(int);
}

template <typename T>
constexpr std::size_t block_lu_inv_smem_bytes(std::size_t ne) {
  const std::size_t ld = fir_block_lu_ld<T>(ne);
  const std::size_t pld = fir_block_panel_ld<T>();
  const std::size_t lu_bytes = (ne * ld * sizeof(T) + std::size_t{15}) & ~std::size_t{15};
  const std::size_t panel_bytes = (ne * pld * sizeof(T) + std::size_t{15}) & ~std::size_t{15};
  return lu_bytes + panel_bytes + std::size_t{16} + (std::size_t{2} * ne + std::size_t{8}) * sizeof(int);
}

// Single-kernel 256-thread zero-spill SMEM panel-blocked LU (`kNB = 16`) for `eval_log_psi`
// (`ainv == nullptr`) supporting dynamic `N` up to A100 164KB opt-in SMEM (`N <= 140` FP64,
// `N <= 200` FP32): uses `sm_80` FP64 Tensor Cores (`DMMA.884`, 19.5 TFLOPs!) and FP32 `4x4`
// register-tiled Schur updates, with FP64 logdet sum and near-singular FP64 rescue flag!
template <typename T>
__global__ __launch_bounds__(256) void fir_block_slogdet_only_kernel(std::size_t M_mats,
                                                                     unsigned int N,
                                                                     const T* __restrict__ full_A,
                                                                     double* __restrict__ signs_out,
                                                                     double* __restrict__ logdets_out,
                                                                     int* __restrict__ fp64_count,
                                                                     int* __restrict__ fp64_list) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);  // 0..255
  const unsigned int wid = tid >> 5;                                // 0..7
  const unsigned int lane = tid & 31u;                              // 0..31
  const unsigned int nn = N * N;
  const unsigned int LD = static_cast<unsigned int>(fir_block_lu_ld<T>(N));
  constexpr unsigned int kNB = 16u;

  extern __shared__ unsigned char smem_raw[];
  T* lu = reinterpret_cast<T*>(smem_raw);
  const std::size_t lu_bytes = (static_cast<std::size_t>(N) * LD * sizeof(T) + std::size_t{15}) & ~std::size_t{15};
  T* s_inv_diag = reinterpret_cast<T*>(smem_raw + lu_bytes);
  int* s_meta = reinterpret_cast<int*>(smem_raw + lu_bytes + std::size_t{16});  // [0]=piv_r,[1]=sgn,[2]=sing

  const T* mat = full_A + m * static_cast<std::size_t>(nn);
  bool bad_input = false;
  for (unsigned int r = wid; r < N; r += 8u) {
    const T* src = mat + r * N;
    T* dst = lu + r * LD;
    for (unsigned int c = lane; c < N; c += 32u) {
      const T v = src[c];
      if (!isfinite(v))
        bad_input = true;
      dst[c] = v;
    }
  }
  if (tid == 0u) {
    s_meta[1] = 1;
    s_meta[2] = 0;
  }
  if (__syncthreads_or(bad_input)) {
    if (tid == 0u) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    return;
  }

  constexpr double kMinPivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;

  for (unsigned int k0 = 0u; k0 < N; k0 += kNB) {
    const unsigned int nb = ((N - k0) < kNB) ? (N - k0) : kNB;
    const unsigned int col_end = k0 + nb;

    for (unsigned int p = 0u; p < nb; ++p) {
      const unsigned int k = k0 + p;

      if (wid == 0u) {
        T best_v = T(-1);
        int best_r = static_cast<int>(k);
        for (unsigned int r = k + lane; r < N; r += 32u) {
          const T v = sl_fabs(lu[r * LD + k]);
          if (v > best_v || (v == best_v && static_cast<int>(r) < best_r)) {
            best_v = v;
            best_r = static_cast<int>(r);
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const T ov = __shfl_xor_sync(kFullWarpMask, best_v, off);
          const int orow = __shfl_xor_sync(kFullWarpMask, best_r, off);
          if (isnan(ov) || (!isnan(best_v) && (ov > best_v || (ov == best_v && orow < best_r)))) {
            best_v = ov;
            best_r = orow;
          }
        }
        if (lane == 0u) {
          const double bv = static_cast<double>(best_v);
          if (!(bv >= kMinPivot) || !isfinite(bv)) {
            s_meta[2] = 1;
          } else {
            s_meta[0] = best_r;
            if (best_r != static_cast<int>(k))
              s_meta[1] = -s_meta[1];
            const T diag = lu[static_cast<unsigned int>(best_r) * LD + k];
            if (diag < T(0))
              s_meta[1] = -s_meta[1];
            s_inv_diag[0] = T(1) / diag;
          }
        }
      }
      __syncthreads();

      if (s_meta[2] != 0) {
        if constexpr (std::is_same_v<T, float>) {
          if (fp64_count != nullptr) {
            if (tid == 0u) {
              const int slot = atomicAdd(fp64_count, 1);
              fp64_list[slot] = static_cast<int>(m);
            }
            return;
          }
        }
        if (tid == 0u) {
          signs_out[m] = 0.0;
          logdets_out[m] = -INFINITY;
        }
        return;
      }

      const unsigned int p_row = static_cast<unsigned int>(s_meta[0]);
      if (p_row != k) {
        for (unsigned int c = k0 + tid; c < N; c += 256u) {
          const T tmp = lu[k * LD + c];
          lu[k * LD + c] = lu[p_row * LD + c];
          lu[p_row * LD + c] = tmp;
        }
        __syncthreads();
      }

      const T inv_d = s_inv_diag[0];
      for (unsigned int r = k + 1u + tid; r < N; r += 256u) {
        const T f = lu[r * LD + k] * inv_d;
        lu[r * LD + k] = f;
        for (unsigned int c = k + 1u; c < col_end; ++c) {
          lu[r * LD + c] = sl_fma(-f, lu[k * LD + c], lu[r * LD + c]);
        }
      }
      __syncthreads();
    }

    if (col_end < N) {
      // 1b. Unit-lower triangular solve `L_11 U_12 = A_12` (`nb == 16`, coalesced across columns).
      for (unsigned int c = col_end + tid; c < N; c += 256u) {
        for (unsigned int i = 1u; i < kNB; ++i) {
          T acc = lu[(k0 + i) * LD + c];
          const T* l_row = lu + (k0 + i) * LD + k0;
          for (unsigned int j = 0u; j < i; ++j) {
            acc = sl_fma(-l_row[j], lu[(k0 + j) * LD + c], acc);
          }
          lu[(k0 + i) * LD + c] = acc;
        }
      }
      __syncthreads();

      // 1c. Blocked Schur `A_22 -= L_21 @ U_12` (`kNB = 16`):
      //     FP64 `sm_80+`: `DMMA.884` 16x16 warp tiles; FP32: 4x4/2x4 warp tiles; FP64 SIMT: 2x4.
      const unsigned int rem = N - col_end;
#if FIR_SLATER_HAS_DMMA
      if constexpr (std::is_same_v<T, double>) {
        const unsigned int g = lane >> 2;
        const unsigned int t = lane & 3u;
        const unsigned int n_rt = (rem + 15u) >> 4;
        const unsigned int n_ct = n_rt;
        const unsigned int n_tiles = n_rt * n_ct;
        for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
          const unsigned int tr = tile / n_ct;
          const unsigned int tc = tile - tr * n_ct;
          const unsigned int r0 = col_end + (tr << 4);
          const unsigned int c0 = col_end + (tc << 4);
          const unsigned int ra0 = r0 + g;
          const unsigned int ra1 = r0 + 8u + g;
          const unsigned int cc0 = c0 + (t << 1);
          const unsigned int cc1 = cc0 + 1u;
          const unsigned int cc2 = cc0 + 8u;
          const unsigned int cc3 = cc2 + 1u;
          const bool hr0 = (ra0 < N), hr1 = (ra1 < N);
          const bool hc0 = (cc0 < N), hc1 = (cc1 < N), hc2 = (cc2 < N), hc3 = (cc3 < N);
          const bool hb0 = (c0 + g < N), hb1 = (c0 + 8u + g < N);

          double d00 = (hr0 && hc0) ? lu[ra0 * LD + cc0] : 0.0;
          double d01 = (hr0 && hc1) ? lu[ra0 * LD + cc1] : 0.0;
          double d02 = (hr0 && hc2) ? lu[ra0 * LD + cc2] : 0.0;
          double d03 = (hr0 && hc3) ? lu[ra0 * LD + cc3] : 0.0;
          double d10 = (hr1 && hc0) ? lu[ra1 * LD + cc0] : 0.0;
          double d11 = (hr1 && hc1) ? lu[ra1 * LD + cc1] : 0.0;
          double d12 = (hr1 && hc2) ? lu[ra1 * LD + cc2] : 0.0;
          double d13 = (hr1 && hc3) ? lu[ra1 * LD + cc3] : 0.0;

#pragma unroll
          for (unsigned int j = 0u; j < kNB; j += 4u) {
            const unsigned int kj = k0 + j + t;
            const double a0 = hr0 ? -lu[ra0 * LD + kj] : 0.0;
            const double a1 = hr1 ? -lu[ra1 * LD + kj] : 0.0;
            const double b0 = hb0 ? lu[kj * LD + (c0 + g)] : 0.0;
            const double b1 = hb1 ? lu[kj * LD + (c0 + 8u + g)] : 0.0;
            sl_mma_m8n8k4_f64(d00, d01, a0, b0, d00, d01);
            sl_mma_m8n8k4_f64(d02, d03, a0, b1, d02, d03);
            sl_mma_m8n8k4_f64(d10, d11, a1, b0, d10, d11);
            sl_mma_m8n8k4_f64(d12, d13, a1, b1, d12, d13);
          }

          if (hr0) {
            if (hc0)
              lu[ra0 * LD + cc0] = d00;
            if (hc1)
              lu[ra0 * LD + cc1] = d01;
            if (hc2)
              lu[ra0 * LD + cc2] = d02;
            if (hc3)
              lu[ra0 * LD + cc3] = d03;
          }
          if (hr1) {
            if (hc0)
              lu[ra1 * LD + cc0] = d10;
            if (hc1)
              lu[ra1 * LD + cc1] = d11;
            if (hc2)
              lu[ra1 * LD + cc2] = d12;
            if (hc3)
              lu[ra1 * LD + cc3] = d13;
          }
        }
      } else
#endif
      {
        const unsigned int wy = lane >> 2;  // 0..7
        const unsigned int wx = lane & 3u;  // 0..3
        if constexpr (std::is_same_v<T, float>) {
          if (rem > 48u) {
            const unsigned int n_rt = (rem + 31u) >> 5;
            const unsigned int n_ct = (rem + 15u) >> 4;
            const unsigned int n_tiles = n_rt * n_ct;
            for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
              const unsigned int tr = tile / n_ct;
              const unsigned int tc = tile - tr * n_ct;
              const unsigned int r0 = col_end + (tr << 5) + wy;
              const unsigned int r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
              const unsigned int c0 = col_end + (tc << 4) + wx;
              const unsigned int c1 = c0 + 4u, c2 = c0 + 8u, c3 = c0 + 12u;
              const bool hr0 = (r0 < N), hr1 = (r1 < N), hr2 = (r2 < N), hr3 = (r3 < N);
              const bool hc0 = (c0 < N), hc1 = (c1 < N), hc2 = (c2 < N), hc3 = (c3 < N);
              if (!hr0 || !hc0)
                continue;

              const T* lr0 = lu + r0 * LD + k0;
              const T* lr1 = hr1 ? (lu + r1 * LD + k0) : lr0;
              const T* lr2 = hr2 ? (lu + r2 * LD + k0) : lr0;
              const T* lr3 = hr3 ? (lu + r3 * LD + k0) : lr0;

              T a00 = lu[r0 * LD + c0];
              T a01 = hc1 ? lu[r0 * LD + c1] : T(0);
              T a02 = hc2 ? lu[r0 * LD + c2] : T(0);
              T a03 = hc3 ? lu[r0 * LD + c3] : T(0);

              T a10 = hr1 ? lu[r1 * LD + c0] : T(0);
              T a11 = (hr1 && hc1) ? lu[r1 * LD + c1] : T(0);
              T a12 = (hr1 && hc2) ? lu[r1 * LD + c2] : T(0);
              T a13 = (hr1 && hc3) ? lu[r1 * LD + c3] : T(0);

              T a20 = hr2 ? lu[r2 * LD + c0] : T(0);
              T a21 = (hr2 && hc1) ? lu[r2 * LD + c1] : T(0);
              T a22 = (hr2 && hc2) ? lu[r2 * LD + c2] : T(0);
              T a23 = (hr2 && hc3) ? lu[r2 * LD + c3] : T(0);

              T a30 = hr3 ? lu[r3 * LD + c0] : T(0);
              T a31 = (hr3 && hc1) ? lu[r3 * LD + c1] : T(0);
              T a32 = (hr3 && hc2) ? lu[r3 * LD + c2] : T(0);
              T a33 = (hr3 && hc3) ? lu[r3 * LD + c3] : T(0);

#pragma unroll
              for (unsigned int j = 0u; j < kNB; ++j) {
                const T l0 = lr0[j], l1 = lr1[j], l2 = lr2[j], l3 = lr3[j];
                const T* uj = lu + (k0 + j) * LD;
                const T u0 = uj[c0];
                const T u1 = hc1 ? uj[c1] : T(0);
                const T u2 = hc2 ? uj[c2] : T(0);
                const T u3 = hc3 ? uj[c3] : T(0);

                a00 = sl_fma(-l0, u0, a00);
                a01 = sl_fma(-l0, u1, a01);
                a02 = sl_fma(-l0, u2, a02);
                a03 = sl_fma(-l0, u3, a03);
                a10 = sl_fma(-l1, u0, a10);
                a11 = sl_fma(-l1, u1, a11);
                a12 = sl_fma(-l1, u2, a12);
                a13 = sl_fma(-l1, u3, a13);
                a20 = sl_fma(-l2, u0, a20);
                a21 = sl_fma(-l2, u1, a21);
                a22 = sl_fma(-l2, u2, a22);
                a23 = sl_fma(-l2, u3, a23);
                a30 = sl_fma(-l3, u0, a30);
                a31 = sl_fma(-l3, u1, a31);
                a32 = sl_fma(-l3, u2, a32);
                a33 = sl_fma(-l3, u3, a33);
              }

              lu[r0 * LD + c0] = a00;
              if (hc1)
                lu[r0 * LD + c1] = a01;
              if (hc2)
                lu[r0 * LD + c2] = a02;
              if (hc3)
                lu[r0 * LD + c3] = a03;
              if (hr1) {
                lu[r1 * LD + c0] = a10;
                if (hc1)
                  lu[r1 * LD + c1] = a11;
                if (hc2)
                  lu[r1 * LD + c2] = a12;
                if (hc3)
                  lu[r1 * LD + c3] = a13;
              }
              if (hr2) {
                lu[r2 * LD + c0] = a20;
                if (hc1)
                  lu[r2 * LD + c1] = a21;
                if (hc2)
                  lu[r2 * LD + c2] = a22;
                if (hc3)
                  lu[r2 * LD + c3] = a23;
              }
              if (hr3) {
                lu[r3 * LD + c0] = a30;
                if (hc1)
                  lu[r3 * LD + c1] = a31;
                if (hc2)
                  lu[r3 * LD + c2] = a32;
                if (hc3)
                  lu[r3 * LD + c3] = a33;
              }
            }
          } else {
            const unsigned int n_rt = (rem + 15u) >> 4;
            const unsigned int n_ct = n_rt;
            const unsigned int n_tiles = n_rt * n_ct;
            for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
              const unsigned int tr = tile / n_ct;
              const unsigned int tc = tile - tr * n_ct;
              const unsigned int r0 = col_end + (tr << 4) + wy;
              const unsigned int r1 = r0 + 8u;
              const unsigned int c0 = col_end + (tc << 4) + wx;
              const unsigned int c1 = c0 + 4u, c2 = c0 + 8u, c3 = c0 + 12u;
              const bool hr0 = (r0 < N), hr1 = (r1 < N);
              const bool hc0 = (c0 < N), hc1 = (c1 < N), hc2 = (c2 < N), hc3 = (c3 < N);
              if (!hr0 || !hc0)
                continue;

              const T* lr0 = lu + r0 * LD + k0;
              const T* lr1 = hr1 ? (lu + r1 * LD + k0) : lr0;

              T a00 = lu[r0 * LD + c0];
              T a01 = hc1 ? lu[r0 * LD + c1] : T(0);
              T a02 = hc2 ? lu[r0 * LD + c2] : T(0);
              T a03 = hc3 ? lu[r0 * LD + c3] : T(0);
              T a10 = hr1 ? lu[r1 * LD + c0] : T(0);
              T a11 = (hr1 && hc1) ? lu[r1 * LD + c1] : T(0);
              T a12 = (hr1 && hc2) ? lu[r1 * LD + c2] : T(0);
              T a13 = (hr1 && hc3) ? lu[r1 * LD + c3] : T(0);

#pragma unroll
              for (unsigned int j = 0u; j < kNB; ++j) {
                const T l0 = lr0[j], l1 = lr1[j];
                const T* uj = lu + (k0 + j) * LD;
                const T u0 = uj[c0];
                const T u1 = hc1 ? uj[c1] : T(0);
                const T u2 = hc2 ? uj[c2] : T(0);
                const T u3 = hc3 ? uj[c3] : T(0);
                a00 = sl_fma(-l0, u0, a00);
                a01 = sl_fma(-l0, u1, a01);
                a02 = sl_fma(-l0, u2, a02);
                a03 = sl_fma(-l0, u3, a03);
                a10 = sl_fma(-l1, u0, a10);
                a11 = sl_fma(-l1, u1, a11);
                a12 = sl_fma(-l1, u2, a12);
                a13 = sl_fma(-l1, u3, a13);
              }

              lu[r0 * LD + c0] = a00;
              if (hc1)
                lu[r0 * LD + c1] = a01;
              if (hc2)
                lu[r0 * LD + c2] = a02;
              if (hc3)
                lu[r0 * LD + c3] = a03;
              if (hr1) {
                lu[r1 * LD + c0] = a10;
                if (hc1)
                  lu[r1 * LD + c1] = a11;
                if (hc2)
                  lu[r1 * LD + c2] = a12;
                if (hc3)
                  lu[r1 * LD + c3] = a13;
              }
            }
          }
        } else {
          const unsigned int n_rt = (rem + 15u) >> 4;
          const unsigned int n_ct = n_rt;
          const unsigned int n_tiles = n_rt * n_ct;
          for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
            const unsigned int tr = tile / n_ct;
            const unsigned int tc = tile - tr * n_ct;
            const unsigned int r0 = col_end + (tr << 4) + wy;
            const unsigned int r1 = r0 + 8u;
            const unsigned int c0 = col_end + (tc << 4) + wx;
            const unsigned int c1 = c0 + 4u, c2 = c0 + 8u, c3 = c0 + 12u;
            const bool hr0 = (r0 < N), hr1 = (r1 < N);
            const bool hc0 = (c0 < N), hc1 = (c1 < N), hc2 = (c2 < N), hc3 = (c3 < N);
            if (!hr0 || !hc0)
              continue;

            const T* lr0 = lu + r0 * LD + k0;
            const T* lr1 = hr1 ? (lu + r1 * LD + k0) : lr0;

            T a00 = lu[r0 * LD + c0];
            T a01 = hc1 ? lu[r0 * LD + c1] : T(0);
            T a02 = hc2 ? lu[r0 * LD + c2] : T(0);
            T a03 = hc3 ? lu[r0 * LD + c3] : T(0);
            T a10 = hr1 ? lu[r1 * LD + c0] : T(0);
            T a11 = (hr1 && hc1) ? lu[r1 * LD + c1] : T(0);
            T a12 = (hr1 && hc2) ? lu[r1 * LD + c2] : T(0);
            T a13 = (hr1 && hc3) ? lu[r1 * LD + c3] : T(0);

#pragma unroll
            for (unsigned int j = 0u; j < kNB; ++j) {
              const T l0 = lr0[j], l1 = lr1[j];
              const T* uj = lu + (k0 + j) * LD;
              const T u0 = uj[c0];
              const T u1 = hc1 ? uj[c1] : T(0);
              const T u2 = hc2 ? uj[c2] : T(0);
              const T u3 = hc3 ? uj[c3] : T(0);
              a00 = sl_fma(-l0, u0, a00);
              a01 = sl_fma(-l0, u1, a01);
              a02 = sl_fma(-l0, u2, a02);
              a03 = sl_fma(-l0, u3, a03);
              a10 = sl_fma(-l1, u0, a10);
              a11 = sl_fma(-l1, u1, a11);
              a12 = sl_fma(-l1, u2, a12);
              a13 = sl_fma(-l1, u3, a13);
            }

            lu[r0 * LD + c0] = a00;
            if (hc1)
              lu[r0 * LD + c1] = a01;
            if (hc2)
              lu[r0 * LD + c2] = a02;
            if (hc3)
              lu[r0 * LD + c3] = a03;
            if (hr1) {
              lu[r1 * LD + c0] = a10;
              if (hc1)
                lu[r1 * LD + c1] = a11;
              if (hc2)
                lu[r1 * LD + c2] = a12;
              if (hc3)
                lu[r1 * LD + c3] = a13;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  if (wid == 0u) {
    double ld_loc = 0.0;
    double u_max = 0.0;
    double u_min = INFINITY;
    for (unsigned int k = lane; k < N; k += 32u) {
      const double abs_u = fabs(static_cast<double>(lu[k * LD + k]));
      ld_loc += log(abs_u);
      u_max = fmax(u_max, abs_u);
      u_min = fmin(u_min, abs_u);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ld_loc += __shfl_xor_sync(kFullWarpMask, ld_loc, off);
      u_max = fmax(u_max, __shfl_xor_sync(kFullWarpMask, u_max, off));
      u_min = fmin(u_min, __shfl_xor_sync(kFullWarpMask, u_min, off));
    }
    if (lane == 0u) {
      if constexpr (std::is_same_v<T, float>) {
        const bool need_fp64 =
            !isfinite(ld_loc) || !(u_min >= 5.0e-7 * u_max) || !(u_min >= 1.0e-30) || (u_max > 1.0e35);
        if (need_fp64 && fp64_count != nullptr) {
          const int slot = atomicAdd(fp64_count, 1);
          fp64_list[slot] = static_cast<int>(m);
          return;
        }
      }
      if (!isfinite(ld_loc)) {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
      } else {
        signs_out[m] = static_cast<double>(s_meta[1]);
        logdets_out[m] = ld_loc;
      }
    }
  }
}

// Single-kernel 256-thread zero-spill SMEM LU + in-place DGETRI (`kNB = 16`: `U <- U^{-1}`,
// `X L = U^{-1}`), generalized for dynamic `N` up to A100 164KB opt-in SMEM (`N <= 132` FP64,
// `N <= 192` FP32): uses `sm_80` FP64 Tensor Cores (`DMMA.884`, 19.5 TFLOPs, 0 bank conflicts!)
// across ALL 3 GEMM phases (Schur 1c, TRTRI 2a, DGETRI 3b) and register-blocked `LDS.128` SIMT
// in FP32. Safe for `full_A_in == out_mat` and preserves `full_A_in[m]` for FP64 rescue!
template <typename T, bool TransposeOut>
__global__ __launch_bounds__(256) void fir_block_slogdet_inv_dgetri_kernel(std::size_t M_mats,
                                                                           unsigned int N,
                                                                           const T* full_A_in,
                                                                           T* out_mat,
                                                                           double* __restrict__ signs_out,
                                                                           double* __restrict__ logdets_out,
                                                                           int* __restrict__ fp64_count,
                                                                           int* __restrict__ fp64_list) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);  // 0..255
  const unsigned int wid = tid >> 5;                                // 0..7
  const unsigned int lane = tid & 31u;                              // 0..31
  const unsigned int ty16 = tid >> 4;                               // 0..15
  const unsigned int tx16 = tid & 15u;                              // 0..15
  const unsigned int nn = N * N;
  const unsigned int LD = static_cast<unsigned int>(fir_block_lu_ld<T>(N));
  constexpr unsigned int kNB = 16u;
  constexpr unsigned int kPanelLD = static_cast<unsigned int>(fir_block_panel_ld<T>());

  extern __shared__ unsigned char smem_raw[];
  T* lu = reinterpret_cast<T*>(smem_raw);
  const std::size_t lu_bytes = (static_cast<std::size_t>(N) * LD * sizeof(T) + std::size_t{15}) & ~std::size_t{15};
  const std::size_t panel_bytes =
      (static_cast<std::size_t>(N) * kPanelLD * sizeof(T) + std::size_t{15}) & ~std::size_t{15};
  T* s_panel = reinterpret_cast<T*>(smem_raw + lu_bytes);
  T* s_inv_diag = reinterpret_cast<T*>(smem_raw + lu_bytes + panel_bytes);
  int* s_piv = reinterpret_cast<int*>(smem_raw + lu_bytes + panel_bytes + std::size_t{16});
  int* s_inv_piv = s_piv + N;
  int* s_meta = s_inv_piv + N;  // [0]=piv_r, [1]=sgn, [2]=sing_or_rescue

  const T* src_mat = full_A_in + m * static_cast<std::size_t>(nn);
  T* dst_mat = out_mat + m * static_cast<std::size_t>(nn);

  bool bad_input = false;
  for (unsigned int r = wid; r < N; r += 8u) {
    const T* src = src_mat + r * N;
    T* dst = lu + r * LD;
    for (unsigned int c = lane; c < N; c += 32u) {
      const T v = src[c];
      if (!isfinite(v))
        bad_input = true;
      dst[c] = v;
    }
  }
  for (unsigned int i = tid; i < N; i += 256u)
    s_piv[i] = static_cast<int>(i);
  if (tid == 0u) {
    s_meta[1] = 1;
    s_meta[2] = 0;
  }
  if (__syncthreads_or(bad_input)) {
    if (tid == 0u) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    for (unsigned int idx = tid; idx < nn; idx += 256u)
      dst_mat[idx] = T(0);
    return;
  }

  // Phase 1: Panel-Blocked LU (`kNB = 16`)
  constexpr double kMinPivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;

  for (unsigned int k0 = 0u; k0 < N; k0 += kNB) {
    const unsigned int nb = ((N - k0) < kNB) ? (N - k0) : kNB;
    const unsigned int col_end = k0 + nb;

    for (unsigned int p = 0u; p < nb; ++p) {
      const unsigned int k = k0 + p;

      if (wid == 0u) {
        T best_v = T(-1);
        int best_r = static_cast<int>(k);
        for (unsigned int r = k + lane; r < N; r += 32u) {
          const T v = sl_fabs(lu[r * LD + k]);
          if (v > best_v || (v == best_v && static_cast<int>(r) < best_r)) {
            best_v = v;
            best_r = static_cast<int>(r);
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const T ov = __shfl_xor_sync(kFullWarpMask, best_v, off);
          const int orow = __shfl_xor_sync(kFullWarpMask, best_r, off);
          if (isnan(ov) || (!isnan(best_v) && (ov > best_v || (ov == best_v && orow < best_r)))) {
            best_v = ov;
            best_r = orow;
          }
        }
        if (lane == 0u) {
          const double bv = static_cast<double>(best_v);
          if (!(bv >= kMinPivot) || !isfinite(bv)) {
            s_meta[2] = 1;
          } else {
            s_meta[0] = best_r;
            if (best_r != static_cast<int>(k)) {
              s_meta[1] = -s_meta[1];
              const int tp = s_piv[k];
              s_piv[k] = s_piv[best_r];
              s_piv[best_r] = tp;
            }
            const T diag = lu[static_cast<unsigned int>(best_r) * LD + k];
            if (diag < T(0))
              s_meta[1] = -s_meta[1];
            s_inv_diag[0] = T(1) / diag;
          }
        }
      }
      __syncthreads();

      if (s_meta[2] != 0) {
        if constexpr (std::is_same_v<T, float>) {
          if (fp64_count != nullptr) {
            if (tid == 0u) {
              const int slot = atomicAdd(fp64_count, 1);
              fp64_list[slot] = static_cast<int>(m);
            }
            return;
          }
        }
        if (tid == 0u) {
          signs_out[m] = 0.0;
          logdets_out[m] = -INFINITY;
        }
        for (unsigned int idx = tid; idx < nn; idx += 256u)
          dst_mat[idx] = T(0);
        return;
      }

      const unsigned int p_row = static_cast<unsigned int>(s_meta[0]);
      if (p_row != k) {
        for (unsigned int c = tid; c < N; c += 256u) {
          const T tmp = lu[k * LD + c];
          lu[k * LD + c] = lu[p_row * LD + c];
          lu[p_row * LD + c] = tmp;
        }
        __syncthreads();
      }

      const T inv_d = s_inv_diag[0];
      for (unsigned int r = k + 1u + tid; r < N; r += 256u) {
        const T f = lu[r * LD + k] * inv_d;
        lu[r * LD + k] = f;
        for (unsigned int c = k + 1u; c < col_end; ++c) {
          lu[r * LD + c] = sl_fma(-f, lu[k * LD + c], lu[r * LD + c]);
        }
      }
      __syncthreads();
    }

    if (col_end < N) {
      // 1b. Unit-lower triangular solve `L_11 U_12 = A_12` (`nb == 16`).
      for (unsigned int c = col_end + tid; c < N; c += 256u) {
        for (unsigned int i = 1u; i < kNB; ++i) {
          T acc = lu[(k0 + i) * LD + c];
          const T* l_row = lu + (k0 + i) * LD + k0;
          for (unsigned int j = 0u; j < i; ++j) {
            acc = sl_fma(-l_row[j], lu[(k0 + j) * LD + c], acc);
          }
          lu[(k0 + i) * LD + c] = acc;
        }
      }
      __syncthreads();

      // 1c. Blocked Schur `A_22 -= L_21 @ U_12` (`kNB = 16`)
      const unsigned int rem = N - col_end;
#if FIR_SLATER_HAS_DMMA
      if constexpr (std::is_same_v<T, double>) {
        const unsigned int g = lane >> 2;
        const unsigned int t = lane & 3u;
        const unsigned int n_rt = (rem + 15u) >> 4;
        const unsigned int n_ct = n_rt;
        const unsigned int n_tiles = n_rt * n_ct;
        for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
          const unsigned int tr = tile / n_ct;
          const unsigned int tc = tile - tr * n_ct;
          const unsigned int r0 = col_end + (tr << 4);
          const unsigned int c0 = col_end + (tc << 4);
          const unsigned int ra0 = r0 + g;
          const unsigned int ra1 = r0 + 8u + g;
          const unsigned int cc0 = c0 + (t << 1);
          const unsigned int cc1 = cc0 + 1u;
          const unsigned int cc2 = cc0 + 8u;
          const unsigned int cc3 = cc2 + 1u;
          const bool hr0 = (ra0 < N), hr1 = (ra1 < N);
          const bool hc0 = (cc0 < N), hc1 = (cc1 < N), hc2 = (cc2 < N), hc3 = (cc3 < N);
          const bool hb0 = (c0 + g < N), hb1 = (c0 + 8u + g < N);

          double d00 = (hr0 && hc0) ? lu[ra0 * LD + cc0] : 0.0;
          double d01 = (hr0 && hc1) ? lu[ra0 * LD + cc1] : 0.0;
          double d02 = (hr0 && hc2) ? lu[ra0 * LD + cc2] : 0.0;
          double d03 = (hr0 && hc3) ? lu[ra0 * LD + cc3] : 0.0;
          double d10 = (hr1 && hc0) ? lu[ra1 * LD + cc0] : 0.0;
          double d11 = (hr1 && hc1) ? lu[ra1 * LD + cc1] : 0.0;
          double d12 = (hr1 && hc2) ? lu[ra1 * LD + cc2] : 0.0;
          double d13 = (hr1 && hc3) ? lu[ra1 * LD + cc3] : 0.0;

#pragma unroll
          for (unsigned int j = 0u; j < kNB; j += 4u) {
            const unsigned int kj = k0 + j + t;
            const double a0 = hr0 ? -lu[ra0 * LD + kj] : 0.0;
            const double a1 = hr1 ? -lu[ra1 * LD + kj] : 0.0;
            const double b0 = hb0 ? lu[kj * LD + (c0 + g)] : 0.0;
            const double b1 = hb1 ? lu[kj * LD + (c0 + 8u + g)] : 0.0;
            sl_mma_m8n8k4_f64(d00, d01, a0, b0, d00, d01);
            sl_mma_m8n8k4_f64(d02, d03, a0, b1, d02, d03);
            sl_mma_m8n8k4_f64(d10, d11, a1, b0, d10, d11);
            sl_mma_m8n8k4_f64(d12, d13, a1, b1, d12, d13);
          }

          if (hr0) {
            if (hc0)
              lu[ra0 * LD + cc0] = d00;
            if (hc1)
              lu[ra0 * LD + cc1] = d01;
            if (hc2)
              lu[ra0 * LD + cc2] = d02;
            if (hc3)
              lu[ra0 * LD + cc3] = d03;
          }
          if (hr1) {
            if (hc0)
              lu[ra1 * LD + cc0] = d10;
            if (hc1)
              lu[ra1 * LD + cc1] = d11;
            if (hc2)
              lu[ra1 * LD + cc2] = d12;
            if (hc3)
              lu[ra1 * LD + cc3] = d13;
          }
        }
      } else
#endif
      {
        const unsigned int wy = lane >> 2;
        const unsigned int wx = lane & 3u;
        if constexpr (std::is_same_v<T, float>) {
          if (rem > 48u) {
            const unsigned int n_rt = (rem + 31u) >> 5;
            const unsigned int n_ct = (rem + 15u) >> 4;
            const unsigned int n_tiles = n_rt * n_ct;
            for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
              const unsigned int tr = tile / n_ct;
              const unsigned int tc = tile - tr * n_ct;
              const unsigned int r0 = col_end + (tr << 5) + wy;
              const unsigned int r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
              const unsigned int c0 = col_end + (tc << 4) + wx;
              const unsigned int c1 = c0 + 4u, c2 = c0 + 8u, c3 = c0 + 12u;
              const bool hr0 = (r0 < N), hr1 = (r1 < N), hr2 = (r2 < N), hr3 = (r3 < N);
              const bool hc0 = (c0 < N), hc1 = (c1 < N), hc2 = (c2 < N), hc3 = (c3 < N);
              if (!hr0 || !hc0)
                continue;

              const T* lr0 = lu + r0 * LD + k0;
              const T* lr1 = hr1 ? (lu + r1 * LD + k0) : lr0;
              const T* lr2 = hr2 ? (lu + r2 * LD + k0) : lr0;
              const T* lr3 = hr3 ? (lu + r3 * LD + k0) : lr0;

              T a00 = lu[r0 * LD + c0];
              T a01 = hc1 ? lu[r0 * LD + c1] : T(0);
              T a02 = hc2 ? lu[r0 * LD + c2] : T(0);
              T a03 = hc3 ? lu[r0 * LD + c3] : T(0);
              T a10 = hr1 ? lu[r1 * LD + c0] : T(0);
              T a11 = (hr1 && hc1) ? lu[r1 * LD + c1] : T(0);
              T a12 = (hr1 && hc2) ? lu[r1 * LD + c2] : T(0);
              T a13 = (hr1 && hc3) ? lu[r1 * LD + c3] : T(0);
              T a20 = hr2 ? lu[r2 * LD + c0] : T(0);
              T a21 = (hr2 && hc1) ? lu[r2 * LD + c1] : T(0);
              T a22 = (hr2 && hc2) ? lu[r2 * LD + c2] : T(0);
              T a23 = (hr2 && hc3) ? lu[r2 * LD + c3] : T(0);
              T a30 = hr3 ? lu[r3 * LD + c0] : T(0);
              T a31 = (hr3 && hc1) ? lu[r3 * LD + c1] : T(0);
              T a32 = (hr3 && hc2) ? lu[r3 * LD + c2] : T(0);
              T a33 = (hr3 && hc3) ? lu[r3 * LD + c3] : T(0);

#pragma unroll
              for (unsigned int j = 0u; j < kNB; ++j) {
                const T l0 = lr0[j], l1 = lr1[j], l2 = lr2[j], l3 = lr3[j];
                const T* uj = lu + (k0 + j) * LD;
                const T u0 = uj[c0];
                const T u1 = hc1 ? uj[c1] : T(0);
                const T u2 = hc2 ? uj[c2] : T(0);
                const T u3 = hc3 ? uj[c3] : T(0);
                a00 = sl_fma(-l0, u0, a00);
                a01 = sl_fma(-l0, u1, a01);
                a02 = sl_fma(-l0, u2, a02);
                a03 = sl_fma(-l0, u3, a03);
                a10 = sl_fma(-l1, u0, a10);
                a11 = sl_fma(-l1, u1, a11);
                a12 = sl_fma(-l1, u2, a12);
                a13 = sl_fma(-l1, u3, a13);
                a20 = sl_fma(-l2, u0, a20);
                a21 = sl_fma(-l2, u1, a21);
                a22 = sl_fma(-l2, u2, a22);
                a23 = sl_fma(-l2, u3, a23);
                a30 = sl_fma(-l3, u0, a30);
                a31 = sl_fma(-l3, u1, a31);
                a32 = sl_fma(-l3, u2, a32);
                a33 = sl_fma(-l3, u3, a33);
              }

              lu[r0 * LD + c0] = a00;
              if (hc1)
                lu[r0 * LD + c1] = a01;
              if (hc2)
                lu[r0 * LD + c2] = a02;
              if (hc3)
                lu[r0 * LD + c3] = a03;
              if (hr1) {
                lu[r1 * LD + c0] = a10;
                if (hc1)
                  lu[r1 * LD + c1] = a11;
                if (hc2)
                  lu[r1 * LD + c2] = a12;
                if (hc3)
                  lu[r1 * LD + c3] = a13;
              }
              if (hr2) {
                lu[r2 * LD + c0] = a20;
                if (hc1)
                  lu[r2 * LD + c1] = a21;
                if (hc2)
                  lu[r2 * LD + c2] = a22;
                if (hc3)
                  lu[r2 * LD + c3] = a23;
              }
              if (hr3) {
                lu[r3 * LD + c0] = a30;
                if (hc1)
                  lu[r3 * LD + c1] = a31;
                if (hc2)
                  lu[r3 * LD + c2] = a32;
                if (hc3)
                  lu[r3 * LD + c3] = a33;
              }
            }
          } else {
            const unsigned int n_rt = (rem + 15u) >> 4;
            const unsigned int n_ct = n_rt;
            const unsigned int n_tiles = n_rt * n_ct;
            for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
              const unsigned int tr = tile / n_ct;
              const unsigned int tc = tile - tr * n_ct;
              const unsigned int r0 = col_end + (tr << 4) + wy;
              const unsigned int r1 = r0 + 8u;
              const unsigned int c0 = col_end + (tc << 4) + wx;
              const unsigned int c1 = c0 + 4u, c2 = c0 + 8u, c3 = c0 + 12u;
              const bool hr0 = (r0 < N), hr1 = (r1 < N);
              const bool hc0 = (c0 < N), hc1 = (c1 < N), hc2 = (c2 < N), hc3 = (c3 < N);
              if (!hr0 || !hc0)
                continue;

              const T* lr0 = lu + r0 * LD + k0;
              const T* lr1 = hr1 ? (lu + r1 * LD + k0) : lr0;

              T a00 = lu[r0 * LD + c0];
              T a01 = hc1 ? lu[r0 * LD + c1] : T(0);
              T a02 = hc2 ? lu[r0 * LD + c2] : T(0);
              T a03 = hc3 ? lu[r0 * LD + c3] : T(0);
              T a10 = hr1 ? lu[r1 * LD + c0] : T(0);
              T a11 = (hr1 && hc1) ? lu[r1 * LD + c1] : T(0);
              T a12 = (hr1 && hc2) ? lu[r1 * LD + c2] : T(0);
              T a13 = (hr1 && hc3) ? lu[r1 * LD + c3] : T(0);

#pragma unroll
              for (unsigned int j = 0u; j < kNB; ++j) {
                const T l0 = lr0[j], l1 = lr1[j];
                const T* uj = lu + (k0 + j) * LD;
                const T u0 = uj[c0];
                const T u1 = hc1 ? uj[c1] : T(0);
                const T u2 = hc2 ? uj[c2] : T(0);
                const T u3 = hc3 ? uj[c3] : T(0);
                a00 = sl_fma(-l0, u0, a00);
                a01 = sl_fma(-l0, u1, a01);
                a02 = sl_fma(-l0, u2, a02);
                a03 = sl_fma(-l0, u3, a03);
                a10 = sl_fma(-l1, u0, a10);
                a11 = sl_fma(-l1, u1, a11);
                a12 = sl_fma(-l1, u2, a12);
                a13 = sl_fma(-l1, u3, a13);
              }

              lu[r0 * LD + c0] = a00;
              if (hc1)
                lu[r0 * LD + c1] = a01;
              if (hc2)
                lu[r0 * LD + c2] = a02;
              if (hc3)
                lu[r0 * LD + c3] = a03;
              if (hr1) {
                lu[r1 * LD + c0] = a10;
                if (hc1)
                  lu[r1 * LD + c1] = a11;
                if (hc2)
                  lu[r1 * LD + c2] = a12;
                if (hc3)
                  lu[r1 * LD + c3] = a13;
              }
            }
          }
        } else {
          const unsigned int n_rt = (rem + 15u) >> 4;
          const unsigned int n_ct = n_rt;
          const unsigned int n_tiles = n_rt * n_ct;
          for (unsigned int tile = wid; tile < n_tiles; tile += 8u) {
            const unsigned int tr = tile / n_ct;
            const unsigned int tc = tile - tr * n_ct;
            const unsigned int r0 = col_end + (tr << 4) + wy;
            const unsigned int r1 = r0 + 8u;
            const unsigned int c0 = col_end + (tc << 4) + wx;
            const unsigned int c1 = c0 + 4u, c2 = c0 + 8u, c3 = c0 + 12u;
            const bool hr0 = (r0 < N), hr1 = (r1 < N);
            const bool hc0 = (c0 < N), hc1 = (c1 < N), hc2 = (c2 < N), hc3 = (c3 < N);
            if (!hr0 || !hc0)
              continue;

            const T* lr0 = lu + r0 * LD + k0;
            const T* lr1 = hr1 ? (lu + r1 * LD + k0) : lr0;

            T a00 = lu[r0 * LD + c0];
            T a01 = hc1 ? lu[r0 * LD + c1] : T(0);
            T a02 = hc2 ? lu[r0 * LD + c2] : T(0);
            T a03 = hc3 ? lu[r0 * LD + c3] : T(0);
            T a10 = hr1 ? lu[r1 * LD + c0] : T(0);
            T a11 = (hr1 && hc1) ? lu[r1 * LD + c1] : T(0);
            T a12 = (hr1 && hc2) ? lu[r1 * LD + c2] : T(0);
            T a13 = (hr1 && hc3) ? lu[r1 * LD + c3] : T(0);

#pragma unroll
            for (unsigned int j = 0u; j < kNB; ++j) {
              const T l0 = lr0[j], l1 = lr1[j];
              const T* uj = lu + (k0 + j) * LD;
              const T u0 = uj[c0];
              const T u1 = hc1 ? uj[c1] : T(0);
              const T u2 = hc2 ? uj[c2] : T(0);
              const T u3 = hc3 ? uj[c3] : T(0);
              a00 = sl_fma(-l0, u0, a00);
              a01 = sl_fma(-l0, u1, a01);
              a02 = sl_fma(-l0, u2, a02);
              a03 = sl_fma(-l0, u3, a03);
              a10 = sl_fma(-l1, u0, a10);
              a11 = sl_fma(-l1, u1, a11);
              a12 = sl_fma(-l1, u2, a12);
              a13 = sl_fma(-l1, u3, a13);
            }

            lu[r0 * LD + c0] = a00;
            if (hc1)
              lu[r0 * LD + c1] = a01;
            if (hc2)
              lu[r0 * LD + c2] = a02;
            if (hc3)
              lu[r0 * LD + c3] = a03;
            if (hr1) {
              lu[r1 * LD + c0] = a10;
              if (hc1)
                lu[r1 * LD + c1] = a11;
              if (hc2)
                lu[r1 * LD + c2] = a12;
              if (hc3)
                lu[r1 * LD + c3] = a13;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // Logdet + condition-ratio reduction in warp 0 (overlapping inverse-piv setup in warp 1)
  if (wid == 0u) {
    double ld_loc = 0.0;
    double u_max = 0.0;
    double u_min = INFINITY;
    for (unsigned int k = lane; k < N; k += 32u) {
      const double abs_u = fabs(static_cast<double>(lu[k * LD + k]));
      ld_loc += log(abs_u);
      u_max = fmax(u_max, abs_u);
      u_min = fmin(u_min, abs_u);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ld_loc += __shfl_xor_sync(kFullWarpMask, ld_loc, off);
      u_max = fmax(u_max, __shfl_xor_sync(kFullWarpMask, u_max, off));
      u_min = fmin(u_min, __shfl_xor_sync(kFullWarpMask, u_min, off));
    }
    if (lane == 0u) {
      if constexpr (std::is_same_v<T, float>) {
        const bool need_fp64 =
            !isfinite(ld_loc) || !(u_min >= 5.0e-7 * u_max) || !(u_min >= 1.0e-30) || (u_max > 1.0e35);
        if (need_fp64 && fp64_count != nullptr) {
          s_meta[2] = 2;
          const int slot = atomicAdd(fp64_count, 1);
          fp64_list[slot] = static_cast<int>(m);
        } else if (!isfinite(ld_loc)) {
          s_meta[2] = 1;
        } else {
          signs_out[m] = static_cast<double>(s_meta[1]);
          logdets_out[m] = ld_loc;
        }
      } else {
        if (!isfinite(ld_loc)) {
          s_meta[2] = 1;
        } else {
          signs_out[m] = static_cast<double>(s_meta[1]);
          logdets_out[m] = ld_loc;
        }
      }
    }
  } else if (wid == 1u) {
    for (unsigned int c = lane; c < N; c += 32u) {
      s_inv_piv[s_piv[c]] = static_cast<int>(c);
    }
  }
  __syncthreads();
  if (s_meta[2] == 2)
    return;
  if (s_meta[2] != 0) {
    if (tid == 0u) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    for (unsigned int idx = tid; idx < nn; idx += 256u)
      dst_mat[idx] = T(0);
    return;
  }

  // Phase 2: In-Place Blocked Upper-Triangular Inversion `U <- U^{-1}` (`kNB = 16`)
  for (unsigned int k0 = 0u; k0 < N; k0 += kNB) {
    const unsigned int nb = ((N - k0) < kNB) ? (N - k0) : kNB;

    // 2a. `s_panel[0:k0, 0:nb] = U_11^{-1} @ U_12` (`k0` is always a multiple of 16)
    if (k0 > 0u) {
#if FIR_SLATER_HAS_DMMA
      if constexpr (std::is_same_v<T, double>) {
        const unsigned int g = lane >> 2;
        const unsigned int t = lane & 3u;
        const bool hb0 = (g < nb);
        const bool hb1 = (g + 8u < nb);
        const unsigned int cc0 = t << 1;
        const unsigned int cc1 = cc0 + 1u;
        const unsigned int cc2 = cc0 + 8u;
        const unsigned int cc3 = cc2 + 1u;
        for (unsigned int r0 = wid << 3; r0 < k0; r0 += 64u) {
          const unsigned int ra = r0 + g;
          double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
          for (unsigned int q = r0; q < k0; q += 4u) {
            const unsigned int qt = q + t;
            const double a0 = (qt >= ra) ? lu[ra * LD + qt] : 0.0;
            const double b0 = hb0 ? lu[qt * LD + (k0 + g)] : 0.0;
            const double b1 = hb1 ? lu[qt * LD + (k0 + 8u + g)] : 0.0;
            sl_mma_m8n8k4_f64(d0, d1, a0, b0, d0, d1);
            sl_mma_m8n8k4_f64(d2, d3, a0, b1, d2, d3);
          }
          if (cc0 < nb)
            s_panel[ra * kPanelLD + cc0] = d0;
          if (cc1 < nb)
            s_panel[ra * kPanelLD + cc1] = d1;
          if (cc2 < nb)
            s_panel[ra * kPanelLD + cc2] = d2;
          if (cc3 < nb)
            s_panel[ra * kPanelLD + cc3] = d3;
        }
      } else
#endif
      {
        // Lockstep 64x4 warp-broadcast register-tiled `U_11^{-1} @ U_12` (`0` divergence!)
        const unsigned int ry = tid >> 2;  // 0..63
        const unsigned int rx = tid & 3u;  // 0..3
        const unsigned int c0 = rx << 2;
        const bool hc0 = (c0 < nb), hc1 = (c0 + 1u < nb), hc2 = (c0 + 2u < nb), hc3 = (c0 + 3u < nb);
        for (unsigned int r = ry; r < k0; r += 64u) {
          const T* ur = lu + r * LD;
          T a0 = T(0), a1 = T(0), a2 = T(0), a3 = T(0);
          const unsigned int q0 = r & ~7u;
          for (unsigned int q = q0; q < k0; ++q) {
            const T u_rq = (q >= r) ? ur[q] : T(0);
            const T* uq = lu + q * LD + k0 + c0;
            if (hc0)
              a0 = sl_fma(u_rq, uq[0], a0);
            if (hc1)
              a1 = sl_fma(u_rq, uq[1], a1);
            if (hc2)
              a2 = sl_fma(u_rq, uq[2], a2);
            if (hc3)
              a3 = sl_fma(u_rq, uq[3], a3);
          }
          T* sp = s_panel + r * kPanelLD + c0;
          if (hc0)
            sp[0] = a0;
          if (hc1)
            sp[1] = a1;
          if (hc2)
            sp[2] = a2;
          if (hc3)
            sp[3] = a3;
        }
      }
      __syncthreads();
    }

    // 2b. Invert `nb x nb` (`nb <= 16`) diagonal upper-triangular block `U_22 <- U_22^{-1}` in warp 0
    if (wid == 0u) {
      if (lane < nb) {
        lu[(k0 + lane) * LD + (k0 + lane)] = T(1) / lu[(k0 + lane) * LD + (k0 + lane)];
      }
      __syncwarp();
      for (unsigned int j = 1u; j < nb; ++j) {
        T new_v = T(0);
        if (lane < j) {
          const T* ui = lu + (k0 + lane) * LD;
          T sum = T(0);
          for (unsigned int q = lane; q < j; ++q) {
            sum = sl_fma(ui[k0 + q], lu[(k0 + q) * LD + (k0 + j)], sum);
          }
          new_v = -lu[(k0 + j) * LD + (k0 + j)] * sum;
        }
        __syncwarp();
        if (lane < j) {
          lu[(k0 + lane) * LD + (k0 + j)] = new_v;
        }
        __syncwarp();
      }
    }
    __syncthreads();

    // 2c. `U_12 <- -s_panel @ U_22^{-1}` (256 threads = 16x16 grid)
    if (k0 > 0u) {
      if (tx16 < nb) {
        const unsigned int col = k0 + tx16;
        for (unsigned int r = ty16; r < k0; r += 16u) {
          const T* sp = s_panel + r * kPanelLD;
          T acc = T(0);
          for (unsigned int q = 0u; q <= tx16; ++q) {
            acc = sl_fma(sp[q], lu[(k0 + q) * LD + col], acc);
          }
          lu[r * LD + col] = -acc;
        }
      }
      __syncthreads();
    }
  }

  // Phase 3: In-Place Blocked `X L = U^{-1}` (LAPACK `DGETRI`, right-to-left `kNB = 16`)
  const unsigned int num_blks = (N + kNB - 1u) >> 4;
  for (unsigned int p_blk = num_blks; p_blk-- > 0u;) {
    const unsigned int j0 = p_blk << 4;
    const unsigned int nb = ((N - j0) < kNB) ? (N - j0) : kNB;
    const unsigned int j1 = j0 + nb;

    // 3a. Copy strict lower triangle of `L[j0:N, j0:j1]` to `s_panel` and zero in `lu`.
    for (unsigned int r = j0 + ty16; r < N; r += 16u) {
      const unsigned int col = j0 + tx16;
      const bool strict_l = (tx16 < nb) && (r > col);
      s_panel[(r - j0) * kPanelLD + tx16] = strict_l ? lu[r * LD + col] : T(0);
      if (strict_l)
        lu[r * LD + col] = T(0);
    }
    __syncthreads();

    // 3b. `lu[0:N, j0:j1] -= lu[0:N, j1:N] @ s_panel[nb:N-j0, 0:nb]` (`j1 < N` => `nb == 16`!)
    if (j1 < N) {
#if FIR_SLATER_HAS_DMMA
      if constexpr (std::is_same_v<T, double>) {
        const unsigned int g = lane >> 2;
        const unsigned int t = lane & 3u;
        const unsigned int cc0 = j0 + (t << 1);
        const unsigned int cc1 = cc0 + 1u;
        const unsigned int cc2 = cc0 + 8u;
        const unsigned int cc3 = cc2 + 1u;
        if (N <= 64u) {
          for (unsigned int r0 = wid << 3; r0 < N; r0 += 64u) {
            const unsigned int ra = r0 + g;
            const bool hr = (ra < N);
            double d0 = hr ? lu[ra * LD + cc0] : 0.0;
            double d1 = hr ? lu[ra * LD + cc1] : 0.0;
            double d2 = hr ? lu[ra * LD + cc2] : 0.0;
            double d3 = hr ? lu[ra * LD + cc3] : 0.0;
            for (unsigned int k = j1; k < N; k += 4u) {
              const unsigned int kt = k + t;
              const bool hkt = (kt < N);
              const double a0 = (hr && hkt) ? -lu[ra * LD + kt] : 0.0;
              const double b0 = hkt ? s_panel[(kt - j0) * kPanelLD + g] : 0.0;
              const double b1 = hkt ? s_panel[(kt - j0) * kPanelLD + (8u + g)] : 0.0;
              sl_mma_m8n8k4_f64(d0, d1, a0, b0, d0, d1);
              sl_mma_m8n8k4_f64(d2, d3, a0, b1, d2, d3);
            }
            if (hr) {
              lu[ra * LD + cc0] = d0;
              lu[ra * LD + cc1] = d1;
              lu[ra * LD + cc2] = d2;
              lu[ra * LD + cc3] = d3;
            }
          }
        } else {
          for (unsigned int r0 = wid << 4; r0 < N; r0 += 128u) {
            const unsigned int ra0 = r0 + g;
            const unsigned int ra1 = r0 + 8u + g;
            const bool hr0 = (ra0 < N), hr1 = (ra1 < N);
            double d00 = hr0 ? lu[ra0 * LD + cc0] : 0.0;
            double d01 = hr0 ? lu[ra0 * LD + cc1] : 0.0;
            double d02 = hr0 ? lu[ra0 * LD + cc2] : 0.0;
            double d03 = hr0 ? lu[ra0 * LD + cc3] : 0.0;
            double d10 = hr1 ? lu[ra1 * LD + cc0] : 0.0;
            double d11 = hr1 ? lu[ra1 * LD + cc1] : 0.0;
            double d12 = hr1 ? lu[ra1 * LD + cc2] : 0.0;
            double d13 = hr1 ? lu[ra1 * LD + cc3] : 0.0;
            for (unsigned int k = j1; k < N; k += 4u) {
              const unsigned int kt = k + t;
              const bool hkt = (kt < N);
              const double a0 = (hr0 && hkt) ? -lu[ra0 * LD + kt] : 0.0;
              const double a1 = (hr1 && hkt) ? -lu[ra1 * LD + kt] : 0.0;
              const double b0 = hkt ? s_panel[(kt - j0) * kPanelLD + g] : 0.0;
              const double b1 = hkt ? s_panel[(kt - j0) * kPanelLD + (8u + g)] : 0.0;
              sl_mma_m8n8k4_f64(d00, d01, a0, b0, d00, d01);
              sl_mma_m8n8k4_f64(d02, d03, a0, b1, d02, d03);
              sl_mma_m8n8k4_f64(d10, d11, a1, b0, d10, d11);
              sl_mma_m8n8k4_f64(d12, d13, a1, b1, d12, d13);
            }
            if (hr0) {
              lu[ra0 * LD + cc0] = d00;
              lu[ra0 * LD + cc1] = d01;
              lu[ra0 * LD + cc2] = d02;
              lu[ra0 * LD + cc3] = d03;
            }
            if (hr1) {
              lu[ra1 * LD + cc0] = d10;
              lu[ra1 * LD + cc1] = d11;
              lu[ra1 * LD + cc2] = d12;
              lu[ra1 * LD + cc3] = d13;
            }
          }
        }
      } else
#endif
      {
        if constexpr (std::is_same_v<T, float>) {
          if (N <= 64u) {
            const unsigned int ry = tid >> 2;  // 0..63
            const unsigned int rx = tid & 3u;  // 0..3
            const unsigned int c_off = rx << 2;
            const unsigned int col0 = j0 + c_off;
            for (unsigned int r = ry; r < N; r += 64u) {
              T* lr = lu + r * LD;
              float a0 = lr[col0 + 0u], a1 = lr[col0 + 1u];
              float a2 = lr[col0 + 2u], a3 = lr[col0 + 3u];
              for (unsigned int k = j1; k < N; ++k) {
                const float neg_lk = -lr[k];
                const float4 sv = *reinterpret_cast<const float4*>(s_panel + (k - j0) * kPanelLD + c_off);
                a0 = fmaf(neg_lk, sv.x, a0);
                a1 = fmaf(neg_lk, sv.y, a1);
                a2 = fmaf(neg_lk, sv.z, a2);
                a3 = fmaf(neg_lk, sv.w, a3);
              }
              lr[col0 + 0u] = a0;
              lr[col0 + 1u] = a1;
              lr[col0 + 2u] = a2;
              lr[col0 + 3u] = a3;
            }
          } else {
            // 128 rows x 2 col-halves (`1x8` per thread, `2x LDS.128` => 2.67 FFMA/LDS, 0 conflicts!)
            const unsigned int r_base = tid >> 1;  // 0..127
            const unsigned int c_off = (tid & 1u) << 3;
            const unsigned int col0 = j0 + c_off;
            for (unsigned int r = r_base; r < N; r += 128u) {
              T* lr = lu + r * LD;
              float a0 = lr[col0 + 0u], a1 = lr[col0 + 1u];
              float a2 = lr[col0 + 2u], a3 = lr[col0 + 3u];
              float a4 = lr[col0 + 4u], a5 = lr[col0 + 5u];
              float a6 = lr[col0 + 6u], a7 = lr[col0 + 7u];
              for (unsigned int k = j1; k < N; ++k) {
                const float neg_lk = -lr[k];
                const float* sp = s_panel + (k - j0) * kPanelLD + c_off;
                const float4 sv0 = *reinterpret_cast<const float4*>(sp);
                const float4 sv1 = *reinterpret_cast<const float4*>(sp + 4u);
                a0 = fmaf(neg_lk, sv0.x, a0);
                a1 = fmaf(neg_lk, sv0.y, a1);
                a2 = fmaf(neg_lk, sv0.z, a2);
                a3 = fmaf(neg_lk, sv0.w, a3);
                a4 = fmaf(neg_lk, sv1.x, a4);
                a5 = fmaf(neg_lk, sv1.y, a5);
                a6 = fmaf(neg_lk, sv1.z, a6);
                a7 = fmaf(neg_lk, sv1.w, a7);
              }
              lr[col0 + 0u] = a0;
              lr[col0 + 1u] = a1;
              lr[col0 + 2u] = a2;
              lr[col0 + 3u] = a3;
              lr[col0 + 4u] = a4;
              lr[col0 + 5u] = a5;
              lr[col0 + 6u] = a6;
              lr[col0 + 7u] = a7;
            }
          }
        } else {
          const unsigned int ry = tid >> 2;  // 0..63
          const unsigned int rx = tid & 3u;  // 0..3
          const unsigned int c_off = rx << 2;
          const unsigned int col0 = j0 + c_off;
          for (unsigned int r = ry; r < N; r += 64u) {
            T* lr = lu + r * LD;
            T a0 = lr[col0 + 0u], a1 = lr[col0 + 1u];
            T a2 = lr[col0 + 2u], a3 = lr[col0 + 3u];
            for (unsigned int k = j1; k < N; ++k) {
              const T neg_lk = -lr[k];
              const T* sp = s_panel + (k - j0) * kPanelLD + c_off;
              a0 = sl_fma(neg_lk, sp[0], a0);
              a1 = sl_fma(neg_lk, sp[1], a1);
              a2 = sl_fma(neg_lk, sp[2], a2);
              a3 = sl_fma(neg_lk, sp[3], a3);
            }
            lr[col0 + 0u] = a0;
            lr[col0 + 1u] = a1;
            lr[col0 + 2u] = a2;
            lr[col0 + 3u] = a3;
          }
        }
      }
      __syncthreads();
    }

    // 3c. Unit-lower right triangular solve `X[:, j0:j1] L_22 = X_tmp[:, j0:j1]` (`nb <= 16`)
    for (unsigned int r = tid; r < N; r += 256u) {
      T* xr = lu + r * LD + j0;
      for (int q = static_cast<int>(nb) - 2; q >= 0; --q) {
        T acc = xr[q];
        for (unsigned int s = static_cast<unsigned int>(q) + 1u; s < nb; ++s) {
          acc = sl_fma(-xr[s], s_panel[s * kPanelLD + static_cast<unsigned int>(q)], acc);
        }
        xr[q] = acc;
      }
    }
    __syncthreads();
  }

  // Finiteness check in SMEM BEFORE writing `dst_mat` so `src_mat` stays intact for FP64 rescue!
  bool bad_inv = false;
  for (unsigned int r = wid; r < N; r += 8u) {
    const T* row_r = lu + r * LD;
    for (unsigned int c = lane; c < N; c += 32u) {
      if (!isfinite(row_r[c]))
        bad_inv = true;
    }
  }
  if (__syncthreads_or(bad_inv)) {
    if constexpr (std::is_same_v<T, float>) {
      if (fp64_count != nullptr) {
        if (tid == 0u) {
          const int slot = atomicAdd(fp64_count, 1);
          fp64_list[slot] = static_cast<int>(m);
        }
        return;
      }
    }
    if (tid == 0u) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    for (unsigned int idx = tid; idx < nn; idx += 256u)
      dst_mat[idx] = T(0);
    return;
  }

  // Phase 4: Direct Coalesced Write of `(A^{-1})^T` (`TransposeOut`) or `A^{-1}` (`!TransposeOut`)
  if constexpr (TransposeOut) {
    for (unsigned int row = wid; row < N; row += 8u) {
      const unsigned int inv_p = static_cast<unsigned int>(s_inv_piv[row]);
      T* dst = dst_mat + row * N;
      for (unsigned int col = lane; col < N; col += 32u) {
        dst[col] = lu[col * LD + inv_p];
      }
    }
  } else {
    for (unsigned int row = wid; row < N; row += 8u) {
      const T* src_r = lu + row * LD;
      T* dst = dst_mat + row * N;
      for (unsigned int col = lane; col < N; col += 32u) {
        dst[col] = src_r[static_cast<unsigned int>(s_inv_piv[col])];
      }
    }
  }
}

template <typename T>
inline bool can_use_block_lu_only_smem(CudaContext& ctx, std::size_t ne) {
  if (ne <= 32)
    return false;
  const std::size_t smem = block_lu_only_smem_bytes<T>(ne);
  return configure_fir_slater_smem<10, T>(ctx, fir_block_slogdet_only_kernel<T>, smem, true);
}

template <typename T, bool TransposeOut>
inline bool can_use_block_lu_inv_smem(CudaContext& ctx, std::size_t ne) {
  if (ne <= 32)
    return false;
  const std::size_t smem = block_lu_inv_smem_bytes<T>(ne);
  constexpr int kTag = TransposeOut ? 12 : 11;
  return configure_fir_slater_smem<kTag, T>(ctx, fir_block_slogdet_inv_dgetri_kernel<T, TransposeOut>, smem, true);
}

template <typename T, bool TransposeOut>
inline void launch_fp64_rescue_after_fp32(CudaContext& ctx,
                                          DeviceArena& arena,
                                          std::size_t M_mats,
                                          std::size_t ne,
                                          const T* full_A,
                                          const int* d_fp64_count,
                                          const int* d_fp64_list,
                                          double* signs_k,
                                          double* logdets_k,
                                          T* out_mat_or_null) {
  if constexpr (std::is_same_v<T, float>) {
    const std::size_t nn = ne * ne;
    const std::size_t rescue_blocks = std::min<std::size_t>(M_mats, (ne >= 128) ? std::size_t{16} : std::size_t{32});
    double* d_rescue_lu = arena.alloc<double>(rescue_blocks * nn);
    double* d_rescue_work = (out_mat_or_null != nullptr) ? arena.alloc<double>(rescue_blocks * nn) : nullptr;
    int* d_rescue_piv = arena.alloc<int>(rescue_blocks * ne);
    cooperative_fp64_rescue_kernel<T, TransposeOut><<<static_cast<unsigned int>(rescue_blocks), 256, 0, ctx.stream()>>>(
        ne, full_A, d_fp64_count, d_fp64_list, d_rescue_lu, d_rescue_work, d_rescue_piv, signs_k, logdets_k,
        out_mat_or_null);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline std::size_t fir_slater_panel_min_ne() {
  static const std::size_t kVal = []() -> std::size_t {
    // Keep single-kernel SMEM DGETRI whenever it fits (`N <= 132` FP64 / `<= 192` FP32 on A100),
    // and dispatch upgraded `kNB = 32` `large_detail` above SMEM cap (still env-tunable!).
    const std::size_t def = std::is_same_v<T, double> ? std::size_t{133} : std::size_t{193};
    const char* env_typed = std::is_same_v<T, double> ? std::getenv("FIR_SLATER_PANEL_MIN_NE_FP64")
                                                      : std::getenv("FIR_SLATER_PANEL_MIN_NE_FP32");
    const char* env_any =
        (env_typed != nullptr && env_typed[0] != '\0') ? env_typed : std::getenv("FIR_SLATER_PANEL_MIN_NE");
    if (env_any != nullptr && env_any[0] != '\0') {
      const long v = std::strtol(env_any, nullptr, 10);
      if (v >= 0)
        return static_cast<std::size_t>(v);
    }
    return def;
  }();
  return kVal;
}

inline std::size_t fir_slater_panel_min_m() {
  static const std::size_t kVal = []() -> std::size_t {
    const char* env = std::getenv("FIR_SLATER_PANEL_MIN_M");
    if (env != nullptr && env[0] != '\0') {
      const long v = std::strtol(env, nullptr, 10);
      if (v >= 1)
        return static_cast<std::size_t>(v);
    }
    return std::size_t{256};
  }();
  return kVal;
}

template <typename T>
inline std::size_t compute_large_inv_tile_m(std::size_t M_mats, std::size_t ne, bool alloc_inv_tmp) {
  constexpr std::size_t kTargetBytes = 256ULL << 20;
  const std::size_t n_slabs = alloc_inv_tmp ? std::size_t{2} : std::size_t{1};
  const std::size_t bytes_per_mat = n_slabs * ne * ne * sizeof(T) + std::size_t{4} * ne * sizeof(int) + std::size_t{64};
  const std::size_t max_tile =
      std::max<std::size_t>(64, std::min<std::size_t>(4096, kTargetBytes / std::max<std::size_t>(1, bytes_per_mat)));
  if (M_mats <= max_tile)
    return M_mats;
  const std::size_t n_tiles = (M_mats + max_tile - 1) / max_tile;
  return (M_mats + n_tiles - 1) / n_tiles;
}

template <typename T>
inline bool can_use_panel_blocked_lu(CudaContext& ctx, std::size_t ne) {
  // Also pre-configure opt-in SMEM & MaxShared carveout for BOTH single-kernel SMEM LU/DGETRI
  // and `kNB = 32` panel/TRSM kernels outside any CUDA Graph capture (called in constructor!).
  if (ne > 32) {
    (void)can_use_block_lu_only_smem<T>(ctx, ne);
    (void)can_use_block_lu_inv_smem<T, false>(ctx, ne);
    (void)can_use_block_lu_inv_smem<T, true>(ctx, ne);
  }
  constexpr int kNB = 32;
  const std::size_t smem_need = (ne * static_cast<std::size_t>(kNB + 1) + static_cast<std::size_t>(kNB)) * sizeof(T);
  const bool ok_panel = configure_fir_slater_smem<13, T>(ctx, panel_lu_and_u12_smem_kernel<T, kNB>, smem_need, true);
  const bool ok_trsm_l = configure_fir_slater_smem<14, T>(ctx, trsm_diag_block_smem_kernel<T, kNB, true>, 0, true);
  const bool ok_trsm_u = configure_fir_slater_smem<15, T>(ctx, trsm_diag_block_smem_kernel<T, kNB, false>, 0, true);
  return ok_panel && ok_trsm_l && ok_trsm_u;
}

template <typename T>
inline bool should_prefer_panel_blocked_inv(CudaContext& ctx, std::size_t M_mats, std::size_t ne) {
  return (ne > 48) && (ne >= fir_slater_panel_min_ne<T>()) && (M_mats >= fir_slater_panel_min_m()) &&
         can_use_panel_blocked_lu<T>(ctx, ne);
}

template <typename T>
inline void run_panel_blocked_lu(CudaContext& ctx,
                                 std::size_t cur_m,
                                 std::size_t ne,
                                 T* d_lu,
                                 int* d_pivots,
                                 int* d_flips,
                                 int* d_sing,
                                 const int* d_state) {
  constexpr int kNB = 32;
  const std::size_t nn = ne * ne;
  for (std::size_t k0 = 0; k0 < ne; k0 += static_cast<std::size_t>(kNB)) {
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);
    const std::size_t rem_rows = ne - k0;
    const std::size_t n_rem = ne - (k0 + nb);
    const std::size_t u_ld = n_rem | std::size_t{1};
    const std::size_t smem_elems =
        std::max(rem_rows * static_cast<std::size_t>(kNB + 1),
                 nb * static_cast<std::size_t>(kNB + 1) + (n_rem > 0 ? nb * u_ld : std::size_t{0}));
    const std::size_t smem_panel = smem_elems * sizeof(T);

    panel_lu_and_u12_smem_kernel<T, kNB><<<static_cast<unsigned int>(cur_m), 256, smem_panel, ctx.stream()>>>(
        cur_m, ne, k0, nb, d_lu, d_pivots, d_flips, d_sing, d_state);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (n_rem > 0) {
      cublas_gemm_strided_batched_nn(ctx, static_cast<int>(n_rem), static_cast<int>(n_rem), static_cast<int>(nb),
                                     d_lu + k0 * ne + (k0 + nb), static_cast<int>(ne), static_cast<long long>(nn),
                                     d_lu + (k0 + nb) * ne + k0, static_cast<int>(ne), static_cast<long long>(nn),
                                     d_lu + (k0 + nb) * ne + (k0 + nb), static_cast<int>(ne),
                                     static_cast<long long>(nn), static_cast<int>(cur_m), T(-1), T(1));
    }
  }
}

template <typename T>
inline void run_panel_blocked_lu_invert(CudaContext& ctx,
                                        std::size_t cur_m,
                                        std::size_t ne,
                                        const T* d_lu,
                                        const int* d_state,
                                        T* d_inv) {
  constexpr int kNB = 32;
  const std::size_t nn = ne * ne;

  for (std::size_t k0 = 0; k0 < ne; k0 += static_cast<std::size_t>(kNB)) {
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);
    const std::size_t n_rem = ne - (k0 + nb);

    trsm_diag_block_smem_kernel<T, kNB, true>
        <<<static_cast<unsigned int>(cur_m), 128, 0, ctx.stream()>>>(cur_m, ne, k0, nb, d_lu, d_state, d_inv);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (n_rem > 0) {
      cublas_gemm_strided_batched_nn(ctx, static_cast<int>(ne), static_cast<int>(n_rem), static_cast<int>(nb),
                                     d_inv + k0 * ne, static_cast<int>(ne), static_cast<long long>(nn),
                                     d_lu + (k0 + nb) * ne + k0, static_cast<int>(ne), static_cast<long long>(nn),
                                     d_inv + (k0 + nb) * ne, static_cast<int>(ne), static_cast<long long>(nn),
                                     static_cast<int>(cur_m), T(-1), T(1));
    }
  }

  const std::size_t num_panels = (ne + static_cast<std::size_t>(kNB) - 1) / static_cast<std::size_t>(kNB);
  for (std::size_t p = num_panels; p-- > 0;) {
    const std::size_t k0 = p * static_cast<std::size_t>(kNB);
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);

    trsm_diag_block_smem_kernel<T, kNB, false>
        <<<static_cast<unsigned int>(cur_m), 128, 0, ctx.stream()>>>(cur_m, ne, k0, nb, d_lu, d_state, d_inv);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (k0 > 0) {
      cublas_gemm_strided_batched_nn(ctx, static_cast<int>(ne), static_cast<int>(k0), static_cast<int>(nb),
                                     d_inv + k0 * ne, static_cast<int>(ne), static_cast<long long>(nn), d_lu + k0,
                                     static_cast<int>(ne), static_cast<long long>(nn), d_inv, static_cast<int>(ne),
                                     static_cast<long long>(nn), static_cast<int>(cur_m), T(-1), T(1));
    }
  }
}

template <typename T>
inline void launch_slogdet_only_large(CudaContext& ctx,
                                      DeviceArena& arena,
                                      std::size_t M_mats,
                                      std::size_t ne,
                                      const T* full_A,
                                      double* signs_k,
                                      double* logdets_k) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  if (M_mats == 0 || ne == 0)
    return;

  ScopedHighPrecisionMatmul high_prec(ctx);
  const std::size_t nn = ne * ne;
  const std::size_t max_batch = compute_large_inv_tile_m<T>(M_mats, ne, false);
  const bool use_blocked = (ne > 48) && can_use_panel_blocked_lu<T>(ctx, ne);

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

      equilibrate_and_prepare_lu_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, full_A + m0 * nn, d_lu, nullptr, nullptr, nullptr, d_pivots, d_flips, d_sing, d_e_row, d_e_col,
          d_log2_sum, d_state, d_fp64_count);
      FERMINET_CUDA_LAUNCH_CHECK();
      run_panel_blocked_lu<T>(ctx, cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_state);
      extract_blocked_slogdet_and_init_perm_rhs_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_log2_sum, d_state, d_fp64_count, d_fp64_list, signs_k + m0,
          logdets_k + m0, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      T** d_lu_ptrs = arena.alloc<T*>(cur_m);
      int* d_infos = arena.alloc<int>(cur_m);

      equilibrate_and_prepare_lu_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, full_A + m0 * nn, d_lu, d_lu_ptrs, nullptr, nullptr, nullptr, nullptr, nullptr, d_e_row, d_e_col,
          d_log2_sum, d_state, d_fp64_count);
      FERMINET_CUDA_LAUNCH_CHECK();
      cublas_getrf_batched(ctx, static_cast<int>(ne), d_lu_ptrs, static_cast<int>(ne), d_pivots, d_infos,
                           static_cast<int>(cur_m));
      extract_slogdet_and_flag_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, d_lu, d_pivots, d_infos, d_log2_sum, d_state, d_fp64_count, d_fp64_list, signs_k + m0,
          logdets_k + m0, false);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const std::size_t k_rescue = std::min<std::size_t>(cur_m, std::max<std::size_t>(4, cur_m / 4));
    const std::size_t rescue_blocks = std::min<std::size_t>(k_rescue, 32);
    double* d_rescue_lu = arena.alloc<double>(rescue_blocks * nn);
    int* d_rescue_piv = arena.alloc<int>(rescue_blocks * ne);
    cooperative_fp64_rescue_kernel<T><<<static_cast<unsigned int>(rescue_blocks), 256, 0, ctx.stream()>>>(
        ne, full_A + m0 * nn, d_fp64_count, d_fp64_list, d_rescue_lu, nullptr, d_rescue_piv, signs_k + m0,
        logdets_k + m0, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T, bool TransposeOut = false>
inline void launch_slogdet_and_inv_large_impl(CudaContext& ctx,
                                              DeviceArena& arena,
                                              std::size_t M_mats,
                                              std::size_t ne,
                                              const T* full_A,
                                              double* signs_k,
                                              double* logdets_k,
                                              T* out_mat) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  if (M_mats == 0 || ne == 0)
    return;

  ScopedHighPrecisionMatmul high_prec(ctx);
  const std::size_t nn = ne * ne;
  const bool need_tmp_inv = TransposeOut || (full_A == out_mat);
  const std::size_t tile_m = compute_large_inv_tile_m<T>(M_mats, ne, need_tmp_inv);
  const bool use_blocked = (ne > 48) && can_use_panel_blocked_lu<T>(ctx, ne);

  for (std::size_t m0 = 0; m0 < M_mats; m0 += tile_m) {
    const std::size_t cur_m = std::min(tile_m, M_mats - m0);
    DeviceArenaScope scope(arena);

    T* d_lu = arena.alloc<T>(cur_m * nn);
    T* d_inv_work = need_tmp_inv ? arena.alloc<T>(cur_m * nn) : (out_mat + m0 * nn);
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

      equilibrate_and_prepare_lu_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, full_A + m0 * nn, d_lu, nullptr, nullptr, nullptr, d_pivots, d_flips, d_sing, d_e_row, d_e_col,
          d_log2_sum, d_state, d_fp64_count);
      FERMINET_CUDA_LAUNCH_CHECK();
      run_panel_blocked_lu<T>(ctx, cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_state);
      extract_blocked_slogdet_and_init_perm_rhs_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_log2_sum, d_state, d_fp64_count, d_fp64_list, signs_k + m0,
          logdets_k + m0, d_inv_work);
      FERMINET_CUDA_LAUNCH_CHECK();
      run_panel_blocked_lu_invert<T>(ctx, cur_m, ne, d_lu, d_state, d_inv_work);
      finalize_and_copy_inv_kernel<T, TransposeOut><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, d_inv_work, out_mat + m0 * nn, nullptr, d_e_row, d_e_col, d_state, d_fp64_count, d_fp64_list);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      T** d_lu_ptrs = arena.alloc<T*>(cur_m);
      T** d_inv_ptrs = arena.alloc<T*>(cur_m);
      int* d_infos = arena.alloc<int>(cur_m);
      int* d_inv_infos = arena.alloc<int>(cur_m);

      equilibrate_and_prepare_lu_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, full_A + m0 * nn, d_lu, d_lu_ptrs, d_inv_work, d_inv_ptrs, nullptr, nullptr, nullptr, d_e_row,
          d_e_col, d_log2_sum, d_state, d_fp64_count);
      FERMINET_CUDA_LAUNCH_CHECK();
      cublas_getrf_batched(ctx, static_cast<int>(ne), d_lu_ptrs, static_cast<int>(ne), d_pivots, d_infos,
                           static_cast<int>(cur_m));
      extract_slogdet_and_flag_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, d_lu, d_pivots, d_infos, d_log2_sum, d_state, d_fp64_count, d_fp64_list, signs_k + m0,
          logdets_k + m0, true);
      FERMINET_CUDA_LAUNCH_CHECK();
      cublas_getri_batched(ctx, static_cast<int>(ne), const_cast<const T* const*>(d_lu_ptrs), static_cast<int>(ne),
                           d_pivots, d_inv_ptrs, static_cast<int>(ne), d_inv_infos, static_cast<int>(cur_m));
      finalize_and_copy_inv_kernel<T, TransposeOut><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
          cur_m, ne, d_inv_work, out_mat + m0 * nn, d_inv_infos, d_e_row, d_e_col, d_state, d_fp64_count, d_fp64_list);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const std::size_t k_rescue = std::min<std::size_t>(cur_m, std::max<std::size_t>(4, cur_m / 4));
    const std::size_t rescue_blocks = std::min<std::size_t>(k_rescue, (ne >= 160) ? std::size_t{16} : std::size_t{32});
    double* d_rescue_lu = arena.alloc<double>(rescue_blocks * nn);
    double* d_rescue_work = arena.alloc<double>(rescue_blocks * nn);
    int* d_rescue_piv = arena.alloc<int>(rescue_blocks * ne);
    cooperative_fp64_rescue_kernel<T, TransposeOut><<<static_cast<unsigned int>(rescue_blocks), 256, 0, ctx.stream()>>>(
        ne, full_A + m0 * nn, d_fp64_count, d_fp64_list, d_rescue_lu, d_rescue_work, d_rescue_piv, signs_k + m0,
        logdets_k + m0, out_mat + m0 * nn);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline void launch_slogdet_and_inv_large(CudaContext& ctx,
                                         DeviceArena& arena,
                                         std::size_t M_mats,
                                         std::size_t ne,
                                         const T* full_A,
                                         double* signs_k,
                                         double* logdets_k,
                                         T* ainv_typed_out) {
  if (ainv_typed_out == nullptr) {
    launch_slogdet_only_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k);
    return;
  }
  launch_slogdet_and_inv_large_impl<T, false>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k, ainv_typed_out);
}

template <typename T>
inline void launch_slogdet_invT_inplace_large(CudaContext& ctx,
                                              DeviceArena& arena,
                                              std::size_t M_mats,
                                              std::size_t ne,
                                              T* full_A_inout,
                                              double* signs_k,
                                              double* logdets_k) {
  launch_slogdet_and_inv_large_impl<T, true>(ctx, arena, M_mats, ne, full_A_inout, signs_k, logdets_k, full_A_inout);
}

}  // namespace large_detail

// =============================================================================
// 1b. Fast Native-T SMEM Subwarp/Warp (`ne <= 32`) & Block (`ne > 32`) LU / DGETRI
//     with FP64 Logdet Accumulation & Near-Singular FP64 Rescue
// =============================================================================

template <typename T, int kSub, int kMaxN, int kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void fir_subwarp_lu_only_kernel(std::size_t M_mats,
                                                                            int N,
                                                                            const T* __restrict__ full_A,
                                                                            double* __restrict__ signs_out,
                                                                            double* __restrict__ logdets_out,
                                                                            int* __restrict__ fp64_count,
                                                                            int* __restrict__ fp64_list) {
  constexpr int kMatsPerBlk = kBlockThreads / kSub;
  constexpr int kStride = kMaxN + 1;
  __shared__ T smem_A[kMatsPerBlk][kMaxN * kStride];
  __shared__ T smem_fac[kMatsPerBlk][kMaxN];

  const int sub_id = static_cast<int>(threadIdx.x) / kSub;
  const int slane = static_cast<int>(threadIdx.x) & (kSub - 1);
  const int sub_root = (static_cast<int>(threadIdx.x) & 31) & ~(kSub - 1);
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kMatsPerBlk + static_cast<std::size_t>(sub_id);
  const bool active = (m < M_mats);

  const int NN = N * N;
  T* s_A = smem_A[sub_id];
  T* s_fac = smem_fac[sub_id];

  bool bad_in = false;
  if (active) {
    const T* src = full_A + m * static_cast<std::size_t>(NN);
    for (int r = 0; r < N; ++r) {
      if (slane < N) {
        const T v = src[r * N + slane];
        if (!isfinite(v))
          bad_in = true;
        s_A[r * kStride + slane] = v;
      }
    }
  }
  int bad_in_i = bad_in ? 1 : 0;
#pragma unroll
  for (int off = kSub / 2; off > 0; off >>= 1) {
    bad_in_i |= __shfl_xor_sync(fir_math::kFullMask, bad_in_i, off);
  }
  const bool any_bad_in = (bad_in_i != 0);
  __syncwarp();

  constexpr double kMinPivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
  double sign = 1.0;
  double logabs = 0.0;
  double u_max = 0.0;
  double u_min = INFINITY;
  bool singular = false;
  const bool skip_init = !active || any_bad_in;

  for (int p = 0; p < N; ++p) {
    const bool live = !skip_init && !singular;
    T my_abs = (live && slane >= p && slane < N) ? large_detail::sl_fabs(s_A[slane * kStride + p]) : T(-1);
    int my_row = slane;
#pragma unroll
    for (int off = kSub / 2; off > 0; off >>= 1) {
      const T oa = __shfl_xor_sync(fir_math::kFullMask, my_abs, off);
      const int orow = __shfl_xor_sync(fir_math::kFullMask, my_row, off);
      if (isnan(oa) || (!isnan(my_abs) && (oa > my_abs || (oa == my_abs && orow < my_row)))) {
        my_abs = oa;
        my_row = orow;
      }
    }
    my_abs = __shfl_sync(fir_math::kFullMask, my_abs, sub_root);
    my_row = __shfl_sync(fir_math::kFullMask, my_row, sub_root);
    if (live) {
      const double mv = static_cast<double>(my_abs);
      if (!(mv >= kMinPivot) || !isfinite(mv)) {
        singular = true;
      } else if (my_row != p) {
        sign = -sign;
        if (slane >= p && slane < N) {
          const T ta = s_A[p * kStride + slane];
          s_A[p * kStride + slane] = s_A[my_row * kStride + slane];
          s_A[my_row * kStride + slane] = ta;
        }
      }
    }
    __syncwarp();
    if (!skip_init && !singular) {
      const T piv = s_A[p * kStride + p];
      if (piv < T(0))
        sign = -sign;
      if (slane == 0) {
        const double ap = fabs(static_cast<double>(piv));
        logabs += log(ap);
        u_max = fmax(u_max, ap);
        u_min = fmin(u_min, ap);
      }
      if (p + 1 < N) {
        const T inv_piv = T(1) / piv;
        if (slane > p && slane < N)
          s_fac[slane] = s_A[slane * kStride + p] * inv_piv;
      }
    }
    __syncwarp();
    if (!skip_init && !singular && p + 1 < N) {
      const T u_pc = (slane > p && slane < N) ? s_A[p * kStride + slane] : T(0);
      for (int r = p + 1; r < N; ++r) {
        const T f = s_fac[r];
        if (slane > p && slane < N) {
          s_A[r * kStride + slane] = large_detail::sl_fma(-f, u_pc, s_A[r * kStride + slane]);
        }
      }
    }
    __syncwarp();
  }

  (void)sub_root;
  if (active && slane == 0) {
    if (any_bad_in) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
      return;
    }
    if constexpr (std::is_same_v<T, float>) {
      const bool need_fp64 =
          singular || !isfinite(logabs) || !(u_min >= 5.0e-7 * u_max) || !(u_min >= 1.0e-30) || (u_max > 1.0e35);
      if (need_fp64 && fp64_count != nullptr) {
        const int slot = atomicAdd(fp64_count, 1);
        fp64_list[slot] = static_cast<int>(m);
        return;
      }
    }
    if (singular || !isfinite(logabs)) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    } else {
      signs_out[m] = sign;
      logdets_out[m] = logabs;
    }
  }
}

// Fast native-`T` in-place SMEM LU + DGETRI (`1.0 N^3` FMAs, single `N x (N+1)` SMEM matrix!)
// for `ne <= 32`, supporting both `A^{-1}` (`!TransposeOut`) and in-place `(A^{-1})^T` (`TransposeOut`).
// Safe for `full_A_in == out_mat` and leaves `full_A_in[m]` untouched when FP64 rescue triggers!
template <typename T, int kSub, int kMaxN, int kBlockThreads, bool TransposeOut>
__global__ __launch_bounds__(kBlockThreads) void fir_subwarp_lu_inv_kernel(std::size_t M_mats,
                                                                           int N,
                                                                           const T* full_A_in,
                                                                           T* out_mat,
                                                                           double* __restrict__ signs_out,
                                                                           double* __restrict__ logdets_out,
                                                                           int* __restrict__ fp64_count,
                                                                           int* __restrict__ fp64_list) {
  constexpr int kMatsPerBlk = kBlockThreads / kSub;
  constexpr int kStride = kMaxN + 1;
  __shared__ T smem_A[kMatsPerBlk][kMaxN * kStride];
  __shared__ T smem_tmp[kMatsPerBlk][kMaxN];
  __shared__ int smem_piv[kMatsPerBlk][kMaxN];
  __shared__ int smem_inv_piv[kMatsPerBlk][kMaxN];

  const int sub_id = static_cast<int>(threadIdx.x) / kSub;
  const int slane = static_cast<int>(threadIdx.x) & (kSub - 1);
  const int sub_root = (static_cast<int>(threadIdx.x) & 31) & ~(kSub - 1);
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kMatsPerBlk + static_cast<std::size_t>(sub_id);
  const bool active = (m < M_mats);

  const int NN = N * N;
  T* s_A = smem_A[sub_id];
  T* s_tmp = smem_tmp[sub_id];
  int* s_piv = smem_piv[sub_id];
  int* s_inv_piv = smem_inv_piv[sub_id];

  bool bad_in = false;
  if (active) {
    const T* src = full_A_in + m * static_cast<std::size_t>(NN);
    for (int r = 0; r < N; ++r) {
      if (slane < N) {
        const T v = src[r * N + slane];
        if (!isfinite(v))
          bad_in = true;
        s_A[r * kStride + slane] = v;
      }
    }
    if (slane < N)
      s_piv[slane] = slane;
  }
  int bad_in_i = bad_in ? 1 : 0;
#pragma unroll
  for (int off = kSub / 2; off > 0; off >>= 1) {
    bad_in_i |= __shfl_xor_sync(fir_math::kFullMask, bad_in_i, off);
  }
  const bool any_bad_in = (bad_in_i != 0);
  __syncwarp();

  // Phase 1: In-place partial-pivoting LU (`PA = LU`)
  constexpr double kMinPivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
  double sign = 1.0;
  double logabs = 0.0;
  double u_max = 0.0;
  double u_min = INFINITY;
  bool singular = false;
  const bool skip_init = !active || any_bad_in;

  for (int p = 0; p < N; ++p) {
    const bool live = !skip_init && !singular;
    T my_abs = (live && slane >= p && slane < N) ? large_detail::sl_fabs(s_A[slane * kStride + p]) : T(-1);
    int my_row = slane;
#pragma unroll
    for (int off = kSub / 2; off > 0; off >>= 1) {
      const T oa = __shfl_xor_sync(fir_math::kFullMask, my_abs, off);
      const int orow = __shfl_xor_sync(fir_math::kFullMask, my_row, off);
      if (isnan(oa) || (!isnan(my_abs) && (oa > my_abs || (oa == my_abs && orow < my_row)))) {
        my_abs = oa;
        my_row = orow;
      }
    }
    my_abs = __shfl_sync(fir_math::kFullMask, my_abs, sub_root);
    my_row = __shfl_sync(fir_math::kFullMask, my_row, sub_root);
    if (live) {
      const double mv = static_cast<double>(my_abs);
      if (!(mv >= kMinPivot) || !isfinite(mv)) {
        singular = true;
      } else if (my_row != p) {
        sign = -sign;
        if (slane < N) {
          const T ta = s_A[p * kStride + slane];
          s_A[p * kStride + slane] = s_A[my_row * kStride + slane];
          s_A[my_row * kStride + slane] = ta;
        }
        if (slane == 0) {
          const int tp = s_piv[p];
          s_piv[p] = s_piv[my_row];
          s_piv[my_row] = tp;
        }
      }
    }
    __syncwarp();
    if (!skip_init && !singular) {
      const T piv = s_A[p * kStride + p];
      if (piv < T(0))
        sign = -sign;
      if (slane == 0) {
        const double ap = fabs(static_cast<double>(piv));
        logabs += log(ap);
        u_max = fmax(u_max, ap);
        u_min = fmin(u_min, ap);
      }
      if (p + 1 < N) {
        const T inv_piv = T(1) / piv;
        if (slane > p && slane < N)
          s_A[slane * kStride + p] *= inv_piv;
      }
    }
    __syncwarp();
    if (!skip_init && !singular && p + 1 < N) {
      const T u_pc = (slane > p && slane < N) ? s_A[p * kStride + slane] : T(0);
      for (int r = p + 1; r < N; ++r) {
        const T l_rp = s_A[r * kStride + p];
        if (slane > p && slane < N) {
          s_A[r * kStride + slane] = large_detail::sl_fma(-l_rp, u_pc, s_A[r * kStride + slane]);
        }
      }
    }
    __syncwarp();
  }

  // Decide status in `slane == 0` and broadcast within subwarp: 0=ok, 1=zero_out, 2=fp64_rescue
  int flag_0 = 0;
  if (active) {
    if (any_bad_in) {
      flag_0 = 1;
    } else if constexpr (std::is_same_v<T, float>) {
      const bool need_fp64 =
          singular || !isfinite(logabs) || !(u_min >= 5.0e-7 * u_max) || !(u_min >= 1.0e-30) || (u_max > 1.0e35);
      if (need_fp64)
        flag_0 = (fp64_count != nullptr) ? 2 : 1;
    } else {
      if (singular || !isfinite(logabs))
        flag_0 = 1;
    }
  }
  int status = __shfl_sync(fir_math::kFullMask, flag_0, sub_root);

  // Phase 2: In-place upper-triangular inversion `U <- U^{-1}`
  if (active && status == 0 && slane < N) {
    s_A[slane * kStride + slane] = T(1) / s_A[slane * kStride + slane];
  }
  __syncwarp();
  for (int j = 1; j < N; ++j) {
    if (active && status == 0 && slane < j) {
      s_tmp[slane] = s_A[slane * kStride + j];
    }
    __syncwarp();
    if (active && status == 0 && slane < j) {
      const T* row_i = s_A + slane * kStride;
      T sum = T(0);
      for (int q = slane; q < j; ++q) {
        sum = large_detail::sl_fma(row_i[q], s_tmp[q], sum);
      }
      s_A[slane * kStride + j] = -s_A[j * kStride + j] * sum;
    }
    __syncwarp();
  }

  // Phase 3: In-place `X L = U^{-1}` (right-to-left `j = N - 2 .. 0`)
  for (int j = N - 2; j >= 0; --j) {
    if (active && status == 0 && slane > j && slane < N) {
      s_tmp[slane] = s_A[slane * kStride + j];
      s_A[slane * kStride + j] = T(0);
    }
    __syncwarp();
    if (active && status == 0 && slane < N) {
      T* row_r = s_A + slane * kStride;
      T acc = row_r[j];
      for (int k = j + 1; k < N; ++k) {
        acc = large_detail::sl_fma(-row_r[k], s_tmp[k], acc);
      }
      row_r[j] = acc;
    }
    __syncwarp();
  }

  // Finiteness check & inverse pivot table BEFORE touching `out_mat`
  bool bad_out = false;
  if (active && status == 0 && slane < N) {
    for (int r = 0; r < N; ++r) {
      if (!isfinite(s_A[r * kStride + slane]))
        bad_out = true;
    }
    s_inv_piv[s_piv[slane]] = slane;
  }
  int bad_out_i = bad_out ? 1 : 0;
#pragma unroll
  for (int off = kSub / 2; off > 0; off >>= 1) {
    bad_out_i |= __shfl_xor_sync(fir_math::kFullMask, bad_out_i, off);
  }
  __syncwarp();

  if (!active)
    return;
  if (status == 0 && bad_out_i != 0) {
    if constexpr (std::is_same_v<T, float>) {
      status = (fp64_count != nullptr) ? 2 : 1;
    } else {
      status = 1;
    }
  }

  if (status == 2) {
    if (slane == 0) {
      const int slot = atomicAdd(fp64_count, 1);
      fp64_list[slot] = static_cast<int>(m);
    }
    return;
  }

  T* dst = out_mat + m * static_cast<std::size_t>(NN);
  if (status == 1) {
    if (slane == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    if (slane < N) {
      for (int r = 0; r < N; ++r)
        dst[r * N + slane] = T(0);
    }
    return;
  }

  if (slane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logabs;
  }
  if (slane < N) {
    if constexpr (TransposeOut) {
      for (int r = 0; r < N; ++r) {
        const int src_c = s_inv_piv[r];
        dst[r * N + slane] = s_A[slane * kStride + src_c];
      }
    } else {
      const int src_c = s_inv_piv[slane];
      for (int r = 0; r < N; ++r) {
        dst[r * N + slane] = s_A[r * kStride + src_c];
      }
    }
  }
}

/// Returns true iff single-kernel SMEM LU-only (`eval_log_psi`) is available for `(T, ne)`
/// (covers `ne <= 32` via subwarp/warp SMEM and `33 <= ne <= 143` FP64 / `<= 203` FP32 on A100).
template <typename T>
inline bool can_use_fir_block_slogdet_only(CudaContext& ctx, std::size_t ne) {
  if (ne == 0)
    return false;
  if (ne <= 32)
    return true;
  return large_detail::can_use_block_lu_only_smem<T>(ctx, ne);
}

/// Returns true iff single-kernel SMEM in-place `slogdet + (A^{-1})^T` is available for `(T, ne)`
/// (covers `ne <= 32` via subwarp/warp SMEM DGETRI and `33 <= ne <= 139` FP64 / `<= 198` FP32 on A100).
template <typename T>
inline bool can_use_fir_block_slogdet_invT_inplace(CudaContext& ctx, std::size_t ne) {
  if (ne == 0)
    return false;
  if (ne <= 32)
    return true;
  return large_detail::can_use_block_lu_inv_smem<T, true>(ctx, ne);
}

/// Compute `slogdet(A)` and overwrite `full_A_inout` IN-PLACE with `(A^{-1})^T` (`[M_mats, ne, ne]`).
/// Works for ALL `ne >= 1`:
/// - `ne <= 32`: native-`T` subwarp/warp SMEM LU+DGETRI (1 `N*(N+1)` SMEM slab) + FP64 rescue (FP32).
/// - `33 <= ne <= max_smem_N`: single-kernel 128-thread block SMEM LU+DGETRI + FP64 rescue (FP32).
/// - `ne > max_smem_N`: tiled `large_detail` equilibrated LU+inv + SMEM transpose back in-place.
template <typename T>
inline void launch_fir_slogdet_invT_inplace(CudaContext& ctx,
                                            DeviceArena& arena,
                                            std::size_t M_mats,
                                            std::size_t ne,
                                            T* full_A_inout,
                                            double* signs_k,
                                            double* logdets_k) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  if (M_mats == 0 || ne == 0)
    return;

  if (ne <= 32) {
    DeviceArenaScope rescue_scope(arena);
    int* d_fp64_count = nullptr;
    int* d_fp64_list = nullptr;
    if constexpr (std::is_same_v<T, float>) {
      d_fp64_count = arena.alloc<int>(1);
      d_fp64_list = arena.alloc<int>(M_mats);
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_fp64_count, 0, sizeof(int), ctx.stream()));
    }
    const int n_int = static_cast<int>(ne);
    if (ne <= 8) {
      fir_subwarp_lu_inv_kernel<T, 8, 8, 128, true>
          <<<static_cast<unsigned int>((M_mats + 15) / 16), 128, 0, ctx.stream()>>>(
              M_mats, n_int, full_A_inout, full_A_inout, signs_k, logdets_k, d_fp64_count, d_fp64_list);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (ne <= 16) {
      fir_subwarp_lu_inv_kernel<T, 16, 16, 128, true>
          <<<static_cast<unsigned int>((M_mats + 7) / 8), 128, 0, ctx.stream()>>>(
              M_mats, n_int, full_A_inout, full_A_inout, signs_k, logdets_k, d_fp64_count, d_fp64_list);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      constexpr int kBlk = std::is_same_v<T, float> ? 128 : 64;
      constexpr int kWarps = kBlk / 32;
      fir_subwarp_lu_inv_kernel<T, 32, 32, kBlk, true>
          <<<static_cast<unsigned int>((M_mats + kWarps - 1) / kWarps), kBlk, 0, ctx.stream()>>>(
              M_mats, n_int, full_A_inout, full_A_inout, signs_k, logdets_k, d_fp64_count, d_fp64_list);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    large_detail::launch_fp64_rescue_after_fp32<T, true>(ctx, arena, M_mats, ne, full_A_inout, d_fp64_count,
                                                         d_fp64_list, signs_k, logdets_k, full_A_inout);
    return;
  }

  if (!large_detail::should_prefer_panel_blocked_inv<T>(ctx, M_mats, ne) &&
      large_detail::can_use_block_lu_inv_smem<T, true>(ctx, ne)) {
    DeviceArenaScope rescue_scope(arena);
    int* d_fp64_count = nullptr;
    int* d_fp64_list = nullptr;
    if constexpr (std::is_same_v<T, float>) {
      d_fp64_count = arena.alloc<int>(1);
      d_fp64_list = arena.alloc<int>(M_mats);
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_fp64_count, 0, sizeof(int), ctx.stream()));
    }
    const std::size_t smem = large_detail::block_lu_inv_smem_bytes<T>(ne);
    large_detail::fir_block_slogdet_inv_dgetri_kernel<T, true>
        <<<static_cast<unsigned int>(M_mats), 256, smem, ctx.stream()>>>(M_mats, static_cast<unsigned int>(ne),
                                                                         full_A_inout, full_A_inout, signs_k, logdets_k,
                                                                         d_fp64_count, d_fp64_list);
    FERMINET_CUDA_LAUNCH_CHECK();
    large_detail::launch_fp64_rescue_after_fp32<T, true>(ctx, arena, M_mats, ne, full_A_inout, d_fp64_count,
                                                         d_fp64_list, signs_k, logdets_k, full_A_inout);
    return;
  }

  large_detail::launch_slogdet_invT_inplace_large<T>(ctx, arena, M_mats, ne, full_A_inout, signs_k, logdets_k);
}

/// Dispatch `slogdet` (+ optional `A^{-1}`) across `M_mats` matrices of size `ne x ne`:
/// - `ne <= 32`: native-`T` subwarp/warp SMEM LU / LU+DGETRI + FP64 near-singular rescue (FP32).
/// - `33 <= ne <= max_smem_N`: single-kernel 128-thread block SMEM LU / LU+DGETRI + FP64 rescue.
/// - `ne > max_smem_N`: equilibrated panel-blocked / cuBLAS LU + inv + cooperative FP64 rescue.
template <typename T>
inline void launch_fir_slogdet_and_inv(CudaContext& ctx,
                                       DeviceArena& arena,
                                       std::size_t M_mats,
                                       std::size_t ne,
                                       const T* full_A,
                                       double* signs_k,
                                       double* logdets_k,
                                       T* ainv_out = nullptr) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  if (M_mats == 0 || ne == 0)
    return;

  if (ne <= 32) {
    DeviceArenaScope rescue_scope(arena);
    int* d_fp64_count = nullptr;
    int* d_fp64_list = nullptr;
    if constexpr (std::is_same_v<T, float>) {
      d_fp64_count = arena.alloc<int>(1);
      d_fp64_list = arena.alloc<int>(M_mats);
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_fp64_count, 0, sizeof(int), ctx.stream()));
    }
    const int n_int = static_cast<int>(ne);
    if (ainv_out == nullptr) {
      if (ne <= 8) {
        fir_subwarp_lu_only_kernel<T, 8, 8, 128>
            <<<static_cast<unsigned int>((M_mats + 15) / 16), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k, d_fp64_count, d_fp64_list);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (ne <= 16) {
        fir_subwarp_lu_only_kernel<T, 16, 16, 128>
            <<<static_cast<unsigned int>((M_mats + 7) / 8), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k, d_fp64_count, d_fp64_list);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        constexpr int kBlk = std::is_same_v<T, float> ? 128 : 64;
        constexpr int kWarps = kBlk / 32;
        fir_subwarp_lu_only_kernel<T, 32, 32, kBlk>
            <<<static_cast<unsigned int>((M_mats + kWarps - 1) / kWarps), kBlk, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k, d_fp64_count, d_fp64_list);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      if (ne <= 8) {
        fir_subwarp_lu_inv_kernel<T, 8, 8, 128, false>
            <<<static_cast<unsigned int>((M_mats + 15) / 16), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, ainv_out, signs_k, logdets_k, d_fp64_count, d_fp64_list);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (ne <= 16) {
        fir_subwarp_lu_inv_kernel<T, 16, 16, 128, false>
            <<<static_cast<unsigned int>((M_mats + 7) / 8), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, ainv_out, signs_k, logdets_k, d_fp64_count, d_fp64_list);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        constexpr int kBlk = std::is_same_v<T, float> ? 128 : 64;
        constexpr int kWarps = kBlk / 32;
        fir_subwarp_lu_inv_kernel<T, 32, 32, kBlk, false>
            <<<static_cast<unsigned int>((M_mats + kWarps - 1) / kWarps), kBlk, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, ainv_out, signs_k, logdets_k, d_fp64_count, d_fp64_list);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    large_detail::launch_fp64_rescue_after_fp32<T, false>(ctx, arena, M_mats, ne, full_A, d_fp64_count, d_fp64_list,
                                                          signs_k, logdets_k, ainv_out);
    return;
  }

  if (ainv_out == nullptr) {
    if (large_detail::can_use_block_lu_only_smem<T>(ctx, ne)) {
      DeviceArenaScope rescue_scope(arena);
      int* d_fp64_count = nullptr;
      int* d_fp64_list = nullptr;
      if constexpr (std::is_same_v<T, float>) {
        d_fp64_count = arena.alloc<int>(1);
        d_fp64_list = arena.alloc<int>(M_mats);
        FERMINET_CUDA_CHECK(cudaMemsetAsync(d_fp64_count, 0, sizeof(int), ctx.stream()));
      }
      const std::size_t smem = large_detail::block_lu_only_smem_bytes<T>(ne);
      large_detail::fir_block_slogdet_only_kernel<T><<<static_cast<unsigned int>(M_mats), 256, smem, ctx.stream()>>>(
          M_mats, static_cast<unsigned int>(ne), full_A, signs_k, logdets_k, d_fp64_count, d_fp64_list);
      FERMINET_CUDA_LAUNCH_CHECK();
      large_detail::launch_fp64_rescue_after_fp32<T, false>(ctx, arena, M_mats, ne, full_A, d_fp64_count, d_fp64_list,
                                                            signs_k, logdets_k, nullptr);
      return;
    }
    large_detail::launch_slogdet_only_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k);
  } else {
    if (!large_detail::should_prefer_panel_blocked_inv<T>(ctx, M_mats, ne) &&
        large_detail::can_use_block_lu_inv_smem<T, false>(ctx, ne)) {
      DeviceArenaScope rescue_scope(arena);
      int* d_fp64_count = nullptr;
      int* d_fp64_list = nullptr;
      if constexpr (std::is_same_v<T, float>) {
        d_fp64_count = arena.alloc<int>(1);
        d_fp64_list = arena.alloc<int>(M_mats);
        FERMINET_CUDA_CHECK(cudaMemsetAsync(d_fp64_count, 0, sizeof(int), ctx.stream()));
      }
      const std::size_t smem = large_detail::block_lu_inv_smem_bytes<T>(ne);
      large_detail::fir_block_slogdet_inv_dgetri_kernel<T, false>
          <<<static_cast<unsigned int>(M_mats), 256, smem, ctx.stream()>>>(
              M_mats, static_cast<unsigned int>(ne), full_A, ainv_out, signs_k, logdets_k, d_fp64_count, d_fp64_list);
      FERMINET_CUDA_LAUNCH_CHECK();
      large_detail::launch_fp64_rescue_after_fp32<T, false>(ctx, arena, M_mats, ne, full_A, d_fp64_count, d_fp64_list,
                                                            signs_k, logdets_k, ainv_out);
      return;
    }
    large_detail::launch_slogdet_and_inv_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k, ainv_out);
  }
}

// =============================================================================
// 2. Orbital Channel Gather / Scatter, Low-Rank Assembly & LogSumExp Helpers
// =============================================================================

template <typename T>
__global__ void gather_spin_rows_kernel(std::size_t B_c,
                                        std::size_t ne,
                                        std::size_t n_el,
                                        std::size_t row_off,
                                        std::size_t C,
                                        const T* __restrict__ src,
                                        T* __restrict__ dst) {
  const std::size_t total = B_c * n_el * C;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  if (total <= 0xffffffffULL) {
    const unsigned int idx_u = static_cast<unsigned int>(idx);
    const unsigned int c_u = static_cast<unsigned int>(C);
    const unsigned int nel_u = static_cast<unsigned int>(n_el);
    const unsigned int row = idx_u / c_u;
    const unsigned int c = idx_u - row * c_u;
    const unsigned int b = row / nel_u;
    const unsigned int i_loc = row - b * nel_u;
    dst[idx] = large_detail::sl_ldg(src + (static_cast<std::size_t>(b) * ne + row_off + i_loc) * C + c);
  } else {
    const std::size_t row = idx / C;
    const std::size_t c = idx - row * C;
    const std::size_t b = row / n_el;
    const std::size_t i_loc = row - b * n_el;
    dst[idx] = large_detail::sl_ldg(src + (b * ne + row_off + i_loc) * C + c);
  }
}

template <typename T>
__global__ void scatter_add_spin_rows_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t n_el,
                                             std::size_t row_off,
                                             std::size_t C,
                                             const T* __restrict__ src,
                                             T* __restrict__ dst_acc) {
  const std::size_t total = B_c * n_el * C;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  if (total <= 0xffffffffULL) {
    const unsigned int idx_u = static_cast<unsigned int>(idx);
    const unsigned int c_u = static_cast<unsigned int>(C);
    const unsigned int nel_u = static_cast<unsigned int>(n_el);
    const unsigned int row = idx_u / c_u;
    const unsigned int c = idx_u - row * c_u;
    const unsigned int b = row / nel_u;
    const unsigned int i_loc = row - b * nel_u;
    dst_acc[(static_cast<std::size_t>(b) * ne + row_off + i_loc) * C + c] += large_detail::sl_ldg(src + idx);
  } else {
    const std::size_t row = idx / C;
    const std::size_t c = idx - row * C;
    const std::size_t b = row / n_el;
    const std::size_t i_loc = row - b * n_el;
    dst_acc[(b * ne + row_off + i_loc) * C + c] += large_detail::sl_ldg(src + idx);
  }
}

/// Scatter spin-channel `(o_lin + optional bias) * env` into `[B_c, k_count, ne, col_dim]`
/// (for active-state slice `k_start .. k_start + k_count - 1`), optionally writing `o_lin + bias`
/// back into `pre_env_out` (for VJP)!
template <typename T>
__global__ void scatter_orb_env_slice_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t n_el,
                                             std::size_t row_off,
                                             std::size_t k_tot,
                                             std::size_t k_start,
                                             std::size_t k_count,
                                             std::size_t col_dim,
                                             const T* __restrict__ o_lin,
                                             const T* __restrict__ bias,
                                             const T* __restrict__ env,
                                             T* __restrict__ pre_env_out,
                                             T* __restrict__ dst_out) {
  const std::size_t M_full = k_tot * col_dim;
  const std::size_t total = B_c * n_el * M_full;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t row = idx / M_full;
  const std::size_t col = idx - row * M_full;
  const std::size_t b = row / n_el;
  const std::size_t ig = row_off + (row - b * n_el);

  const T lv = o_lin[idx] + ((bias != nullptr) ? large_detail::sl_ldg(bias + col) : T(0));
  if (pre_env_out != nullptr)
    pre_env_out[idx] = lv;

  const std::size_t k = col / col_dim;
  if (k < k_start || k >= k_start + k_count)
    return;
  const std::size_t k_loc = k - k_start;
  const std::size_t j = col - k * col_dim;
  dst_out[((b * k_count + k_loc) * ne + ig) * col_dim + j] = lv * env[idx];
}

/// Add low-rank contribution `P @ V` into `full_A [B_c, k_count, ne, ne]`:
/// `P` has layout `[B_c, k_count, ne, R]`, `V` is `v_mat + k_start * R * ne` (`[k_count, R, ne]`).
template <typename T>
__global__ void assemble_lowrank_A_kernel(std::size_t B_c,
                                          std::size_t k_count,
                                          std::size_t ne,
                                          std::size_t rank,
                                          const T* __restrict__ plr_in,
                                          const T* __restrict__ v_slice,
                                          T* __restrict__ full_A_inout) {
  const std::size_t total = B_c * k_count * ne * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const std::size_t rem0 = idx / ne;
  const std::size_t j = idx - rem0 * ne;
  const std::size_t rem1 = rem0 / ne;
  const std::size_t i = rem0 - rem1 * ne;
  const std::size_t b = rem1 / k_count;
  const std::size_t k_loc = rem1 - b * k_count;

  const T* p_row = plr_in + ((b * k_count + k_loc) * ne + i) * rank;
  const T* v_k = v_slice + k_loc * rank * ne + j;
  T acc = full_A_inout[idx];
  for (std::size_t r = 0; r < rank; ++r) {
    acc = large_detail::sl_fma(large_detail::sl_ldg(p_row + r), large_detail::sl_ldg(v_k + r * ne), acc);
  }
  full_A_inout[idx] = acc;
}

/// Combine `K_det` determinants via signed logsumexp + optional Jastrow terms + `state_scale`,
/// and optionally write `det_weights_out [B_c, K_det]`.
template <typename T>
__global__ void combine_logsumexp_primal_kernel(std::size_t B_c,
                                                std::size_t K_det,
                                                double state_scale,
                                                const double* __restrict__ signs_k,
                                                const double* __restrict__ logdets_k,
                                                const T* __restrict__ j_simple,
                                                const T* __restrict__ j_neural,
                                                const T* __restrict__ j_reg,
                                                T* __restrict__ sign_out,
                                                T* __restrict__ log_abs_out,
                                                double* __restrict__ det_weights_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;

  const double* sk = signs_k + b * K_det;
  const double* lk = logdets_k + b * K_det;
  double m = -INFINITY;
  for (std::size_t k = 0; k < K_det; ++k) {
    if (sk[k] != 0.0 && lk[k] > m)
      m = lk[k];
  }

  double s_sum = 0.0;
  if (isfinite(m)) {
    for (std::size_t k = 0; k < K_det; ++k) {
      if (sk[k] != 0.0)
        s_sum += sk[k] * exp(lk[k] - m);
    }
  }

  double s_out = 0.0;
  double l_out = -INFINITY;
  if (isfinite(m) && fabs(s_sum) > 0.0) {
    s_out = (s_sum > 0.0) ? 1.0 : -1.0;
    l_out = m + log(fabs(s_sum));
    if (j_simple != nullptr)
      l_out += static_cast<double>(j_simple[b]);
    if (j_neural != nullptr)
      l_out += static_cast<double>(j_neural[b]);
    if (j_reg != nullptr)
      l_out += static_cast<double>(j_reg[b]);
    l_out += state_scale;
  }

  if (sign_out != nullptr)
    sign_out[b] = static_cast<T>(s_out);
  if (log_abs_out != nullptr)
    log_abs_out[b] = static_cast<T>(l_out);

  if (det_weights_out != nullptr) {
    double* wk = det_weights_out + b * K_det;
    if (isfinite(m) && fabs(s_sum) > 0.0) {
      const double inv_s = 1.0 / s_sum;
      for (std::size_t k = 0; k < K_det; ++k) {
        wk[k] = (sk[k] != 0.0) ? (sk[k] * exp(lk[k] - m) * inv_s) : 0.0;
      }
    } else {
      for (std::size_t k = 0; k < K_det; ++k)
        wk[k] = 0.0;
    }
  }
}

template <typename T>
__global__ void scale_ainv_T_to_dA_kernel(std::size_t B_c,
                                          std::size_t K_det,
                                          std::size_t ne,
                                          const double* __restrict__ det_weights,
                                          const T* __restrict__ walker_weights,
                                          const T* __restrict__ ainv,
                                          T* __restrict__ dA_out) {
  const std::size_t nn = ne * ne;
  const std::size_t total = B_c * K_det * nn;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  std::size_t m, i, j;
  if (total <= 0xffffffffULL) {
    const unsigned int idx_u = static_cast<unsigned int>(idx);
    const unsigned int nn_u = static_cast<unsigned int>(nn);
    const unsigned int ne_u = static_cast<unsigned int>(ne);
    const unsigned int m_u = idx_u / nn_u;
    const unsigned int ij_u = idx_u - m_u * nn_u;
    const unsigned int i_u = ij_u / ne_u;
    const unsigned int j_u = ij_u - i_u * ne_u;
    m = m_u;
    i = i_u;
    j = j_u;
  } else {
    m = idx / nn;
    const std::size_t ij = idx - m * nn;
    i = ij / ne;
    j = ij - i * ne;
  }
  const std::size_t b = m / K_det;
  const double wb = (walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0;
  const double sc = wb * det_weights[m];
  dA_out[idx] = static_cast<T>(sc * static_cast<double>(large_detail::sl_ldg(ainv + m * nn + j * ne + i)));
}

/// Vectorized in-place scaling `invT_inout[m] *= wb * det_weights[m]` (eliminates `dA` allocation!).
template <typename T>
__global__ __launch_bounds__(256) void fir_scale_invT_inplace_kernel(std::size_t M_mats,
                                                                     unsigned int K_det,
                                                                     unsigned int ne,
                                                                     const double* __restrict__ det_weights,
                                                                     const T* __restrict__ walker_weights,
                                                                     T* __restrict__ invT_inout) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const std::size_t b = m / K_det;
  double sc = 1.0;
  if (det_weights != nullptr)
    sc *= det_weights[m];
  if (walker_weights != nullptr)
    sc *= static_cast<double>(walker_weights[b]);

  const unsigned int nn = ne * ne;
  T* mat = invT_inout + m * static_cast<std::size_t>(nn);

  if constexpr (std::is_same_v<T, float>) {
    if ((nn & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(mat) & 15u) == 0u) {
      float4* m4 = reinterpret_cast<float4*>(mat);
      const unsigned int n4 = nn >> 2;
      if (sc == 0.0) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned int idx = tid; idx < n4; idx += 256u)
          m4[idx] = z4;
      } else {
        for (unsigned int idx = tid; idx < n4; idx += 256u) {
          float4 v = m4[idx];
          v.x = static_cast<float>(sc * static_cast<double>(v.x));
          v.y = static_cast<float>(sc * static_cast<double>(v.y));
          v.z = static_cast<float>(sc * static_cast<double>(v.z));
          v.w = static_cast<float>(sc * static_cast<double>(v.w));
          m4[idx] = v;
        }
      }
      return;
    }
  } else {
    if ((nn & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(mat) & 15u) == 0u) {
      double2* m2 = reinterpret_cast<double2*>(mat);
      const unsigned int n2 = nn >> 1;
      if (sc == 0.0) {
        const double2 z2 = make_double2(0.0, 0.0);
        for (unsigned int idx = tid; idx < n2; idx += 256u)
          m2[idx] = z2;
      } else {
        for (unsigned int idx = tid; idx < n2; idx += 256u) {
          double2 v = m2[idx];
          v.x *= sc;
          v.y *= sc;
          m2[idx] = v;
        }
      }
      return;
    }
  }
  if (sc == 0.0) {
    for (unsigned int idx = tid; idx < nn; idx += 256u)
      mat[idx] = T(0);
  } else {
    for (unsigned int idx = tid; idx < nn; idx += 256u) {
      mat[idx] = static_cast<T>(sc * static_cast<double>(mat[idx]));
    }
  }
}

template <typename T>
inline void launch_fir_scale_invT_inplace(CudaContext& ctx,
                                          std::size_t B_c,
                                          std::size_t K_det,
                                          std::size_t ne,
                                          const double* det_weights,
                                          const T* walker_weights,
                                          T* invT_inout) {
  const std::size_t M_mats = B_c * K_det;
  if (M_mats == 0 || ne == 0)
    return;
  if (det_weights == nullptr && walker_weights == nullptr)
    return;
  fir_scale_invT_inplace_kernel<T><<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
      M_mats, static_cast<unsigned int>(K_det), static_cast<unsigned int>(ne), det_weights, walker_weights, invT_inout);
  FERMINET_CUDA_LAUNCH_CHECK();
}

/// Compute `dP [B_c, k_count, ne, rank] = dA [B_c, k_count, ne, ne] @ V^T` (`V`: `[k_count, R, ne]`).
template <typename T>
__global__ void lowrank_dP_kernel(std::size_t B_c,
                                  std::size_t k_count,
                                  std::size_t ne,
                                  std::size_t rank,
                                  const T* __restrict__ dA,
                                  const T* __restrict__ v_slice,
                                  T* __restrict__ dP_out) {
  const std::size_t total = B_c * k_count * ne * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const std::size_t rem0 = idx / rank;
  const std::size_t r = idx - rem0 * rank;
  const std::size_t rem1 = rem0 / ne;
  const std::size_t i = rem0 - rem1 * ne;
  const std::size_t b = rem1 / k_count;
  const std::size_t k_loc = rem1 - b * k_count;

  const T* da_row = dA + ((b * k_count + k_loc) * ne + i) * ne;
  const T* v_kr = v_slice + (k_loc * rank + r) * ne;
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) {
    acc = large_detail::sl_fma(large_detail::sl_ldg(da_row + j), large_detail::sl_ldg(v_kr + j), acc);
  }
  dP_out[idx] = acc;
}

// Fast 100%-Coalesced Warp-per-Row SMEM `dP = (sc * invT) @ V^T` for `rank == 16`:
// Each warp streams `invT[i, j]` 100% coalesced (1x HBM read!), accumulates all 16 rank cols in
// registers against zero-conflict `s_V[r, j]`, reduces via 16-shuffle binary butterfly into lanes
// `0..15`, and executes a single coalesced store!
template <typename T>
__global__ __launch_bounds__(128) void fir_lowrank_dP_coalesced_r16_kernel(std::size_t M_mats,
                                                                           unsigned int K_det,
                                                                           unsigned int ne,
                                                                           const T* __restrict__ invT,
                                                                           const double* __restrict__ det_weights,
                                                                           const T* __restrict__ walker_weights,
                                                                           const T* __restrict__ v_slice,
                                                                           T* __restrict__ dP_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const unsigned int k = static_cast<unsigned int>(m % K_det);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  T* dP_m = dP_out + m * (static_cast<std::size_t>(ne) * 16u);
  const bool has_sc = (det_weights != nullptr || walker_weights != nullptr);
  double sc = 1.0;
  if (det_weights != nullptr)
    sc *= det_weights[m];
  if (walker_weights != nullptr)
    sc *= static_cast<double>(walker_weights[m / K_det]);
  if (has_sc && sc == 0.0) {
    const unsigned int nr = ne * 16u;
    for (unsigned int idx = tid; idx < nr; idx += 128u)
      dP_m[idx] = T(0);
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_V = reinterpret_cast<T*>(smem_raw);  // [16 * ne]

  const T* v_k = v_slice + static_cast<std::size_t>(k) * (16u * ne);
  const unsigned int v_elems = 16u * ne;
  for (unsigned int idx = tid; idx < v_elems; idx += 128u) {
    s_V[idx] = large_detail::sl_ldg(v_k + idx);
  }
  __syncthreads();

  const T* inv_m = invT + m * (static_cast<std::size_t>(ne) * ne);
  const bool s8 = (lane & 8u) != 0u;
  const bool s4 = (lane & 4u) != 0u;
  const bool s2 = (lane & 2u) != 0u;
  const bool s1 = (lane & 1u) != 0u;

  for (unsigned int i = wid; i < ne; i += 4u) {
    const T* inv_row = inv_m + static_cast<std::size_t>(i) * ne;
    T c0 = T(0), c1 = T(0), c2 = T(0), c3 = T(0);
    T c4 = T(0), c5 = T(0), c6 = T(0), c7 = T(0);
    T c8 = T(0), c9 = T(0), c10 = T(0), c11 = T(0);
    T c12 = T(0), c13 = T(0), c14 = T(0), c15 = T(0);
    for (unsigned int j = lane; j < ne; j += 32u) {
      const T a = large_detail::sl_ldg(inv_row + j);
      c0 = large_detail::sl_fma(a, s_V[0u * ne + j], c0);
      c1 = large_detail::sl_fma(a, s_V[1u * ne + j], c1);
      c2 = large_detail::sl_fma(a, s_V[2u * ne + j], c2);
      c3 = large_detail::sl_fma(a, s_V[3u * ne + j], c3);
      c4 = large_detail::sl_fma(a, s_V[4u * ne + j], c4);
      c5 = large_detail::sl_fma(a, s_V[5u * ne + j], c5);
      c6 = large_detail::sl_fma(a, s_V[6u * ne + j], c6);
      c7 = large_detail::sl_fma(a, s_V[7u * ne + j], c7);
      c8 = large_detail::sl_fma(a, s_V[8u * ne + j], c8);
      c9 = large_detail::sl_fma(a, s_V[9u * ne + j], c9);
      c10 = large_detail::sl_fma(a, s_V[10u * ne + j], c10);
      c11 = large_detail::sl_fma(a, s_V[11u * ne + j], c11);
      c12 = large_detail::sl_fma(a, s_V[12u * ne + j], c12);
      c13 = large_detail::sl_fma(a, s_V[13u * ne + j], c13);
      c14 = large_detail::sl_fma(a, s_V[14u * ne + j], c14);
      c15 = large_detail::sl_fma(a, s_V[15u * ne + j], c15);
    }

    // 16-shuffle binary butterfly: lanes 0..15 hold full 32-lane sums for cols 0..15 in order!
    T b0 = (s8 ? c8 : c0) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c0 : c8, 8);
    T b1 = (s8 ? c9 : c1) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c1 : c9, 8);
    T b2 = (s8 ? c10 : c2) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c2 : c10, 8);
    T b3 = (s8 ? c11 : c3) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c3 : c11, 8);
    T b4 = (s8 ? c12 : c4) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c4 : c12, 8);
    T b5 = (s8 ? c13 : c5) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c5 : c13, 8);
    T b6 = (s8 ? c14 : c6) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c6 : c14, 8);
    T b7 = (s8 ? c15 : c7) + __shfl_xor_sync(fir_math::kFullMask, s8 ? c7 : c15, 8);

    T q0 = (s4 ? b4 : b0) + __shfl_xor_sync(fir_math::kFullMask, s4 ? b0 : b4, 4);
    T q1 = (s4 ? b5 : b1) + __shfl_xor_sync(fir_math::kFullMask, s4 ? b1 : b5, 4);
    T q2 = (s4 ? b6 : b2) + __shfl_xor_sync(fir_math::kFullMask, s4 ? b2 : b6, 4);
    T q3 = (s4 ? b7 : b3) + __shfl_xor_sync(fir_math::kFullMask, s4 ? b3 : b7, 4);

    T p0 = (s2 ? q2 : q0) + __shfl_xor_sync(fir_math::kFullMask, s2 ? q0 : q2, 2);
    T p1 = (s2 ? q3 : q1) + __shfl_xor_sync(fir_math::kFullMask, s2 ? q1 : q3, 2);

    T v = (s1 ? p1 : p0) + __shfl_xor_sync(fir_math::kFullMask, s1 ? p0 : p1, 1);
    v += __shfl_xor_sync(fir_math::kFullMask, v, 16);

    if (lane < 16u) {
      if (has_sc)
        v = static_cast<T>(sc * static_cast<double>(v));
      dP_m[static_cast<std::size_t>(i) * 16u + lane] = v;
    }
  }
}

// Generic 100%-Coalesced Warp-per-Row SMEM `dP = (sc * invT) @ V^T` (any `rank`, 8-col strips).
template <typename T>
__global__ __launch_bounds__(128) void fir_lowrank_dP_coalesced_r8_kernel(std::size_t M_mats,
                                                                          unsigned int K_det,
                                                                          unsigned int ne,
                                                                          unsigned int rank,
                                                                          const T* __restrict__ invT,
                                                                          const double* __restrict__ det_weights,
                                                                          const T* __restrict__ walker_weights,
                                                                          const T* __restrict__ v_slice,
                                                                          T* __restrict__ dP_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const unsigned int k = static_cast<unsigned int>(m % K_det);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  T* dP_m = dP_out + m * (static_cast<std::size_t>(ne) * rank);
  const bool has_sc = (det_weights != nullptr || walker_weights != nullptr);
  double sc = 1.0;
  if (det_weights != nullptr)
    sc *= det_weights[m];
  if (walker_weights != nullptr)
    sc *= static_cast<double>(walker_weights[m / K_det]);
  if (has_sc && sc == 0.0) {
    const unsigned int nr = ne * rank;
    for (unsigned int idx = tid; idx < nr; idx += 128u)
      dP_m[idx] = T(0);
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_V = reinterpret_cast<T*>(smem_raw);  // [rank * ne]

  const T* v_k = v_slice + static_cast<std::size_t>(k) * rank * ne;
  const unsigned int v_elems = rank * ne;
  for (unsigned int idx = tid; idx < v_elems; idx += 128u) {
    s_V[idx] = large_detail::sl_ldg(v_k + idx);
  }
  __syncthreads();

  const T* inv_m = invT + m * (static_cast<std::size_t>(ne) * ne);
  const bool s4 = (lane & 4u) != 0u;
  const bool s2 = (lane & 2u) != 0u;
  const bool s1 = (lane & 1u) != 0u;

  for (unsigned int i = wid; i < ne; i += 4u) {
    const T* inv_row = inv_m + static_cast<std::size_t>(i) * ne;
    for (unsigned int r0 = 0u; r0 < rank; r0 += 8u) {
      const unsigned int rem = rank - r0;
      T c0 = T(0), c1 = T(0), c2 = T(0), c3 = T(0);
      T c4 = T(0), c5 = T(0), c6 = T(0), c7 = T(0);
      for (unsigned int j = lane; j < ne; j += 32u) {
        const T a = large_detail::sl_ldg(inv_row + j);
        c0 = large_detail::sl_fma(a, s_V[(r0 + 0u) * ne + j], c0);
        if (rem > 1u)
          c1 = large_detail::sl_fma(a, s_V[(r0 + 1u) * ne + j], c1);
        if (rem > 2u)
          c2 = large_detail::sl_fma(a, s_V[(r0 + 2u) * ne + j], c2);
        if (rem > 3u)
          c3 = large_detail::sl_fma(a, s_V[(r0 + 3u) * ne + j], c3);
        if (rem > 4u)
          c4 = large_detail::sl_fma(a, s_V[(r0 + 4u) * ne + j], c4);
        if (rem > 5u)
          c5 = large_detail::sl_fma(a, s_V[(r0 + 5u) * ne + j], c5);
        if (rem > 6u)
          c6 = large_detail::sl_fma(a, s_V[(r0 + 6u) * ne + j], c6);
        if (rem > 7u)
          c7 = large_detail::sl_fma(a, s_V[(r0 + 7u) * ne + j], c7);
      }

      T q0 = (s4 ? c4 : c0) + __shfl_xor_sync(fir_math::kFullMask, s4 ? c0 : c4, 4);
      T q1 = (s4 ? c5 : c1) + __shfl_xor_sync(fir_math::kFullMask, s4 ? c1 : c5, 4);
      T q2 = (s4 ? c6 : c2) + __shfl_xor_sync(fir_math::kFullMask, s4 ? c2 : c6, 4);
      T q3 = (s4 ? c7 : c3) + __shfl_xor_sync(fir_math::kFullMask, s4 ? c3 : c7, 4);

      T p0 = (s2 ? q2 : q0) + __shfl_xor_sync(fir_math::kFullMask, s2 ? q0 : q2, 2);
      T p1 = (s2 ? q3 : q1) + __shfl_xor_sync(fir_math::kFullMask, s2 ? q1 : q3, 2);

      T v = (s1 ? p1 : p0) + __shfl_xor_sync(fir_math::kFullMask, s1 ? p0 : p1, 1);
      v += __shfl_xor_sync(fir_math::kFullMask, v, 8);
      v += __shfl_xor_sync(fir_math::kFullMask, v, 16);

      if (lane < 8u && (r0 + lane) < rank) {
        if (has_sc)
          v = static_cast<T>(sc * static_cast<double>(v));
        dP_m[static_cast<std::size_t>(i) * rank + r0 + lane] = v;
      }
    }
  }
}

// Fast 128-Thread 2-Row x 4-Col Register-Tiled SMEM `dP = (sc * invT) @ V^T` (`float`, `rank % 4 == 0`):
// Optimal in FP32 where `invT` fits in L1/L2 cache (zero shuffle overhead + `float4` coalesced stores).
template <typename T>
__global__ __launch_bounds__(128) void fir_lowrank_dP_smem_r4_kernel(std::size_t M_mats,
                                                                     unsigned int K_det,
                                                                     unsigned int ne,
                                                                     unsigned int rank,
                                                                     const T* __restrict__ invT,
                                                                     const double* __restrict__ det_weights,
                                                                     const T* __restrict__ walker_weights,
                                                                     const T* __restrict__ v_slice,
                                                                     T* __restrict__ dP_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const unsigned int k = static_cast<unsigned int>(m % K_det);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int LD_v = ne | 1u;

  T* dP_m = dP_out + m * (static_cast<std::size_t>(ne) * rank);
  const bool has_sc = (det_weights != nullptr || walker_weights != nullptr);
  double sc = 1.0;
  if (det_weights != nullptr)
    sc *= det_weights[m];
  if (walker_weights != nullptr)
    sc *= static_cast<double>(walker_weights[m / K_det]);
  if (has_sc && sc == 0.0) {
    const unsigned int nr = ne * rank;
    for (unsigned int idx = tid; idx < nr; idx += 128u)
      dP_m[idx] = T(0);
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_V = reinterpret_cast<T*>(smem_raw);  // [rank * LD_v]

  const T* v_k = v_slice + static_cast<std::size_t>(k) * rank * ne;
  for (unsigned int idx = tid; idx < rank * ne; idx += 128u) {
    const unsigned int r = idx / ne;
    const unsigned int j = idx - r * ne;
    s_V[r * LD_v + j] = large_detail::sl_ldg(v_k + idx);
  }
  __syncthreads();

  const T* dA_m = invT + m * (static_cast<std::size_t>(ne) * ne);
  const unsigned int r4 = rank >> 2;
  const unsigned int r_tiles = (ne + 1u) >> 1;
  const unsigned int total = r_tiles * r4;
  for (unsigned int t = tid; t < total; t += 128u) {
    const unsigned int i0 = (t / r4) << 1;
    const unsigned int r0 = (t % r4) << 2;
    const bool h1 = (i0 + 1u < ne);
    const T* a0 = dA_m + i0 * ne;
    const T* a1 = h1 ? (a0 + ne) : a0;
    const T* v0 = s_V + (r0 + 0u) * LD_v;
    const T* v1 = s_V + (r0 + 1u) * LD_v;
    const T* v2 = s_V + (r0 + 2u) * LD_v;
    const T* v3 = s_V + (r0 + 3u) * LD_v;
    T c00 = T(0), c01 = T(0), c02 = T(0), c03 = T(0);
    T c10 = T(0), c11 = T(0), c12 = T(0), c13 = T(0);
    for (unsigned int j = 0u; j < ne; ++j) {
      const T da0 = large_detail::sl_ldg(a0 + j);
      const T da1 = large_detail::sl_ldg(a1 + j);
      const T vj0 = v0[j], vj1 = v1[j], vj2 = v2[j], vj3 = v3[j];
      c00 = large_detail::sl_fma(da0, vj0, c00);
      c01 = large_detail::sl_fma(da0, vj1, c01);
      c02 = large_detail::sl_fma(da0, vj2, c02);
      c03 = large_detail::sl_fma(da0, vj3, c03);
      c10 = large_detail::sl_fma(da1, vj0, c10);
      c11 = large_detail::sl_fma(da1, vj1, c11);
      c12 = large_detail::sl_fma(da1, vj2, c12);
      c13 = large_detail::sl_fma(da1, vj3, c13);
    }
    if (has_sc) {
      c00 = static_cast<T>(sc * static_cast<double>(c00));
      c01 = static_cast<T>(sc * static_cast<double>(c01));
      c02 = static_cast<T>(sc * static_cast<double>(c02));
      c03 = static_cast<T>(sc * static_cast<double>(c03));
      c10 = static_cast<T>(sc * static_cast<double>(c10));
      c11 = static_cast<T>(sc * static_cast<double>(c11));
      c12 = static_cast<T>(sc * static_cast<double>(c12));
      c13 = static_cast<T>(sc * static_cast<double>(c13));
    }
    T* dst0 = dP_m + i0 * rank + r0;
    if constexpr (std::is_same_v<T, float>) {
      if ((reinterpret_cast<std::uintptr_t>(dst0) & 15u) == 0u) {
        *reinterpret_cast<float4*>(dst0) = make_float4(c00, c01, c02, c03);
      } else {
        dst0[0] = c00;
        dst0[1] = c01;
        dst0[2] = c02;
        dst0[3] = c03;
      }
      if (h1) {
        T* dst1 = dP_m + (i0 + 1u) * rank + r0;
        if ((reinterpret_cast<std::uintptr_t>(dst1) & 15u) == 0u) {
          *reinterpret_cast<float4*>(dst1) = make_float4(c10, c11, c12, c13);
        } else {
          dst1[0] = c10;
          dst1[1] = c11;
          dst1[2] = c12;
          dst1[3] = c13;
        }
      }
    } else {
      if ((reinterpret_cast<std::uintptr_t>(dst0) & 15u) == 0u) {
        reinterpret_cast<double2*>(dst0)[0] = make_double2(c00, c01);
        reinterpret_cast<double2*>(dst0)[1] = make_double2(c02, c03);
      } else {
        dst0[0] = c00;
        dst0[1] = c01;
        dst0[2] = c02;
        dst0[3] = c03;
      }
      if (h1) {
        T* dst1 = dP_m + (i0 + 1u) * rank + r0;
        if ((reinterpret_cast<std::uintptr_t>(dst1) & 15u) == 0u) {
          reinterpret_cast<double2*>(dst1)[0] = make_double2(c10, c11);
          reinterpret_cast<double2*>(dst1)[1] = make_double2(c12, c13);
        } else {
          dst1[0] = c10;
          dst1[1] = c11;
          dst1[2] = c12;
          dst1[3] = c13;
        }
      }
    }
  }
}

template <typename T>
__global__ void fir_lowrank_dP_weighted_fallback_kernel(std::size_t B_c,
                                                        std::size_t K_det,
                                                        std::size_t ne,
                                                        std::size_t rank,
                                                        const T* __restrict__ invT,
                                                        const double* __restrict__ det_weights,
                                                        const T* __restrict__ walker_weights,
                                                        const T* __restrict__ v_slice,
                                                        T* __restrict__ dP_out) {
  const std::size_t total = B_c * K_det * ne * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const std::size_t rem0 = idx / rank;
  const std::size_t r = idx - rem0 * rank;
  const std::size_t m = rem0 / ne;
  const std::size_t i = rem0 - m * ne;
  const std::size_t b = m / K_det;
  const std::size_t k_loc = m - b * K_det;

  const bool has_sc = (det_weights != nullptr || walker_weights != nullptr);
  double sc = 1.0;
  if (det_weights != nullptr)
    sc *= det_weights[m];
  if (walker_weights != nullptr)
    sc *= static_cast<double>(walker_weights[b]);
  if (has_sc && sc == 0.0) {
    dP_out[idx] = T(0);
    return;
  }

  const T* da_row = invT + (m * ne + i) * ne;
  const T* v_kr = v_slice + (k_loc * rank + r) * ne;
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) {
    acc = large_detail::sl_fma(large_detail::sl_ldg(da_row + j), large_detail::sl_ldg(v_kr + j), acc);
  }
  dP_out[idx] = has_sc ? static_cast<T>(sc * static_cast<double>(acc)) : acc;
}

/// Compute `dP_out [B_c, K_det, ne, rank] = (sc * invT) @ V^T` with precision-optimal SMEM kernels:
/// - `double`: 100%-coalesced warp-per-row butterfly (`r16` / `r8`, 2.4x faster at `ne=100` FP64!).
/// - `float`: 2x4 register-tiled `smem_r4` (`rank % 4 == 0`, zero shuffle overhead) / `r8` fallback.
/// Either or both of `det_weights` / `walker_weights` may be `nullptr`.
template <typename T>
inline void launch_fir_lowrank_dP_from_invT(CudaContext& ctx,
                                            std::size_t B_c,
                                            std::size_t K_det,
                                            std::size_t ne,
                                            std::size_t rank,
                                            const T* invT,
                                            const double* det_weights,
                                            const T* walker_weights,
                                            const T* v_slice,
                                            T* dP_out) {
  const std::size_t M_mats = B_c * K_det;
  if (M_mats == 0 || ne == 0 || rank == 0)
    return;

  if constexpr (std::is_same_v<T, float>) {
    if ((rank & 3u) == 0u) {
      const std::size_t LD_v = ne | std::size_t{1};
      const std::size_t smem_r4 = rank * LD_v * sizeof(T);
      if (large_detail::configure_fir_slater_smem<22, T>(ctx, fir_lowrank_dP_smem_r4_kernel<T>, smem_r4, false)) {
        fir_lowrank_dP_smem_r4_kernel<T><<<static_cast<unsigned int>(M_mats), 128, smem_r4, ctx.stream()>>>(
            M_mats, static_cast<unsigned int>(K_det), static_cast<unsigned int>(ne), static_cast<unsigned int>(rank),
            invT, det_weights, walker_weights, v_slice, dP_out);
        FERMINET_CUDA_LAUNCH_CHECK();
        return;
      }
    }
  }

  const std::size_t smem = rank * ne * sizeof(T);
  if constexpr (std::is_same_v<T, double>) {
    if (rank == 16 &&
        large_detail::configure_fir_slater_smem<20, T>(ctx, fir_lowrank_dP_coalesced_r16_kernel<T>, smem, false)) {
      fir_lowrank_dP_coalesced_r16_kernel<T><<<static_cast<unsigned int>(M_mats), 128, smem, ctx.stream()>>>(
          M_mats, static_cast<unsigned int>(K_det), static_cast<unsigned int>(ne), invT, det_weights, walker_weights,
          v_slice, dP_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }
  if (large_detail::configure_fir_slater_smem<21, T>(ctx, fir_lowrank_dP_coalesced_r8_kernel<T>, smem, false)) {
    fir_lowrank_dP_coalesced_r8_kernel<T><<<static_cast<unsigned int>(M_mats), 128, smem, ctx.stream()>>>(
        M_mats, static_cast<unsigned int>(K_det), static_cast<unsigned int>(ne), static_cast<unsigned int>(rank), invT,
        det_weights, walker_weights, v_slice, dP_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  const std::size_t total = M_mats * ne * rank;
  fir_lowrank_dP_weighted_fallback_kernel<T><<<static_cast<unsigned int>((total + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, K_det, ne, rank, invT, det_weights, walker_weights, v_slice, dP_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

/// Gather orbital cotangent from `[B_c, k_count, ne, col_dim]` (active slice `k_start..k_start+k_count`)
/// into spin-channel matrix `[B_c * n_el, k_tot * col_dim]` (zeros outside active state!).
template <typename T>
__global__ void gather_dorb_channel_slice_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t n_el,
                                                 std::size_t row_off,
                                                 std::size_t k_tot,
                                                 std::size_t k_start,
                                                 std::size_t k_count,
                                                 std::size_t col_dim,
                                                 const T* __restrict__ dM_slice,
                                                 T* __restrict__ dY_ch_out) {
  const std::size_t M_full = k_tot * col_dim;
  const std::size_t total = B_c * n_el * M_full;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  if (total <= 0xffffffffULL) {
    const unsigned int idx_u = static_cast<unsigned int>(idx);
    const unsigned int mf_u = static_cast<unsigned int>(M_full);
    const unsigned int nel_u = static_cast<unsigned int>(n_el);
    const unsigned int cd_u = static_cast<unsigned int>(col_dim);
    const unsigned int row = idx_u / mf_u;
    const unsigned int col = idx_u - row * mf_u;
    const unsigned int k = col / cd_u;
    const unsigned int ks_u = static_cast<unsigned int>(k_start);
    const unsigned int kc_u = static_cast<unsigned int>(k_count);
    if (k < ks_u || k >= ks_u + kc_u) {
      dY_ch_out[idx] = T(0);
      return;
    }
    const unsigned int b = row / nel_u;
    const unsigned int ig = static_cast<unsigned int>(row_off) + (row - b * nel_u);
    const unsigned int k_loc = k - ks_u;
    const unsigned int j = col - k * cd_u;
    dY_ch_out[idx] =
        large_detail::sl_ldg(dM_slice + ((static_cast<std::size_t>(b) * k_count + k_loc) * ne + ig) * col_dim + j);
  } else {
    const std::size_t row = idx / M_full;
    const std::size_t col = idx - row * M_full;
    const std::size_t k = col / col_dim;
    if (k < k_start || k >= k_start + k_count) {
      dY_ch_out[idx] = T(0);
      return;
    }
    const std::size_t b = row / n_el;
    const std::size_t ig = row_off + (row - b * n_el);
    const std::size_t k_loc = k - k_start;
    const std::size_t j = col - k * col_dim;
    dY_ch_out[idx] = large_detail::sl_ldg(dM_slice + ((b * k_count + k_loc) * ne + ig) * col_dim + j);
  }
}

__device__ __forceinline__ double fir_gather_scale_val(bool use_smem_wk,
                                                       const double* __restrict__ s_wk,
                                                       const double* __restrict__ det_weights,
                                                       std::size_t b,
                                                       unsigned int k_count,
                                                       unsigned int k_loc,
                                                       double wb) {
  if (use_smem_wk)
    return s_wk[k_loc];
  const double dw = (det_weights != nullptr) ? large_detail::sl_ldg(det_weights + b * k_count + k_loc) : 1.0;
  return wb * dw;
}

// Vectorized 1-block-per-row gather from `[B_c, k_count, ne, col_dim]` into
// `[B_c * n_el, k_tot * col_dim]` with zero-division inner loop and optional on-the-fly
// `det_weights` / `walker_weights` scaling!
template <typename T, int kThreads>
__global__ __launch_bounds__(kThreads) void fir_gather_dorb_vec_kernel(std::size_t B_c,
                                                                       unsigned int ne,
                                                                       unsigned int n_el,
                                                                       unsigned int row_off,
                                                                       unsigned int k_tot,
                                                                       unsigned int k_start,
                                                                       unsigned int k_count,
                                                                       unsigned int col_dim,
                                                                       const T* __restrict__ dM_slice,
                                                                       const double* __restrict__ det_weights,
                                                                       const T* __restrict__ walker_weights,
                                                                       T* __restrict__ dY_ch_out) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= B_c * n_el)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const std::size_t b = row / n_el;
  const unsigned int ig = row_off + static_cast<unsigned int>(row - b * n_el);
  const unsigned int M_full = k_tot * col_dim;
  const unsigned int k_end = k_start + k_count;
  T* dst_row = dY_ch_out + row * static_cast<std::size_t>(M_full);

  const bool has_w = (det_weights != nullptr || walker_weights != nullptr);
  const double wb = (walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0;
  const bool use_smem_wk = has_w && (k_count <= 256u);
  __shared__ double s_wk[256];
  if (use_smem_wk) {
    for (unsigned int kl = tid; kl < k_count; kl += static_cast<unsigned int>(kThreads)) {
      const double dw = (det_weights != nullptr) ? det_weights[b * k_count + kl] : 1.0;
      s_wk[kl] = wb * dw;
    }
    __syncthreads();
  }

  if constexpr (std::is_same_v<T, float>) {
    if ((col_dim & 3u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(dM_slice) | reinterpret_cast<std::uintptr_t>(dY_ch_out)) & 15u) == 0u) {
      const unsigned int M4 = col_dim >> 2;
      const unsigned int cols4 = M_full >> 2;
      unsigned int k = tid / M4;
      unsigned int j4 = tid - k * M4;
      const unsigned int dk = static_cast<unsigned int>(kThreads) / M4;
      const unsigned int dj = static_cast<unsigned int>(kThreads) - dk * M4;
      float4* dst4 = reinterpret_cast<float4*>(dst_row);
      const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned int c4 = tid; c4 < cols4; c4 += static_cast<unsigned int>(kThreads)) {
        if (k < k_start || k >= k_end) {
          dst4[c4] = z4;
        } else {
          const unsigned int k_loc = k - k_start;
          const float4* src4 = reinterpret_cast<const float4*>(dM_slice + ((b * k_count + k_loc) * ne + ig) * col_dim);
          float4 v = large_detail::sl_ldg(src4 + j4);
          if (has_w) {
            const double sc = fir_gather_scale_val(use_smem_wk, s_wk, det_weights, b, k_count, k_loc, wb);
            v.x = static_cast<float>(sc * static_cast<double>(v.x));
            v.y = static_cast<float>(sc * static_cast<double>(v.y));
            v.z = static_cast<float>(sc * static_cast<double>(v.z));
            v.w = static_cast<float>(sc * static_cast<double>(v.w));
          }
          dst4[c4] = v;
        }
        j4 += dj;
        if (j4 >= M4) {
          j4 -= M4;
          ++k;
        }
        k += dk;
      }
      return;
    }
    if ((col_dim & 1u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(dM_slice) | reinterpret_cast<std::uintptr_t>(dY_ch_out)) & 7u) == 0u) {
      const unsigned int M2 = col_dim >> 1;
      const unsigned int cols2 = M_full >> 1;
      unsigned int k = tid / M2;
      unsigned int j2 = tid - k * M2;
      const unsigned int dk = static_cast<unsigned int>(kThreads) / M2;
      const unsigned int dj = static_cast<unsigned int>(kThreads) - dk * M2;
      float2* dst2 = reinterpret_cast<float2*>(dst_row);
      const float2 z2 = make_float2(0.0f, 0.0f);
      for (unsigned int c2 = tid; c2 < cols2; c2 += static_cast<unsigned int>(kThreads)) {
        if (k < k_start || k >= k_end) {
          dst2[c2] = z2;
        } else {
          const unsigned int k_loc = k - k_start;
          const float2* src2 = reinterpret_cast<const float2*>(dM_slice + ((b * k_count + k_loc) * ne + ig) * col_dim);
          float2 v = large_detail::sl_ldg(src2 + j2);
          if (has_w) {
            const double sc = fir_gather_scale_val(use_smem_wk, s_wk, det_weights, b, k_count, k_loc, wb);
            v.x = static_cast<float>(sc * static_cast<double>(v.x));
            v.y = static_cast<float>(sc * static_cast<double>(v.y));
          }
          dst2[c2] = v;
        }
        j2 += dj;
        if (j2 >= M2) {
          j2 -= M2;
          ++k;
        }
        k += dk;
      }
      return;
    }
  } else {
    if ((col_dim & 1u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(dM_slice) | reinterpret_cast<std::uintptr_t>(dY_ch_out)) & 15u) == 0u) {
      const unsigned int M2 = col_dim >> 1;
      const unsigned int cols2 = M_full >> 1;
      unsigned int k = tid / M2;
      unsigned int j2 = tid - k * M2;
      const unsigned int dk = static_cast<unsigned int>(kThreads) / M2;
      const unsigned int dj = static_cast<unsigned int>(kThreads) - dk * M2;
      double2* dst2 = reinterpret_cast<double2*>(dst_row);
      const double2 z2 = make_double2(0.0, 0.0);
      for (unsigned int c2 = tid; c2 < cols2; c2 += static_cast<unsigned int>(kThreads)) {
        if (k < k_start || k >= k_end) {
          dst2[c2] = z2;
        } else {
          const unsigned int k_loc = k - k_start;
          const double2* src2 =
              reinterpret_cast<const double2*>(dM_slice + ((b * k_count + k_loc) * ne + ig) * col_dim);
          double2 v = large_detail::sl_ldg(src2 + j2);
          if (has_w) {
            const double sc = fir_gather_scale_val(use_smem_wk, s_wk, det_weights, b, k_count, k_loc, wb);
            v.x *= sc;
            v.y *= sc;
          }
          dst2[c2] = v;
        }
        j2 += dj;
        if (j2 >= M2) {
          j2 -= M2;
          ++k;
        }
        k += dk;
      }
      return;
    }
  }

  unsigned int k = tid / col_dim;
  unsigned int j = tid - k * col_dim;
  const unsigned int dk = static_cast<unsigned int>(kThreads) / col_dim;
  const unsigned int dj = static_cast<unsigned int>(kThreads) - dk * col_dim;
  for (unsigned int c = tid; c < M_full; c += static_cast<unsigned int>(kThreads)) {
    if (k < k_start || k >= k_end) {
      dst_row[c] = T(0);
    } else {
      const unsigned int k_loc = k - k_start;
      T v = large_detail::sl_ldg(dM_slice + ((b * k_count + k_loc) * ne + ig) * col_dim + j);
      if (has_w) {
        v = static_cast<T>(fir_gather_scale_val(use_smem_wk, s_wk, det_weights, b, k_count, k_loc, wb) *
                           static_cast<double>(v));
      }
      dst_row[c] = v;
    }
    j += dj;
    if (j >= col_dim) {
      j -= col_dim;
      ++k;
    }
    k += dk;
  }
}

/// Vectorized 1-block-per-row orbital cotangent gather with optional on-the-fly
/// `det_weights` / `walker_weights` scaling (eliminates `scale_ainv_T_to_dA` & speeds up gather 4-5x!).
template <typename T>
inline void launch_fir_gather_dorb_from_invT(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t n_el,
                                             std::size_t row_off,
                                             std::size_t k_tot,
                                             std::size_t k_start,
                                             std::size_t k_count,
                                             std::size_t col_dim,
                                             const T* dM_slice,
                                             const double* det_weights,
                                             const T* walker_weights,
                                             T* dY_ch_out) {
  const std::size_t rows = B_c * n_el;
  if (rows == 0 || k_tot == 0 || col_dim == 0)
    return;
  const std::size_t M_full = k_tot * col_dim;
  if (M_full <= 512) {
    fir_gather_dorb_vec_kernel<T, 128><<<static_cast<unsigned int>(rows), 128, 0, ctx.stream()>>>(
        B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_el), static_cast<unsigned int>(row_off),
        static_cast<unsigned int>(k_tot), static_cast<unsigned int>(k_start), static_cast<unsigned int>(k_count),
        static_cast<unsigned int>(col_dim), dM_slice, det_weights, walker_weights, dY_ch_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    fir_gather_dorb_vec_kernel<T, 256><<<static_cast<unsigned int>(rows), 256, 0, ctx.stream()>>>(
        B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_el), static_cast<unsigned int>(row_off),
        static_cast<unsigned int>(k_tot), static_cast<unsigned int>(k_start), static_cast<unsigned int>(k_count),
        static_cast<unsigned int>(col_dim), dM_slice, det_weights, walker_weights, dY_ch_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Scatter active-state `dV_active [B_c, K_det, R, ne]` into full `dV_b [B_c, k_tot, R, ne]`
/// (zeroing inactive states) when `num_states > 1`.
template <typename T>
__global__ void scatter_active_dV_kernel(std::size_t B_c,
                                         std::size_t k_tot,
                                         std::size_t k_start,
                                         std::size_t K_det,
                                         std::size_t rn,
                                         const T* __restrict__ dV_act,
                                         T* __restrict__ dV_full) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_tot * rn)
    return;
  const std::size_t elem = idx % rn;
  const std::size_t bk = idx / rn;
  const std::size_t b = bk / k_tot;
  const std::size_t k = bk % k_tot;
  if (k < k_start || k >= k_start + K_det) {
    dV_full[idx] = T(0);
  } else {
    dV_full[idx] = dV_act[(b * K_det + (k - k_start)) * rn + elem];
  }
}

/// HF pretraining orbital MSE loss & cotangent kernel (exact match to `GpuNodusFormer`).
template <typename T>
__global__ void fir_orb_mse_loss_cot_warp_kernel(std::size_t B_c,
                                                 std::size_t K_state,
                                                 std::size_t K_det,
                                                 std::size_t ne,
                                                 std::size_t na,
                                                 std::size_t nb,
                                                 double inv_denom,
                                                 const T* __restrict__ full_A,
                                                 const T* __restrict__ target_alpha,
                                                 const T* __restrict__ target_beta,
                                                 T* __restrict__ cot_A_out,
                                                 double* __restrict__ loss_b_out) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c)
    return;

  const std::size_t k_tot = K_state * K_det;
  const std::size_t nn = ne * ne;
  const std::size_t total_items = k_tot * nn;
  const std::size_t w_base = b * total_items;

  double l_acc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < total_items; idx += 32) {
    const std::size_t ij = idx % nn;
    const std::size_t sk = idx / nn;
    const std::size_t s = sk / K_det;
    const std::size_t i = ij / ne;
    const std::size_t j = ij % ne;

    double t_val = 0.0;
    if (i < na && j < na && target_alpha != nullptr) {
      t_val = static_cast<double>(target_alpha[(b * K_state + s) * na * na + i * na + j]);
    } else if (i >= na && j >= na && nb > 0 && target_beta != nullptr) {
      t_val = static_cast<double>(target_beta[(b * K_state + s) * nb * nb + (i - na) * nb + (j - na)]);
    }
    const double diff = static_cast<double>(full_A[w_base + idx]) - t_val;
    l_acc += diff * diff * inv_denom;
    if (cot_A_out != nullptr) {
      cot_A_out[w_base + idx] = static_cast<T>(2.0 * diff * inv_denom);
    }
  }
  const double l_sum = fir_math::warp_sum<double>(l_acc);
  if (lane == 0)
    loss_b_out[b] = l_sum;
}

// =============================================================================
// 3. Sparse-Row Low-Rank Slater Determinant Forward-Laplacian Jet (Spec §4)
// =============================================================================

/// Fuse 1e `orb1e_5p` (`[B_c*n_el, 5, 1, k_tot*ne]`) with `env_1e_5p` (`[B_c*n_el, 5, 1, k_tot*ne]`)
/// and scatter ONLY the active state's `K_det` slice (`[k_start .. k_start + K_det)`) into
/// determinant-major `(a1e_val, a1e_grad, a1e_lap)`:
///   - `a1e_val`:  `[B_c * K_det, ne, ne]`
///   - `a1e_grad`: `[B_c * K_det, ne, 3, ne]`
///   - `a1e_lap`:  `[B_c * K_det, ne, ne]`
template <typename T>
__global__ void fuse_env_1e_5p_scatter_active_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t n_el,
                                                     std::size_t row_off,
                                                     std::size_t k_tot,
                                                     std::size_t k_start,
                                                     std::size_t K_det,
                                                     ConstDeviceJetView<T> orb1e_5p,
                                                     ConstDeviceJetView<T> env1e_5p,
                                                     T* __restrict__ a1e_val_out,
                                                     T* __restrict__ a1e_grad_out,
                                                     T* __restrict__ a1e_lap_out) {
  const std::size_t M_act = K_det * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * M_act)
    return;

  const std::size_t col_act = idx % M_act;
  const std::size_t row = idx / M_act;
  const std::size_t b = row / n_el;
  const std::size_t ig = row_off + (row % n_el);
  const std::size_t k_loc = col_act / ne;
  const std::size_t j = col_act % ne;
  const std::size_t col_full = (k_start + k_loc) * ne + j;

  const T ov = orb1e_5p.val_ptr(row)[col_full];
  const T og0 = orb1e_5p.grad_ptr(row, 0)[col_full];
  const T og1 = orb1e_5p.grad_ptr(row, 1)[col_full];
  const T og2 = orb1e_5p.grad_ptr(row, 2)[col_full];
  const T ol = orb1e_5p.lap_ptr(row)[col_full];

  const T ev = env1e_5p.val_ptr(row)[col_full];
  const T eg0 = env1e_5p.grad_ptr(row, 0)[col_full];
  const T eg1 = env1e_5p.grad_ptr(row, 1)[col_full];
  const T eg2 = env1e_5p.grad_ptr(row, 2)[col_full];
  const T el = env1e_5p.lap_ptr(row)[col_full];

  const std::size_t m = b * K_det + k_loc;
  const std::size_t off_ij = (m * ne + ig) * ne + j;
  a1e_val_out[off_ij] = ov * ev;
  a1e_lap_out[off_ij] = ol * ev + ov * el + T(2) * (og0 * eg0 + og1 * eg1 + og2 * eg2);

  const std::size_t gbase = (m * ne + ig) * (3 * ne);
  a1e_grad_out[gbase + 0 * ne + j] = fir_math::fma_t(og0, ev, ov * eg0);
  a1e_grad_out[gbase + 1 * ne + j] = fir_math::fma_t(og1, ev, ov * eg1);
  a1e_grad_out[gbase + 2 * ne + j] = fir_math::fma_t(og2, ev, ov * eg2);
}

/// Tiled 32x32 SMEM assembly of `full_A [M_wtile, ne, ne] = a1e_val + P @ V` for walker tile
/// `[w0, w0 + W_tile)` (`plr_val`: `[B_c_total * ne, k_tot * rank]`, `v_slice`: `[K_det, rank, ne]`).
template <typename T>
__global__ __launch_bounds__(256) void assemble_lowrank_a_tiled_fir_kernel(std::size_t w0,
                                                                           std::size_t W_tile,
                                                                           std::size_t K_det,
                                                                           std::size_t k_start,
                                                                           std::size_t k_tot,
                                                                           std::size_t ne,
                                                                           std::size_t rank,
                                                                           const T* __restrict__ a1e_val,
                                                                           const T* __restrict__ plr_val,
                                                                           const T* __restrict__ v_slice,
                                                                           T* __restrict__ full_a_out) {
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.z);
  const std::size_t M_wtile = W_tile * K_det;
  if (m_loc >= M_wtile)
    return;

  const std::size_t bk = w0 * K_det + m_loc;
  const std::size_t b = w0 + (m_loc / K_det);
  const std::size_t k_loc = m_loc % K_det;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t nn = ne * ne;
  const std::size_t kr_stride = k_tot * rank;

  const std::size_t i0 = static_cast<std::size_t>(blockIdx.y) * 32;
  const std::size_t j0 = static_cast<std::size_t>(blockIdx.x) * 32;
  if (i0 >= ne || j0 >= ne)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 5;
  const int tx = tid & 31;

  __shared__ T s_p[32][17];
  __shared__ T s_v[16][33];

  T acc[4] = {T(0), T(0), T(0), T(0)};
  const T* p_base = plr_val + (b * ne) * kr_stride + k_abs * rank;
  const T* v_k = v_slice + k_loc * rank * ne;

  for (std::size_t r0 = 0; r0 < rank; r0 += 16) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int flat = tid + step * 256;
      const int pr = flat >> 4;
      const int pc = flat & 15;
      const std::size_t gi = i0 + static_cast<std::size_t>(pr);
      const std::size_t gr = r0 + static_cast<std::size_t>(pc);
      s_p[pr][pc] = (gi < ne && gr < rank) ? large_detail::sl_ldg(p_base + gi * kr_stride + gr) : T(0);
    }
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int vr = ty + step * 8;
      const std::size_t gr = r0 + static_cast<std::size_t>(vr);
      const std::size_t gj = j0 + static_cast<std::size_t>(tx);
      s_v[vr][tx] = (gr < rank && gj < ne) ? large_detail::sl_ldg(v_k + gr * ne + gj) : T(0);
    }
    __syncthreads();

    const int r_lim = ((rank - r0) < 16) ? static_cast<int>(rank - r0) : 16;
    for (int r = 0; r < r_lim; ++r) {
      const T vrj = s_v[r][tx];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        acc[u] = large_detail::sl_fma(s_p[ty + u * 8][r], vrj, acc[u]);
      }
    }
    __syncthreads();
  }

  const std::size_t j = j0 + static_cast<std::size_t>(tx);
  if (j < ne) {
    const T* a0 = a1e_val + bk * nn;
    T* dst = full_a_out + m_loc * nn;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const std::size_t i = i0 + static_cast<std::size_t>(ty + u * 8);
      if (i < ne) {
        dst[i * ne + j] = large_detail::sl_ldg(a0 + i * ne + j) + acc[u];
      }
    }
  }
}

/// Legacy signature preserved: Base Laplacian trace `Tr(M * lap(A_1e)) + sum B_{r,i} lap(P)_{i,r}`
/// upgraded with 32x33 SMEM transpose (eliminating uncoalesced stride-`ne` reads!).
template <typename T>
__global__ __launch_bounds__(256) void init_fir_slater_lap_trace_kernel(std::size_t M_mats,
                                                                        std::size_t K_det,
                                                                        std::size_t k_start,
                                                                        std::size_t k_tot,
                                                                        std::size_t ne,
                                                                        std::size_t rank,
                                                                        const double* __restrict__ signs_k,
                                                                        const T* __restrict__ ainv,
                                                                        const T* __restrict__ bt_mat,
                                                                        const T* __restrict__ a1e_lap,
                                                                        const T* __restrict__ plr_lap,
                                                                        double* __restrict__ dlog_out,
                                                                        double* __restrict__ llog_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (signs_k[m] == 0.0) {
    const std::size_t D = 3 * ne;
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 256) {
      dlog_out[m * D + d] = 0.0;
    }
    if (tid == 0)
      llog_out[m] = 0.0;
    return;
  }

  const std::size_t b = m / K_det;
  const std::size_t k_loc = m % K_det;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t nn = ne * ne;
  const T* M_m = ainv + m * nn;
  const T* lap1e_m = a1e_lap + m * nn;

  __shared__ T s_minv_t[32][33];
  __shared__ double s_w[8];

  const int ty = warp_id;
  const int tx = lane;
  double acc = 0.0;

  for (std::size_t i0 = 0; i0 < ne; i0 += 32) {
    for (std::size_t j0 = 0; j0 < ne; j0 += 32) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const std::size_t r = j0 + static_cast<std::size_t>(ty + u * 8);
        const std::size_t c = i0 + static_cast<std::size_t>(tx);
        s_minv_t[ty + u * 8][tx] = (r < ne && c < ne) ? M_m[r * ne + c] : T(0);
      }
      __syncthreads();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const std::size_t i = i0 + static_cast<std::size_t>(ty + u * 8);
        const std::size_t j = j0 + static_cast<std::size_t>(tx);
        if (i < ne && j < ne) {
          acc = fma(static_cast<double>(s_minv_t[tx][ty + u * 8]), static_cast<double>(lap1e_m[i * ne + j]), acc);
        }
      }
      __syncthreads();
    }
  }

  if (rank > 0) {
    const std::size_t nr = ne * rank;
    const std::size_t kr_stride = k_tot * rank;
    const T* bt_m = bt_mat + m * nr;
    const T* pl_b = plr_lap + (b * ne) * kr_stride + k_abs * rank;
    for (std::size_t ir = static_cast<std::size_t>(tid); ir < nr; ir += 256) {
      const std::size_t i = ir / rank;
      const std::size_t r = ir - i * rank;
      acc = fma(static_cast<double>(bt_m[ir]), static_cast<double>(pl_b[i * kr_stride + r]), acc);
    }
  }

  acc = fir_math::warp_sum<double>(acc);
  if (lane == 0)
    s_w[warp_id] = acc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w)
      tot += s_w[w];
    llog_out[m] = tot;
  }
}

/// Coalesced vectorized base Laplacian trace directly from `invT = (A^{-1})^T` (ZERO transpose!):
/// `Tr(M * lap(A_1e)) + sum_{i, r} B_T[i, r] * lap(P)[i, r]` in FP64 for walker tile `[w0, w0+W_tile)`.
template <typename T>
__global__ __launch_bounds__(256) void init_fir_slater_lap_trace_from_invT_kernel(std::size_t w0,
                                                                                  std::size_t W_tile,
                                                                                  std::size_t K_det,
                                                                                  std::size_t k_start,
                                                                                  std::size_t k_tot,
                                                                                  std::size_t ne,
                                                                                  std::size_t rank,
                                                                                  const double* __restrict__ signs_k,
                                                                                  const T* __restrict__ invT_wtile,
                                                                                  const T* __restrict__ bt_wtile,
                                                                                  const T* __restrict__ a1e_lap,
                                                                                  const T* __restrict__ plr_lap,
                                                                                  double* __restrict__ dlog_out,
                                                                                  double* __restrict__ llog_out) {
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.x);
  const std::size_t M_wtile = W_tile * K_det;
  if (m_loc >= M_wtile)
    return;

  const std::size_t bk = w0 * K_det + m_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (signs_k[bk] == 0.0) {
    const std::size_t D = 3 * ne;
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 256) {
      dlog_out[bk * D + d] = 0.0;
    }
    if (tid == 0)
      llog_out[bk] = 0.0;
    return;
  }

  const std::size_t b = w0 + (m_loc / K_det);
  const std::size_t k_loc = m_loc % K_det;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t nn = ne * ne;
  const T* invT_m = invT_wtile + m_loc * nn;
  const T* lap1e_m = a1e_lap + bk * nn;

  double acc = 0.0;
  if constexpr (std::is_same_v<T, float>) {
    if ((nn & 3u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(invT_m) | reinterpret_cast<std::uintptr_t>(lap1e_m)) & 15u) == 0u) {
      const float4* a4 = reinterpret_cast<const float4*>(invT_m);
      const float4* l4 = reinterpret_cast<const float4*>(lap1e_m);
      const std::size_t n4 = nn >> 2;
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < n4; idx += 256) {
        const float4 va = large_detail::sl_ldg(a4 + idx);
        const float4 vl = large_detail::sl_ldg(l4 + idx);
        acc = fma(static_cast<double>(va.x), static_cast<double>(vl.x), acc);
        acc = fma(static_cast<double>(va.y), static_cast<double>(vl.y), acc);
        acc = fma(static_cast<double>(va.z), static_cast<double>(vl.z), acc);
        acc = fma(static_cast<double>(va.w), static_cast<double>(vl.w), acc);
      }
    } else {
      for (std::size_t ij = static_cast<std::size_t>(tid); ij < nn; ij += 256) {
        acc = fma(static_cast<double>(large_detail::sl_ldg(invT_m + ij)),
                  static_cast<double>(large_detail::sl_ldg(lap1e_m + ij)), acc);
      }
    }
  } else {
    if ((nn & 1u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(invT_m) | reinterpret_cast<std::uintptr_t>(lap1e_m)) & 15u) == 0u) {
      const double2* a2 = reinterpret_cast<const double2*>(invT_m);
      const double2* l2 = reinterpret_cast<const double2*>(lap1e_m);
      const std::size_t n2 = nn >> 1;
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < n2; idx += 256) {
        const double2 va = large_detail::sl_ldg(a2 + idx);
        const double2 vl = large_detail::sl_ldg(l2 + idx);
        acc = fma(va.x, vl.x, fma(va.y, vl.y, acc));
      }
    } else {
      for (std::size_t ij = static_cast<std::size_t>(tid); ij < nn; ij += 256) {
        acc = fma(large_detail::sl_ldg(invT_m + ij), large_detail::sl_ldg(lap1e_m + ij), acc);
      }
    }
  }

  if (rank > 0) {
    const std::size_t nr = ne * rank;
    const std::size_t kr_stride = k_tot * rank;
    const T* bt_m = bt_wtile + m_loc * nr;
    const T* pl_b = plr_lap + (b * ne) * kr_stride + k_abs * rank;
    for (std::size_t ir = static_cast<std::size_t>(tid); ir < nr; ir += 256) {
      const std::size_t i = ir / rank;
      const std::size_t r = ir - i * rank;
      acc = fma(static_cast<double>(large_detail::sl_ldg(bt_m + ir)),
                static_cast<double>(large_detail::sl_ldg(pl_b + i * kr_stride + r)), acc);
    }
  }

  acc = fir_math::warp_sum<double>(acc);
  __shared__ double s_w[8];
  if (lane == 0)
    s_w[warp_id] = acc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w)
      tot += s_w[w];
    llog_out[bk] = tot;
  }
}

/// Specialized native-`T` `rank == 16` register + `LDS.128` + 2-neighbor MLP + XOR-swizzled SMEM
/// sparse trace kernel looping ONLY over `{e} U N_e` via `ee_rev_edge`, consuming precomputed
/// `H = a1e_grad @ invT^T` (`[M_wtile, 3*ne, ne]`).
/// Grid `(K_det, ceil(3*ne / 32), W_tile)` puts `k_loc` fastest for 100% L2 reuse across determinants!
template <typename T>
__global__ __launch_bounds__(256) void fir_sparse_lowrank_traces_r16_kernel(std::size_t B_c_total,
                                                                            std::size_t w0,
                                                                            std::size_t W_tile,
                                                                            std::size_t K_det,
                                                                            std::size_t k_start,
                                                                            std::size_t k_tot,
                                                                            std::size_t ne,
                                                                            const std::size_t* __restrict__ ee_row_ptr,
                                                                            const int* __restrict__ ee_col_idx,
                                                                            const std::size_t* __restrict__ ee_rev_edge,
                                                                            const double* __restrict__ signs_k,
                                                                            const T* __restrict__ h_wtile,
                                                                            const T* __restrict__ bt_wtile,
                                                                            const T* __restrict__ plr_jac,
                                                                            double* __restrict__ dlog_out,
                                                                            double* __restrict__ q_partials_out) {
  const std::size_t k_loc = static_cast<std::size_t>(blockIdx.x);
  const std::size_t ec_blk = static_cast<std::size_t>(blockIdx.y);
  const std::size_t w_loc = static_cast<std::size_t>(blockIdx.z);
  if (w_loc >= W_tile || k_loc >= K_det)
    return;

  const std::size_t m_loc = w_loc * K_det + k_loc;
  const std::size_t bk = (w0 + w_loc) * K_det + k_loc;
  const std::size_t num_ec_blks = static_cast<std::size_t>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (signs_k[bk] == 0.0) {
    if (tid == 0)
      q_partials_out[m_loc * num_ec_blks + ec_blk] = 0.0;
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_bt = reinterpret_cast<T*>(smem_raw);
  const int ne_i = static_cast<int>(ne);
  const int nr_i = ne_i * 16;
  T* s_cw = s_bt + nr_i;
  __shared__ double s_q_warp[8];

  const T* bt_src = bt_wtile + m_loc * static_cast<std::size_t>(nr_i);
  for (int idx = tid; idx < nr_i; idx += 256) {
    s_bt[idx] = large_detail::sl_ldg(bt_src + idx);
  }
  __syncthreads();

  const int D_i = 3 * ne_i;
  const std::size_t b = w0 + w_loc;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t kr_stride = k_tot * 16;
  const std::size_t bn = B_c_total * ne;
  const int half = lane >> 4;
  const int s_lane = lane & 15;
  const int r_base = half * 8;
  T* c_w = s_cw + warp_id * 256;

  double q_warp = 0.0;
  for (int step = 0; step < 4; ++step) {
    const int ec = static_cast<int>(ec_blk * 4 + static_cast<std::size_t>(step)) * 8 + warp_id;
    if (ec >= D_i)
      break;

    const int e = ec / 3;
    const int gamma = ec - 3 * e;
    const std::size_t be = b * ne + static_cast<std::size_t>(e);
    const T* h_ec = h_wtile + (m_loc * static_cast<std::size_t>(D_i) + static_cast<std::size_t>(ec)) * ne;
    const T h_ee = large_detail::sl_ldg(h_ec + e);
    const double t1 = static_cast<double>(h_ee);

    const std::size_t p0 = ee_row_ptr[be];
    const std::size_t p1 = ee_row_ptr[be + 1];
    const std::size_t deg = p1 - p0;

    T c_reg[8] = {T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0)};
    T hp_reg = T(0);

    for (std::size_t u_idx = 0; u_idx <= deg; u_idx += 2) {
      const std::size_t my_u = u_idx + static_cast<std::size_t>(half);
      int my_i = 0;
      T my_dp = T(0);
      if (my_u <= deg) {
        std::size_t my_slot;
        if (my_u == 0) {
          my_i = e;
          my_slot = be;
        } else {
          const std::size_t p = p0 + my_u - 1;
          my_i = ee_col_idx[p];
          my_slot = bn + ee_rev_edge[p];
        }
        my_dp = large_detail::sl_ldg(plr_jac + (my_slot * 3 + static_cast<std::size_t>(gamma)) * kr_stride +
                                     k_abs * 16 + static_cast<std::size_t>(s_lane));
      }

      const T dp0 = __shfl_sync(fir_math::kFullMask, my_dp, s_lane);
      const int i0 = __shfl_sync(fir_math::kFullMask, my_i, 0);
      if (half == 0) {
        const T h0 = (u_idx == 0) ? h_ee : large_detail::sl_ldg(h_ec + i0);
        hp_reg = large_detail::sl_fma(h0, dp0, hp_reg);
      }
      const T* bt0 = s_bt + i0 * 16 + r_base;
      if constexpr (std::is_same_v<T, float>) {
        const float4 b0a = *reinterpret_cast<const float4*>(bt0);
        const float4 b0b = *reinterpret_cast<const float4*>(bt0 + 4);
        c_reg[0] = fmaf(b0a.x, dp0, c_reg[0]);
        c_reg[1] = fmaf(b0a.y, dp0, c_reg[1]);
        c_reg[2] = fmaf(b0a.z, dp0, c_reg[2]);
        c_reg[3] = fmaf(b0a.w, dp0, c_reg[3]);
        c_reg[4] = fmaf(b0b.x, dp0, c_reg[4]);
        c_reg[5] = fmaf(b0b.y, dp0, c_reg[5]);
        c_reg[6] = fmaf(b0b.z, dp0, c_reg[6]);
        c_reg[7] = fmaf(b0b.w, dp0, c_reg[7]);
      } else {
        const double2* bv0 = reinterpret_cast<const double2*>(bt0);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const double2 v0 = bv0[q];
          c_reg[2 * q] = fma(v0.x, dp0, c_reg[2 * q]);
          c_reg[2 * q + 1] = fma(v0.y, dp0, c_reg[2 * q + 1]);
        }
      }

      if (u_idx + 1 <= deg) {
        const T dp1 = __shfl_sync(fir_math::kFullMask, my_dp, 16 + s_lane);
        const int i1 = __shfl_sync(fir_math::kFullMask, my_i, 16);
        if (half == 0) {
          hp_reg = large_detail::sl_fma(large_detail::sl_ldg(h_ec + i1), dp1, hp_reg);
        }
        const T* bt1 = s_bt + i1 * 16 + r_base;
        if constexpr (std::is_same_v<T, float>) {
          const float4 b1a = *reinterpret_cast<const float4*>(bt1);
          const float4 b1b = *reinterpret_cast<const float4*>(bt1 + 4);
          c_reg[0] = fmaf(b1a.x, dp1, c_reg[0]);
          c_reg[1] = fmaf(b1a.y, dp1, c_reg[1]);
          c_reg[2] = fmaf(b1a.z, dp1, c_reg[2]);
          c_reg[3] = fmaf(b1a.w, dp1, c_reg[3]);
          c_reg[4] = fmaf(b1b.x, dp1, c_reg[4]);
          c_reg[5] = fmaf(b1b.y, dp1, c_reg[5]);
          c_reg[6] = fmaf(b1b.z, dp1, c_reg[6]);
          c_reg[7] = fmaf(b1b.w, dp1, c_reg[7]);
        } else {
          const double2* bv1 = reinterpret_cast<const double2*>(bt1);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const double2 v1 = bv1[q];
            c_reg[2 * q] = fma(v1.x, dp1, c_reg[2 * q]);
            c_reg[2 * q + 1] = fma(v1.y, dp1, c_reg[2 * q + 1]);
          }
        }
      }
    }

#pragma unroll
    for (int rr0 = 0; rr0 < 8; ++rr0) {
      const int r = r_base + rr0;
      c_w[16 * r + (r ^ s_lane)] = c_reg[rr0];
    }
    __syncwarp();

    const double t2_loc = (half == 0) ? static_cast<double>(c_w[16 * s_lane]) : 0.0;
    const double t2 = fir_math::warp_sum<double>(t2_loc);

    const double cross_loc =
        (half == 0) ? (static_cast<double>(hp_reg) * static_cast<double>(s_bt[e * 16 + s_lane])) : 0.0;
    const double cross = fir_math::warp_sum<double>(cross_loc);

    double q22_loc = 0.0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = r_base + j;
      q22_loc = fma(static_cast<double>(c_reg[j]), static_cast<double>(c_w[16 * s_lane + (s_lane ^ r)]), q22_loc);
    }
    const double q22 = fir_math::warp_sum<double>(q22_loc);
    __syncwarp();

    if (lane == 0) {
      dlog_out[bk * static_cast<std::size_t>(D_i) + static_cast<std::size_t>(ec)] = t1 + t2;
      q_warp += fma(t1, t1, q22 + 2.0 * cross);
    }
  }

  if (lane == 0)
    s_q_warp[warp_id] = q_warp;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w)
      tot += s_q_warp[w];
    q_partials_out[m_loc * num_ec_blks + ec_blk] = tot;
  }
}

/// Generic sparse trace kernel (`rank != 16`, including `rank == 0`) consuming precomputed
/// `H = a1e_grad @ invT^T` (eliminating ALL uncoalesced stride-`ne` column reads!).
template <typename T>
__global__ void fir_sparse_lowrank_traces_generic_kernel(std::size_t B_c_total,
                                                         std::size_t w0,
                                                         std::size_t W_tile,
                                                         std::size_t K_det,
                                                         std::size_t k_start,
                                                         std::size_t k_tot,
                                                         std::size_t ne,
                                                         std::size_t rank,
                                                         const std::size_t* __restrict__ ee_row_ptr,
                                                         const int* __restrict__ ee_col_idx,
                                                         const std::size_t* __restrict__ ee_rev_edge,
                                                         const double* __restrict__ signs_k,
                                                         const T* __restrict__ h_wtile,
                                                         const T* __restrict__ bt_wtile,
                                                         const T* __restrict__ plr_jac,
                                                         double* __restrict__ gmem_C_scratch,
                                                         double* __restrict__ dlog_out,
                                                         double* __restrict__ q_ec_out) {
  const std::size_t warp_in_blk = static_cast<std::size_t>(threadIdx.x >> 5);
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t D = 3 * ne;
  const std::size_t M_wtile = W_tile * K_det;
  if (warp_id >= M_wtile * D)
    return;

  const std::size_t m_loc = warp_id / D;
  const std::size_t ec = warp_id - m_loc * D;
  const std::size_t bk = w0 * K_det + m_loc;
  if (signs_k[bk] == 0.0) {
    if (lane == 0) {
      dlog_out[bk * D + ec] = 0.0;
      q_ec_out[warp_id] = 0.0;
    }
    return;
  }

  const std::size_t e = ec / 3;
  const std::size_t gamma = ec - 3 * e;
  const T* h_ec = h_wtile + (m_loc * D + ec) * ne;
  const double t1 = static_cast<double>(large_detail::sl_ldg(h_ec + e));
  const double q11 = t1 * t1;

  if (rank == 0) {
    if (lane == 0) {
      dlog_out[bk * D + ec] = t1;
      q_ec_out[warp_id] = q11;
    }
    return;
  }

  const std::size_t b = w0 + (m_loc / K_det);
  const std::size_t k_loc = m_loc % K_det;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t bn = B_c_total * ne;
  const std::size_t be = b * ne + e;
  const std::size_t nr = ne * rank;
  const std::size_t rr = rank * rank;

  extern __shared__ double smem_c[];
  double* s_C = (gmem_C_scratch != nullptr) ? (gmem_C_scratch + warp_id * rr) : (smem_c + warp_in_blk * rr);
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < rr; idx += 32) {
    s_C[idx] = 0.0;
  }

  const T* bt_m = bt_wtile + m_loc * nr;
  const T* B_e = bt_m + e * rank;
  const std::size_t p0 = ee_row_ptr[be];
  const std::size_t p1 = ee_row_ptr[be + 1];
  const std::size_t deg = p1 - p0;
  const std::size_t kr_stride = k_tot * rank;

  double q12 = 0.0;
  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t i = (u_idx == 0) ? e : static_cast<std::size_t>(ee_col_idx[p0 + u_idx - 1]);
    const std::size_t slot = (u_idx == 0) ? be : (bn + ee_rev_edge[p0 + u_idx - 1]);

    const T* B_i = bt_m + i * rank;
    const T* dP_i = plr_jac + (slot * 3 + gamma) * kr_stride + k_abs * rank;

    for (std::size_t idx = static_cast<std::size_t>(lane); idx < rr; idx += 32) {
      const std::size_t r = idx / rank;
      const std::size_t s = idx - r * rank;
      s_C[idx] = fma(static_cast<double>(large_detail::sl_ldg(B_i + r)),
                     static_cast<double>(large_detail::sl_ldg(dP_i + s)), s_C[idx]);
    }

    const double h_i = (u_idx == 0) ? t1 : static_cast<double>(large_detail::sl_ldg(h_ec + i));
    double pb_loc = 0.0;
    for (std::size_t r = static_cast<std::size_t>(lane); r < rank; r += 32) {
      pb_loc = fma(static_cast<double>(large_detail::sl_ldg(dP_i + r)),
                   static_cast<double>(large_detail::sl_ldg(B_e + r)), pb_loc);
    }
    const double pb = fir_math::warp_sum<double>(pb_loc);
    if (lane == 0)
      q12 = fma(2.0 * h_i, pb, q12);
  }
  __syncwarp();

  double t2_loc = 0.0;
  for (std::size_t r = static_cast<std::size_t>(lane); r < rank; r += 32) {
    t2_loc += s_C[r * rank + r];
  }
  const double t2 = fir_math::warp_sum<double>(t2_loc);

  double q22_loc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < rr; idx += 32) {
    const std::size_t r = idx / rank;
    const std::size_t s = idx - r * rank;
    q22_loc = fma(s_C[idx], s_C[s * rank + r], q22_loc);
  }
  const double q22 = fir_math::warp_sum<double>(q22_loc);

  if (lane == 0) {
    dlog_out[bk * D + ec] = t1 + t2;
    q_ec_out[warp_id] = q11 + q22 + q12;
  }
}

/// Deterministic reduction subtracting `sum_{p=0..num_partials-1} q_partials[m_loc, p]` from `llog[bk0 + m_loc]`.
static __global__ void subtract_q_partials_fir_kernel(std::size_t bk0,
                                                      std::size_t M_wtile,
                                                      std::size_t num_partials,
                                                      const double* __restrict__ signs_k,
                                                      const double* __restrict__ q_partials,
                                                      double* __restrict__ llog_inout) {
  const std::size_t m_loc = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (m_loc >= M_wtile)
    return;
  const std::size_t bk = bk0 + m_loc;
  if (signs_k[bk] == 0.0)
    return;
  const double* qm = q_partials + m_loc * num_partials;
  double acc = 0.0;
  for (std::size_t p = static_cast<std::size_t>(lane); p < num_partials; p += 32) {
    acc += qm[p];
  }
  acc = fir_math::warp_sum<double>(acc);
  if (lane == 0)
    llog_inout[bk] -= acc;
}

/// Full Sparse-Row Low-Rank Slater Determinant Forward-Laplacian Jet (Spec §4):
/// Computes `d_sign_c`, `d_log_abs_c`, `d_grad_c`, `d_lap_c` for the active state's `K_det`
/// determinants using:
///   - Walker tiling `W_tile` (~128 MB bounded scratch even at `ne = 200` FP64!)
///   - In-place `launch_fir_slogdet_invT_inplace` (single matrix slab, no separate `full_A`/`ainv`)
///   - 2x4 register-tiled SMEM `B_T = invT @ V^T`
///   - Coalesced vectorized `Tr(invT * a1e_lap) + sum B_T * lap(P)`
///   - Single batched cuBLAS GEMM `H = a1e_grad @ invT^T` (zero uncoalesced column reads!)
///   - Specialized native-`T` `rank == 16` `LDS.128` + XOR-swizzled SMEM sparse trace kernel
/// Optional trailing outputs (`signs_k_out`, `logdets_k_out`, `invT_out`) allow JetTape reuse
/// directly without recomputing Slater LU+inv in `eval_param_grad`:
///   - `signs_k_out`:   `[B_c * K_det]` double
///   - `logdets_k_out`: `[B_c * K_det]` double
///   - `invT_out`:      `[B_c * K_det, ne, ne]` `T` storing **`(A^{-1})^T`** row-major!
template <typename T>
inline void launch_fir_lowrank_slogdet_jet_sparse(CudaContext& ctx,
                                                  DeviceArena& arena,
                                                  const fir_nbr::ExactCsrGraphs& g,
                                                  std::size_t K_det,
                                                  std::size_t k_start,
                                                  std::size_t k_tot,
                                                  std::size_t rank,
                                                  double state_scale,
                                                  const T* a1e_val,
                                                  const T* a1e_grad,
                                                  const T* a1e_lap,
                                                  const fir_attn::FirSparseJetView<T>& plr_sparse,
                                                  const T* v_mat,
                                                  T* d_sign_c,
                                                  T* d_log_abs_c,
                                                  T* d_grad_c,
                                                  T* d_lap_c,
                                                  double* signs_k_out = nullptr,
                                                  double* logdets_k_out = nullptr,
                                                  T* invT_out = nullptr) {
  const std::size_t B_c = g.B_c;
  const std::size_t ne = g.ne;
  const std::size_t M_mats = B_c * K_det;
  if (M_mats == 0 || ne == 0)
    return;

  ScopedHighPrecisionMatmul high_prec(ctx);
  DeviceArenaScope scope(arena);

  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;
  const T* v_slice = v_mat + k_start * rank * ne;

  double* signs_k = (signs_k_out != nullptr) ? signs_k_out : arena.alloc<double>(M_mats);
  double* logdets_k = (logdets_k_out != nullptr) ? logdets_k_out : arena.alloc<double>(M_mats);
  double* dlog = arena.alloc<double>(M_mats * D);
  double* llog = arena.alloc<double>(M_mats);

  // Walker tiling `W_tile` bounding per-tile scratch (`invT + bt + H`) to ~128 MB while saturating
  // A100 SMs and respecting `blockIdx.z <= 65535`!
  constexpr std::size_t kTargetTileBytes = 128ULL << 20;
  const std::size_t per_mat_bytes = ((invT_out == nullptr ? nn : std::size_t{0}) + nr + D * ne) * sizeof(T) + 64;
  const std::size_t per_walker_bytes = std::max<std::size_t>(1, K_det * per_mat_bytes);
  const std::size_t max_w_by_mem = std::max<std::size_t>(1, kTargetTileBytes / per_walker_bytes);
  const std::size_t max_w_by_grid = std::max<std::size_t>(1, std::size_t{32768} / std::max<std::size_t>(1, K_det));
  const std::size_t max_w_tile = std::min<std::size_t>(B_c, std::min(max_w_by_mem, max_w_by_grid));

  const std::size_t smem_r16 = (ne * 16 + 2048) * sizeof(T);
  const bool use_r16 =
      (rank == 16) && (K_det <= 65535) &&
      large_detail::configure_fir_slater_smem<30, T>(ctx, fir_sparse_lowrank_traces_r16_kernel<T>, smem_r16, true);

  for (std::size_t w0 = 0; w0 < B_c; w0 += max_w_tile) {
    const std::size_t W_tile = std::min(max_w_tile, B_c - w0);
    const std::size_t bk0 = w0 * K_det;
    const std::size_t M_wtile = W_tile * K_det;

    DeviceArenaScope w_scope(arena);

    // 1. Assemble `full_A = A_1e + P @ V` directly into `d_invT`, then invert IN-PLACE to `(A^{-1})^T`!
    T* d_invT = (invT_out != nullptr) ? (invT_out + bk0 * nn) : arena.alloc<T>(M_wtile * nn);
    {
      const dim3 grid_a(static_cast<unsigned int>((ne + 31) / 32), static_cast<unsigned int>((ne + 31) / 32),
                        static_cast<unsigned int>(M_wtile));
      assemble_lowrank_a_tiled_fir_kernel<T><<<grid_a, 256, 0, ctx.stream()>>>(
          w0, W_tile, K_det, k_start, k_tot, ne, rank, a1e_val, plr_sparse.val, v_slice, d_invT);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_fir_slogdet_invT_inplace<T>(ctx, arena, M_wtile, ne, d_invT, signs_k + bk0, logdets_k + bk0);
    }

    // 2. `B_T[m_loc] = invT[m_loc] @ V[k_loc]^T` (`[ne, rank]` row-major) via 2x4 SMEM kernel!
    T* d_bt = (rank > 0) ? arena.alloc<T>(M_wtile * nr) : nullptr;
    if (rank > 0) {
      launch_fir_lowrank_dP_from_invT<T>(ctx, W_tile, K_det, ne, rank, d_invT, nullptr, nullptr, v_slice, d_bt);
    }

    // 3. Base Laplacian trace `Tr(invT * lap(A_1e)) + sum B_T * lap(P)` in FP64 (coalesced!).
    init_fir_slater_lap_trace_from_invT_kernel<T><<<static_cast<unsigned int>(M_wtile), 256, 0, ctx.stream()>>>(
        w0, W_tile, K_det, k_start, k_tot, ne, rank, signs_k, d_invT, d_bt, a1e_lap, plr_sparse.lap, dlog, llog);
    FERMINET_CUDA_LAUNCH_CHECK();

    // 4. `H_wtile[m_loc] = a1e_grad[bk] @ invT[m_loc]^T` (`[D, ne]` row-major) via ONE batched GEMM!
    T* d_h_wtile = arena.alloc<T>(M_wtile * D * ne);
    large_detail::cublas_gemm_strided_batched_tn(
        ctx, static_cast<int>(ne), static_cast<int>(D), static_cast<int>(ne), d_invT, static_cast<int>(ne),
        static_cast<long long>(nn), a1e_grad + bk0 * D * ne, static_cast<int>(ne), static_cast<long long>(D * ne),
        d_h_wtile, static_cast<int>(ne), static_cast<long long>(D * ne), static_cast<int>(M_wtile));

    // 5. Sparse-row contractions `(t1, q11, t2, q22, q12)` over `{e} U N_e` using precomputed `H`!
    if (use_r16) {
      const std::size_t num_ec_blks = (D + 31) / 32;
      double* d_q_partials = arena.alloc<double>(M_wtile * num_ec_blks);
      const dim3 grid_r16(static_cast<unsigned int>(K_det), static_cast<unsigned int>(num_ec_blks),
                          static_cast<unsigned int>(W_tile));
      fir_sparse_lowrank_traces_r16_kernel<T><<<grid_r16, 256, smem_r16, ctx.stream()>>>(
          B_c, w0, W_tile, K_det, k_start, k_tot, ne, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, signs_k, d_h_wtile,
          d_bt, plr_sparse.jac, dlog, d_q_partials);
      FERMINET_CUDA_LAUNCH_CHECK();
      subtract_q_partials_fir_kernel<<<static_cast<unsigned int>((M_wtile + 3) / 4), 128, 0, ctx.stream()>>>(
          bk0, M_wtile, num_ec_blks, signs_k, d_q_partials, llog);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      const std::size_t total_warps = M_wtile * D;
      double* d_q_ec = arena.alloc<double>(total_warps);
      const std::size_t per_warp_bytes = rank * rank * sizeof(double);
      auto kern = fir_sparse_lowrank_traces_generic_kernel<T>;

      if (configure_kernel_smem(ctx, kern, 4 * per_warp_bytes)) {
        const unsigned int grid = static_cast<unsigned int>((total_warps + 3) / 4);
        kern<<<grid, 128, 4 * per_warp_bytes, ctx.stream()>>>(B_c, w0, W_tile, K_det, k_start, k_tot, ne, rank,
                                                              g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, signs_k,
                                                              d_h_wtile, d_bt, plr_sparse.jac, nullptr, dlog, d_q_ec);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (configure_kernel_smem(ctx, kern, per_warp_bytes)) {
        kern<<<static_cast<unsigned int>(total_warps), 32, per_warp_bytes, ctx.stream()>>>(
            B_c, w0, W_tile, K_det, k_start, k_tot, ne, rank, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, signs_k,
            d_h_wtile, d_bt, plr_sparse.jac, nullptr, dlog, d_q_ec);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        DeviceArenaScope c_scope(arena);
        double* gmem_C = arena.alloc<double>(total_warps * rank * rank);
        const unsigned int grid = static_cast<unsigned int>((total_warps + 3) / 4);
        kern<<<grid, 128, 0, ctx.stream()>>>(B_c, w0, W_tile, K_det, k_start, k_tot, ne, rank, g.ee_row_ptr,
                                             g.ee_col_idx, g.ee_rev_edge, signs_k, d_h_wtile, d_bt, plr_sparse.jac,
                                             gmem_C, dlog, d_q_ec);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      subtract_q_partials_fir_kernel<<<static_cast<unsigned int>((M_wtile + 3) / 4), 128, 0, ctx.stream()>>>(
          bk0, M_wtile, D, signs_k, d_q_ec, llog);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // 6. Combine `K_det` determinants via signed logsumexp Forward-Laplacian.
  cuda_combine_slater_matrices<T>(ctx, B_c, K_det, D, signs_k, logdets_k, dlog, llog, d_sign_c, d_log_abs_c, d_grad_c,
                                  d_lap_c);
  if (state_scale != 0.0 && d_log_abs_c != nullptr) {
    detail::add_constant_scalar_batch<T>(ctx, static_cast<T>(state_scale), d_log_abs_c, B_c);
  }
}

}  // namespace ferminet::cuda::fir_slater
