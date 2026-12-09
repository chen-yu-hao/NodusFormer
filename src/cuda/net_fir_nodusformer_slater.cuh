#pragma once

#include "net_fir_nodusformer_attn.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

inline void cublas_getrf_batched(CudaContext& ctx,
                                 int n,
                                 float* const* d_a_ptrs,
                                 int lda,
                                 int* d_pivots,
                                 int* d_infos,
                                 int batch_size) {
  FERMINET_CUBLAS_CHECK(cublasSgetrfBatched(ctx.cublas(), n, const_cast<float**>(d_a_ptrs), lda,
                                            d_pivots, d_infos, batch_size));
}

inline void cublas_getrf_batched(CudaContext& ctx,
                                 int n,
                                 double* const* d_a_ptrs,
                                 int lda,
                                 int* d_pivots,
                                 int* d_infos,
                                 int batch_size) {
  FERMINET_CUBLAS_CHECK(cublasDgetrfBatched(ctx.cublas(), n, const_cast<double**>(d_a_ptrs), lda,
                                            d_pivots, d_infos, batch_size));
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
                                            const_cast<float**>(d_c_ptrs), ldc, d_infos,
                                            batch_size));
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
                                            const_cast<double**>(d_c_ptrs), ldc, d_infos,
                                            batch_size));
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

template <typename T>
__global__ __launch_bounds__(256) void equilibrate_and_prepare_lu_kernel(
    std::size_t M_mats,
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

  if (m == 0 && tid == 0) *fp64_count_out = 0;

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

    for (std::size_t i = static_cast<std::size_t>(warp_id); i < N; i += 8) {
      float rmax = 0.0f;
      bool bad = false;
      for (std::size_t j = static_cast<std::size_t>(lane); j < N; j += 32) {
        const float v = src[i * N + j];
        if (!isfinite(v)) bad = true;
        else rmax = fmaxf(rmax, fabsf(v));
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

    for (std::size_t j = static_cast<std::size_t>(tid); j < N; j += 256) {
      float cmax = 0.0f;
      for (std::size_t i = 0; i < N; ++i) cmax = fmaxf(cmax, fabsf(lu[i * N + j]));
      int ec = 0;
      if (!(cmax > 0.0f)) {
        atomicOr(&s_bad, 1);
      } else {
        frexpf(cmax, &ec);
        ec = max(-110, min(110, ec));
        for (std::size_t i = 0; i < N; ++i) lu[i * N + j] = ldexpf(lu[i * N + j], -ec);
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
      if (tid == 0) state_out[m] = 2;
      return;
    }
    if (tid == 0) state_out[m] = 0;
  }
}

template <typename T, int NB>
__global__ __launch_bounds__(256) void panel_lu_and_u12_smem_kernel(
    std::size_t M_mats,
    std::size_t N,
    std::size_t k0,
    std::size_t nb,
    T* __restrict__ lu_all,
    int* __restrict__ pivots_all,
    int* __restrict__ flips_inout,
    int* __restrict__ sing_inout,
    const int* __restrict__ state_in) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats || state_in[m] == 2) return;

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
      for (std::size_t i = 0; i < nb; ++i) lu[(k0 + i) * N + col] = T(0);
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
        if (c >= j) s_panel[r * (NB + 1) + c] = (r == c) ? T(1) : T(0);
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

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < panel_elems; idx += 256) {
    const std::size_t r = idx / nb;
    const std::size_t c = idx % nb;
    lu[(k0 + r) * N + (k0 + c)] = s_panel[r * (NB + 1) + c];
  }
  if (tid == 0 && s_flips != 0) flips_inout[m] ^= 1;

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
        for (std::size_t i = 0; i < nb; ++i) lu[(k0 + i) * N + col] = T(0);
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

  if (state_inout[m] == 2) {
    if (tid == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    return;
  }

  const T* lu = lu_all + m * N * N;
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
    if constexpr (std::is_same_v<T, float>) ld_tot += static_cast<double>(log2_sum[m]) * kLn2;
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

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) inv[idx] = T(0);
  if (state_in[m] != 0) return;
  __syncthreads();

  const int* piv = pivots_all + m * N;
  for (std::size_t r = static_cast<std::size_t>(tid); r < N; r += 256) {
    inv[r * N + static_cast<std::size_t>(piv[r])] = T(1);
  }
}

template <typename T, int NB, bool IsUnitLower>
__global__ __launch_bounds__(128, 2) void trsm_diag_block_smem_kernel(
    std::size_t M_mats,
    std::size_t N,
    std::size_t k0,
    std::size_t nb,
    const T* __restrict__ lu_all,
    const int* __restrict__ state_in,
    T* __restrict__ inv_all) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats || state_in[m] != 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;
  const T* lu = lu_all + m * nn;
  T* inv = inv_all + m * nn;

  __shared__ T s_tri[NB][NB + 1];
  __shared__ T s_x[NB][128];

  const std::size_t blk_elems = nb * nb;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < blk_elems; idx += 128) {
    s_tri[idx / nb][idx % nb] = lu[(k0 + idx / nb) * N + (k0 + idx % nb)];
  }
  __syncthreads();

  for (std::size_t col = static_cast<std::size_t>(tid); col < N; col += 128) {
    if constexpr (IsUnitLower) {
      for (std::size_t i = 0; i < nb; ++i) {
        T sum = inv[(k0 + i) * N + col];
        for (std::size_t k = 0; k < i; ++k) sum = sl_fma(-s_tri[i][k], s_x[k][tid], sum);
        s_x[i][tid] = sum;
        inv[(k0 + i) * N + col] = sum;
      }
    } else {
      for (std::size_t ii = nb; ii-- > 0;) {
        T sum = inv[(k0 + ii) * N + col];
        for (std::size_t k = ii + 1; k < nb; ++k) sum = sl_fma(-s_tri[ii][k], s_x[k][tid], sum);
        sum /= s_tri[ii][ii];
        s_x[ii][tid] = sum;
        inv[(k0 + ii) * N + col] = sum;
      }
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void extract_slogdet_and_flag_kernel(
    std::size_t M_mats,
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
    double ld_tot = 0.0, g_max = 0.0, g_min = INFINITY;
    int flips_tot = 0;
    for (int w = 0; w < 8; ++w) {
      ld_tot += s_ld[w];
      g_max = fmax(g_max, s_umax[w]);
      g_min = fmin(g_min, s_umin[w]);
      flips_tot += s_flips[w];
    }
    if constexpr (std::is_same_v<T, float>) ld_tot += static_cast<double>(log2_sum[m]) * kLn2;
    constexpr double kRelThresh = std::is_same_v<T, float> ? 5.0e-7 : 1.0e-13;
    constexpr double kAbsThresh = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
    const bool need_fp64 = (infos[m] != 0) || !isfinite(ld_tot) ||
                           !(g_min >= kRelThresh * g_max) || !(g_min >= kAbsThresh);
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
__global__ __launch_bounds__(256) void finalize_inv_and_flag_kernel(
    std::size_t M_mats,
    std::size_t N,
    T* __restrict__ inv_all,
    const int* __restrict__ inv_infos,
    const int* __restrict__ e_row,
    const int* __restrict__ e_col,
    int* __restrict__ state_inout,
    int* __restrict__ fp64_count,
    int* __restrict__ fp64_list) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;

  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;
  T* inv = inv_all + m * nn;

  const int st = state_inout[m];
  if (st == 2) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) inv[idx] = T(0);
    return;
  }
  if (st == 1) return;

  bool nonfinite_loc = (inv_infos != nullptr && inv_infos[m] != 0);
  if constexpr (std::is_same_v<T, float>) {
    const int* er_m = e_row + m * N;
    const int* ec_m = e_col + m * N;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      const float v = ldexpf(inv[idx], -(ec_m[idx / N] + er_m[idx % N]));
      if (!isfinite(v)) nonfinite_loc = true;
      inv[idx] = v;
    }
  } else {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      if (!isfinite(inv[idx])) nonfinite_loc = true;
    }
  }
  if (__syncthreads_or(nonfinite_loc)) {
    if (tid == 0) {
      state_inout[m] = 1;
      const int slot = atomicAdd(fp64_count, 1);
      fp64_list[slot] = static_cast<int>(m);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void cooperative_fp64_rescue_kernel(
    std::size_t N,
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
  double* work =
      (ainv_out != nullptr) ? (rescue_work_pool + static_cast<std::size_t>(blockIdx.x) * nn) : nullptr;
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
    for (std::size_t i = static_cast<std::size_t>(tid); i < N; i += 256) piv[i] = static_cast<int>(i);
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
          for (std::size_t k = first; k < r; ++k) y = fma(-lu[r * N + k], work[k * N + col], y);
          work[r * N + col] = y;
        }
        for (std::size_t r = N; r-- > 0;) {
          double x = (r < first) ? 0.0 : work[r * N + col];
          for (std::size_t k = r + 1; k < N; ++k) x = fma(-lu[r * N + k], work[k * N + col], x);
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
inline bool can_use_panel_blocked_lu(CudaContext& ctx, std::size_t ne) {
  // Per-device, mutex-protected cache (PR #22 pattern): budget dynamic SMEM against the kernel's
  // static `__shared__` footprint (`s_max/s_idx/s_rel_piv/s_sing/s_flips`, 168-232 B) queried via
  // `cudaFuncGetAttributes`, so `smem_need + static` never exceeds the default / opt-in limit.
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
inline void run_panel_blocked_lu(CudaContext& ctx,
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
inline void run_panel_blocked_lu_invert(CudaContext& ctx,
                                        std::size_t cur_m,
                                        std::size_t ne,
                                        const T* d_lu,
                                        const int* d_pivots,
                                        const int* d_state,
                                        T* d_inv) {
  constexpr int kNB = std::is_same_v<T, float> ? 32 : 16;
  const std::size_t nn = ne * ne;

  init_perm_rhs_kernel<T><<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
      cur_m, ne, d_pivots, d_state, d_inv);

  for (std::size_t k0 = 0; k0 < ne; k0 += static_cast<std::size_t>(kNB)) {
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);
    const std::size_t n_rem = ne - (k0 + nb);

    trsm_diag_block_smem_kernel<T, kNB, true>
        <<<static_cast<unsigned int>(cur_m), 128, 0, ctx.stream()>>>(
            cur_m, ne, k0, nb, d_lu, d_state, d_inv);

    if (n_rem > 0) {
      cublas_gemm_strided_batched_nn(
          ctx, static_cast<int>(ne), static_cast<int>(n_rem), static_cast<int>(nb),
          d_inv + k0 * ne, static_cast<int>(ne), static_cast<long long>(nn),
          d_lu + (k0 + nb) * ne + k0, static_cast<int>(ne), static_cast<long long>(nn),
          d_inv + (k0 + nb) * ne, static_cast<int>(ne), static_cast<long long>(nn),
          static_cast<int>(cur_m), T(-1), T(1));
    }
  }

  const std::size_t num_panels =
      (ne + static_cast<std::size_t>(kNB) - 1) / static_cast<std::size_t>(kNB);
  for (std::size_t p = num_panels; p-- > 0;) {
    const std::size_t k0 = p * static_cast<std::size_t>(kNB);
    const std::size_t nb = std::min<std::size_t>(static_cast<std::size_t>(kNB), ne - k0);

    trsm_diag_block_smem_kernel<T, kNB, false>
        <<<static_cast<unsigned int>(cur_m), 128, 0, ctx.stream()>>>(
            cur_m, ne, k0, nb, d_lu, d_state, d_inv);

    if (k0 > 0) {
      cublas_gemm_strided_batched_nn(
          ctx, static_cast<int>(ne), static_cast<int>(k0), static_cast<int>(nb),
          d_inv + k0 * ne, static_cast<int>(ne), static_cast<long long>(nn),
          d_lu + k0, static_cast<int>(ne), static_cast<long long>(nn),
          d_inv, static_cast<int>(ne), static_cast<long long>(nn),
          static_cast<int>(cur_m), T(-1), T(1));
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
  if (M_mats == 0 || ne == 0) return;

  ScopedHighPrecisionMatmul high_prec(ctx);
  const std::size_t nn = ne * ne;
  const std::size_t max_batch =
      (ne >= 240) ? 64 : ((ne >= 140) ? 96 : ((ne >= 96) ? 128 : 32768));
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

      equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, nullptr, nullptr, nullptr, d_pivots, d_flips,
              d_sing, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);
      run_panel_blocked_lu<T>(ctx, cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_state);
      extract_blocked_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_flips, d_sing, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0);
    } else {
      T** d_lu_ptrs = arena.alloc<T*>(cur_m);
      int* d_infos = arena.alloc<int>(cur_m);

      equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, d_lu_ptrs, nullptr, nullptr, nullptr, nullptr,
              nullptr, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);
      cublas_getrf_batched(ctx, static_cast<int>(ne), d_lu_ptrs, static_cast<int>(ne), d_pivots,
                           d_infos, static_cast<int>(cur_m));
      extract_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_pivots, d_infos, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0, false);
    }

    const std::size_t k_rescue = std::min<std::size_t>(cur_m, std::max<std::size_t>(4, cur_m / 4));
    const std::size_t rescue_blocks = std::min<std::size_t>(k_rescue, 32);
    double* d_rescue_lu = arena.alloc<double>(rescue_blocks * nn);
    int* d_rescue_piv = arena.alloc<int>(rescue_blocks * ne);
    cooperative_fp64_rescue_kernel<T>
        <<<static_cast<unsigned int>(rescue_blocks), 256, 0, ctx.stream()>>>(
            ne, full_A + m0 * nn, d_fp64_count, d_fp64_list, d_rescue_lu, nullptr, d_rescue_piv,
            signs_k + m0, logdets_k + m0, nullptr);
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

      equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, nullptr, nullptr, nullptr, d_pivots, d_flips,
              d_sing, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);
      run_panel_blocked_lu<T>(ctx, cur_m, ne, d_lu, d_pivots, d_flips, d_sing, d_state);
      extract_blocked_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_flips, d_sing, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0);
      run_panel_blocked_lu_invert<T>(ctx, cur_m, ne, d_lu, d_pivots, d_state,
                                     ainv_typed_out + m0 * nn);
      finalize_inv_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, ainv_typed_out + m0 * nn, nullptr, d_e_row, d_e_col, d_state,
              d_fp64_count, d_fp64_list);
    } else {
      T** d_lu_ptrs = arena.alloc<T*>(cur_m);
      T** d_inv_ptrs = arena.alloc<T*>(cur_m);
      int* d_infos = arena.alloc<int>(cur_m);
      int* d_inv_infos = arena.alloc<int>(cur_m);

      equilibrate_and_prepare_lu_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, full_A + m0 * nn, d_lu, d_lu_ptrs, ainv_typed_out + m0 * nn, d_inv_ptrs,
              nullptr, nullptr, nullptr, d_e_row, d_e_col, d_log2_sum, d_state, d_fp64_count);
      cublas_getrf_batched(ctx, static_cast<int>(ne), d_lu_ptrs, static_cast<int>(ne), d_pivots,
                           d_infos, static_cast<int>(cur_m));
      extract_slogdet_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, d_lu, d_pivots, d_infos, d_log2_sum, d_state, d_fp64_count, d_fp64_list,
              signs_k + m0, logdets_k + m0, true);
      cublas_getri_batched(ctx, static_cast<int>(ne), const_cast<const T* const*>(d_lu_ptrs),
                           static_cast<int>(ne), d_pivots, d_inv_ptrs, static_cast<int>(ne),
                           d_inv_infos, static_cast<int>(cur_m));
      finalize_inv_and_flag_kernel<T>
          <<<static_cast<unsigned int>(cur_m), 256, 0, ctx.stream()>>>(
              cur_m, ne, ainv_typed_out + m0 * nn, d_inv_infos, d_e_row, d_e_col, d_state,
              d_fp64_count, d_fp64_list);
    }

    const std::size_t k_rescue = std::min<std::size_t>(cur_m, std::max<std::size_t>(4, cur_m / 4));
    const std::size_t rescue_blocks = std::min<std::size_t>(k_rescue, 32);
    double* d_rescue_lu = arena.alloc<double>(rescue_blocks * nn);
    double* d_rescue_work = arena.alloc<double>(rescue_blocks * nn);
    int* d_rescue_piv = arena.alloc<int>(rescue_blocks * ne);
    cooperative_fp64_rescue_kernel<T>
        <<<static_cast<unsigned int>(rescue_blocks), 256, 0, ctx.stream()>>>(
            ne, full_A + m0 * nn, d_fp64_count, d_fp64_list, d_rescue_lu, d_rescue_work,
            d_rescue_piv, signs_k + m0, logdets_k + m0, ainv_typed_out + m0 * nn);
  }
}

}  // namespace large_detail

// =============================================================================
// 1b. Small-N (1..32) FP64-Promoted Warp LU/Gauss-Jordan + Large-N Dispatch
// =============================================================================

template <typename T, int MAX_N, bool NEED_INV>
__global__ void warp_fp64_slogdet_inv_kernel(std::size_t M_mats,
                                             int N,
                                             const T* __restrict__ full_A,
                                             double* __restrict__ signs_out,
                                             double* __restrict__ logdets_out,
                                             T* __restrict__ ainv_out) {
  const std::size_t m =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (m >= M_mats) return;

  const std::size_t nn = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  const T* src = full_A + m * nn;
  T* dst = NEED_INV ? (ainv_out + m * nn) : nullptr;

  double a[MAX_N];
  double inv[NEED_INV ? MAX_N : 1];

  bool bad_in = false;
  if (lane < N) {
    for (int r = 0; r < N; ++r) {
      const double v = static_cast<double>(src[static_cast<std::size_t>(r) * N + lane]);
      if (!isfinite(v)) bad_in = true;
      a[r] = v;
      if constexpr (NEED_INV) {
        inv[r] = (r == lane) ? 1.0 : 0.0;
      }
    }
  }

  if (__any_sync(fir_math::kFullMask, bad_in)) {
    if (lane == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    if constexpr (NEED_INV) {
      if (lane < N) {
        for (int r = 0; r < N; ++r) dst[static_cast<std::size_t>(r) * N + lane] = T(0);
      }
    }
    return;
  }

  double sign = 1.0;
  double logdet = 0.0;

  for (int k = 0; k < N; ++k) {
    // Lane `k` holds column `k` and finds partial pivot in rows `k .. N - 1`.
    int piv_row = k;
    double piv_abs = -1.0;
    if (lane == k) {
      for (int r = k; r < N; ++r) {
        const double av = fabs(a[r]);
        if (av > piv_abs) {
          piv_abs = av;
          piv_row = r;
        }
      }
    }
    piv_row = __shfl_sync(fir_math::kFullMask, piv_row, k);
    piv_abs = __shfl_sync(fir_math::kFullMask, piv_abs, k);

    if (!isfinite(piv_abs) || piv_abs <= 1.0e-300) {
      if (lane == 0) {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
      }
      if constexpr (NEED_INV) {
        if (lane < N) {
          for (int r = 0; r < N; ++r) dst[static_cast<std::size_t>(r) * N + lane] = T(0);
        }
      }
      return;
    }

    if (piv_row != k) {
      sign = -sign;
      if (lane < N) {
        const double ta = a[k];
        a[k] = a[piv_row];
        a[piv_row] = ta;
        if constexpr (NEED_INV) {
          const double ti = inv[k];
          inv[k] = inv[piv_row];
          inv[piv_row] = ti;
        }
      }
    }

    const double piv = __shfl_sync(fir_math::kFullMask, a[k], k);
    if (piv < 0.0) sign = -sign;
    logdet += log(fabs(piv));
    const double inv_piv = 1.0 / piv;

    if constexpr (NEED_INV) {
      if (lane < N) {
        a[k] *= inv_piv;
        inv[k] *= inv_piv;
      }
      for (int r = 0; r < N; ++r) {
        if (r == k) continue;
        const double f = __shfl_sync(fir_math::kFullMask, a[r], k);
        if (lane < N) {
          a[r] = fma(-f, a[k], a[r]);
          inv[r] = fma(-f, inv[k], inv[r]);
        }
      }
    } else {
      for (int r = k + 1; r < N; ++r) {
        const double f = __shfl_sync(fir_math::kFullMask, a[r], k) * inv_piv;
        if (lane > k && lane < N) {
          a[r] = fma(-f, a[k], a[r]);
        }
      }
    }
  }

  if constexpr (NEED_INV) {
    bool bad_out = false;
    if (lane < N) {
      for (int r = 0; r < N; ++r) {
        // Check finiteness AFTER the cast to `T` so FP32 overflow (|inv| > 3.4e38 -> inf) is caught.
        if (!isfinite(static_cast<T>(inv[r]))) bad_out = true;
      }
    }
    if (__any_sync(fir_math::kFullMask, bad_out) || !isfinite(logdet)) {
      if (lane == 0) {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
      }
      if (lane < N) {
        for (int r = 0; r < N; ++r) dst[static_cast<std::size_t>(r) * N + lane] = T(0);
      }
      return;
    }
    if (lane < N) {
      for (int r = 0; r < N; ++r) {
        dst[static_cast<std::size_t>(r) * N + lane] = static_cast<T>(inv[r]);
      }
    }
  } else {
    if (!isfinite(logdet)) {
      sign = 0.0;
      logdet = -INFINITY;
    }
  }

  if (lane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logdet;
  }
}

/// Dispatch `slogdet` (+ optional `A^{-1}`) across `M_mats` matrices of size `ne x ne`:
/// - `ne <= 32`: exact IEEE FP64 warp Gauss-Jordan (fast, zero cuBLAS overhead, CUDA Graph safe).
/// - `ne > 32`: reuses `nf_slater::launch_slogdet_only_large` / `launch_slogdet_and_inv_large`
///   with equilibrated LU + FP64 near-node cooperative rescue.
template <typename T>
inline void launch_fir_slogdet_and_inv(CudaContext& ctx,
                                       DeviceArena& arena,
                                       std::size_t M_mats,
                                       std::size_t ne,
                                       const T* full_A,
                                       double* signs_k,
                                       double* logdets_k,
                                       T* ainv_out = nullptr) {
  if (M_mats == 0 || ne == 0) return;
  if (ne <= 16) {
    const unsigned int grid = static_cast<unsigned int>((M_mats * 32 + 127) / 128);
    if (ainv_out != nullptr) {
      warp_fp64_slogdet_inv_kernel<T, 16, true><<<grid, 128, 0, ctx.stream()>>>(
          M_mats, static_cast<int>(ne), full_A, signs_k, logdets_k, ainv_out);
    } else {
      warp_fp64_slogdet_inv_kernel<T, 16, false><<<grid, 128, 0, ctx.stream()>>>(
          M_mats, static_cast<int>(ne), full_A, signs_k, logdets_k, nullptr);
    }
  } else if (ne <= 32) {
    const unsigned int grid = static_cast<unsigned int>((M_mats * 32 + 127) / 128);
    if (ainv_out != nullptr) {
      warp_fp64_slogdet_inv_kernel<T, 32, true><<<grid, 128, 0, ctx.stream()>>>(
          M_mats, static_cast<int>(ne), full_A, signs_k, logdets_k, ainv_out);
    } else {
      warp_fp64_slogdet_inv_kernel<T, 32, false><<<grid, 128, 0, ctx.stream()>>>(
          M_mats, static_cast<int>(ne), full_A, signs_k, logdets_k, nullptr);
    }
  } else {
    if (ainv_out != nullptr) {
      large_detail::launch_slogdet_and_inv_large<T>(ctx, arena, M_mats, ne, full_A, signs_k,
                                                    logdets_k, ainv_out);
    } else {
      large_detail::launch_slogdet_only_large<T>(ctx, arena, M_mats, ne, full_A, signs_k,
                                                 logdets_k);
    }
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * C) return;
  const std::size_t c = idx % C;
  const std::size_t row = idx / C;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  dst[idx] = src[(b * ne + row_off + i_loc) * C + c];
}

template <typename T>
__global__ void scatter_add_spin_rows_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t n_el,
                                             std::size_t row_off,
                                             std::size_t C,
                                             const T* __restrict__ src,
                                             T* __restrict__ dst_acc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * C) return;
  const std::size_t c = idx % C;
  const std::size_t row = idx / C;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  dst_acc[(b * ne + row_off + i_loc) * C + c] += src[idx];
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * M_full) return;

  const std::size_t col = idx % M_full;
  const std::size_t row = idx / M_full;
  const std::size_t b = row / n_el;
  const std::size_t ig = row_off + (row % n_el);

  const T lv = o_lin[idx] + ((bias != nullptr) ? bias[col] : T(0));
  if (pre_env_out != nullptr) pre_env_out[idx] = lv;

  const std::size_t k = col / col_dim;
  if (k < k_start || k >= k_start + k_count) return;
  const std::size_t k_loc = k - k_start;
  const std::size_t j = col % col_dim;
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_count * ne * ne) return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k_loc = rem % k_count;
  const std::size_t b = rem / k_count;

  const T* p_row = plr_in + ((b * k_count + k_loc) * ne + i) * rank;
  const T* v_k = v_slice + k_loc * rank * ne;
  double acc = static_cast<double>(full_A_inout[idx]);
  for (std::size_t r = 0; r < rank; ++r) {
    acc += static_cast<double>(p_row[r]) * static_cast<double>(v_k[r * ne + j]);
  }
  full_A_inout[idx] = static_cast<T>(acc);
}

/// Combine `K_det` determinants via signed logsumexp + optional Jastrow terms + `state_scale`,
/// and optionally write `dA_out [B_c, K_det, ne, ne] = w_b * weight_k * A_inv^T`!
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
  if (b >= B_c) return;

  const double* sk = signs_k + b * K_det;
  const double* lk = logdets_k + b * K_det;
  double m = -INFINITY;
  for (std::size_t k = 0; k < K_det; ++k) {
    if (sk[k] != 0.0 && lk[k] > m) m = lk[k];
  }

  double s_sum = 0.0;
  if (isfinite(m)) {
    for (std::size_t k = 0; k < K_det; ++k) {
      if (sk[k] != 0.0) s_sum += sk[k] * exp(lk[k] - m);
    }
  }

  double s_out = 0.0;
  double l_out = -INFINITY;
  if (isfinite(m) && fabs(s_sum) > 0.0) {
    s_out = (s_sum > 0.0) ? 1.0 : -1.0;
    l_out = m + log(fabs(s_sum));
    if (j_simple != nullptr) l_out += static_cast<double>(j_simple[b]);
    if (j_neural != nullptr) l_out += static_cast<double>(j_neural[b]);
    if (j_reg != nullptr) l_out += static_cast<double>(j_reg[b]);
    l_out += state_scale;
  }

  if (sign_out != nullptr) sign_out[b] = static_cast<T>(s_out);
  if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(l_out);

  if (det_weights_out != nullptr) {
    double* wk = det_weights_out + b * K_det;
    if (isfinite(m) && fabs(s_sum) > 0.0) {
      const double inv_s = 1.0 / s_sum;
      for (std::size_t k = 0; k < K_det; ++k) {
        wk[k] = (sk[k] != 0.0) ? (sk[k] * exp(lk[k] - m) * inv_s) : 0.0;
      }
    } else {
      for (std::size_t k = 0; k < K_det; ++k) wk[k] = 0.0;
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nn = ne * ne;
  if (idx >= B_c * K_det * nn) return;
  const std::size_t ij = idx % nn;
  const std::size_t m = idx / nn;
  const std::size_t b = m / K_det;
  const std::size_t i = ij / ne;
  const std::size_t j = ij % ne;
  const double wb = (walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0;
  const double sc = wb * det_weights[m];
  dA_out[idx] = static_cast<T>(sc * static_cast<double>(ainv[m * nn + j * ne + i]));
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_count * ne * rank) return;
  const std::size_t r = idx % rank;
  std::size_t rem = idx / rank;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k_loc = rem % k_count;
  const std::size_t b = rem / k_count;

  const T* da_row = dA + ((b * k_count + k_loc) * ne + i) * ne;
  const T* v_kr = v_slice + (k_loc * rank + r) * ne;
  double acc = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    acc += static_cast<double>(da_row[j]) * static_cast<double>(v_kr[j]);
  }
  dP_out[idx] = static_cast<T>(acc);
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * M_full) return;

  const std::size_t col = idx % M_full;
  const std::size_t row = idx / M_full;
  const std::size_t b = row / n_el;
  const std::size_t ig = row_off + (row % n_el);
  const std::size_t k = col / col_dim;
  if (k < k_start || k >= k_start + k_count) {
    dY_ch_out[idx] = T(0);
    return;
  }
  const std::size_t k_loc = k - k_start;
  const std::size_t j = col % col_dim;
  dY_ch_out[idx] = dM_slice[((b * k_count + k_loc) * ne + ig) * col_dim + j];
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
  if (idx >= B_c * k_tot * rn) return;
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
  const std::size_t b =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c) return;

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
      t_val = static_cast<double>(
          target_beta[(b * K_state + s) * nb * nb + (i - na) * nb + (j - na)]);
    }
    const double diff = static_cast<double>(full_A[w_base + idx]) - t_val;
    l_acc += diff * diff * inv_denom;
    if (cot_A_out != nullptr) {
      cot_A_out[w_base + idx] = static_cast<T>(2.0 * diff * inv_denom);
    }
  }
  const double l_sum = fir_math::warp_sum<double>(l_acc);
  if (lane == 0) loss_b_out[b] = l_sum;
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
  if (idx >= B_c * n_el * M_act) return;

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

/// Assemble `full_A [M_mats, ne, ne]` from `a1e_val [M_mats, ne, ne]`, `plr_sparse.val [B_c*ne, k_tot*R]`,
/// and `v_slice [K_det, R, ne]`, and populate pointer arrays for batched `B_T = (V @ M)^T`!
template <typename T>
__global__ void assemble_lowrank_A_from_sparse_jet_kernel(std::size_t B_c,
                                                          std::size_t K_det,
                                                          std::size_t k_start,
                                                          std::size_t k_tot,
                                                          std::size_t ne,
                                                          std::size_t rank,
                                                          const T* __restrict__ a1e_val,
                                                          const T* __restrict__ plr_val,
                                                          const T* __restrict__ v_slice,
                                                          T* __restrict__ full_A_out,
                                                          const T** __restrict__ d_v_ptrs,
                                                          const T** __restrict__ d_ainv_ptrs,
                                                          const T* __restrict__ d_ainv,
                                                          T** __restrict__ d_bt_ptrs,
                                                          T* __restrict__ d_bt) {
  const std::size_t M_mats = B_c * K_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nn = ne * ne;
  if (idx >= M_mats * nn) return;

  const std::size_t ij = idx % nn;
  const std::size_t m = idx / nn;
  const std::size_t b = m / K_det;
  const std::size_t k_loc = m % K_det;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t i = ij / ne;
  const std::size_t j = ij % ne;

  if (ij == 0 && d_v_ptrs != nullptr) {
    d_v_ptrs[m] = v_slice + k_loc * rank * ne;
    d_ainv_ptrs[m] = d_ainv + m * nn;
    d_bt_ptrs[m] = d_bt + m * ne * rank;
  }

  const T* p_row = plr_val + (b * ne + i) * (k_tot * rank) + k_abs * rank;
  const T* v_k = v_slice + k_loc * rank * ne;
  double acc = static_cast<double>(a1e_val[idx]);
  for (std::size_t r = 0; r < rank; ++r) {
    acc += static_cast<double>(p_row[r]) * static_cast<double>(v_k[r * ne + j]);
  }
  full_A_out[idx] = static_cast<T>(acc);
}

/// Base Laplacian trace `Tr(M * lap(A_1e)) + sum_{i, r} B_{r, i} * lap(P)_{i, r}` in FP64.
template <typename T>
__global__ void init_fir_slater_lap_trace_kernel(std::size_t M_mats,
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
  if (m >= M_mats) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (signs_k[m] == 0.0) {
    const std::size_t D = 3 * ne;
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 256) {
      dlog_out[m * D + d] = 0.0;
    }
    if (tid == 0) llog_out[m] = 0.0;
    return;
  }

  const std::size_t b = m / K_det;
  const std::size_t k_loc = m % K_det;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t nn = ne * ne;
  const T* M_m = ainv + m * nn;
  const T* lap1e_m = a1e_lap + m * nn;

  double acc = 0.0;
  for (std::size_t ij = static_cast<std::size_t>(tid); ij < nn; ij += 256) {
    const std::size_t i = ij / ne;
    const std::size_t j = ij % ne;
    acc += static_cast<double>(M_m[j * ne + i]) * static_cast<double>(lap1e_m[ij]);
  }
  const std::size_t nr = ne * rank;
  const T* bt_m = bt_mat + m * nr;
  for (std::size_t ir = static_cast<std::size_t>(tid); ir < nr; ir += 256) {
    const std::size_t i = ir / rank;
    const std::size_t r = ir % rank;
    acc += static_cast<double>(bt_m[ir]) *
           static_cast<double>(plr_lap[(b * ne + i) * (k_tot * rank) + k_abs * rank + r]);
  }

  acc = fir_math::warp_sum<double>(acc);
  __shared__ double s_w[8];
  if (lane == 0) s_w[warp_id] = acc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    llog_out[m] = tot;
  }
}

/// Sparse-Row Low-Rank Contractions (Spec §4):
/// Computes `(t1, q11, t2, q22, q12)` per `(m, e, gamma)` iterating ONLY over active rows
/// `i in {e} U N_e` via symmetric `ee_rev_edge` CSR!
/// Writes `dlog_out[m, 3*e + gamma] = t1 + t2` and `q_ec_out[m, 3*e + gamma] = q11 + q22 + q12`.
template <typename T>
__global__ void fir_lowrank_slater_sparse_contractions_kernel(
    std::size_t B_c,
    std::size_t K_det,
    std::size_t k_start,
    std::size_t k_tot,
    std::size_t ne,
    std::size_t rank,
    const std::size_t* __restrict__ ee_row_ptr,
    const int* __restrict__ ee_col_idx,
    const std::size_t* __restrict__ ee_rev_edge,
    const double* __restrict__ signs_k,
    const T* __restrict__ ainv,
    const T* __restrict__ bt_mat,
    const T* __restrict__ a1e_grad,
    const T* __restrict__ plr_jac,
    double* __restrict__ gmem_C_scratch,
    double* __restrict__ dlog_out,
    double* __restrict__ q_ec_out) {
  const std::size_t warp_in_blk = static_cast<std::size_t>(threadIdx.x >> 5);
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t D = 3 * ne;
  const std::size_t M_mats = B_c * K_det;
  if (warp_id >= M_mats * D) return;

  const std::size_t ec = warp_id % D;
  const std::size_t m = warp_id / D;
  if (signs_k[m] == 0.0) {
    if (lane == 0) {
      dlog_out[warp_id] = 0.0;
      q_ec_out[warp_id] = 0.0;
    }
    return;
  }

  const std::size_t b = m / K_det;
  const std::size_t k_loc = m % K_det;
  const std::size_t k_abs = k_start + k_loc;
  const std::size_t e = ec / 3;
  const std::size_t gamma = ec % 3;
  const std::size_t bn = B_c * ne;
  const std::size_t be = b * ne + e;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;
  const std::size_t rr = rank * rank;

  extern __shared__ double smem_c[];
  double* s_C = (gmem_C_scratch != nullptr)
                    ? (gmem_C_scratch + warp_id * rr)
                    : (smem_c + warp_in_blk * rr);
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < rr; idx += 32) {
    s_C[idx] = 0.0;
  }

  const T* M_m = ainv + m * nn;
  const T* bt_m = bt_mat + m * nr;
  const T* g_ptr = a1e_grad + (m * ne + e) * (3 * ne) + gamma * ne;

  // 1. 1e term: `t1 = sum_j M[j, e] * g[j]`, `q11 = t1^2`
  double t1_loc = 0.0;
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    t1_loc += static_cast<double>(M_m[j * ne + e]) * static_cast<double>(g_ptr[j]);
  }
  const double t1 = fir_math::warp_sum<double>(t1_loc);
  const double q11 = t1 * t1;

  // 2 & 3. Active rows `i in {e} U N_e`: accumulate `C[r, s]` AND sparse cross term `q12`!
  const std::size_t p0 = ee_row_ptr[be];
  const std::size_t p1 = ee_row_ptr[be + 1];
  const std::size_t deg = p1 - p0;
  const T* B_e = bt_m + e * rank;
  const std::size_t kr_stride = k_tot * rank;

  double q12 = 0.0;
  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t i =
        (u_idx == 0) ? e : static_cast<std::size_t>(ee_col_idx[p0 + u_idx - 1]);
    const std::size_t slot =
        (u_idx == 0) ? be : (bn + ee_rev_edge[p0 + u_idx - 1]);

    const T* B_i = bt_m + i * rank;
    const T* dP_i = plr_jac + (slot * 3 + gamma) * kr_stride + k_abs * rank;

    // Accumulate `C[r, s] += B[r, i] * dP[i, s]`
    for (std::size_t idx = static_cast<std::size_t>(lane); idx < rr; idx += 32) {
      const std::size_t r = idx / rank;
      const std::size_t s = idx % rank;
      s_C[idx] += static_cast<double>(B_i[r]) * static_cast<double>(dP_i[s]);
    }

    // Sparse cross term: `h_i = (i == e) ? t1 : sum_j g[j] * M[j, i]`
    double h_i = t1;
    if (u_idx != 0) {
      double h_loc = 0.0;
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
        h_loc += static_cast<double>(g_ptr[j]) * static_cast<double>(M_m[j * ne + i]);
      }
      h_i = fir_math::warp_sum<double>(h_loc);
    }

    double pb_loc = 0.0;
    for (std::size_t r = static_cast<std::size_t>(lane); r < rank; r += 32) {
      pb_loc += static_cast<double>(dP_i[r]) * static_cast<double>(B_e[r]);
    }
    const double pb = fir_math::warp_sum<double>(pb_loc);
    if (lane == 0) {
      q12 += 2.0 * h_i * pb;
    }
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
    const std::size_t s = idx % rank;
    q22_loc += s_C[idx] * s_C[s * rank + r];
  }
  const double q22 = fir_math::warp_sum<double>(q22_loc);

  if (lane == 0) {
    dlog_out[warp_id] = t1 + t2;
    q_ec_out[warp_id] = q11 + q22 + q12;
  }
}

/// Deterministic reduction subtracting `sum_{ec=0..3*ne-1} q_ec[m, ec]` from `llog[m]`.
static __global__ void subtract_q_ec_deterministic_kernel(std::size_t M_mats,
                                                          std::size_t D,
                                                          const double* __restrict__ signs_k,
                                                          const double* __restrict__ q_ec,
                                                          double* __restrict__ llog_inout) {
  const std::size_t m =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (m >= M_mats || signs_k[m] == 0.0) return;
  const double* qm = q_ec + m * D;
  double acc = 0.0;
  for (std::size_t ec = static_cast<std::size_t>(lane); ec < D; ec += 32) {
    acc += qm[ec];
  }
  acc = fir_math::warp_sum<double>(acc);
  if (lane == 0) {
    llog_inout[m] -= acc;
  }
}

/// Full Sparse-Row Low-Rank Slater Determinant Forward-Laplacian Jet (Spec §4):
/// Computes `d_sign_c`, `d_log_abs_c`, `d_grad_c`, `d_lap_c` for the active state's `K_det`
/// determinants, with `slogdet_and_inv` as the sole `O(K N^3)` step!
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
                                                  T* d_lap_c) {
  const std::size_t B_c = g.B_c;
  const std::size_t ne = g.ne;
  const std::size_t M_mats = B_c * K_det;
  if (M_mats == 0 || ne == 0) return;

  ScopedHighPrecisionMatmul high_prec(ctx);
  DeviceArenaScope scope(arena);

  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;
  const T* v_slice = v_mat + k_start * rank * ne;

  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  double* dlog = arena.alloc<double>(M_mats * D);
  double* llog = arena.alloc<double>(M_mats);
  double* q_ec = arena.alloc<double>(M_mats * D);

  T* d_ainv = arena.alloc<T>(M_mats * nn);
  T* d_bt = arena.alloc<T>(M_mats * nr);
  const T** d_v_ptrs = arena.alloc<const T*>(M_mats);
  const T** d_ainv_ptrs = arena.alloc<const T*>(M_mats);
  T** d_bt_ptrs = arena.alloc<T*>(M_mats);

  // 1. Assemble `full_A = A_1e + P @ V`, factor & invert `A`, then release `full_A`.
  {
    DeviceArenaScope lu_scope(arena);
    T* full_A = arena.alloc<T>(M_mats * nn);
    const std::size_t tot_a = M_mats * nn;
    assemble_lowrank_A_from_sparse_jet_kernel<T>
        <<<static_cast<unsigned int>((tot_a + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, k_start, k_tot, ne, rank, a1e_val, plr_sparse.val, v_slice, full_A,
            d_v_ptrs, d_ainv_ptrs, d_ainv, d_bt_ptrs, d_bt);
    launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k, d_ainv);
  }

  // 2. `B_T[m] = (V[k_loc] @ M[m])^T` (`[ne, rank]` row-major).
  if (rank > 0) {
    large_detail::cublas_gemm_batched_tt(
        ctx, static_cast<int>(rank), static_cast<int>(ne), static_cast<int>(ne), d_v_ptrs,
        static_cast<int>(ne), d_ainv_ptrs, static_cast<int>(ne), d_bt_ptrs, static_cast<int>(rank),
        static_cast<int>(M_mats));
  }

  // 3. Base Laplacian trace `Tr(M * lap(A_1e)) + sum B_{r,i} lap(P)_{i,r}` in FP64.
  init_fir_slater_lap_trace_kernel<T><<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
      M_mats, K_det, k_start, k_tot, ne, rank, signs_k, d_ainv, d_bt, a1e_lap, plr_sparse.lap,
      dlog, llog);

  // 4. Sparse-row contractions `(t1, q11, t2, q22, q12)` via symmetric `ee_rev_edge` CSR!
  const std::size_t total_warps = M_mats * D;
  const std::size_t per_warp_bytes = rank * rank * sizeof(double);
  const std::size_t smem_lim = ctx.props().shared_mem_per_block;

  if (4 * per_warp_bytes <= smem_lim) {
    const unsigned int grid = static_cast<unsigned int>((total_warps + 3) / 4);
    fir_lowrank_slater_sparse_contractions_kernel<T>
        <<<grid, 128, 4 * per_warp_bytes, ctx.stream()>>>(
            B_c, K_det, k_start, k_tot, ne, rank, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge,
            signs_k, d_ainv, d_bt, a1e_grad, plr_sparse.jac, nullptr, dlog, q_ec);
  } else if (per_warp_bytes <= smem_lim) {
    fir_lowrank_slater_sparse_contractions_kernel<T>
        <<<static_cast<unsigned int>(total_warps), 32, per_warp_bytes, ctx.stream()>>>(
            B_c, K_det, k_start, k_tot, ne, rank, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge,
            signs_k, d_ainv, d_bt, a1e_grad, plr_sparse.jac, nullptr, dlog, q_ec);
  } else {
    DeviceArenaScope c_scope(arena);
    double* gmem_C = arena.alloc<double>(total_warps * rank * rank);
    const unsigned int grid = static_cast<unsigned int>((total_warps + 3) / 4);
    fir_lowrank_slater_sparse_contractions_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
        B_c, K_det, k_start, k_tot, ne, rank, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, signs_k,
        d_ainv, d_bt, a1e_grad, plr_sparse.jac, gmem_C, dlog, q_ec);
  }

  subtract_q_ec_deterministic_kernel
      <<<static_cast<unsigned int>((M_mats * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          M_mats, D, signs_k, q_ec, llog);

  // 5. Combine `K_det` determinants via signed logsumexp Forward-Laplacian.
  cuda_combine_slater_matrices<T>(ctx, B_c, K_det, D, signs_k, logdets_k, dlog, llog, d_sign_c,
                                  d_log_abs_c, d_grad_c, d_lap_c);
  if (state_scale != 0.0 && d_log_abs_c != nullptr) {
    detail::add_constant_scalar_batch<T>(ctx, static_cast<T>(state_scale), d_log_abs_c, B_c);
  }
}

}  // namespace ferminet::cuda::fir_slater
