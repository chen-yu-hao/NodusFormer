#pragma once

#include "ferminet/cuda/opt.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "cuda_math_primitives.cuh"
#include "ozaki_fp64.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ferminet::cuda::opt {

inline bool param_blocks_equal(const std::vector<ParamBlockMeta>& a,
                               const std::vector<ParamBlockMeta>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const auto& x = a[i];
    const auto& y = b[i];
    if (x.name != y.name || x.offset != y.offset || x.size != y.size ||
        x.in_dim != y.in_dim || x.out_dim != y.out_dim || x.repeat_count != y.repeat_count ||
        x.has_bias != y.has_bias || x.bias_offset != y.bias_offset ||
        x.weight_decay != y.weight_decay || x.kfac_type != y.kfac_type || x.shape != y.shape) {
      return false;
    }
  }
  return true;
}

inline void validate_blocks_against_num_params(const std::vector<ParamBlockMeta>& blocks,
                                               std::size_t num_params,
                                               const char* who) {
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    const ParamBlockMeta& m = blocks[bi];
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      if (m.in_dim > 0 && m.out_dim > (std::numeric_limits<std::size_t>::max)() / m.in_dim) {
        throw std::invalid_argument(std::string(who) + ": block weight size overflow");
      }
      const std::size_t w_sz = m.in_dim * m.out_dim;
      if (m.offset > num_params || w_sz > num_params - m.offset) {
        throw std::invalid_argument(std::string(who) + ": block weight span exceeds num_params");
      }
      if (m.has_bias && (m.bias_offset > num_params || m.out_dim > num_params - m.bias_offset)) {
        throw std::invalid_argument(std::string(who) + ": block bias span exceeds num_params");
      }
    } else {
      if (m.offset > num_params || m.size > num_params - m.offset) {
        throw std::invalid_argument(std::string(who) + ": block span exceeds num_params");
      }
    }
  }
}

void launch_reduce_finalize_f64(CudaContext& ctx,
                                const double* d_partials,
                                std::size_t num_blocks,
                                std::size_t num_metrics,
                                double* d_out_metrics);

void launch_check_chol_lower_f64(CudaContext& ctx,
                                 const double* d_chol_lower,
                                 std::size_t n,
                                 double min_pivot,
                                 const int* d_cusolver_info,
                                 int* d_ok_out);

void launch_scale_eigvecs_inv_f64(CudaContext& ctx,
                                  const double* d_V,
                                  const double* d_eigs,
                                  double* d_V_scaled,
                                  std::size_t n,
                                  double scale_out,
                                  double min_eig_clamp,
                                  double add_damping);

template <typename T>
void invert_psd_scaled_fp64_on_gpu(CudaContext& ctx,
                                   const double* d_M_f64,
                                   std::size_t n,
                                   double scale_out,
                                   DeviceBuffer<T>& d_inv_out,
                                   DeviceBuffer<int>& d_info_buf);

void ozaki_fp64_gram_aat(CudaContext& ctx,
                         const double* d_A,
                         std::size_t N,
                         std::size_t K,
                         std::size_t lda,
                         double beta,
                         double* d_C,
                         std::size_t ldc);

void ozaki_fp64_kron_pair(CudaContext& ctx,
                          std::size_t d_a,
                          std::size_t d_g,
                          std::size_t M,
                          const double* d_Q_A,
                          const double* d_Q_G,
                          double* d_V_amg,
                          double* d_tmp_amg);

void ozaki_fp64_right_mul_q(CudaContext& ctx,
                            std::size_t M_tot,
                            std::size_t d_g,
                            const double* d_tmp,
                            const double* d_Q_G,
                            double* d_out);

void fp16x2_gram_aat_f32(CudaContext& ctx,
                         const float* d_A,
                         std::size_t N,
                         std::size_t K,
                         std::size_t lda,
                         float beta,
                         float* d_C,
                         std::size_t ldc);

void fp16x3_kron_pair_f32(CudaContext& ctx,
                          std::size_t d_a,
                          std::size_t d_g,
                          std::size_t M,
                          const float* d_Q_A,
                          const float* d_Q_G,
                          float* d_V_amg,
                          float* d_tmp_amg);

template <typename T>
void build_spherical_isotropy_target_gpu(CudaContext& ctx,
                                         const T* d_params,
                                         const std::vector<ParamBlockMeta>& blocks,
                                         std::size_t num_params,
                                         T* d_g_sph_out);

constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr unsigned int kBlockThreads = 256;
constexpr unsigned int kMaxReduceBlocks = 1024;

__device__ __forceinline__ double warp_sum_f64(double v) {
  return ferminet::cuda::primitives::warp_sum<double>(v);
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem_warps) {
  return ferminet::cuda::primitives::block_sum<double>(v, smem_warps);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  return ferminet::cuda::primitives::warp_sum<float>(v);
}

__device__ __forceinline__ float block_sum_f32(float v, float* smem_warps) {
  return ferminet::cuda::primitives::block_sum<float>(v, smem_warps);
}

inline unsigned int calc_reduce_blocks(std::size_t n) noexcept {
  if (n == 0) return 1;
  const std::size_t b = (n + kBlockThreads - 1) / kBlockThreads;
  return static_cast<unsigned int>(std::min<std::size_t>(b, kMaxReduceBlocks));
}

template <typename T>
__global__ void dot_partials_f64_kernel(const T* x,
                                        const T* y,
                                        std::size_t n,
                                        double* partials) {
  __shared__ double smem[8];
  double acc = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n;
       idx += stride) {
    const double xv = static_cast<double>(x[idx]);
    const double yv = (y != nullptr) ? static_cast<double>(y[idx]) : xv;
    acc = fma(xv, yv, acc);
  }
  const double bsum = block_sum_f64(acc, smem);
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = bsum;
  }
}

// Keep the norm and clipping decision on the update stream. Slot 0 is filled
// later by the step-norm reduction, so all stats need just one host transfer.
template <bool Kfac>
__global__ void finalize_clip_kernel(const double* partials, unsigned int count,
                                     double limit, double lr, double* stats) {
  __shared__ double smem[8];
  double acc = 0.0;
  for (unsigned int i = threadIdx.x; i < count; i += blockDim.x) acc += partials[i];
  const double dot = block_sum_f64(acc, smem);
  if (threadIdx.x == 0) {
    double scale = 1.0;
    if constexpr (Kfac) {
      const double sq = dot < 0.0 ? 0.0 : dot;
      const double scaled = sq * lr * lr;
      if (limit > 0.0 && scaled > 0.0) scale = fmin(1.0, sqrt(limit / scaled));
      stats[2] = sq;
    } else {
      const double norm = sqrt(dot);
      if (norm > limit) scale = limit / norm;
    }
    stats[1] = scale;
  }
}

template <bool Kfac, typename T>
void compute_clip(CudaContext& ctx, std::size_t n, const T* x, const T* y,
                  double limit, double lr, double* stats, double* partials) {
  const unsigned int nb = calc_reduce_blocks(n);
  dot_partials_f64_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(x, y, n, partials);
  FERMINET_CUDA_LAUNCH_CHECK();
  finalize_clip_kernel<Kfac><<<1, kBlockThreads, 0, ctx.stream()>>>(partials, nb, limit, lr, stats);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
double dot_fp64_to_host(CudaContext& ctx,
                        std::size_t n,
                        const T* d_x,
                        const T* d_y,
                        DeviceBuffer<double>& d_scalar_buf) {
  if (n == 0) return 0.0;
  if (d_scalar_buf.size() < 1) d_scalar_buf.resize(4, false, ctx.stream());
  DeviceArenaScope scope(ctx.arena());
  const unsigned int nb = calc_reduce_blocks(n);
  double* d_part = ctx.arena().alloc<double>(nb);
  dot_partials_f64_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(d_x, d_y, n, d_part);
  FERMINET_CUDA_LAUNCH_CHECK();
  launch_reduce_finalize_f64(ctx, d_part, nb, 1, d_scalar_buf.data());
  double h_val = 0.0;
  d_scalar_buf.download(&h_val, 1, ctx.stream());
  ctx.synchronize();
  return h_val;
}

template <typename SrcT, typename DstT>
__global__ void cast_vec_kernel(const SrcT* src, DstT* dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = static_cast<DstT>(src[idx]);
  }
}

template <typename T>
__global__ void fill_const_kernel(T* dst, std::size_t n, T val) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = val;
  }
}

template <typename T>
__global__ void check_all_finite_kernel(const T* x, std::size_t n, int* d_bad_flag) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n;
       idx += stride) {
    if (!isfinite(x[idx])) {
      *d_bad_flag = 1;
      return;
    }
  }
}

inline bool path_excludes_wd_host(const std::string& name) {
  std::string lower = name;
  for (char& ch : lower) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return (lower.find("envelope") != std::string::npos) ||
         (lower.find("jastrow") != std::string::npos) ||
         (lower.find("state_scale") != std::string::npos);
}

// -----------------------------------------------------------------------------
// 1. Adam & LAMB Kernels
// -----------------------------------------------------------------------------

template <typename T>
__global__ void wma_update_scaled_kernel(double* ema_val,
                                         const T* batch_stat,
                                         std::size_t n,
                                         double eta_old,
                                         double eta_new_scaled) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    ema_val[idx] = eta_old * ema_val[idx] + eta_new_scaled * static_cast<double>(batch_stat[idx]);
  }
}

template <typename T>
__global__ void accum_diag_from_scores_kernel(ConstDeviceMatrixView<T> scores,
                                              T* diag_out,
                                              double scale) {
  const std::size_t c = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= scores.cols()) return;
  double sum_sq = 0.0;
  for (std::size_t r = 0; r < scores.rows(); ++r) {
    const double v = static_cast<double>(scores(r, c));
    sum_sq = fma(v, v, sum_sq);
  }
  diag_out[c] = static_cast<T>(static_cast<double>(diag_out[c]) + 2.0 * scale * sum_sq);
}

constexpr std::size_t kSmallBatchCholMaxN = 128;

inline bool prefer_chol_solve_g(std::size_t d_a, std::size_t d_g) noexcept {
  return (d_g >= 1024) && (d_g >= 4 * std::max<std::size_t>(d_a, 1));
}

/// Right-solve row-major `Y` (`[rows, d_g]`, `ld = d_g`) in-place by `s^{-1/2} * G_hat^{-1}`,
/// where `d_chol_upper` stores column-major upper-triangular `U` (`G_hat = U^T U`) from
/// `cusolverDn<S|D>potrf(CUBLAS_FILL_MODE_UPPER, d_g, d_chol_upper, d_g, ...)`:
///   - Row-major: `Y <- ((inv_sqrt_s * Y) * U^{-T}) * U^{-1}`
///   - Col-major (`B_cm = Y^T` of shape `[d_g, rows]`, `ldb = d_g`):
///       1) `U^T * X_1 = inv_sqrt_s * B_cm` (`SIDE_LEFT`, `FILL_MODE_UPPER`, `OP_T`)
///       2) `U   * X_2 = X_1`               (`SIDE_LEFT`, `FILL_MODE_UPPER`, `OP_N`)
template <typename T>
void solve_chol_upper_right_inplace(CudaContext& ctx,
                                    const T* d_chol_upper,
                                    std::size_t d_g,
                                    std::size_t rows,
                                    double inv_sqrt_s,
                                    T* d_Y_rm) {
  if (d_g == 0 || rows == 0) return;
  ScopedHighPrecisionMatmul hp_mm(ctx);
  const int m = static_cast<int>(d_g);
  const int n = static_cast<int>(rows);
  const T alpha = static_cast<T>(inv_sqrt_s);
  const T one = T(1);
  if constexpr (std::is_same_v<T, float>) {
    FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, m, n, &alpha,
                                      d_chol_upper, m, d_Y_rm, m));
    FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, m, n, &one,
                                      d_chol_upper, m, d_Y_rm, m));
  } else {
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, m, n, &alpha,
                                      d_chol_upper, m, d_Y_rm, m));
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, m, n, &one,
                                      d_chol_upper, m, d_Y_rm, m));
  }
}

template <typename T>
struct PiPairDesc {
  const double* A;
  const double* G;
  std::size_t d_a;
  std::size_t d_g;
  double tilde_gamma;
  T* A_hat;
  T* G_hat;
};

/// Multi-SM coalesced 32x32 shared-memory tiled symmetrize + pi-scale + diagonal shift for large factors (`n > 128`).
template <typename T>
__global__ void pi_symmetrize_scale_large_tiled_kernel(const double* __restrict__ src,
                                                       std::size_t n,
                                                       const double* __restrict__ scale_diag_2,
                                                       T* __restrict__ dst) {
  const std::size_t c0 = static_cast<std::size_t>(blockIdx.x) * 32u;
  const std::size_t r0 = static_cast<std::size_t>(blockIdx.y) * 32u;
  if (r0 >= n || c0 >= n) return;

  const double scale = scale_diag_2[0];
  const double diag_add = scale_diag_2[1];
  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;

  if (scale == 0.0) {
    for (unsigned int y = ty; y < 32u; y += 8u) {
      const std::size_t r = r0 + y;
      const std::size_t c = c0 + tx;
      if (r < n && c < n) {
        dst[r * n + c] = (r == c) ? static_cast<T>(diag_add) : T(0);
      }
    }
    return;
  }

  __shared__ double s_rc[32][33];
  __shared__ double s_cr[32][33];

  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t r = r0 + y;
    const std::size_t c = c0 + tx;
    s_rc[y][tx] = (r < n && c < n) ? src[r * n + c] : 0.0;

    const std::size_t rt = c0 + y;
    const std::size_t ct = r0 + tx;
    s_cr[y][tx] = (rt < n && ct < n) ? src[rt * n + ct] : 0.0;
  }
  __syncthreads();

  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t r = r0 + y;
    const std::size_t c = c0 + tx;
    if (r < n && c < n) {
      double val = 0.5 * (s_rc[y][tx] + s_cr[tx][y]) * scale;
      if (r == c) val += diag_add;
      dst[r * n + c] = static_cast<T>(val);
    }
  }
}

/// Batched 1-block-per-pair `pi_adjusted_kronecker_factors`: FP64 trace/pi math, native-T output
/// for small factors (`d <= kSmallBatchCholMaxN`), exporting `(scale_a, diag_a, scale_g, diag_g)`
/// for multi-SM tiled population of large factors (`d > kSmallBatchCholMaxN`).
template <typename T>
__global__ void pi_adjusted_2d_batched_kernel(const PiPairDesc<T>* pairs,
                                              std::size_t num_pairs,
                                              double* pair_scales_4x) {
  const std::size_t pid = static_cast<std::size_t>(blockIdx.x);
  if (pid >= num_pairs) return;
  const PiPairDesc<T> desc = pairs[pid];
  const double* A = desc.A;
  const double* G = desc.G;
  const std::size_t d_a = desc.d_a;
  const std::size_t d_g = desc.d_g;
  const double tilde_gamma = desc.tilde_gamma;
  T* A_hat = desc.A_hat;
  T* G_hat = desc.G_hat;

  __shared__ double smem[8];
  __shared__ double s_scalars[4];

  double tr_a_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < d_a; i += blockDim.x) {
    tr_a_loc += A[i * d_a + i];
  }
  const double tr_a = block_sum_f64(tr_a_loc, smem);
  __syncthreads();

  double tr_g_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < d_g; i += blockDim.x) {
    tr_g_loc += G[i * d_g + i];
  }
  const double tr_g = block_sum_f64(tr_g_loc, smem);
  if (threadIdx.x == 0) {
    s_scalars[0] = (d_a > 0) ? (tr_a / static_cast<double>(d_a)) : 0.0;
    s_scalars[1] = (d_g > 0) ? (tr_g / static_cast<double>(d_g)) : 0.0;
  }
  __syncthreads();

  const double n_a = s_scalars[0];
  const double n_g = s_scalars[1];
  const double d_safe = fmax(tilde_gamma, 1.0e-30);
  const std::size_t sz_a = d_a * d_a;
  const std::size_t sz_g = d_g * d_g;

  if (n_a <= 0.0 || n_g <= 0.0) {
    const double c_kd = std::sqrt(d_safe);
    if (pair_scales_4x != nullptr && threadIdx.x == 0) {
      pair_scales_4x[4 * pid + 0] = 0.0;
      pair_scales_4x[4 * pid + 1] = c_kd;
      pair_scales_4x[4 * pid + 2] = 0.0;
      pair_scales_4x[4 * pid + 3] = c_kd;
    }
    const T c_k = static_cast<T>(c_kd);
    if (d_a <= kSmallBatchCholMaxN) {
      for (std::size_t idx = threadIdx.x; idx < sz_a; idx += blockDim.x) {
        A_hat[idx] = ((idx / d_a) == (idx % d_a)) ? c_k : T(0);
      }
    }
    if (d_g <= kSmallBatchCholMaxN) {
      for (std::size_t idx = threadIdx.x; idx < sz_g; idx += blockDim.x) {
        G_hat[idx] = ((idx / d_g) == (idx % d_g)) ? c_k : T(0);
      }
    }
    return;
  }

  const int num_non_scalars = (d_a > 1 ? 1 : 0) + (d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    if (threadIdx.x == 0) {
      const double c_kd = std::sqrt(n_a * n_g + d_safe);
      if (pair_scales_4x != nullptr) {
        pair_scales_4x[4 * pid + 0] = 0.0;
        pair_scales_4x[4 * pid + 1] = c_kd;
        pair_scales_4x[4 * pid + 2] = 0.0;
        pair_scales_4x[4 * pid + 3] = c_kd;
      }
      const T c_k = static_cast<T>(c_kd);
      if (d_a > 0) A_hat[0] = c_k;
      if (d_g > 0) G_hat[0] = c_k;
    }
    return;
  }

  const double c_k = std::exp(0.5 * (std::log(n_a) + std::log(n_g)));
  double d_hat = std::sqrt(d_safe) / c_k;
  if (num_non_scalars == 1) {
    d_hat = d_safe / (c_k * c_k);
  }
  const double scale_a = (d_a == 1) ? 0.0 : (c_k / n_a);
  const double diag_a = (d_a == 1) ? c_k : (c_k * d_hat);
  const double scale_g = (d_g == 1) ? 0.0 : (c_k / n_g);
  const double diag_g = (d_g == 1) ? c_k : (c_k * d_hat);
  if (pair_scales_4x != nullptr && threadIdx.x == 0) {
    pair_scales_4x[4 * pid + 0] = scale_a;
    pair_scales_4x[4 * pid + 1] = diag_a;
    pair_scales_4x[4 * pid + 2] = scale_g;
    pair_scales_4x[4 * pid + 3] = diag_g;
  }

  if (d_a == 1) {
    if (threadIdx.x == 0) A_hat[0] = static_cast<T>(c_k);
  } else if (d_a <= kSmallBatchCholMaxN) {
    for (std::size_t idx = threadIdx.x; idx < sz_a; idx += blockDim.x) {
      const std::size_t r = idx / d_a;
      const std::size_t c = idx % d_a;
      double val = 0.5 * (A[r * d_a + c] + A[c * d_a + r]) * scale_a;
      if (r == c) val += diag_a;
      A_hat[idx] = static_cast<T>(val);
    }
  }

  if (d_g == 1) {
    if (threadIdx.x == 0) G_hat[0] = static_cast<T>(c_k);
  } else if (d_g <= kSmallBatchCholMaxN) {
    for (std::size_t idx = threadIdx.x; idx < sz_g; idx += blockDim.x) {
      const std::size_t r = idx / d_g;
      const std::size_t c = idx % d_g;
      double val = 0.5 * (G[r * d_g + c] + G[c * d_g + r]) * scale_g;
      if (r == c) val += diag_g;
      G_hat[idx] = static_cast<T>(val);
    }
  }
}

template <typename T>
__global__ void set_scaled_identity_batched_kernel(T* const* mats,
                                                   const T* diag_vals,
                                                   std::size_t n,
                                                   std::size_t bsz) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= bsz || idx >= n * n) return;
  mats[g][idx] = ((idx / n) == (idx % n)) ? diag_vals[g] : T(0);
}

template <typename T>
__global__ void check_chol_lower_batched_kernel(T* const* chol_ptrs,
                                                std::size_t n,
                                                T min_pivot,
                                                const int* d_grp_infos,
                                                const std::size_t* d_orig_indices,
                                                int* d_oks_out,
                                                std::size_t bsz) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.x);
  if (g >= bsz) return;
  __shared__ int s_bad;
  if (threadIdx.x == 0) {
    s_bad = (d_grp_infos[g] != 0) ? 1 : 0;
  }
  __syncthreads();
  if (s_bad != 0) {
    if (threadIdx.x == 0) d_oks_out[d_orig_indices[g]] = 0;
    return;
  }
  const T* chol = chol_ptrs[g];
  const std::size_t tot = n * n;
  for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const std::size_t r = idx / n;
    const std::size_t c = idx % n;
    if (r >= c) {
      const T v = chol[idx];
      if (!isfinite(v) || (r == c && v < min_pivot)) {
        s_bad = 1;
        break;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    d_oks_out[d_orig_indices[g]] = (s_bad == 0) ? 1 : 0;
  }
}

template <typename T>
__global__ void check_chol_lower_large_batched_kernel(T* const* chol_ptrs,
                                                      const T* const* x_ptrs,
                                                      std::size_t n,
                                                      T min_pivot,
                                                      const int* d_grp_infos,
                                                      const std::size_t* d_orig_indices,
                                                      int* d_oks_out,
                                                      std::size_t bsz) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.y);
  if (g >= bsz) return;
  if (d_grp_infos[g] != 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      d_oks_out[d_orig_indices[g]] = 0;
    }
    return;
  }

  const T* chol = chol_ptrs[g];
  const T* x_inv = (x_ptrs != nullptr) ? x_ptrs[g] : nullptr;
  const std::size_t tot = n * n;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  bool bad = false;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += stride) {
    if (x_inv != nullptr && !isfinite(x_inv[idx])) {
      bad = true;
      break;
    }
    const std::size_t r = idx / n;
    const std::size_t c = idx % n;
    if (r >= c) {
      const T v = chol[idx];
      if (!isfinite(v) || (r == c && v < min_pivot)) {
        bad = true;
        break;
      }
    }
  }
  if (__any_sync(kFullWarpMask, bad) && (threadIdx.x & 31) == 0) {
    d_oks_out[d_orig_indices[g]] = 0;
  }
}

template <typename T>
__global__ void set_scaled_identity_single_kernel(T* M, std::size_t n, T diag_val) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n * n) {
    M[idx] = ((idx / n) == (idx % n)) ? diag_val : T(0);
  }
}

template <typename T>
__global__ void check_chol_lower_single_large_kernel(const T* chol,
                                                     std::size_t n,
                                                     T min_pivot,
                                                     const int* d_cusolver_info,
                                                     int* ok_inout) {
  if (*d_cusolver_info != 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      *ok_inout = 0;
    }
    return;
  }
  const std::size_t tot = n * n;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  bool bad = false;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += stride) {
    const std::size_t r = idx / n;
    const std::size_t c = idx % n;
    if (r >= c) {
      const T v = chol[idx];
      if (!isfinite(v) || (r == c && v < min_pivot)) {
        bad = true;
        break;
      }
    }
  }
  if (__any_sync(kFullWarpMask, bad) && (threadIdx.x & 31) == 0) {
    *ok_inout = 0;
  }
}

template <typename T>
__global__ void check_array_finite_multi_cta_kernel(const T* arr, std::size_t tot, int* ok_inout) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  bool bad = false;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += stride) {
    if (!isfinite(arr[idx])) {
      bad = true;
      break;
    }
  }
  if (__any_sync(kFullWarpMask, bad) && (threadIdx.x & 31) == 0) {
    *ok_inout = 0;
  }
}

template <typename SrcT, typename DstT>
__global__ void symmetrize_cast_single_large_tiled_kernel(const SrcT* __restrict__ src,
                                                          DstT* __restrict__ dst,
                                                          std::size_t n) {
  const std::size_t c0 = static_cast<std::size_t>(blockIdx.x) * 32u;
  const std::size_t r0 = static_cast<std::size_t>(blockIdx.y) * 32u;
  if (r0 >= n || c0 >= n) return;
  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  __shared__ SrcT s_rc[32][33];
  __shared__ SrcT s_cr[32][33];
  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t r = r0 + y;
    const std::size_t c = c0 + tx;
    s_rc[y][tx] = (r < n && c < n) ? src[r * n + c] : SrcT(0);
    const std::size_t rt = c0 + y;
    const std::size_t ct = r0 + tx;
    s_cr[y][tx] = (rt < n && ct < n) ? src[rt * n + ct] : SrcT(0);
  }
  __syncthreads();
  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t r = r0 + y;
    const std::size_t c = c0 + tx;
    if (r < n && c < n) {
      dst[r * n + c] = static_cast<DstT>(SrcT(0.5) * (s_rc[y][tx] + s_cr[tx][y]));
    }
  }
}

template <typename SrcT, typename DstT>
__global__ void symmetrize_cast_large_tiled_kernel(const SrcT* const* src_ptrs,
                                                   DstT* const* dst_ptrs,
                                                   std::size_t n,
                                                   std::size_t bsz) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.z);
  const std::size_t c0 = static_cast<std::size_t>(blockIdx.x) * 32u;
  const std::size_t r0 = static_cast<std::size_t>(blockIdx.y) * 32u;
  if (g >= bsz || r0 >= n || c0 >= n) return;

  const SrcT* src = src_ptrs[g];
  DstT* dst = dst_ptrs[g];
  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;

  __shared__ SrcT s_rc[32][33];
  __shared__ SrcT s_cr[32][33];

  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t r = r0 + y;
    const std::size_t c = c0 + tx;
    s_rc[y][tx] = (r < n && c < n) ? src[r * n + c] : SrcT(0);

    const std::size_t rt = c0 + y;
    const std::size_t ct = r0 + tx;
    s_cr[y][tx] = (rt < n && ct < n) ? src[rt * n + ct] : SrcT(0);
  }
  __syncthreads();

  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t r = r0 + y;
    const std::size_t c = c0 + tx;
    if (r < n && c < n) {
      dst[r * n + c] = static_cast<DstT>(SrcT(0.5) * (s_rc[y][tx] + s_cr[tx][y]));
    }
  }
}

template <typename SrcT, typename DstT>
__global__ void symmetrize_cast_batched_kernel(const SrcT* const* src_ptrs,
                                               DstT* const* dst_ptrs,
                                               std::size_t n,
                                               std::size_t bsz) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= bsz || idx >= n * n) return;
  const std::size_t r = idx / n;
  const std::size_t c = idx % n;
  const SrcT* src = src_ptrs[g];
  dst_ptrs[g][idx] = static_cast<DstT>(SrcT(0.5) * (src[r * n + c] + src[c * n + r]));
}

template <typename T>
__global__ void invert_1x1_scaled_f64_kernel(const double* d_hat,
                                             T* dst,
                                             double scale_out,
                                             int* ok_out) {
  if (threadIdx.x == 0) {
    const double v = fmax(d_hat[0], 1.0e-30);
    dst[0] = static_cast<T>(scale_out / v);
    if (ok_out) ok_out[0] = 1;
  }
}

template <typename SrcT, typename DstT>
__global__ void invert_1x1_scaled_kernel(const SrcT* d_hat, DstT* dst, double scale_out) {
  if (threadIdx.x == 0) {
    const double v = fmax(static_cast<double>(d_hat[0]), 1.0e-30);
    dst[0] = static_cast<DstT>(scale_out / v);
  }
}

template <typename T>
__global__ void symmetrize_cast_f64_to_T_kernel(const double* src, T* dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n) return;
  const std::size_t r = idx / n;
  const std::size_t c = idx % n;
  dst[idx] = static_cast<T>(0.5 * (src[r * n + c] + src[c * n + r]));
}
template <typename T>
__global__ void compute_diag_inv_kernel(const double* ema_diag,
                                        T* inv_diag_out,
                                        std::size_t n,
                                        double s_scale,
                                        double id_safe) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    inv_diag_out[idx] = static_cast<T>(1.0 / fmax(s_scale * ema_diag[idx] + id_safe, 1.0e-30));
  }
}

template <typename T>
__global__ void apply_uncovered_inv_kernel(const T* grad_in,
                                           T* precond_out,
                                           const std::uint8_t* covered_mask,
                                           std::size_t n,
                                           T inv_uncov) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n && covered_mask[idx] == 0) {
    precond_out[idx] = inv_uncov * grad_in[idx];
  }
}

template <typename T>
__global__ void apply_diag_block_kernel(const T* grad_in,
                                        const T* inv_diag,
                                        T* precond_out,
                                        std::size_t offset,
                                        std::size_t len) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < len) {
    precond_out[offset + idx] = inv_diag[idx] * grad_in[offset + idx];
  }
}

template <typename T>
__global__ void pack_dense_with_bias_kernel(const T* vec,
                                            std::size_t w_off,
                                            std::size_t b_off,
                                            std::size_t d_in,
                                            std::size_t d_out,
                                            T* mat_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t w_sz = d_in * d_out;
  if (idx < w_sz) {
    mat_out[idx] = vec[w_off + idx];
  } else if (idx < w_sz + d_out) {
    mat_out[idx] = vec[b_off + (idx - w_sz)];
  }
}

template <typename T>
__global__ void unpack_dense_with_bias_kernel(const T* mat_in,
                                              std::size_t w_off,
                                              std::size_t b_off,
                                              std::size_t d_in,
                                              std::size_t d_out,
                                              T* vec_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t w_sz = d_in * d_out;
  if (idx < w_sz) {
    vec_out[w_off + idx] = mat_in[idx];
  } else if (idx < w_sz + d_out) {
    vec_out[b_off + (idx - w_sz)] = mat_in[idx];
  }
}

template <typename T>
__global__ void pack_qmc_atom_kernel(const T* vec,
                                     std::size_t offset,
                                     std::size_t n_atoms,
                                     std::size_t atom_j,
                                     std::size_t n_orb,
                                     T* s_out_3_x_3norb) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t d_g = 3 * n_orb;
  if (idx >= 3 * d_g) return;
  const std::size_t k = idx / d_g;
  const std::size_t col = idx % d_g;
  const std::size_t m = col / n_orb;
  const std::size_t orb = col % n_orb;
  s_out_3_x_3norb[idx] = vec[offset + ((k * 3 + m) * n_atoms + atom_j) * n_orb + orb];
}

template <typename T>
__global__ void unpack_qmc_atom_kernel(const T* s_in_3_x_3norb,
                                       std::size_t offset,
                                       std::size_t n_atoms,
                                       std::size_t atom_j,
                                       std::size_t n_orb,
                                       T* vec_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t d_g = 3 * n_orb;
  if (idx >= 3 * d_g) return;
  const std::size_t k = idx / d_g;
  const std::size_t col = idx % d_g;
  const std::size_t m = col / n_orb;
  const std::size_t orb = col % n_orb;
  vec_out[offset + ((k * 3 + m) * n_atoms + atom_j) * n_orb + orb] = s_in_3_x_3norb[idx];
}

template <typename T>
__global__ void kfac_momentum_update_partials_kernel(T* params,
                                                     T* velocities,
                                                     const T* pgrad,
                                                     std::size_t n,
                                                     double neg_lr,
                                                     const double* clip,
                                                     double momentum,
                                                     double* step_sq_partials) {
  __shared__ double smem[8];
  double local_sq = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < n;
       j += stride) {
    const double delta = (neg_lr * *clip) * static_cast<double>(pgrad[j]) +
                         momentum * static_cast<double>(velocities[j]);
    const double p_old = static_cast<double>(params[j]);
    const T p_new = static_cast<T>(p_old + delta);
    params[j] = p_new;
    velocities[j] = static_cast<T>(delta);
    local_sq = fma(delta, delta, local_sq);
  }
  const double bsum = block_sum_f64(local_sq, smem);
  if (threadIdx.x == 0) {
    step_sq_partials[blockIdx.x] = bsum;
  }
}

// -----------------------------------------------------------------------------
// 3. P-SPRING Kernels (Coalesced Welford + FP64 Fisher EMA + FP64 Gram Solve + WD)
// -----------------------------------------------------------------------------

/// 1-block mean TV local energy clipping (`clip_from_median == false`).
template <typename T>
__global__ void clip_local_energy_mean_tv_kernel(const T* e_in,
                                                 const T* weights_in,
                                                 std::size_t B,
                                                 double clip_scale,
                                                 bool center_at_clipped,
                                                 T* weights_out,
                                                 T* eps_bar_out,
                                                 double* stats_out) {
  __shared__ double smem[8];
  __shared__ double s_vals[4];  // [w_sum, mean, tv, clipped_mean]

  double w_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    const double wi = (weights_in != nullptr) ? fmax(static_cast<double>(weights_in[i]), 0.0) : 1.0;
    w_loc += wi;
  }
  const double w_tot = block_sum_f64(w_loc, smem);
  if (threadIdx.x == 0) {
    s_vals[0] = (w_tot > 0.0) ? w_tot : static_cast<double>(B);
  }
  __syncthreads();
  const double inv_w = 1.0 / s_vals[0];

  double mean_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    const double wi = (weights_in != nullptr) ? fmax(static_cast<double>(weights_in[i]), 0.0) : 1.0;
    const double pi = wi * inv_w;
    weights_out[i] = static_cast<T>(pi);
    mean_loc = fma(pi, static_cast<double>(e_in[i]), mean_loc);
  }
  const double mean_re = block_sum_f64(mean_loc, smem);
  if (threadIdx.x == 0) s_vals[1] = mean_re;
  __syncthreads();

  double var_loc = 0.0;
  double tv_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    const double pi = static_cast<double>(weights_out[i]);
    const double d = static_cast<double>(e_in[i]) - s_vals[1];
    var_loc = fma(pi, d * d, var_loc);
    tv_loc = fma(pi, std::abs(d), tv_loc);
  }
  const double var_re = block_sum_f64(var_loc, smem);
  __syncthreads();
  const double tv_re = block_sum_f64(tv_loc, smem);
  if (threadIdx.x == 0) {
    s_vals[2] = tv_re;
    stats_out[0] = s_vals[1];
    stats_out[1] = var_re;
  }
  __syncthreads();

  const double half_w = clip_scale * s_vals[2];
  const double lo = s_vals[1] - half_w;
  const double hi = s_vals[1] + half_w;

  double cmean_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    const double raw = static_cast<double>(e_in[i]);
    const double ec = (clip_scale > 0.0) ? fmin(fmax(raw, lo), hi) : raw;
    cmean_loc = fma(static_cast<double>(weights_out[i]), ec, cmean_loc);
  }
  const double cmean = block_sum_f64(cmean_loc, smem);
  if (threadIdx.x == 0) s_vals[3] = cmean;
  __syncthreads();

  const double ref = (clip_scale > 0.0 && center_at_clipped) ? s_vals[3] : s_vals[1];
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    const double raw = static_cast<double>(e_in[i]);
    const double ec = (clip_scale > 0.0) ? fmin(fmax(raw, lo), hi) : raw;
    const double pi = static_cast<double>(weights_out[i]);
    eps_bar_out[i] = static_cast<T>(std::sqrt(pi) * (ec - ref));
  }
}

/// Precompute `sqrt_weights[i] = sqrt(p_i)` and Welford ratio `w_ratio[i] = p_i / sum_{k<=i} p_k`
/// ONCE per step (`O(B)` instead of `O(B * P)` `dsqrt` and `ddiv` stalls on GPU!).
template <typename T>
__global__ void precompute_walker_weight_tables_kernel(const T* weights_b,
                                                       T* sqrt_weights_out,
                                                       double* w_ratio_out,
                                                       std::size_t B) {
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    sqrt_weights_out[i] = static_cast<T>(std::sqrt(fmax(static_cast<double>(weights_b[i]), 0.0)));
  }
  if (threadIdx.x == 0 && w_ratio_out != nullptr) {
    double w_sum = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      const double wi = static_cast<double>(weights_b[i]);
      if (wi > 0.0) {
        w_sum += wi;
        w_ratio_out[i] = wi / w_sum;
      } else {
        w_ratio_out[i] = 0.0;
      }
    }
  }
}

template <typename T>
__global__ void init_normalized_weights_kernel(const T* w_in, T* w_out, std::size_t B) {
  __shared__ double smem[8];
  __shared__ double s_inv;
  double loc = 0.0;
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    loc += (w_in != nullptr) ? fmax(static_cast<double>(w_in[i]), 0.0) : 1.0;
  }
  const double tot = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) {
    s_inv = (tot > 0.0) ? (1.0 / tot) : (1.0 / static_cast<double>(B));
  }
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    const double wi = (w_in != nullptr) ? fmax(static_cast<double>(w_in[i]), 0.0) : 1.0;
    w_out[i] = static_cast<T>(wi * s_inv);
  }
}

/// 100% coalesced column mean & `m2` + FP64 diagonal Fisher EMA update over columns `[0..nc)`:
///   - `T = double`: division-free exact FP64 Welford using precomputed `w_ratio_b[i]`.
///   - `T = float`:  64-walker register-chunked FP32 FMA with FP64 outer accumulation (avoids
///     RTX 4090's 64:1 FP64 throttling while preserving `< 5e-7` accuracy!).
template <typename T>
__global__ void spring_col_stats_ema_kernel(ConstDeviceMatrixView<T> O_mat,
                                            const T* weights_b,
                                            const double* w_ratio_b,
                                            double gamma_f,
                                            double inv_bias_corr,
                                            T* mu_out,
                                            double* batch_diag_out,
                                            double* ema_inout,
                                            double* ema_backup_out,
                                            double* f_eff_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = O_mat.rows();
  const std::size_t nc = O_mat.cols();
  const std::size_t ld = O_mat.ld();
  if (j >= nc) return;

  const T* col_ptr = O_mat.data() + j;
  double mean = 0.0;
  double m2 = 0.0;

  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kChunk = 64;
    for (std::size_t i0 = 0; i0 < B; i0 += kChunk) {
      const std::size_t i_end = (i0 + kChunk < B) ? (i0 + kChunk) : B;
      float s_c = 0.0f;
      for (std::size_t i = i0; i < i_end; ++i) {
        s_c = fmaf(weights_b[i], col_ptr[i * ld], s_c);
      }
      mean += static_cast<double>(s_c);
    }
    const float mu_f = static_cast<float>(mean);
    for (std::size_t i0 = 0; i0 < B; i0 += kChunk) {
      const std::size_t i_end = (i0 + kChunk < B) ? (i0 + kChunk) : B;
      float m2_c = 0.0f;
      for (std::size_t i = i0; i < i_end; ++i) {
        const float d = col_ptr[i * ld] - mu_f;
        m2_c = fmaf(weights_b[i], d * d, m2_c);
      }
      m2 += static_cast<double>(m2_c);
    }
  } else {
    for (std::size_t i = 0; i < B; ++i) {
      const double wi = static_cast<double>(weights_b[i]);
      if (wi <= 0.0) continue;
      const double x = static_cast<double>(col_ptr[i * ld]);
      const double delta = x - mean;
      mean = fma(w_ratio_b[i], delta, mean);
      m2 = fma(wi * delta, x - mean, m2);
    }
  }

  const double old_ema = ema_inout[j];
  ema_backup_out[j] = old_ema;
  const double new_ema = gamma_f * old_ema + (1.0 - gamma_f) * m2;
  ema_inout[j] = new_ema;
  const double f_hat = new_ema * inv_bias_corr;

  mu_out[j] = static_cast<T>(mean);
  batch_diag_out[j] = m2;
  f_eff_out[j] = (f_hat > 0.0) ? f_hat : 0.0;
}

template <typename SpanT>
__global__ void spring_per_leaf_rms_kernel(double* f_eff,
                                           const SpanT* leaves,
                                           std::size_t num_leaves) {
  __shared__ double smem[8];
  __shared__ double s_avg;
  const std::size_t lid = blockIdx.x;
  if (lid >= num_leaves) return;
  const std::size_t off = leaves[lid].offset;
  const std::size_t len = leaves[lid].length;
  if (len == 0) return;

  double acc = 0.0;
  for (std::size_t i = threadIdx.x; i < len; i += blockDim.x) {
    acc += f_eff[off + i];
  }
  const double tot = block_sum_f64(acc, smem);
  if (threadIdx.x == 0) {
    s_avg = tot / static_cast<double>(len);
  }
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < len; i += blockDim.x) {
    f_eff[off + i] = s_avg;
  }
}

template <typename T>
__global__ void spring_finalize_precond_partials_kernel(const double* f_eff_or_draw,
                                                        const double* batch_diag,
                                                        const T* phi_prev,
                                                        const T* mu_re,
                                                        std::size_t P,
                                                        double beta,
                                                        bool normalize,
                                                        double inv_d_mean,
                                                        double eps,
                                                        bool need_o_prev,
                                                        bool use_gauge,
                                                        T* d_out,
                                                        T* d_inv_sqrt_out,
                                                        T* d_sqrt_prev_out,
                                                        T* m_tilde_out,
                                                        double* gram_trace_partials) {
  __shared__ double smem[8];
  double tr_loc = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    double dj = 1.0;
    if (beta != 0.0) {
      dj = normalize ? (f_eff_or_draw[j] * inv_d_mean) : std::pow(f_eff_or_draw[j] + eps, beta);
    }
    const double inv_dj = 1.0 / dj;
    const double dis = std::sqrt(inv_dj);
    d_out[j] = static_cast<T>(dj);
    d_inv_sqrt_out[j] = static_cast<T>(dis);
    if (need_o_prev) {
      d_sqrt_prev_out[j] = static_cast<T>(std::sqrt(dj) * static_cast<double>(phi_prev[j]));
    }
    if (use_gauge) {
      m_tilde_out[j] = static_cast<T>(dis * static_cast<double>(mu_re[j]));
    }
    tr_loc = fma(batch_diag[j], inv_dj, tr_loc);
  }
  const double bsum = block_sum_f64(tr_loc, smem);
  if (threadIdx.x == 0) {
    gram_trace_partials[blockIdx.x] = bsum;
  }
}

/// Coalesced centering & preconditioning `O_tilde(i, j) = sqrt_p[i] * (O(i, j) - mu[j]) * d_inv_sqrt[j]`
/// (`src` and `dst` may alias for zero-extra-VRAM in-place update; zero `dsqrt` calls!).
template <typename T>
__global__ void spring_center_scale_otilde_kernel(ConstDeviceMatrixView<T> src,
                                                  const T* sqrt_weights_b,
                                                  const T* mu_cols,
                                                  const T* d_inv_sqrt_cols,
                                                  DeviceMatrixView<T> dst) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i = blockIdx.y;
  if (i >= src.rows() || j >= src.cols()) return;

  const T sp = sqrt_weights_b[i];
  dst(i, j) = sp * (src(i, j) - mu_cols[j]) * d_inv_sqrt_cols[j];
}

template <typename T>
__global__ void reduce_gram_slices_kernel(const T* slices,
                                          std::size_t num_slices,
                                          std::size_t bb,
                                          T beta,
                                          T* G_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bb) return;
  double sum = (beta == T(0)) ? 0.0 : static_cast<double>(beta) * static_cast<double>(G_out[idx]);
  for (std::size_t s = 0; s < num_slices; ++s) {
    sum += static_cast<double>(slices[s * bb + idx]);
  }
  G_out[idx] = static_cast<T>(sum);
}

template <typename T>
__global__ void mirror_upper_to_lower_rowmajor_kernel(T* C, std::size_t N, std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * N) return;
  const std::size_t r = idx / N;
  const std::size_t c = idx % N;
  if (r > c) {
    C[r * ldc + c] = C[c * ldc + r];
  }
}

template <typename T>
__global__ void mirror_upper_to_lower_tiled_kernel(T* C, std::size_t N, std::size_t ldc) {
  const std::size_t bx = static_cast<std::size_t>(blockIdx.x);
  const std::size_t by = static_cast<std::size_t>(blockIdx.y);
  if (bx < by) return;
  const std::size_t c0 = bx * 32u;
  const std::size_t r0 = by * 32u;
  if (r0 >= N || c0 >= N) return;

  __shared__ T s_tile[32][33];
  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;

  // Load upper-triangle tile `(r0..r0+31, c0..c0+31)` coalesced along `c0 + tx`:
  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t ru = r0 + y;
    const std::size_t cu = c0 + tx;
    s_tile[y][tx] = (ru < N && cu < N) ? C[ru * ldc + cu] : T(0);
  }
  __syncthreads();

  // Write transposed lower-triangle tile `(c0..c0+31, r0..r0+31)` coalesced along `r0 + tx`:
  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t rl = c0 + y;
    const std::size_t cl = r0 + tx;
    if (rl < N && cl < N && rl > cl) {
      C[rl * ldc + cl] = s_tile[tx][y];
    }
  }
}

inline bool env_flag_override(const char* name, bool default_val) noexcept {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return default_val;
  if (v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F') return false;
  return true;
}

inline bool use_ozaki_fp64_imma(const CudaContext& ctx) noexcept {
  const int maj = ctx.props().major;
  const int min = ctx.props().minor;
  const bool hw_ok = (maj == 7 && min >= 5) || (maj >= 8);
  if (!hw_ok) return false;
  // Auto-enable on non-DMMA INT8-TC GPUs (T4 sm_75, RTX 30xx sm_86/87, L4/RTX 40xx sm_89).
  // Native-DMMA GPUs (A100 sm_80, H100 sm_90) use IEEE-754 FP64 DMMA via ScopedFp64Dmma.
  const bool default_on = (maj == 7 && min == 5) || (maj == 8 && min >= 6) || (maj > 9);
  return env_flag_override("FERMINET_OZAKI_FP64", default_on);
}

inline bool use_fp16x2_gram_f32(const CudaContext& ctx, std::size_t N, std::size_t K) noexcept {
  const int maj = ctx.props().major;
  const int min = ctx.props().minor;
  if (maj < 7) return false;
  // On 16:1 TC GPUs (A100/H100), 2x-FP16 SymGram wins from N >= 128; on T4/L4/RTX, wins from N >= 256.
  const std::size_t min_n = ((maj == 8 && min == 0) || maj >= 9) ? 128u : 256u;
  if (N < min_n || K < 256) return false;
  if (N * N * K < (1ULL << 25)) return false;
  return env_flag_override("FERMINET_FP16X2_GRAM", true);
}

inline bool use_fp16x3_kron_f32(const CudaContext& ctx,
                                std::size_t d_a,
                                std::size_t d_g,
                                std::size_t M) noexcept {
  const int maj = ctx.props().major;
  const int min = ctx.props().minor;
  if (maj < 7) return false;
  if (d_a < 64 || d_g < 64 || d_a * d_g * M < (1ULL << 20)) return false;
  // Multi-call 3x-FP16 only beats native cublasSgemm on 16:1 high-bandwidth GPUs (A100/H100).
  const bool high_bw_tc = (maj == 8 && min == 0) || (maj == 9);
  return env_flag_override("FERMINET_FP16X3_KRON", high_bw_tc);
}

template <typename T>
void kron_amg_gemm_pair(CudaContext& ctx,
                        std::size_t d_a,
                        std::size_t d_g,
                        std::size_t M,
                        const T* d_Q_A,
                        const T* d_Q_G,
                        T* d_V_amg,
                        T* d_tmp_amg) {
  if constexpr (std::is_same_v<T, double>) {
    if (use_ozaki_fp64_imma(ctx) && d_a >= 64 && d_g >= 64 && d_a * d_g * M >= (1ULL << 18)) {
      ozaki_fp64_kron_pair(ctx, d_a, d_g, M, d_Q_A, d_Q_G, d_V_amg, d_tmp_amg);
      return;
    }
    ScopedMatmulPrecision dmma(
        ctx, ctx.matmul_precision() == MatmulPrecision::kPedanticFp32
                 ? MatmulPrecision::kDefaultFp32
                 : ctx.matmul_precision());
    blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, d_a, M * d_g, d_a,
                       1.0, d_Q_A, d_a, d_V_amg, M * d_g, 0.0, d_tmp_amg, M * d_g);
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, d_a * M, d_g, d_g,
                       1.0, d_tmp_amg, d_g, d_Q_G, d_g, 0.0, d_V_amg, d_g);
  } else {
    if (use_fp16x3_kron_f32(ctx, d_a, d_g, M)) {
      fp16x3_kron_pair_f32(ctx, d_a, d_g, M, d_Q_A, d_Q_G, d_V_amg, d_tmp_amg);
      return;
    }
    blas::gemm<float>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, d_a, M * d_g, d_a,
                      1.0f, d_Q_A, d_a, d_V_amg, M * d_g, 0.0f, d_tmp_amg, M * d_g);
    blas::gemm<float>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, d_a * M, d_g, d_g,
                      1.0f, d_tmp_amg, d_g, d_Q_G, d_g, 0.0f, d_V_amg, d_g);
  }
}

/// High-SM-occupancy symmetric rank-K Gram update `C = A * A^T + beta * C`:
///   - FP64 on non-DMMA GPUs: exact Ozaki-II 15-mod INT8 TC (`~3e-16` rel L2).
///   - FP64 on DMMA GPUs (A100/H100): IEEE-754 FP64 DMMA (`ScopedFp64Dmma`).
///   - FP32 on Tensor Core GPUs (`N >= 64, K >= 256`): exact `2x-FP16` symmetric Gram (`~5e-7` rel L2).
///   - Fallback: single `blas::gemm` (`N < 512`), 3 blocked `blas::gemm`s (`512 <= N < 2048`), or `syrk`.
template <typename T>
void fast_gram_aat(CudaContext& ctx,
                   const T* d_A,
                   std::size_t N,
                   std::size_t K,
                   std::size_t lda,
                   T beta,
                   T* d_C,
                   std::size_t ldc,
                   bool mirror_lower = true) {
  if (N == 0) return;
  if (K == 0) {
    if (beta == T(0)) {
      const unsigned int blk = static_cast<unsigned int>((N * N + kBlockThreads - 1) / kBlockThreads);
      fill_const_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(d_C, N * N, T(0));
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  if constexpr (std::is_same_v<T, double>) {
    if (use_ozaki_fp64_imma(ctx) && N >= 64 && K >= 256 && N * N * K >= (1ULL << 22)) {
      ozaki_fp64_gram_aat(ctx, d_A, N, K, lda, beta, d_C, ldc);
      return;
    }
  } else {
    if (use_fp16x2_gram_f32(ctx, N, K)) {
      fp16x2_gram_aat_f32(ctx, d_A, N, K, lda, beta, d_C, ldc);
      return;
    }
  }

  auto run_dense = [&]() {
    if (N >= 2048 && ldc == N) {
      blas::syrk<T>(ctx, blas::Transpose::kNoTrans, N, K, T(1), d_A, lda, beta, d_C, ldc);
      return;
    }
    // Below N = 512, 3 blocked GEMMs read A twice and lose to a single GEMM
    // (1.2x-4.7x slower for N <= 256 on H200). At N >= 512 with K > 2N, the
    // 3-GEMM upper-triangular path wins by 1.18x-1.75x with or without mirroring.
    if (N < 512 || K <= 2 * N) {
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, N, N, K, T(1), d_A, lda,
                    d_A, lda, beta, d_C, ldc);
      return;
    }
    const std::size_t m0 = N / 2;
    const std::size_t m1 = N - m0;
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, m0, m1, K, T(1),
                  d_A, lda, d_A + m0 * lda, lda, beta, d_C + m0, ldc);
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, m0, m0, K, T(1),
                  d_A, lda, d_A, lda, beta, d_C, ldc);
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, m1, m1, K, T(1),
                  d_A + m0 * lda, lda, d_A + m0 * lda, lda, beta, d_C + m0 * ldc + m0, ldc);

    if (mirror_lower) {
      if (N > 128) {
        const unsigned int ntiles = static_cast<unsigned int>((N + 31) / 32);
        mirror_upper_to_lower_tiled_kernel<T>
            <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(d_C, N, ldc);
            FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        const unsigned int blk = static_cast<unsigned int>((N * N + kBlockThreads - 1) / kBlockThreads);
        mirror_upper_to_lower_rowmajor_kernel<T>
            <<<blk, kBlockThreads, 0, ctx.stream()>>>(d_C, N, ldc);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  };

  if constexpr (std::is_same_v<T, double>) {
    ScopedMatmulPrecision dmma(
        ctx, ctx.matmul_precision() == MatmulPrecision::kPedanticFp32
                 ? MatmulPrecision::kDefaultFp32
                 : ctx.matmul_precision());
    run_dense();
  } else {
    run_dense();
  }
}

/// High-SM-occupancy Gram `G = beta * G + A * A^T` (`A` is `[B, nc]`, stride `lda`):
/// Uses recursive upper-triangular blocked GEMM (`fast_gram_aat`) so both FP32 & FP64 saturate all
/// SMs at full Split-K GEMM throughput with ~0.56x-0.625x the FLOPs of full GEMM!
template <typename T>
void launch_gram_syrk_fast(CudaContext& ctx,
                           const T* d_A,
                           std::size_t B,
                           std::size_t nc,
                           std::size_t lda,
                           T beta,
                           T* d_G) {
  ScopedHighPrecisionMatmul hp_mm(ctx);
  fast_gram_aat<T>(ctx, d_A, B, nc, lda, beta, d_G, B, /*mirror_lower=*/true);
}

/// High-occupancy 2D-grid coalesced row dot-product kernel replacing `cublasSgemv(OP_T)`'s 1-SM stall!
/// Computes `y0[i] = beta * y0[i] + dot(A[i, :], x0)` and optional `y1[i] = beta * y1[i] + dot(A[i, :], x1)`
/// in ONE single coalesced pass over `A` (`[B, nc]`).
template <typename T, unsigned int kSplitK = 16>
__global__ void row_dots_2vec_partials_kernel(ConstDeviceMatrixView<T> A,
                                              const T* x0,
                                              const T* x1,
                                              double* partials_b_x_split_x_2) {
  __shared__ double smem[8];
  const std::size_t row = blockIdx.y;
  const std::size_t split = blockIdx.x;
  const std::size_t nc = A.cols();
  if (row >= A.rows()) return;

  const T* a_row = A.row_ptr(row);
  double s0 = 0.0;
  double s1 = 0.0;
  const std::size_t stride = static_cast<std::size_t>(kSplitK) * blockDim.x;
  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kChunk = 64;
    if (x0 != nullptr && x1 != nullptr) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc;) {
        float c0 = 0.0f, c1 = 0.0f;
        for (std::size_t u = 0; u < kChunk && j < nc; ++u, j += stride) {
          const float a = a_row[j];
          c0 = fmaf(a, x0[j], c0);
          c1 = fmaf(a, x1[j], c1);
        }
        s0 += static_cast<double>(c0);
        s1 += static_cast<double>(c1);
      }
    } else if (x0 != nullptr) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc;) {
        float c0 = 0.0f;
        for (std::size_t u = 0; u < kChunk && j < nc; ++u, j += stride) {
          c0 = fmaf(a_row[j], x0[j], c0);
        }
        s0 += static_cast<double>(c0);
      }
    } else if (x1 != nullptr) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc;) {
        float c1 = 0.0f;
        for (std::size_t u = 0; u < kChunk && j < nc; ++u, j += stride) {
          c1 = fmaf(a_row[j], x1[j], c1);
        }
        s1 += static_cast<double>(c1);
      }
    }
  } else {
    if (x0 != nullptr && x1 != nullptr) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc; j += stride) {
        const double a = static_cast<double>(a_row[j]);
        s0 = fma(a, static_cast<double>(x0[j]), s0);
        s1 = fma(a, static_cast<double>(x1[j]), s1);
      }
    } else if (x0 != nullptr) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc; j += stride) {
        s0 = fma(static_cast<double>(a_row[j]), static_cast<double>(x0[j]), s0);
      }
    } else if (x1 != nullptr) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc; j += stride) {
        s1 = fma(static_cast<double>(a_row[j]), static_cast<double>(x1[j]), s1);
      }
    }
  }

  const double tot0 = block_sum_f64(s0, smem);
  __syncthreads();
  const double tot1 = block_sum_f64(s1, smem);
  if (threadIdx.x == 0) {
    const std::size_t base = (row * kSplitK + split) * 2;
    partials_b_x_split_x_2[base + 0] = tot0;
    partials_b_x_split_x_2[base + 1] = tot1;
  }
}

template <typename T, unsigned int kSplitK = 16>
__global__ void row_dots_2vec_finalize_kernel(const double* partials_b_x_split_x_2,
                                              std::size_t B,
                                              T beta,
                                              T* y0,
                                              T* y1) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= B) return;
  double s0 = 0.0, s1 = 0.0;
  const std::size_t base = row * kSplitK * 2;
#pragma unroll
  for (unsigned int s = 0; s < kSplitK; ++s) {
    s0 += partials_b_x_split_x_2[base + 2 * s + 0];
    s1 += partials_b_x_split_x_2[base + 2 * s + 1];
  }
  if (y0 != nullptr) {
    y0[row] = (beta == T(0)) ? static_cast<T>(s0)
                             : static_cast<T>(static_cast<double>(beta) * static_cast<double>(y0[row]) + s0);
  }
  if (y1 != nullptr) {
    y1[row] = (beta == T(0)) ? static_cast<T>(s1)
                             : static_cast<T>(static_cast<double>(beta) * static_cast<double>(y1[row]) + s1);
  }
}

template <typename T>
void launch_row_dots_2vec(CudaContext& ctx,
                          ConstDeviceMatrixView<T> A,
                          const T* d_x0,
                          const T* d_x1,
                          T beta,
                          T* d_y0,
                          T* d_y1) {
  const std::size_t B = A.rows();
  if (B == 0 || (d_y0 == nullptr && d_y1 == nullptr)) return;
  constexpr unsigned int kSplitK = 16;
  DeviceArenaScope scope(ctx.arena());
  double* d_part = ctx.arena().alloc<double>(B * kSplitK * 2);
  const dim3 grid(kSplitK, static_cast<unsigned int>(B));
  row_dots_2vec_partials_kernel<T, kSplitK>
      <<<grid, kBlockThreads, 0, ctx.stream()>>>(A, d_x0, d_x1, d_part);
      FERMINET_CUDA_LAUNCH_CHECK();
  const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
  row_dots_2vec_finalize_kernel<T, kSplitK>
      <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_part, B, beta, d_y0, d_y1);
      FERMINET_CUDA_LAUNCH_CHECK();
}

/// Single-pass coalesced transpose back-projection `out_kp = vecs_kb * A` (`K = 1` or `2` rows simultaneously!).
template <typename T>
__global__ void col_dots_1or2_kernel(ConstDeviceMatrixView<T> A,
                                     const T* c0_b,
                                     const T* c1_b,
                                     T* out0_p,
                                     T* out1_p) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = A.rows();
  const std::size_t nc = A.cols();
  const std::size_t ld = A.ld();
  if (j >= nc) return;

  const T* col_ptr = A.data() + j;
  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kChunk = 64;
    double acc0 = 0.0, acc1 = 0.0;
    if (c1_b != nullptr) {
      for (std::size_t i0 = 0; i0 < B; i0 += kChunk) {
        const std::size_t i_end = (i0 + kChunk < B) ? (i0 + kChunk) : B;
        float s0 = 0.0f, s1 = 0.0f;
        for (std::size_t i = i0; i < i_end; ++i) {
          const float a = col_ptr[i * ld];
          s0 = fmaf(c0_b[i], a, s0);
          s1 = fmaf(c1_b[i], a, s1);
        }
        acc0 += static_cast<double>(s0);
        acc1 += static_cast<double>(s1);
      }
      out0_p[j] = static_cast<float>(acc0);
      out1_p[j] = static_cast<float>(acc1);
    } else {
      for (std::size_t i0 = 0; i0 < B; i0 += kChunk) {
        const std::size_t i_end = (i0 + kChunk < B) ? (i0 + kChunk) : B;
        float s0 = 0.0f;
        for (std::size_t i = i0; i < i_end; ++i) {
          s0 = fmaf(c0_b[i], col_ptr[i * ld], s0);
        }
        acc0 += static_cast<double>(s0);
      }
      out0_p[j] = static_cast<float>(acc0);
    }
  } else {
    double acc0 = 0.0, acc1 = 0.0;
    if (c1_b != nullptr) {
      for (std::size_t i = 0; i < B; ++i) {
        const double a = col_ptr[i * ld];
        acc0 = fma(c0_b[i], a, acc0);
        acc1 = fma(c1_b[i], a, acc1);
      }
      out0_p[j] = acc0;
      out1_p[j] = acc1;
    } else {
      for (std::size_t i = 0; i < B; ++i) {
        acc0 = fma(c0_b[i], col_ptr[i * ld], acc0);
      }
      out0_p[j] = acc0;
    }
  }
}

/// Promote & symmetrize `G_t` (`[B, B]` in `T`) into `G_f64` (`0.5*(G+G^T)`) and `G_chol_f64` (`+ lam * I`).
template <typename T>
__global__ void symmetrize_promote_gram_f64_kernel(const T* G_t,
                                                   double* G_f64,
                                                   double* G_chol_f64,
                                                   std::size_t B,
                                                   double lambda_safe) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * B) return;
  const std::size_t r = idx / B;
  const std::size_t c = idx % B;
  const double sym = 0.5 * (static_cast<double>(G_t[r * B + c]) + static_cast<double>(G_t[c * B + r]));
  G_f64[idx] = sym;
  G_chol_f64[idx] = (r == c) ? (sym + lambda_safe) : sym;
}

template <typename T>
__global__ void build_dual_rhs_f64_kernel(const T* eps_bar,
                                          const T* o_prev_b,
                                          const T* h_re_b,
                                          std::size_t B,
                                          double mu_t,
                                          bool need_o_prev,
                                          bool use_gauge,
                                          double* rhs_f64) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= B) return;
  const double o_prev_i = need_o_prev ? static_cast<double>(o_prev_b[i]) : 0.0;
  const double rhs_c = static_cast<double>(eps_bar[i]) - mu_t * o_prev_i;
  if (use_gauge) {
    const double h_i = static_cast<double>(h_re_b[i]);
    rhs_f64[2 * i + 0] = rhs_c;
    rhs_f64[2 * i + 1] = h_i;
  } else {
    rhs_f64[i] = rhs_c;
  }
}

template <typename T>
__global__ void extract_dual_sol_and_cast_kernel(const double* sol_f64,
                                                 std::size_t B,
                                                 bool use_gauge,
                                                 double* dual_c_f64_col,
                                                 T* dual_c_t,
                                                 T* u_re_t,
                                                 double* u_norm_sq_out) {
  __shared__ double smem[8];
  double u_sq = 0.0;
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    if (use_gauge) {
      const double ci = sol_f64[2 * i + 0];
      const double ui = sol_f64[2 * i + 1];
      dual_c_f64_col[i] = ci;
      dual_c_t[i] = static_cast<T>(ci);
      u_re_t[i] = static_cast<T>(ui);
      u_sq = fma(ui, ui, u_sq);
    } else {
      const double ci = sol_f64[i];
      dual_c_f64_col[i] = ci;
      dual_c_t[i] = static_cast<T>(ci);
    }
  }
  const double tot = block_sum_f64(u_sq, smem);
  if (threadIdx.x == 0 && u_norm_sq_out != nullptr) {
    *u_norm_sq_out = tot;
  }
}

template <typename T>
__global__ void add_mu_oprev_f64_kernel(double* o_bar_phi_f64,
                                        const T* o_prev_b,
                                        std::size_t B,
                                        double mu_t) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < B) {
    o_bar_phi_f64[i] += mu_t * static_cast<double>(o_prev_b[i]);
  }
}

/// Fused velocity assembly `phi[j] = mu_t * phi_prev[j] + d_inv_sqrt[j] * ot_c[j]` AND
/// gauge `vg_re[j] = d_inv_sqrt[j] * (d_inv_sqrt[j] * mu[j] - ot_u[j])` + FP64 partials
/// for `z_re_re = ||z||_2^2` and `mu_dot_phi = <mu, phi>`.
template <typename T>
__global__ void spring_assemble_phi_and_gauge_partials_kernel(const T* phi_prev,
                                                              const T* d_inv_sqrt,
                                                              const T* mu_re,
                                                              const T* ot_c_p,
                                                              const T* ot_u_p,
                                                              std::size_t P,
                                                              double mu_t,
                                                              bool use_gauge,
                                                              T* phi_out,
                                                              T* vg_re_out,
                                                              double* partials_2x) {
  __shared__ double smem[8];
  const std::size_t nb = gridDim.x;
  const std::size_t stride = nb * blockDim.x;
  double z_sq_loc = 0.0;
  double mu_phi_loc = 0.0;

  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    const double dis = static_cast<double>(d_inv_sqrt[j]);
    const double ot_c = static_cast<double>(ot_c_p[j]);
    const double phi_j = mu_t * static_cast<double>(phi_prev[j]) + dis * ot_c;
    phi_out[j] = static_cast<T>(phi_j);

    if (use_gauge) {
      const double muj = static_cast<double>(mu_re[j]);
      const double ot_u = static_cast<double>(ot_u_p[j]);
      const double zj = dis * muj - ot_u;
      vg_re_out[j] = static_cast<T>(dis * zj);
      z_sq_loc = fma(zj, zj, z_sq_loc);
      mu_phi_loc = fma(muj, phi_j, mu_phi_loc);
    }
  }

  const double z_sum = block_sum_f64(z_sq_loc, smem);
  __syncthreads();
  const double mp_sum = block_sum_f64(mu_phi_loc, smem);
  if (threadIdx.x == 0) {
    partials_2x[0 * nb + blockIdx.x] = z_sum;
    partials_2x[1 * nb + blockIdx.x] = mp_sum;
  }
}

template <typename T>
__global__ void apply_gauge_to_obar_f64_kernel(double* o_bar_phi_f64,
                                               const double* sol_f64_2col,
                                               std::size_t B,
                                               double neg_lam_alpha) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < B) {
    o_bar_phi_f64[i] += neg_lam_alpha * sol_f64_2col[2 * i + 1];
  }
}

template <typename T>
__global__ void spring_phi_norms_partials_kernel(const T* phi,
                                                 const T* d_vec,
                                                 std::size_t P,
                                                 double* partials_2x) {
  __shared__ double smem[8];
  const std::size_t nb = gridDim.x;
  const std::size_t stride = nb * blockDim.x;
  double pre_loc = 0.0;
  double euc_loc = 0.0;

  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    const double pv = static_cast<double>(phi[j]);
    const double p2 = pv * pv;
    pre_loc = fma(static_cast<double>(d_vec[j]), p2, pre_loc);
    euc_loc += p2;
  }
  const double pre_sum = block_sum_f64(pre_loc, smem);
  __syncthreads();
  const double euc_sum = block_sum_f64(euc_loc, smem);
  if (threadIdx.x == 0) {
    partials_2x[0 * nb + blockIdx.x] = pre_sum;
    partials_2x[1 * nb + blockIdx.x] = euc_sum;
  }
}

template <typename T>
__global__ void build_wd_target_kernel(const T* params,
                                       const T* wd_mask,
                                       const T* anchor_params,
                                       bool use_anchor,
                                       std::size_t P,
                                       T* w_wd_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double base = use_anchor
                          ? (static_cast<double>(params[j]) - static_cast<double>(anchor_params[j]))
                          : static_cast<double>(params[j]);
  w_wd_out[j] = static_cast<T>(static_cast<double>(wd_mask[j]) * base);
}

template <typename T>
__global__ void mul_sqrt_vec_kernel(const T* d_vec, const T* v, T* out, std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(std::sqrt(static_cast<double>(d_vec[j])) * static_cast<double>(v[j]));
  }
}

template <typename T>
__global__ void compute_nullspace_sub_kernel(const T* w_wd,
                                             const T* d_inv_sqrt,
                                             const T* ot_cw,
                                             std::size_t P,
                                             T* v_null_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    v_null_out[j] = static_cast<T>(static_cast<double>(w_wd[j]) -
                                   static_cast<double>(d_inv_sqrt[j]) * static_cast<double>(ot_cw[j]));
  }
}

template <typename T>
__global__ void spring_apply_step_kernel(T* params_inout,
                                         T* phi_state_out,
                                         const T* phi_new,
                                         const T* v_wd,
                                         std::size_t P,
                                         double scale_1,
                                         double wd_coeff,
                                         double mom_scale) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double ph = static_cast<double>(phi_new[j]);
  double delta = scale_1 * ph;
  if (v_wd != nullptr && wd_coeff != 0.0) {
    delta -= wd_coeff * static_cast<double>(v_wd[j]);
  }
  params_inout[j] = static_cast<T>(static_cast<double>(params_inout[j]) + delta);
  phi_state_out[j] = static_cast<T>(mom_scale * ph);
}

template <typename T>
__global__ void scale_copy_vec_kernel(const T* src, double alpha, T* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = static_cast<T>(alpha * static_cast<double>(src[i]));
  }
}

template <typename T>
__global__ void spherical_project_kernel(const T* W,
                                         const T* W_ns,
                                         double scale_ns,
                                         double proj,
                                         T* out,
                                         std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const double w_i = static_cast<double>(W[i]);
    const double wns_i = scale_ns * static_cast<double>(W_ns[i]);
    out[i] = static_cast<T>(proj * w_i - wns_i);
  }
}

template <typename T>
__global__ void spring_col_stats_ema_complex_kernel(ConstDeviceMatrixView<T> O_re,
                                                    ConstDeviceMatrixView<T> O_im,
                                                    const T* weights_b,
                                                    const double* w_ratio_b,
                                                    double gamma_f,
                                                    double inv_bias_corr,
                                                    T* mu_re_out,
                                                    T* mu_im_out,
                                                    double* batch_diag_out,
                                                    double* ema_inout,
                                                    double* ema_backup_out,
                                                    double* f_eff_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = O_re.rows();
  const std::size_t nc = O_re.cols();
  const std::size_t ld_re = O_re.ld();
  const std::size_t ld_im = O_im.ld();
  if (j >= nc) return;

  const T* col_re = O_re.data() + j;
  const T* col_im = O_im.data() + j;
  double mean_r = 0.0, m2_r = 0.0;
  double mean_i = 0.0, m2_i = 0.0;

  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kChunk = 64;
    for (std::size_t i0 = 0; i0 < B; i0 += kChunk) {
      const std::size_t i_end = (i0 + kChunk < B) ? (i0 + kChunk) : B;
      float sr = 0.0f, si = 0.0f;
      for (std::size_t i = i0; i < i_end; ++i) {
        const float w = weights_b[i];
        sr = fmaf(w, col_re[i * ld_re], sr);
        si = fmaf(w, col_im[i * ld_im], si);
      }
      mean_r += static_cast<double>(sr);
      mean_i += static_cast<double>(si);
    }
    const float mr_f = static_cast<float>(mean_r);
    const float mi_f = static_cast<float>(mean_i);
    for (std::size_t i0 = 0; i0 < B; i0 += kChunk) {
      const std::size_t i_end = (i0 + kChunk < B) ? (i0 + kChunk) : B;
      float vr = 0.0f, vi = 0.0f;
      for (std::size_t i = i0; i < i_end; ++i) {
        const float w = weights_b[i];
        const float dr = col_re[i * ld_re] - mr_f;
        const float di = col_im[i * ld_im] - mi_f;
        vr = fmaf(w, dr * dr, vr);
        vi = fmaf(w, di * di, vi);
      }
      m2_r += static_cast<double>(vr);
      m2_i += static_cast<double>(vi);
    }
  } else {
    for (std::size_t i = 0; i < B; ++i) {
      const double wi = static_cast<double>(weights_b[i]);
      if (wi <= 0.0) continue;
      const double xr = static_cast<double>(col_re[i * ld_re]);
      const double dr = xr - mean_r;
      mean_r = fma(w_ratio_b[i], dr, mean_r);
      m2_r = fma(wi * dr, xr - mean_r, m2_r);

      const double xi = static_cast<double>(col_im[i * ld_im]);
      const double di = xi - mean_i;
      mean_i = fma(w_ratio_b[i], di, mean_i);
      m2_i = fma(wi * di, xi - mean_i, m2_i);
    }
  }

  const double m2 = m2_r + m2_i;
  const double old_ema = ema_inout[j];
  ema_backup_out[j] = old_ema;
  const double new_ema = gamma_f * old_ema + (1.0 - gamma_f) * m2;
  ema_inout[j] = new_ema;
  const double f_hat = new_ema * inv_bias_corr;

  mu_re_out[j] = static_cast<T>(mean_r);
  mu_im_out[j] = static_cast<T>(mean_i);
  batch_diag_out[j] = m2;
  f_eff_out[j] = (f_hat > 0.0) ? f_hat : 0.0;
}

template <typename T>
__global__ void mul_vec_elem_kernel(const T* a, const T* b, T* out, std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(static_cast<double>(a[j]) * static_cast<double>(b[j]));
  }
}

template <typename T>
__global__ void build_dual_rhs_complex_f64_kernel(const T* eps_bar_m,
                                                  const T* o_prev_m,
                                                  const T* h_re_m,
                                                  const T* h_im_m,
                                                  std::size_t M,
                                                  double mu_t,
                                                  bool need_o_prev,
                                                  bool use_gauge,
                                                  double* rhs_f64) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= M) return;
  const double op = need_o_prev ? static_cast<double>(o_prev_m[i]) : 0.0;
  const double rc = static_cast<double>(eps_bar_m[i]) - mu_t * op;
  if (use_gauge) {
    rhs_f64[3 * i + 0] = rc;
    rhs_f64[3 * i + 1] = static_cast<double>(h_re_m[i]);
    rhs_f64[3 * i + 2] = static_cast<double>(h_im_m[i]);
  } else {
    rhs_f64[i] = rc;
  }
}

template <typename T>
__global__ void extract_dual_sol_complex_kernel(const double* sol_f64,
                                                std::size_t M,
                                                bool use_gauge,
                                                double* dual_c_f64,
                                                T* dual_c_t,
                                                T* u_re_t,
                                                T* u_im_t,
                                                double* u_dots_3_out) {
  __shared__ double smem[8];
  double u_rr = 0.0, u_ri = 0.0, u_ii = 0.0;
  for (std::size_t i = threadIdx.x; i < M; i += blockDim.x) {
    if (use_gauge) {
      const double ci = sol_f64[3 * i + 0];
      const double ur = sol_f64[3 * i + 1];
      const double ui = sol_f64[3 * i + 2];
      dual_c_f64[i] = ci;
      dual_c_t[i] = static_cast<T>(ci);
      u_re_t[i] = static_cast<T>(ur);
      u_im_t[i] = static_cast<T>(ui);
      u_rr = fma(ur, ur, u_rr);
      u_ri = fma(ur, ui, u_ri);
      u_ii = fma(ui, ui, u_ii);
    } else {
      const double ci = sol_f64[i];
      dual_c_f64[i] = ci;
      dual_c_t[i] = static_cast<T>(ci);
    }
  }
  const double s_rr = block_sum_f64(u_rr, smem);
  __syncthreads();
  const double s_ri = block_sum_f64(u_ri, smem);
  __syncthreads();
  const double s_ii = block_sum_f64(u_ii, smem);
  if (threadIdx.x == 0 && u_dots_3_out != nullptr) {
    u_dots_3_out[0] = s_rr;
    u_dots_3_out[1] = s_ri;
    u_dots_3_out[2] = s_ii;
  }
}

template <typename T>
__global__ void assemble_phi_and_complex_gauge_partials_kernel(const T* phi_prev,
                                                               const T* d_inv_sqrt,
                                                               const T* mu_re,
                                                               const T* mu_im,
                                                               const T* ot_c_p,
                                                               const T* ot_ur_p,
                                                               const T* ot_ui_p,
                                                               std::size_t P,
                                                               double mu_t,
                                                               bool use_gauge,
                                                               T* phi_out,
                                                               T* vg_re_out,
                                                               T* vg_im_out,
                                                               double* partials_5x) {
  __shared__ double smem[8];
  const std::size_t nb = gridDim.x;
  const std::size_t stride = nb * blockDim.x;
  double z_rr = 0.0, z_ri = 0.0, z_ii = 0.0;
  double mp_r = 0.0, mp_i = 0.0;

  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    const double dis = static_cast<double>(d_inv_sqrt[j]);
    const double ot_c = static_cast<double>(ot_c_p[j]);
    const double phi_j = mu_t * static_cast<double>(phi_prev[j]) + dis * ot_c;
    phi_out[j] = static_cast<T>(phi_j);

    if (use_gauge) {
      const double mr = static_cast<double>(mu_re[j]);
      const double mi = static_cast<double>(mu_im[j]);
      const double zr = dis * mr - static_cast<double>(ot_ur_p[j]);
      const double zi = dis * mi - static_cast<double>(ot_ui_p[j]);
      vg_re_out[j] = static_cast<T>(dis * zr);
      vg_im_out[j] = static_cast<T>(dis * zi);
      z_rr = fma(zr, zr, z_rr);
      z_ri = fma(zr, zi, z_ri);
      z_ii = fma(zi, zi, z_ii);
      mp_r = fma(mr, phi_j, mp_r);
      mp_i = fma(mi, phi_j, mp_i);
    }
  }

  const double s0 = block_sum_f64(z_rr, smem);
  __syncthreads();
  const double s1 = block_sum_f64(z_ri, smem);
  __syncthreads();
  const double s2 = block_sum_f64(z_ii, smem);
  __syncthreads();
  const double s3 = block_sum_f64(mp_r, smem);
  __syncthreads();
  const double s4 = block_sum_f64(mp_i, smem);
  if (threadIdx.x == 0 && partials_5x != nullptr) {
    partials_5x[0 * nb + blockIdx.x] = s0;
    partials_5x[1 * nb + blockIdx.x] = s1;
    partials_5x[2 * nb + blockIdx.x] = s2;
    partials_5x[3 * nb + blockIdx.x] = s3;
    partials_5x[4 * nb + blockIdx.x] = s4;
  }
}

namespace robust_detail {
void launch_copy_add_diag_f64(CudaContext& ctx,
                              const double* G_f64,
                              double* G_chol_f64,
                              std::size_t M,
                              double lambda_diag);
}  // namespace robust_detail

template <typename T>
__global__ void linear_comb_2_kernel(const T* a, double ca, const T* b, double cb, T* out, std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(fma(cb, static_cast<double>(b[j]), ca * static_cast<double>(a[j])));
  }
}

template <typename T>
__global__ void linear_comb_3_kernel(const T* a, double ca,
                                     const T* b, double cb,
                                     const T* c, double cc,
                                     T* out, std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(
        fma(cc, static_cast<double>(c[j]),
            fma(cb, static_cast<double>(b[j]), ca * static_cast<double>(a[j]))));
  }
}

/// Robust (median + MAD) winsorized variance of `x[0..n)` on host: if ANY entry is non-finite,
/// returns quiet NaN so callers treat the OOS evaluation as a trust-region violation rather than
/// silently dropping/zeroing it. Finite samples are clipped to
/// `median +/- clip_mad_mult * 1.4826 * MAD` (fallback: `clip_mad_mult * mean |x - median|`),
/// then the population variance of the clipped samples is returned (`0.0` for `n < 2` finite entries).
inline double robust_winsorized_var_host(std::vector<double>& x, double clip_mad_mult) {
  const std::size_t m = x.size();
  for (std::size_t i = 0; i < m; ++i) {
    if (!std::isfinite(x[i])) return std::numeric_limits<double>::quiet_NaN();
  }
  if (m < 2) return 0.0;
  std::vector<double> tmp(x);
  auto median_of = [](std::vector<double>& v) {
    const std::size_t h = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h), v.end());
    double med = v[h];
    if ((v.size() % 2) == 0) {
      med = 0.5 * (med + *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h)));
    }
    return med;
  };
  const double med = median_of(tmp);
  double mean_abs = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    tmp[i] = std::abs(x[i] - med);
    mean_abs += tmp[i];
  }
  mean_abs /= static_cast<double>(m);
  const double mad = median_of(tmp);
  double half_w = 1.0e300;
  if (clip_mad_mult > 0.0) {
    if (mad > 0.0) {
      half_w = clip_mad_mult * 1.4826 * mad;
    } else if (mean_abs > 0.0) {
      half_w = clip_mad_mult * mean_abs;
    }
  }
  if (!std::isfinite(med) || !std::isfinite(half_w)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double s = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    x[i] = std::clamp(x[i], med - half_w, med + half_w);
    s += x[i];
  }
  const double mean = s / static_cast<double>(m);
  if (!std::isfinite(mean)) return std::numeric_limits<double>::quiet_NaN();
  double v = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    const double d = x[i] - mean;
    v = std::fma(d, d, v);
  }
  const double out = v / static_cast<double>(m);
  return (std::isfinite(out) && out >= 0.0) ? out : std::numeric_limits<double>::quiet_NaN();
}

template <typename T>
__global__ void whiten_vec_kernel(const T* in,
                                  const T* m_inv_sqrt,
                                  double geo_damp,
                                  std::size_t P,
                                  T* out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    const double ms = static_cast<double>(m_inv_sqrt[j]);
    const double w = (geo_damp > 0.0) ? (1.0 / (1.0 + geo_damp * ms * ms)) : 1.0;
    out[j] = static_cast<T>(static_cast<double>(in[j]) * ms * w);
  }
}

template <typename T>
__global__ void fd_2pt_self_d2_kernel(const T* lp_p,
                                      const T* lp_m,
                                      const T* lp_0,
                                      double inv_a2,
                                      std::size_t n,
                                      T* f2_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const double v = static_cast<double>(lp_p[i]) + static_cast<double>(lp_m[i]) -
                     2.0 * static_cast<double>(lp_0[i]);
    f2_out[i] = static_cast<T>(inv_a2 * v);
  }
}

template <typename T>
__global__ void fd_centered_j_kernel(const T* lp_p, const T* lp_m, double scale, std::size_t n, T* j_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    j_out[i] = static_cast<T>(scale * (static_cast<double>(lp_p[i]) - static_cast<double>(lp_m[i])));
  }
}

template <typename T>
__global__ void fd_4pt_bilinear_kernel(const T* lp_pp,
                                       const T* lp_pm,
                                       const T* lp_mp,
                                       const T* lp_mm,
                                       double scale,
                                       std::size_t n,
                                       T* f2_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const double v = static_cast<double>(lp_pp[i]) - static_cast<double>(lp_pm[i]) -
                     static_cast<double>(lp_mp[i]) + static_cast<double>(lp_mm[i]);
    f2_out[i] = static_cast<T>(scale * v);
  }
}

template <typename T>
__global__ void center_scale_1d_kernel(const T* x, std::size_t n, double inv_sqrt_n, T* out) {
  __shared__ double smem[8];
  __shared__ double s_mean;
  double s = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) s += static_cast<double>(x[i]);
  const double tot = block_sum_f64(s, smem);
  if (threadIdx.x == 0) s_mean = (n > 0) ? (tot / static_cast<double>(n)) : 0.0;
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    out[i] = static_cast<T>(inv_sqrt_n * (static_cast<double>(x[i]) - s_mean));
  }
}

/// Promote upper triangle of `G_t` (`[B, B]`) into exact symmetric FP64 `G_f64` and `G_chol_f64`.
template <typename T>
__global__ void symmetrize_promote_upper_gram_f64_kernel(const T* G_t,
                                                         double* G_f64,
                                                         double* G_chol_f64,
                                                         std::size_t B,
                                                         double lambda_safe) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * B) return;
  const std::size_t r = idx / B;
  const std::size_t c = idx % B;
  const std::size_t r0 = (r <= c) ? r : c;
  const std::size_t c0 = (r <= c) ? c : r;
  const double sym = static_cast<double>(G_t[r0 * B + c0]);
  G_f64[idx] = sym;
  G_chol_f64[idx] = (r == c) ? (sym + lambda_safe) : sym;
}

/// Zero-`cudaMalloc` FP64 `[r, r]` SPD Cholesky (with `syevd_device<double>` fallback) factorizer.
/// Backed by caller-owned persistent or arena buffers (`attach(...)`).
struct GpuSpdFactorF64 {
  std::size_t r = 0;
  double diag_reg = 1.0e-6;
  bool used_cholesky = false;
  double* d_G_sym = nullptr;
  double* d_factor = nullptr;
  double* d_eigs = nullptr;

  void attach(double* g_sym, double* factor, double* eigs) noexcept {
    d_G_sym = g_sym;
    d_factor = factor;
    d_eigs = eigs;
  }

  template <typename T>
  void factor_cholesky_async(CudaContext& ctx,
                             const T* d_G_t,
                             std::size_t n,
                             double reg,
                             DeviceBuffer<int>& d_info,
                             bool upper_only = true) {
    r = n;
    diag_reg = std::max(reg, 1.0e-30);
    used_cholesky = true;
    if (r == 0) return;
    if (d_info.size() < 2) d_info.resize(2, false, ctx.stream());

    const unsigned int blk = static_cast<unsigned int>((r * r + kBlockThreads - 1) / kBlockThreads);
    if (upper_only) {
      symmetrize_promote_upper_gram_f64_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t, d_G_sym, d_factor, r, diag_reg);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      symmetrize_promote_gram_f64_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t, d_G_sym, d_factor, r, diag_reg);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    DeviceArenaScope scope(ctx.arena());
    const int ri = static_cast<int>(r);
    int lwork = 0;
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
        ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri, d_factor, ri, &lwork));
    double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri,
                                             d_factor, ri, d_work, lwork, d_info.data()));
    const double min_pivot = 0.5 * std::sqrt(diag_reg);
    launch_check_chol_lower_f64(ctx, d_factor, r, min_pivot, d_info.data(), d_info.data() + 1);
  }

  void finish_eigh_fallback(CudaContext& ctx) {
    used_cholesky = false;
    if (r == 0) return;
    blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_sym, r, r, r),
                               d_eigs, DeviceMatrixView<double>(d_factor, r, r, r));
  }

  /// Factorize directly from already-populated symmetric FP64 `d_G_sym` (`[n, n]`).
  void factor_from_sym_f64_async(CudaContext& ctx,
                                 std::size_t n,
                                 double reg,
                                 DeviceBuffer<int>& d_info) {
    r = n;
    diag_reg = std::max(reg, 1.0e-30);
    used_cholesky = true;
    if (r == 0) return;
    if (d_info.size() < 2) d_info.resize(2, false, ctx.stream());
    robust_detail::launch_copy_add_diag_f64(ctx, d_G_sym, d_factor, r, diag_reg);
    DeviceArenaScope scope(ctx.arena());
    const int ri = static_cast<int>(r);
    int lwork = 0;
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
        ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri, d_factor, ri, &lwork));
    double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri,
                                             d_factor, ri, d_work, lwork, d_info.data()));
    const double min_pivot = 0.5 * std::sqrt(diag_reg);
    launch_check_chol_lower_f64(ctx, d_factor, r, min_pivot, d_info.data(), d_info.data() + 1);
  }

  void factor_from_sym_f64(CudaContext& ctx,
                           std::size_t n,
                           double reg,
                           ferminet::opt::SolverType solver,
                           DeviceBuffer<int>& d_info) {
    r = n;
    diag_reg = std::max(reg, 1.0e-30);
    used_cholesky = false;
    if (r == 0) return;
    if (d_info.size() < 2) d_info.resize(2, false, ctx.stream());
    if (solver == ferminet::opt::SolverType::Cholesky) {
      factor_from_sym_f64_async(ctx, n, reg, d_info);
      int h_ok = 0;
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info.data() + 1, sizeof(int),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      if (h_ok == 1) {
        used_cholesky = true;
        return;
      }
    }
    finish_eigh_fallback(ctx);
  }

  template <typename T>
  void factor(CudaContext& ctx,
              const T* d_G_t,
              std::size_t n,
              double reg,
              ferminet::opt::SolverType solver,
              DeviceBuffer<int>& d_info,
              bool upper_only = false) {
    r = n;
    diag_reg = std::max(reg, 1.0e-30);
    used_cholesky = false;
    if (r == 0) return;
    if (d_info.size() < 2) d_info.resize(2, false, ctx.stream());

    if (solver == ferminet::opt::SolverType::Cholesky) {
      factor_cholesky_async(ctx, d_G_t, n, reg, d_info, upper_only);
      int h_ok = 0;
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info.data() + 1, sizeof(int),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      if (h_ok == 1) {
        used_cholesky = true;
        return;
      }
      finish_eigh_fallback(ctx);
      return;
    }

    const unsigned int blk = static_cast<unsigned int>((r * r + kBlockThreads - 1) / kBlockThreads);
    if (upper_only) {
      symmetrize_promote_upper_gram_f64_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t, d_G_sym, d_factor, r, diag_reg);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      symmetrize_promote_gram_f64_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t, d_G_sym, d_factor, r, diag_reg);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    finish_eigh_fallback(ctx);
  }

  template <typename T>
  void solve_vec_f64(CudaContext& ctx,
                     const double* d_rhs_f64,
                     T* d_sol_t,
                     DeviceBuffer<int>& d_info,
                     double* d_sol_f64_opt = nullptr) const {
    if (r == 0) return;
    DeviceArenaScope scope(ctx.arena());
    double* d_b = ctx.arena().alloc<double>(r);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_b, d_rhs_f64, r * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    if (used_cholesky) {
      const int ri = static_cast<int>(r);
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri, 1,
                                               d_factor, ri, d_b, ri, d_info.data()));
    } else {
      double* d_vt_b = ctx.arena().alloc<double>(r);
      double* d_Vs = ctx.arena().alloc<double>(r * r);
      launch_scale_eigvecs_inv_f64(ctx, d_factor, d_eigs, d_Vs, r, 1.0, 0.0, diag_reg);
      blas::gemv<double>(ctx, blas::Transpose::kTrans, r, r, 1.0, d_factor, r, d_b, 0.0, d_vt_b);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, r, r, 1.0, d_Vs, r, d_vt_b, 0.0, d_b);
    }
    if (d_sol_f64_opt != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sol_f64_opt, d_b, r * sizeof(double),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    const unsigned int blk_r = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);
    cast_vec_kernel<double, T><<<blk_r, kBlockThreads, 0, ctx.stream()>>>(d_b, d_sol_t, r);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  template <typename T>
  void solve_vec(CudaContext& ctx,
                 const T* d_rhs_t,
                 T* d_sol_t,
                 DeviceBuffer<int>& d_info,
                 double* d_sol_f64_opt = nullptr) const {
    if (r == 0) return;
    DeviceArenaScope scope(ctx.arena());
    double* d_rhs_f64 = ctx.arena().alloc<double>(r);
    const unsigned int blk_r = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);
    cast_vec_kernel<T, double><<<blk_r, kBlockThreads, 0, ctx.stream()>>>(d_rhs_t, d_rhs_f64, r);
    FERMINET_CUDA_LAUNCH_CHECK();
    solve_vec_f64(ctx, d_rhs_f64, d_sol_t, d_info, d_sol_f64_opt);
  }
};

template <typename T>
bool check_vec_all_finite_gpu(CudaContext& ctx, const T* d_x, std::size_t n, DeviceBuffer<int>& d_info) {
  if (n == 0) return true;
  if (d_info.size() < 2) d_info.resize(2, false, ctx.stream());
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info.data(), 0, sizeof(int), ctx.stream()));
  const unsigned int nb = calc_reduce_blocks(n);
  check_all_finite_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(d_x, n, d_info.data());
  FERMINET_CUDA_LAUNCH_CHECK();
  int h_bad = 0;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_info.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  return h_bad == 0;
}

template <typename KronDesc>
__device__ __forceinline__ std::size_t kron_sub_param_index(const KronDesc& d, std::size_t idx) {
  if (!d.is_qmc) {
    const std::size_t w_sz = d.in_dim * d.out_dim;
    return (idx < w_sz) ? (d.w_off + idx) : (d.b_off + (idx - w_sz));
  }
  const std::size_t k = idx / d.d_g;
  const std::size_t col = idx % d.d_g;
  const std::size_t m = col / d.n_orb;
  const std::size_t orb = col % d.n_orb;
  return d.w_off + ((k * 3 + m) * d.n_atoms + d.atom_j) * d.n_orb + orb;
}

template <typename T, typename KronDesc>
__global__ void center_scale_pack_kron_amg_kernel(ConstDeviceMatrixView<T> O_sub,
                                                  const KronDesc* kron_descs,
                                                  std::size_t sub0,
                                                  std::size_t n_sub,
                                                  std::size_t d_a,
                                                  std::size_t d_g,
                                                  double inv_r,
                                                  T inv_sqrt_r,
                                                  T* V_amg_out) {
  const std::size_t r = O_sub.rows();
  const std::size_t sub_tot = d_a * d_g;
  const std::size_t tot_blk = n_sub * sub_tot;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot_blk || r == 0) return;

  const std::size_t s = (n_sub == 1) ? 0 : (idx / sub_tot);
  const std::size_t rem = (n_sub == 1) ? idx : (idx - s * sub_tot);
  const std::size_t a = rem / d_g;
  const std::size_t g = rem - a * d_g;
  const KronDesc sd = kron_descs[sub0 + s];
  const std::size_t p_idx = kron_sub_param_index(sd, rem);

  const T* col_ptr = O_sub.data() + p_idx;
  const std::size_t ld = O_sub.ld();
  double acc = 0.0;
  if constexpr (std::is_same_v<T, float>) {
    for (std::size_t m0 = 0; m0 < r; m0 += 16) {
      const std::size_t m_end = (m0 + 16 < r) ? (m0 + 16) : r;
      float c = 0.0f;
      for (std::size_t m = m0; m < m_end; ++m) c += col_ptr[m * ld];
      acc += static_cast<double>(c);
    }
  } else {
    for (std::size_t m = 0; m < r; ++m) {
      acc += col_ptr[m * ld];
    }
  }
  const T mu_t = static_cast<T>(acc * inv_r);
  T* dst_base = V_amg_out + s * (r * sub_tot) + a * (r * d_g) + g;
  for (std::size_t m = 0; m < r; ++m) {
    dst_base[m * d_g] = (col_ptr[m * ld] - mu_t) * inv_sqrt_r;
  }
}

template <typename T, typename DiagDesc>
__global__ void centered_diag_sq_from_osub_kernel(ConstDeviceMatrixView<T> O_sub,
                                                  const DiagDesc* diag_descs,
                                                  std::size_t bi_desc,
                                                  double inv_r,
                                                  double inv_sqrt_rm1,
                                                  T* diag_out) {
  const DiagDesc dd = diag_descs[bi_desc];
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = O_sub.rows();
  if (i >= dd.len || r == 0) return;
  const std::size_t p_idx = dd.offset + i;
  const T* col_ptr = O_sub.data() + p_idx;
  const std::size_t ld = O_sub.ld();
  double mean = 0.0;
  for (std::size_t m = 0; m < r; ++m) mean += static_cast<double>(col_ptr[m * ld]);
  mean *= inv_r;
  double sq = 0.0;
  for (std::size_t m = 0; m < r; ++m) {
    const double u = (static_cast<double>(col_ptr[m * ld]) - mean) * inv_sqrt_rm1;
    sq = fma(u, u, sq);
  }
  diag_out[i] = static_cast<T>(sq);
}

template <typename T>
__global__ void spring_write_candidate_kernel(const T* phi_new,
                                              const T* v_wd,
                                              std::size_t P,
                                              double scale_1,
                                              double wd_coeff,
                                              double scale_mult,
                                              double vel_scale,
                                              T* delta_out,
                                              T* phi_next_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double ph = static_cast<double>(phi_new[j]);
  double delta = scale_1 * ph;
  if (v_wd != nullptr && wd_coeff != 0.0) {
    delta -= wd_coeff * static_cast<double>(v_wd[j]);
  }
  delta_out[j] = static_cast<T>(scale_mult * delta);
  if (phi_next_out != nullptr) {
    phi_next_out[j] = static_cast<T>(vel_scale * ph);
  }
}

template <typename T>
__global__ void ekspring_apply_m_inv_vec_kernel(const double* diag_eig,
                                                const double* m_cross,
                                                const T* g_eig,
                                                double id_w,
                                                bool use_pi_damping,
                                                std::size_t P,
                                                T* out_eig) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double mj = fmax(diag_eig[j] + (use_pi_damping ? m_cross[j] : id_w), 1.0e-30);
  out_eig[j] = static_cast<T>(static_cast<double>(g_eig[j]) / mj);
}

template <typename T>
inline void cublas_gemm_batched_rowmajor(CudaContext& ctx,
                                         blas::Transpose trans_a,
                                         blas::Transpose trans_b,
                                         std::size_t M,
                                         std::size_t N,
                                         std::size_t K,
                                         T alpha,
                                         const T* const* d_A_arr,
                                         std::size_t lda,
                                         const T* const* d_B_arr,
                                         std::size_t ldb,
                                         T beta,
                                         T* const* d_C_arr,
                                         std::size_t ldc,
                                         std::size_t batch_count) {
  if (M == 0 || N == 0 || K == 0 || batch_count == 0) return;
  const cublasOperation_t op_a = (trans_a == blas::Transpose::kTrans) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_b = (trans_b == blas::Transpose::kTrans) ? CUBLAS_OP_T : CUBLAS_OP_N;
  if constexpr (std::is_same_v<T, float>) {
    FERMINET_CUBLAS_CHECK(cublasSgemmBatched(
        ctx.cublas(), op_b, op_a, static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
        &alpha, d_B_arr, static_cast<int>(ldb), d_A_arr, static_cast<int>(lda), &beta, d_C_arr,
        static_cast<int>(ldc), static_cast<int>(batch_count)));
  } else {
    ScopedMatmulPrecision dmma(
        ctx, ctx.matmul_precision() == MatmulPrecision::kPedanticFp32
                 ? MatmulPrecision::kDefaultFp32
                 : ctx.matmul_precision());
    FERMINET_CUBLAS_CHECK(cublasDgemmBatched(
        ctx.cublas(), op_b, op_a, static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
        &alpha, d_B_arr, static_cast<int>(ldb), d_A_arr, static_cast<int>(lda), &beta, d_C_arr,
        static_cast<int>(ldc), static_cast<int>(batch_count)));
  }
}

}  // namespace ferminet::cuda::opt
