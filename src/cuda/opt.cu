#include "ferminet/cuda/opt.hpp"
#include "ferminet/core/linalg.hpp"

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
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ferminet::cuda::opt {

namespace {

constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr unsigned int kBlockThreads = 256;
constexpr unsigned int kMaxReduceBlocks = 1024;

__device__ __forceinline__ double warp_sum_f64(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(kFullWarpMask, v, offset);
  }
  return v;
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem_warps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  v = warp_sum_f64(v);
  if (lane == 0) {
    smem_warps[wid] = v;
  }
  __syncthreads();
  double tot = (threadIdx.x < static_cast<unsigned int>(num_warps)) ? smem_warps[threadIdx.x] : 0.0;
  if (wid == 0) {
    tot = warp_sum_f64(tot);
  }
  return tot;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(kFullWarpMask, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_sum_f32(float v, float* smem_warps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  v = warp_sum_f32(v);
  if (lane == 0) {
    smem_warps[wid] = v;
  }
  __syncthreads();
  float tot = (threadIdx.x < static_cast<unsigned int>(num_warps)) ? smem_warps[threadIdx.x] : 0.0f;
  if (wid == 0) {
    tot = warp_sum_f32(tot);
  }
  return tot;
}

inline unsigned int calc_reduce_blocks(std::size_t n) noexcept {
  if (n == 0) return 1;
  const std::size_t b = (n + kBlockThreads - 1) / kBlockThreads;
  return static_cast<unsigned int>(std::min<std::size_t>(b, kMaxReduceBlocks));
}

// -----------------------------------------------------------------------------
// Deterministic 2-Stage FP64 Reduction Kernels (Zero atomicAdd non-determinism!)
// -----------------------------------------------------------------------------

__global__ void reduce_finalize_f64_kernel(const double* partials,
                                           std::size_t num_blocks,
                                           std::size_t num_metrics,
                                           double* out_metrics) {
  __shared__ double smem[8];
  for (std::size_t m = 0; m < num_metrics; ++m) {
    double acc = 0.0;
    for (std::size_t b = threadIdx.x; b < num_blocks; b += blockDim.x) {
      acc += partials[m * num_blocks + b];
    }
    const double sum_m = block_sum_f64(acc, smem);
    if (threadIdx.x == 0) {
      out_metrics[m] = sum_m;
    }
    __syncthreads();
  }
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
  finalize_clip_kernel<Kfac><<<1, kBlockThreads, 0, ctx.stream()>>>(partials, nb, limit, lr, stats);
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
  reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1, d_scalar_buf.data());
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

bool path_excludes_wd_host(const std::string& name) {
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
__global__ void adam_step_partials_kernel(T* params,
                                          const T* grad,
                                          double* mu,
                                          double* nu,
                                          std::size_t n,
                                          const double* clip,
                                          double b1,
                                          double b2,
                                          double inv_bc1,
                                          double inv_bc2,
                                          double eps,
                                          double eps_root,
                                          double lr_t,
                                          double* step_sq_partials) {
  __shared__ double smem[8];
  const double one_m_b1 = 1.0 - b1;
  const double one_m_b2 = 1.0 - b2;
  double local_sq = 0.0;

  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < n;
       j += stride) {
    const double gj = (clip ? *clip : 1.0) * static_cast<double>(grad[j]);
    const double mj = b1 * mu[j] + one_m_b1 * gj;
    const double vj = b2 * nu[j] + one_m_b2 * gj * gj;
    mu[j] = mj;
    nu[j] = vj;

    const double m_hat = mj * inv_bc1;
    const double v_hat = vj * inv_bc2;
    const double pj = static_cast<double>(params[j]);
    const double u_j = m_hat / (std::sqrt(v_hat + eps_root) + eps);
    const double upd = -lr_t * u_j;
    const T p_new = static_cast<T>(pj + upd);
    const double actual_upd = static_cast<double>(p_new) - pj;
    params[j] = p_new;
    local_sq = fma(actual_upd, actual_upd, local_sq);
  }

  const double bsum = block_sum_f64(local_sq, smem);
  if (threadIdx.x == 0) {
    step_sq_partials[blockIdx.x] = bsum;
  }
}

template <typename T>
__global__ void lamb_adam_direction_kernel(const T* grad,
                                           double* mu,
                                           double* nu,
                                           double* u_out,
                                           std::size_t n,
                                           const double* clip,
                                           double b1,
                                           double b2,
                                           double inv_bc1,
                                           double inv_bc2,
                                           double eps) {
  const double one_m_b1 = 1.0 - b1;
  const double one_m_b2 = 1.0 - b2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const double gj = (clip ? *clip : 1.0) * static_cast<double>(grad[idx]);
  const double mj = b1 * mu[idx] + one_m_b1 * gj;
  const double vj = b2 * nu[idx] + one_m_b2 * gj * gj;
  mu[idx] = mj;
  nu[idx] = vj;
  const double m_hat = mj * inv_bc1;
  const double v_hat = vj * inv_bc2;
  u_out[idx] = m_hat / (std::sqrt(v_hat) + eps);
}

template <typename T, typename SpanT>
__global__ void lamb_leaf_trust_ratios_kernel(const T* params,
                                              const double* u,
                                              const SpanT* leaves,
                                              std::size_t num_leaves,
                                              double* leaf_ratios_out) {
  __shared__ double smem[8];
  const std::size_t leaf_id = blockIdx.x;
  if (leaf_id >= num_leaves) return;
  const std::size_t off = leaves[leaf_id].offset;
  const std::size_t len = leaves[leaf_id].length;

  double p_sq = 0.0;
  double u_sq = 0.0;
  for (std::size_t i = threadIdx.x; i < len; i += blockDim.x) {
    const double pv = static_cast<double>(params[off + i]);
    const double uv = u[off + i];
    p_sq = fma(pv, pv, p_sq);
    u_sq = fma(uv, uv, u_sq);
  }
  const double p_tot = block_sum_f64(p_sq, smem);
  __syncthreads();
  const double u_tot = block_sum_f64(u_sq, smem);
  if (threadIdx.x == 0) {
    const double p_norm = std::sqrt(p_tot);
    const double u_norm = std::sqrt(u_tot);
    leaf_ratios_out[leaf_id] = (p_norm == 0.0 || u_norm == 0.0) ? 1.0 : (p_norm / u_norm);
  }
}

template <typename T>
__global__ void lamb_apply_update_partials_kernel(T* params,
                                                  const double* u,
                                                  const int* param_leaf_idx,
                                                  const double* leaf_ratios,
                                                  std::size_t n,
                                                  double lr_t,
                                                  double* step_sq_partials) {
  __shared__ double smem[8];
  double local_sq = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < n;
       j += stride) {
    const int lid = param_leaf_idx[j];
    const double ratio = (lid >= 0) ? leaf_ratios[lid] : 1.0;
    const double pj = static_cast<double>(params[j]);
    const double upd = -lr_t * ratio * u[j];
    const T p_new = static_cast<T>(pj + upd);
    const double actual = static_cast<double>(p_new) - pj;
    params[j] = p_new;
    local_sq = fma(actual, actual, local_sq);
  }
  const double bsum = block_sum_f64(local_sq, smem);
  if (threadIdx.x == 0) {
    step_sq_partials[blockIdx.x] = bsum;
  }
}

// -----------------------------------------------------------------------------
// 2. KFAC Kernels (FP64 WMA, FP64 Pi-Adjusted Damping, FP64 Inverse, Pack/Unpack)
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

/// 1-block FP64 `kfac_jax.utils.pi_adjusted_kronecker_factors(A, G, tilde_gamma)`.
__global__ void pi_adjusted_2d_f64_kernel(const double* A,
                                          std::size_t d_a,
                                          const double* G,
                                          std::size_t d_g,
                                          double tilde_gamma,
                                          double* A_hat,
                                          double* G_hat) {
  __shared__ double smem[8];
  __shared__ double s_scalars[4];  // [n_a, n_g]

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
    const double c_k = std::sqrt(d_safe);
    for (std::size_t idx = threadIdx.x; idx < sz_a; idx += blockDim.x) {
      A_hat[idx] = ((idx / d_a) == (idx % d_a)) ? c_k : 0.0;
    }
    for (std::size_t idx = threadIdx.x; idx < sz_g; idx += blockDim.x) {
      G_hat[idx] = ((idx / d_g) == (idx % d_g)) ? c_k : 0.0;
    }
    return;
  }

  const int num_non_scalars = (d_a > 1 ? 1 : 0) + (d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    if (threadIdx.x == 0) {
      const double c_k = std::sqrt(n_a * n_g + d_safe);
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

  if (d_a == 1) {
    if (threadIdx.x == 0) A_hat[0] = c_k;
  } else {
    const double scale_a = c_k / n_a;
    const double diag_add = c_k * d_hat;
    for (std::size_t idx = threadIdx.x; idx < sz_a; idx += blockDim.x) {
      const std::size_t r = idx / d_a;
      const std::size_t c = idx % d_a;
      double val = 0.5 * (A[r * d_a + c] + A[c * d_a + r]) * scale_a;
      if (r == c) val += diag_add;
      A_hat[idx] = val;
    }
  }

  if (d_g == 1) {
    if (threadIdx.x == 0) G_hat[0] = c_k;
  } else {
    const double scale_g = c_k / n_g;
    const double diag_add = c_k * d_hat;
    for (std::size_t idx = threadIdx.x; idx < sz_g; idx += blockDim.x) {
      const std::size_t r = idx / d_g;
      const std::size_t c = idx % d_g;
      double val = 0.5 * (G[r * d_g + c] + G[c * d_g + r]) * scale_g;
      if (r == c) val += diag_add;
      G_hat[idx] = val;
    }
  }
}

__global__ void set_scaled_identity_f64_kernel(double* M, std::size_t n, double diag_val) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n) return;
  M[idx] = ((idx / n) == (idx % n)) ? diag_val : 0.0;
}

/// Check cuSolver `d_info == 0`, lower-triangle finiteness (`r >= c` in row-major), and `L(i, i) >= min_pivot`.
__global__ void check_chol_lower_f64_kernel(const double* chol_lower,
                                            std::size_t n,
                                            double min_pivot,
                                            const int* d_cusolver_info,
                                            int* d_ok_out) {
  __shared__ int s_bad;
  if (threadIdx.x == 0) {
    s_bad = (*d_cusolver_info != 0) ? 1 : 0;
  }
  __syncthreads();
  if (s_bad != 0) {
    if (threadIdx.x == 0) *d_ok_out = 0;
    return;
  }

  const std::size_t tot = n * n;
  for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const std::size_t r = idx / n;
    const std::size_t c = idx % n;
    if (r >= c) {
      const double v = chol_lower[idx];
      if (!isfinite(v) || (r == c && v < min_pivot)) {
        s_bad = 1;
        break;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *d_ok_out = (s_bad == 0) ? 1 : 0;
  }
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

__global__ void check_chol_lower_f32_single_kernel(const float* chol_lower,
                                                   std::size_t n,
                                                   float min_pivot,
                                                   const int* d_cusolver_info,
                                                   int* d_ok_out) {
  __shared__ int s_bad;
  __shared__ float s_min_d[8];
  __shared__ float s_max_d[8];
  if (threadIdx.x == 0) {
    s_bad = (*d_cusolver_info != 0) ? 1 : 0;
  }
  __syncthreads();
  if (s_bad != 0) {
    if (threadIdx.x == 0) *d_ok_out = 0;
    return;
  }
  float loc_min = 1.0e38f;
  float loc_max = 0.0f;
  const std::size_t tot = n * n;
  for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const std::size_t r = idx / n;
    const std::size_t c = idx % n;
    if (r >= c) {
      const float v = chol_lower[idx];
      if (!isfinite(v) || (r == c && v < min_pivot)) {
        s_bad = 1;
        break;
      }
      if (r == c) {
        loc_min = fminf(loc_min, v);
        loc_max = fmaxf(loc_max, v);
      }
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    loc_min = fminf(loc_min, __shfl_xor_sync(kFullWarpMask, loc_min, offset));
    loc_max = fmaxf(loc_max, __shfl_xor_sync(kFullWarpMask, loc_max, offset));
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0 && wid < 8) {
    s_min_d[wid] = loc_min;
    s_max_d[wid] = loc_max;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = static_cast<int>(blockDim.x >> 5);
    float gmin = s_min_d[0];
    float gmax = s_max_d[0];
    for (int w = 1; w < nw; ++w) {
      gmin = fminf(gmin, s_min_d[w]);
      gmax = fmaxf(gmax, s_max_d[w]);
    }
    if (!(gmin > 0.0f) || gmin < 5.0e-4f * gmax) s_bad = 1;
    *d_ok_out = (s_bad == 0) ? 1 : 0;
  }
}

__global__ void add_f32_to_f64_kernel(const float* delta_f32, double* x_f64, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x_f64[idx] += static_cast<double>(delta_f32[idx]);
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

__global__ void diag_mean_f64_kernel(const double* M, std::size_t n, double* mean_out) {
  __shared__ double smem[8];
  double loc = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    loc += M[i * n + i];
  }
  const double sum = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) {
    *mean_out = (n > 0) ? (sum / static_cast<double>(n)) : 0.0;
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

__global__ void scale_eigvecs_inv_f64_kernel(const double* V,
                                             const double* eigs,
                                             double* V_scaled,
                                             std::size_t n,
                                             double scale_out,
                                             double min_eig_clamp,
                                             double add_damping) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n) return;
  const std::size_t c = idx % n;
  const double clamped = fmax(eigs[c], min_eig_clamp);
  const double inv_e = scale_out / fmax(clamped + add_damping, 1.0e-30);
  V_scaled[idx] = V[idx] * inv_e;
}

template <typename T>
void invert_psd_scaled_fp64_on_gpu(CudaContext& ctx,
                                   const double* d_M_f64,
                                   std::size_t n,
                                   double scale_out,
                                   DeviceBuffer<T>& d_inv_out,
                                   DeviceBuffer<int>& d_info_buf) {
  d_inv_out.resize(n * n, false, ctx.stream());
  if (n == 0) return;
  if (d_info_buf.size() < 2) d_info_buf.resize(2, false, ctx.stream());

  DeviceArenaScope scope(ctx.arena());
  if (n == 1) {
    double h_m = 0.0;
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(&h_m, d_M_f64, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    const T v = static_cast<T>(scale_out / std::max(h_m, 1.0e-30));
    d_inv_out.upload(&v, 1, ctx.stream());
    return;
  }

  double* d_chol = ctx.arena().alloc<double>(n * n);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_chol, d_M_f64, n * n * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));

  const int ni = static_cast<int>(n);
  int lwork = 0;
  FERMINET_CUSOLVER_CHECK(
      cusolverDnDpotrf_bufferSize(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol, ni, &lwork));
  double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
  FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol, ni,
                                           d_work, lwork, d_info_buf.data()));

  check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_chol, n, 1.0e-30, d_info_buf.data(), d_info_buf.data() + 1);
  int h_ok = 0;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_buf.data() + 1, sizeof(int),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  double* d_X = ctx.arena().alloc<double>(n * n);
  const unsigned int blk = static_cast<unsigned int>((n * n + kBlockThreads - 1) / kBlockThreads);
  if (h_ok == 1) {
    set_scaled_identity_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(d_X, n, scale_out);
    const double one = 1.0;
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, ni, ni, &one, d_chol, ni,
                                      d_X, ni));
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, ni, ni, &one, d_chol, ni,
                                      d_X, ni));
    symmetrize_cast_f64_to_T_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(d_X, d_inv_out.data(), n);
    return;
  }

  // Automatic PSD `syevd_device<double>` fallback:
  double* d_V = ctx.arena().alloc<double>(n * n);
  double* d_eigs = ctx.arena().alloc<double>(n);
  double* d_Vs = ctx.arena().alloc<double>(n * n);
  blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_M_f64, n, n, n), d_eigs,
                             DeviceMatrixView<double>(d_V, n, n, n));
  scale_eigvecs_inv_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
      d_V, d_eigs, d_Vs, n, scale_out, 1.0e-30, 0.0);
  blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, n, n, n, 1.0, d_Vs, n,
                     d_V, n, 0.0, d_X, n);
  symmetrize_cast_f64_to_T_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(d_X, d_inv_out.data(), n);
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

__global__ void spring_d_raw_partials_kernel(const double* f_eff,
                                             double* d_raw_out,
                                             std::size_t P,
                                             bool use_rel,
                                             double inv_f_mean,
                                             double eps,
                                             double beta,
                                             double* d_raw_sum_partials) {
  __shared__ double smem[8];
  double loc = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    const double f_rel = use_rel ? (f_eff[j] * inv_f_mean) : 1.0;
    const double dj = std::pow(f_rel + eps, beta);
    d_raw_out[j] = dj;
    loc += dj;
  }
  const double bsum = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) {
    d_raw_sum_partials[blockIdx.x] = bsum;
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

// -----------------------------------------------------------------------------
// Exact Tensor-Core Acceleration Engines:
//   1. ScopedFp64Dmma: enables IEEE-754 FP64 DMMA Tensor Cores on A100/H100 (2x speedup).
//   2. Ozaki-II 15-mod INT8 IMMA (`fixed96` CRT): exact 53-bit FP64 (`~7e-16` rel L2)
//      on non-DMMA GPUs (`sm_75` T4, `sm_86`/`sm_89` L4/RTX) — 4.5x–25x faster than Dgemm.
//   3. Per-row scaled `2x-FP16` Symmetric Gram + L2-chunked `3x-FP16` Kronecker GEMM:
//      exact 22-bit FP32 (`~5e-7` rel L2) on Tensor Core GPUs — 2.5x–10x faster than Sgemm/Ssyrk.
// -----------------------------------------------------------------------------

struct ScopedFp64Dmma {
  CudaContext& ctx_;
  MatmulPrecision prev_;
  bool changed_ = false;
  explicit ScopedFp64Dmma(CudaContext& ctx) : ctx_(ctx), prev_(ctx.matmul_precision()) {
    if (prev_ == MatmulPrecision::kPedanticFp32) {
      ctx_.set_matmul_precision(MatmulPrecision::kDefaultFp32);
      changed_ = true;
    }
  }
  ~ScopedFp64Dmma() {
    if (changed_) ctx_.set_matmul_precision(prev_);
  }
  ScopedFp64Dmma(const ScopedFp64Dmma&) = delete;
  ScopedFp64Dmma& operator=(const ScopedFp64Dmma&) = delete;
};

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

constexpr int kOzakiS = 15;
constexpr int kOzakiBits = 57;
constexpr int kTcNonFiniteExp = 0x40000000;
constexpr int kOzakiMods[kOzakiS] = {256, 255, 253, 251, 247, 241, 239, 233,
                                     229, 227, 223, 217, 211, 199, 197};

__constant__ int c_oz_qinv[kOzakiS];
__constant__ std::uint64_t c_oz_inv_hi64[kOzakiS];
__constant__ std::uint32_t c_oz_inv_lo32[kOzakiS];
__constant__ double c_oz_M_hi;
__constant__ double c_oz_M_lo;

inline int oz_ext_gcd(int a, int b, int& x, int& y) {
  if (b == 0) {
    x = 1;
    y = 0;
    return a;
  }
  int x1 = 0, y1 = 0;
  const int g = oz_ext_gcd(b, a % b, x1, y1);
  x = y1;
  y = x1 - (a / b) * y1;
  return g;
}

inline int oz_mod_inv(int a, int m) {
  int x = 0, y = 0;
  oz_ext_gcd((a % m + m) % m, m, x, y);
  return (x % m + m) % m;
}

inline void ensure_ozaki_constants(CudaContext& ctx) {
  static std::mutex mu;
  static bool initialized[32] = {};
  const int dev = ctx.device_id();
  if (dev >= 0 && dev < 32 && initialized[dev]) return;
  std::lock_guard<std::mutex> lock(mu);
  if (dev >= 0 && dev < 32 && initialized[dev]) return;
  ctx.bind_device();

  int h_qinv[kOzakiS];
  std::uint64_t h_hi[kOzakiS];
  std::uint32_t h_lo[kOzakiS];
  double M_hi = 1.0, M_lo = 0.0;
  for (int s = 0; s < kOzakiS; ++s) {
    const double m = static_cast<double>(kOzakiMods[s]);
    const double p = M_hi * m;
    const double e = std::fma(M_hi, m, -p);
    const double lo = e + M_lo * m;
    const double s1 = p + lo;
    M_lo = (p - s1) + lo;
    M_hi = s1;

    long long prod = 1;
    for (int t = 0; t < kOzakiS; ++t) {
      if (t != s) prod = (prod * (kOzakiMods[t] % kOzakiMods[s])) % kOzakiMods[s];
    }
    h_qinv[s] = oz_mod_inv(static_cast<int>(prod), kOzakiMods[s]);

    const unsigned __int128 num = (static_cast<unsigned __int128>(1)) << 96;
    const unsigned __int128 q = num / static_cast<unsigned>(kOzakiMods[s]);
    h_hi[s] = static_cast<std::uint64_t>(q >> 32);
    h_lo[s] = static_cast<std::uint32_t>(q & 0xffffffffULL);
  }
  FERMINET_CUDA_CHECK(cudaMemcpyToSymbol(c_oz_qinv, h_qinv, sizeof(h_qinv)));
  FERMINET_CUDA_CHECK(cudaMemcpyToSymbol(c_oz_inv_hi64, h_hi, sizeof(h_hi)));
  FERMINET_CUDA_CHECK(cudaMemcpyToSymbol(c_oz_inv_lo32, h_lo, sizeof(h_lo)));
  FERMINET_CUDA_CHECK(cudaMemcpyToSymbol(c_oz_M_hi, &M_hi, sizeof(double)));
  FERMINET_CUDA_CHECK(cudaMemcpyToSymbol(c_oz_M_lo, &M_lo, sizeof(double)));
  if (dev >= 0 && dev < 32) initialized[dev] = true;
}

template <int M_VAL>
__device__ __forceinline__ std::int8_t oz_mod_center_64(std::int64_t q) {
  if constexpr (M_VAL == 256) {
    return static_cast<std::int8_t>(q & 255);
  } else {
    const std::int32_t q_lo = static_cast<std::int32_t>(q & ((1LL << 30) - 1));
    const std::int32_t q_hi = static_cast<std::int32_t>(q >> 30);
    constexpr std::int32_t P30 = static_cast<std::int32_t>((1LL << 30) % M_VAL);
    std::int32_t r = ((q_hi % M_VAL) * P30 + (q_lo % M_VAL)) % M_VAL;
    constexpr std::int32_t HALF = M_VAL >> 1;
    if (r > HALF) r -= M_VAL;
    else if (r < -HALF) r += M_VAL;
    return static_cast<std::int8_t>(r);
  }
}

__device__ __forceinline__ void oz_write_15_slices(std::int64_t q,
                                                   std::size_t off,
                                                   std::size_t slice_stride,
                                                   std::int8_t* X_q) {
  X_q[ 0 * slice_stride + off] = oz_mod_center_64<256>(q);
  X_q[ 1 * slice_stride + off] = oz_mod_center_64<255>(q);
  X_q[ 2 * slice_stride + off] = oz_mod_center_64<253>(q);
  X_q[ 3 * slice_stride + off] = oz_mod_center_64<251>(q);
  X_q[ 4 * slice_stride + off] = oz_mod_center_64<247>(q);
  X_q[ 5 * slice_stride + off] = oz_mod_center_64<241>(q);
  X_q[ 6 * slice_stride + off] = oz_mod_center_64<239>(q);
  X_q[ 7 * slice_stride + off] = oz_mod_center_64<233>(q);
  X_q[ 8 * slice_stride + off] = oz_mod_center_64<229>(q);
  X_q[ 9 * slice_stride + off] = oz_mod_center_64<227>(q);
  X_q[10 * slice_stride + off] = oz_mod_center_64<223>(q);
  X_q[11 * slice_stride + off] = oz_mod_center_64<217>(q);
  X_q[12 * slice_stride + off] = oz_mod_center_64<211>(q);
  X_q[13 * slice_stride + off] = oz_mod_center_64<199>(q);
  X_q[14 * slice_stride + off] = oz_mod_center_64<197>(q);
}

__global__ void ozaki_quantize_rows_f64_kernel(const double* __restrict__ X,
                                               std::size_t rows,
                                               std::size_t K,
                                               std::size_t ldx,
                                               std::size_t rows_p,
                                               std::size_t K_p,
                                               std::int8_t* __restrict__ X_q,
                                               int* __restrict__ s_row) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= rows_p) return;
  const std::size_t slice_stride = rows_p * K_p;
  const std::size_t row_off = i * K_p;
  if (i >= rows) {
    for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
      for (int s = 0; s < kOzakiS; ++s) X_q[static_cast<std::size_t>(s) * slice_stride + row_off + k] = 0;
    }
    return;
  }

  const double* row = X + i * ldx;
  double sum2 = 0.0;
  for (std::size_t k = threadIdx.x; k < K; k += blockDim.x) {
    const double v = row[k];
    sum2 = fma(v, v, sum2);
  }
  __shared__ double smem[8];
  __shared__ int s_sh;
  const double tot = block_sum_f64(sum2, smem);
  if (threadIdx.x == 0) {
    const double nrm = sqrt(tot);
    int sh = 0;
    if (!isfinite(tot) || !isfinite(nrm)) {
      sh = kTcNonFiniteExp;
    } else if (nrm > 1.0e-250) {
      sh = kOzakiBits - (ilogb(nrm) + 1);
    }
    s_sh = sh;
    s_row[i] = sh;
  }
  __syncthreads();
  const int sh = s_sh;
  const bool valid_row = (sh != kTcNonFiniteExp);
  for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
    const std::int64_t q = (valid_row && k < K) ? llrint(ldexp(row[k], sh)) : 0LL;
    oz_write_15_slices(q, row_off + k, slice_stride, X_q);
  }
}

__global__ void ozaki_quantize_cols_f64_kernel(const double* __restrict__ X,
                                               std::size_t K,
                                               std::size_t cols,
                                               std::size_t ldx,
                                               std::size_t K_p,
                                               std::size_t cols_p,
                                               std::int8_t* __restrict__ X_q,
                                               int* __restrict__ s_col) {
  __shared__ double s_partial[8][33];
  __shared__ int s_sh[32];
  __shared__ double s_tile[32][33];

  const std::size_t j0 = static_cast<std::size_t>(blockIdx.x) * 32u;
  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const std::size_t j_col = j0 + tx;

  double sum2 = 0.0;
  if (j_col < cols) {
    for (std::size_t k = ty; k < K; k += 8u) {
      const double v = X[k * ldx + j_col];
      sum2 = fma(v, v, sum2);
    }
  }
  s_partial[ty][tx] = sum2;
  __syncthreads();
  if (ty == 0u) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_partial[w][tx];
    const double nrm = sqrt(tot);
    int sh = 0;
    if (!isfinite(tot) || !isfinite(nrm)) {
      sh = kTcNonFiniteExp;
    } else if (nrm > 1.0e-250) {
      sh = kOzakiBits - (ilogb(nrm) + 1);
    }
    s_sh[tx] = sh;
    if (j_col < cols) s_col[j_col] = sh;
  }
  __syncthreads();

  const std::size_t slice_stride = cols_p * K_p;
  for (std::size_t k0 = 0; k0 < K_p; k0 += 32u) {
#pragma unroll
    for (unsigned int y = 0; y < 32u; y += 8u) {
      const std::size_t k = k0 + ty + y;
      s_tile[ty + y][tx] = (k < K && j_col < cols) ? X[k * ldx + j_col] : 0.0;
    }
    __syncthreads();
    const std::size_t k_out = k0 + tx;
    if (k_out < K_p) {
#pragma unroll
      for (unsigned int y = 0; y < 32u; y += 8u) {
        const std::size_t j_out = j0 + ty + y;
        if (j_out < cols_p) {
          const int sh_j = s_sh[ty + y];
          const std::int64_t q = (j_out < cols && k_out < K && sh_j != kTcNonFiniteExp)
                                     ? llrint(ldexp(s_tile[tx][ty + y], sh_j))
                                     : 0LL;
          oz_write_15_slices(q, j_out * K_p + k_out, slice_stride, X_q);
        }
      }
    }
    __syncthreads();
  }
}

template <int S_IDX, int M_VAL>
__device__ __forceinline__ void oz_crt_acc_term(std::int32_t c_s,
                                                std::uint64_t& acc_hi,
                                                std::uint32_t& acc_lo) {
  std::uint32_t u;
  if constexpr (M_VAL == 256) {
    u = (static_cast<std::uint32_t>(c_s) * static_cast<std::uint32_t>(c_oz_qinv[S_IDX])) & 255u;
  } else {
    std::int32_t r = c_s % M_VAL;
    if (r < 0) r += M_VAL;
    u = static_cast<std::uint32_t>((r * c_oz_qinv[S_IDX]) % M_VAL);
  }
  const std::uint64_t p_lo = static_cast<std::uint64_t>(u) * static_cast<std::uint64_t>(c_oz_inv_lo32[S_IDX]);
  const std::uint32_t new_lo = acc_lo + static_cast<std::uint32_t>(p_lo);
  const std::uint64_t carry = static_cast<std::uint64_t>(new_lo < acc_lo) + (p_lo >> 32);
  acc_lo = new_lo;
  acc_hi += static_cast<std::uint64_t>(u) * c_oz_inv_hi64[S_IDX] + carry;
}

__device__ __forceinline__ void oz_two_sum(double a, double b, double& s, double& e) {
  s = a + b;
  const double bb = s - a;
  e = (a - (s - bb)) + (b - bb);
}

__global__ void ozaki_crt_fixed96_f64_kernel(const std::int32_t* __restrict__ C_q,
                                             std::size_t M,
                                             std::size_t N,
                                             std::size_t M_p,
                                             std::size_t N_p,
                                             const int* __restrict__ s_A,
                                             const int* __restrict__ s_B,
                                             double beta,
                                             double* __restrict__ C_out,
                                             std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = M * N;
  if (idx >= total) return;
  const std::size_t i = idx / N;
  const std::size_t j = idx - i * N;
  const int sa = s_A[i];
  const int sb = s_B[j];
  if (sa == kTcNonFiniteExp || sb == kTcNonFiniteExp) {
    C_out[i * ldc + j] = nan("");
    return;
  }
  const std::size_t slice_stride = M_p * N_p;
  const std::size_t pos = i * N_p + j;

  std::uint64_t acc_hi = 0;
  std::uint32_t acc_lo = 0;
  oz_crt_acc_term< 0, 256>(C_q[ 0 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 1, 255>(C_q[ 1 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 2, 253>(C_q[ 2 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 3, 251>(C_q[ 3 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 4, 247>(C_q[ 4 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 5, 241>(C_q[ 5 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 6, 239>(C_q[ 6 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 7, 233>(C_q[ 7 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 8, 229>(C_q[ 8 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term< 9, 227>(C_q[ 9 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<10, 223>(C_q[10 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<11, 217>(C_q[11 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<12, 211>(C_q[12 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<13, 199>(C_q[13 * slice_stride + pos], acc_hi, acc_lo);
  oz_crt_acc_term<14, 197>(C_q[14 * slice_stride + pos], acc_hi, acc_lo);

  const std::int64_t shi = static_cast<std::int64_t>(acc_hi);
  const double hi_part = static_cast<double>(shi >> 32) * 2.3283064365386962890625e-10;
  const double mid_u =
      static_cast<double>(static_cast<std::uint32_t>(shi & 0xffffffffULL)) * 5.4210108624275221700372640043497e-20;
  const double lo_u = static_cast<double>(acc_lo) * 1.2621774483536188886587657044525e-29;
  double t_hi, t_lo, frac_hi, frac_lo;
  oz_two_sum(hi_part, mid_u, t_hi, t_lo);
  oz_two_sum(t_hi, t_lo + lo_u, frac_hi, frac_lo);

  const double p_hi = frac_hi * c_oz_M_hi;
  const double p_lo = fma(frac_hi, c_oz_M_hi, -p_hi) + frac_hi * c_oz_M_lo + frac_lo * c_oz_M_hi;
  const double val = ldexp(p_hi + p_lo, -(sa + sb));
  double& dst = C_out[i * ldc + j];
  dst = (beta == 0.0) ? val : fma(beta, dst, val);
}

inline void ozaki_fp64_gram_aat(CudaContext& ctx,
                                const double* d_A,
                                std::size_t N,
                                std::size_t K,
                                std::size_t lda,
                                double beta,
                                double* d_C,
                                std::size_t ldc) {
  ensure_ozaki_constants(ctx);
  const std::size_t N_p = ((N + 15u) / 16u) * 16u;
  // Bound INT32 accumulator (K_chunk <= 65536) and INT8 scratch (<= 64 MiB):
  const std::size_t max_k_mem =
      std::max<std::size_t>(256u, ((64ULL << 20) / (static_cast<std::size_t>(kOzakiS) * N_p)) & ~15ULL);
  const std::size_t K_chunk = std::min<std::size_t>(65536u, max_k_mem);
  const std::int32_t ialpha = 1, ibeta = 0;

  for (std::size_t k0 = 0; k0 < K; k0 += K_chunk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t kc = std::min(K_chunk, K - k0);
    const std::size_t kc_p = ((kc + 15u) / 16u) * 16u;
    auto* d_Aq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(kOzakiS) * N_p * kc_p);
    auto* d_Gq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(kOzakiS) * N_p * N_p);
    int* d_sA = ctx.arena().alloc<int>(N);

    ozaki_quantize_rows_f64_kernel<<<static_cast<unsigned int>(N_p), kBlockThreads, 0, ctx.stream()>>>(
        d_A + k0, N, kc, lda, N_p, kc_p, d_Aq, d_sA);
    FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N_p), static_cast<int>(N_p),
        static_cast<int>(kc_p), &ialpha, d_Aq, CUDA_R_8I, static_cast<int>(kc_p),
        static_cast<long long>(N_p * kc_p), d_Aq, CUDA_R_8I, static_cast<int>(kc_p),
        static_cast<long long>(N_p * kc_p), &ibeta, d_Gq, CUDA_R_32I, static_cast<int>(N_p),
        static_cast<long long>(N_p * N_p), kOzakiS, CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const unsigned int nb = static_cast<unsigned int>((N * N + kBlockThreads - 1) / kBlockThreads);
    const double cur_beta = (k0 == 0) ? beta : 1.0;
    ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_Gq, N, N, N_p, N_p, d_sA, d_sA, cur_beta, d_C, ldc);
  }
}

inline void ozaki_fp64_kron_pair(CudaContext& ctx,
                                 std::size_t d_a,
                                 std::size_t d_g,
                                 std::size_t M,
                                 const double* d_Q_A,
                                 const double* d_Q_G,
                                 double* d_V_amg,
                                 double* d_tmp_amg) {
  ensure_ozaki_constants(ctx);
  const std::size_t da_p = ((d_a + 15u) / 16u) * 16u;
  const std::size_t dg_p = ((d_g + 15u) / 16u) * 16u;
  const std::int32_t ialpha = 1, ibeta = 0;

  // Step 1: d_tmp_amg[d_a, M*d_g] = Q_A^T[d_a, d_a] * d_V_amg[d_a, M*d_g]
  {
    DeviceArenaScope qa_scope(ctx.arena());
    auto* d_QAq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(kOzakiS) * da_p * da_p);
    int* d_sQA = ctx.arena().alloc<int>(d_a);
    ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((da_p + 31u) / 32u), dim3(32, 8), 0,
                                     ctx.stream()>>>(d_Q_A, d_a, d_a, d_a, da_p, da_p, d_QAq, d_sQA);

    const std::size_t N_tot = M * d_g;
    // Keep C_q <= ~32 MiB on large-L2 GPUs (L4 48 MB) and <= ~64 MiB VRAM on all GPUs:
    const std::size_t target_cq = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
    const std::size_t N_chunk = std::max<std::size_t>(
        256u, std::min<std::size_t>(N_tot, (target_cq / (static_cast<std::size_t>(kOzakiS) * da_p * 4u)) & ~15ULL));
    for (std::size_t j0 = 0; j0 < N_tot; j0 += N_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t nc = std::min(N_chunk, N_tot - j0);
      const std::size_t nc_p = ((nc + 15u) / 16u) * 16u;
      auto* d_Bq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(kOzakiS) * nc_p * da_p);
      auto* d_Cq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(kOzakiS) * da_p * nc_p);
      int* d_sB = ctx.arena().alloc<int>(nc);
      ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((nc_p + 31u) / 32u), dim3(32, 8), 0,
                                       ctx.stream()>>>(
          d_V_amg + j0, d_a, nc, N_tot, da_p, nc_p, d_Bq, d_sB);
      FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nc_p), static_cast<int>(da_p),
          static_cast<int>(da_p), &ialpha, d_Bq, CUDA_R_8I, static_cast<int>(da_p),
          static_cast<long long>(nc_p * da_p), d_QAq, CUDA_R_8I, static_cast<int>(da_p),
          static_cast<long long>(da_p * da_p), &ibeta, d_Cq, CUDA_R_32I, static_cast<int>(nc_p),
          static_cast<long long>(da_p * nc_p), kOzakiS, CUBLAS_COMPUTE_32I,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int nb = static_cast<unsigned int>((d_a * nc + kBlockThreads - 1) / kBlockThreads);
      ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_Cq, d_a, nc, da_p, nc_p, d_sQA, d_sB, 0.0, d_tmp_amg + j0, N_tot);
    }
  }

  // Step 2: d_V_amg[d_a*M, d_g] = d_tmp_amg[d_a*M, d_g] * Q_G[d_g, d_g]
  {
    DeviceArenaScope qg_scope(ctx.arena());
    auto* d_QGq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(kOzakiS) * dg_p * dg_p);
    int* d_sQG = ctx.arena().alloc<int>(d_g);
    ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((dg_p + 31u) / 32u), dim3(32, 8), 0,
                                     ctx.stream()>>>(d_Q_G, d_g, d_g, d_g, dg_p, dg_p, d_QGq, d_sQG);

    const std::size_t M_tot = d_a * M;
    const std::size_t target_cq = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
    const std::size_t M_chunk = std::max<std::size_t>(
        256u, std::min<std::size_t>(M_tot, (target_cq / (static_cast<std::size_t>(kOzakiS) * dg_p * 4u)) & ~15ULL));
    for (std::size_t m0 = 0; m0 < M_tot; m0 += M_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t mc = std::min(M_chunk, M_tot - m0);
      const std::size_t mc_p = ((mc + 15u) / 16u) * 16u;
      auto* d_Aq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(kOzakiS) * mc_p * dg_p);
      auto* d_Cq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(kOzakiS) * mc_p * dg_p);
      int* d_sA = ctx.arena().alloc<int>(mc);
      ozaki_quantize_rows_f64_kernel<<<static_cast<unsigned int>(mc_p), kBlockThreads, 0, ctx.stream()>>>(
          d_tmp_amg + m0 * d_g, mc, d_g, d_g, mc_p, dg_p, d_Aq, d_sA);
      FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(dg_p), static_cast<int>(mc_p),
          static_cast<int>(dg_p), &ialpha, d_QGq, CUDA_R_8I, static_cast<int>(dg_p),
          static_cast<long long>(dg_p * dg_p), d_Aq, CUDA_R_8I, static_cast<int>(dg_p),
          static_cast<long long>(mc_p * dg_p), &ibeta, d_Cq, CUDA_R_32I, static_cast<int>(dg_p),
          static_cast<long long>(mc_p * dg_p), kOzakiS, CUBLAS_COMPUTE_32I,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int nb = static_cast<unsigned int>((mc * d_g + kBlockThreads - 1) / kBlockThreads);
      ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_Cq, mc, d_g, mc_p, dg_p, d_sA, d_sQG, 0.0, d_V_amg + m0 * d_g, d_g);
    }
  }
}

inline void ozaki_fp64_right_mul_q(CudaContext& ctx,
                                   std::size_t M_tot,
                                   std::size_t d_g,
                                   const double* d_tmp,
                                   const double* d_Q_G,
                                   double* d_out) {
  ensure_ozaki_constants(ctx);
  const std::size_t dg_p = ((d_g + 15u) / 16u) * 16u;
  const std::int32_t ialpha = 1, ibeta = 0;
  DeviceArenaScope qg_scope(ctx.arena());
  auto* d_QGq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(kOzakiS) * dg_p * dg_p);
  int* d_sQG = ctx.arena().alloc<int>(d_g);
  ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((dg_p + 31u) / 32u), dim3(32, 8), 0,
                                   ctx.stream()>>>(d_Q_G, d_g, d_g, d_g, dg_p, dg_p, d_QGq, d_sQG);
  const std::size_t target_cq = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
  const std::size_t M_chunk = std::max<std::size_t>(
      256u, std::min<std::size_t>(M_tot, (target_cq / (static_cast<std::size_t>(kOzakiS) * dg_p * 4u)) & ~15ULL));
  for (std::size_t m0 = 0; m0 < M_tot; m0 += M_chunk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t mc = std::min(M_chunk, M_tot - m0);
    const std::size_t mc_p = ((mc + 15u) / 16u) * 16u;
    auto* d_Aq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(kOzakiS) * mc_p * dg_p);
    auto* d_Cq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(kOzakiS) * mc_p * dg_p);
    int* d_sA = ctx.arena().alloc<int>(mc);
    ozaki_quantize_rows_f64_kernel<<<static_cast<unsigned int>(mc_p), kBlockThreads, 0, ctx.stream()>>>(
        d_tmp + m0 * d_g, mc, d_g, d_g, mc_p, dg_p, d_Aq, d_sA);
    FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(dg_p), static_cast<int>(mc_p),
        static_cast<int>(dg_p), &ialpha, d_QGq, CUDA_R_8I, static_cast<int>(dg_p),
        static_cast<long long>(dg_p * dg_p), d_Aq, CUDA_R_8I, static_cast<int>(dg_p),
        static_cast<long long>(mc_p * dg_p), &ibeta, d_Cq, CUDA_R_32I, static_cast<int>(dg_p),
        static_cast<long long>(mc_p * dg_p), kOzakiS, CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const unsigned int nb = static_cast<unsigned int>((mc * d_g + kBlockThreads - 1) / kBlockThreads);
    ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_Cq, mc, d_g, mc_p, dg_p, d_sA, d_sQG, 0.0, d_out + m0 * d_g, d_g);
  }
}

// --- FP32 2x-FP16 Symmetric Gram & 3x-FP16 Kronecker TC Helpers (zero host sync!) ---

__global__ void split_rows_fp16x2_f32_kernel(const float* __restrict__ A,
                                             std::size_t N,
                                             std::size_t K,
                                             std::size_t lda,
                                             std::size_t N_p,
                                             std::size_t K_p,
                                             __half* __restrict__ A_hi,
                                             __half* __restrict__ A_lo,
                                             int* __restrict__ e_row) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= N_p) return;
  const std::size_t dst_off = i * K_p;
  if (i >= N) {
    for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
      A_hi[dst_off + k] = __float2half_rn(0.0f);
      A_lo[dst_off + k] = __float2half_rn(0.0f);
    }
    return;
  }

  const float* row = A + i * lda;
  float mx = 0.0f;
  int bad = 0;
  for (std::size_t k = threadIdx.x; k < K; k += blockDim.x) {
    const float rv = row[k];
    if (!isfinite(rv)) bad = 1;
    mx = fmaxf(mx, fabsf(rv));
  }
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFullWarpMask, mx, off));
  const int warp_bad = __any_sync(kFullWarpMask, bad);
  __shared__ float smem[8];
  __shared__ int s_bad[8];
  __shared__ int s_e;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem[wid] = mx;
    s_bad[wid] = warp_bad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = 0.0f;
    int gbad = 0;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; ++w) {
      gmx = fmaxf(gmx, smem[w]);
      gbad |= s_bad[w];
    }
    int e = 0;
    if (gbad || !isfinite(gmx)) {
      e = kTcNonFiniteExp;
    } else if (gmx > 1.0e-30f) {
      e = ilogbf(gmx) - 2;  // |row[k] * 2^-e| <= 8.0 -> FP16 sweet spot!
    }
    s_e = e;
    e_row[i] = e;
  }
  __syncthreads();
  const bool valid_row = (s_e != kTcNonFiniteExp);
  const float inv_s = valid_row ? ldexpf(1.0f, -s_e) : 0.0f;
  for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
    const float v = (valid_row && k < K) ? (row[k] * inv_s) : 0.0f;
    const __half h = __float2half_rn(v);
    A_hi[dst_off + k] = h;
    A_lo[dst_off + k] = __float2half_rn((v - __half2float(h)) * 2048.0f);
  }
}

__global__ void sym_combine_fp16x2_gram_kernel(const float* __restrict__ G_hh,
                                               const float* __restrict__ G_hl,
                                               const int* __restrict__ e_row,
                                               std::size_t N,
                                               std::size_t N_p,
                                               float beta,
                                               float* __restrict__ C,
                                               std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * N) return;
  const std::size_t i = idx / N;
  const std::size_t j = idx - i * N;
  const int ei = e_row[i];
  const int ej = e_row[j];
  if (ei == kTcNonFiniteExp || ej == kTcNonFiniteExp) {
    C[i * ldc + j] = nanf("");
    return;
  }
  const float hh = G_hh[i * N_p + j];
  const float hl = G_hl[i * N_p + j] + G_hl[j * N_p + i];
  const float val = ldexpf(fmaf(1.0f / 2048.0f, hl, hh), ei + ej);
  float& dst = C[i * ldc + j];
  dst = (beta == 0.0f) ? val : fmaf(beta, dst, val);
}

inline void fp16x2_gram_aat_f32(CudaContext& ctx,
                                const float* d_A,
                                std::size_t N,
                                std::size_t K,
                                std::size_t lda,
                                float beta,
                                float* d_C,
                                std::size_t ldc) {
  const std::size_t N_p = ((N + 7u) / 8u) * 8u;
  // Bound FP16 scratch (d_Ah + d_Al = 4 * N_p * K_chunk bytes <= 32 MiB):
  const std::size_t K_chunk = std::max<std::size_t>(
      256u, std::min<std::size_t>(65536u, ((32ULL << 20) / (4u * N_p)) & ~7ULL));
  const float one = 1.0f, zero = 0.0f;

  for (std::size_t k0 = 0; k0 < K; k0 += K_chunk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t kc = std::min(K_chunk, K - k0);
    const std::size_t kc_p = ((kc + 7u) / 8u) * 8u;
    auto* d_Ah = ctx.arena().alloc<__half>(N_p * kc_p);
    auto* d_Al = ctx.arena().alloc<__half>(N_p * kc_p);
    float* d_Ghh = ctx.arena().alloc<float>(N_p * N_p);
    float* d_Ghl = ctx.arena().alloc<float>(N_p * N_p);
    int* d_erow = ctx.arena().alloc<int>(N);

    split_rows_fp16x2_f32_kernel<<<static_cast<unsigned int>(N_p), kBlockThreads, 0, ctx.stream()>>>(
        d_A + k0, N, kc, lda, N_p, kc_p, d_Ah, d_Al, d_erow);
    FERMINET_CUBLAS_CHECK(cublasGemmEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N_p), static_cast<int>(N_p),
        static_cast<int>(kc_p), &one, d_Ah, CUDA_R_16F, static_cast<int>(kc_p), d_Ah, CUDA_R_16F,
        static_cast<int>(kc_p), &zero, d_Ghh, CUDA_R_32F, static_cast<int>(N_p), CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    FERMINET_CUBLAS_CHECK(cublasGemmEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N_p), static_cast<int>(N_p),
        static_cast<int>(kc_p), &one, d_Ah, CUDA_R_16F, static_cast<int>(kc_p), d_Al, CUDA_R_16F,
        static_cast<int>(kc_p), &zero, d_Ghl, CUDA_R_32F, static_cast<int>(N_p), CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const unsigned int nb = static_cast<unsigned int>((N * N + kBlockThreads - 1) / kBlockThreads);
    const float cur_beta = (k0 == 0) ? beta : 1.0f;
    sym_combine_fp16x2_gram_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_Ghh, d_Ghl, d_erow, N, N_p, cur_beta, d_C, ldc);
  }
}

__global__ void max_abs_partials_f32_kernel(const float* __restrict__ X,
                                            std::size_t n,
                                            float* __restrict__ partials) {
  float mx = 0.0f;
  int bad = 0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const float xv = X[i];
    if (!isfinite(xv)) bad = 1;
    mx = fmaxf(mx, fabsf(xv));
  }
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFullWarpMask, mx, off));
  const int wbad = __any_sync(kFullWarpMask, bad);
  __shared__ float smem[8];
  __shared__ int sbad[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem[wid] = mx;
    sbad[wid] = wbad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = 0.0f;
    int gbad = 0;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; ++w) {
      gmx = fmaxf(gmx, smem[w]);
      gbad |= sbad[w];
    }
    partials[blockIdx.x] = gbad ? nanf("") : gmx;
  }
}

__global__ void finalize_exp_from_maxabs_f32_kernel(const float* __restrict__ partials,
                                                    std::size_t n_blocks,
                                                    int* __restrict__ e_out) {
  float mx = 0.0f;
  int bad = 0;
  for (std::size_t i = threadIdx.x; i < n_blocks; i += blockDim.x) {
    const float pv = partials[i];
    if (!isfinite(pv)) bad = 1;
    mx = fmaxf(mx, pv);
  }
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFullWarpMask, mx, off));
  const int wbad = __any_sync(kFullWarpMask, bad);
  __shared__ float smem[8];
  __shared__ int sbad[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem[wid] = mx;
    sbad[wid] = wbad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = 0.0f;
    int gbad = 0;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; ++w) {
      gmx = fmaxf(gmx, smem[w]);
      gbad |= sbad[w];
    }
    int e = 0;
    if (gbad || !isfinite(gmx)) e = kTcNonFiniteExp;
    else if (gmx > 1.0e-30f) e = ilogbf(gmx) - 2;
    *e_out = e;
  }
}

__global__ void split_pad_mat_fp16x2_f32_kernel(const float* __restrict__ X,
                                                std::size_t rows,
                                                std::size_t cols,
                                                std::size_t ldx,
                                                std::size_t rows_p,
                                                std::size_t cols_p,
                                                const int* __restrict__ e_ptr,
                                                __half* __restrict__ X_hi,
                                                __half* __restrict__ X_lo) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = rows_p * cols_p;
  if (idx >= tot) return;
  const std::size_t r = idx / cols_p;
  const std::size_t c = idx - r * cols_p;
  const int e = (e_ptr != nullptr) ? (*e_ptr) : 0;
  const bool ok = (e != kTcNonFiniteExp);
  const float inv_s = ok ? ldexpf(1.0f, -e) : 0.0f;
  const float v = (ok && r < rows && c < cols) ? (X[r * ldx + c] * inv_s) : 0.0f;
  const __half h = __float2half_rn(v);
  X_hi[idx] = h;
  X_lo[idx] = __float2half_rn((v - __half2float(h)) * 2048.0f);
}

__global__ void unpad_rescale_mat_f32_kernel(const float* __restrict__ C_pad,
                                             std::size_t rows,
                                             std::size_t cols,
                                             std::size_t cols_p,
                                             const int* __restrict__ e_ptr,
                                             float* __restrict__ C_out,
                                             std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx - r * cols;
  const int e = (e_ptr != nullptr) ? (*e_ptr) : 0;
  if (e == kTcNonFiniteExp) {
    C_out[r * ldc + c] = nanf("");
    return;
  }
  const float s = ldexpf(1.0f, e);
  C_out[r * ldc + c] = C_pad[r * cols_p + c] * s;
}

inline void fp16x3_kron_pair_f32(CudaContext& ctx,
                                 std::size_t d_a,
                                 std::size_t d_g,
                                 std::size_t M,
                                 const float* d_Q_A,
                                 const float* d_Q_G,
                                 float* d_V_amg,
                                 float* d_tmp_amg) {
  const std::size_t da_p = ((d_a + 7u) / 8u) * 8u;
  const std::size_t dg_p = ((d_g + 7u) / 8u) * 8u;
  const float one = 1.0f, zero = 0.0f, inv2048 = 1.0f / 2048.0f;
  const std::size_t tot_v = d_a * M * d_g;

  // Step 1: d_tmp_amg[d_a, M*d_g] = Q_A^T[d_a, d_a] * d_V_amg[d_a, M*d_g]
  {
    DeviceArenaScope qa_scope(ctx.arena());
    auto* d_QAh = ctx.arena().alloc<__half>(da_p * da_p);
    auto* d_QAl = ctx.arena().alloc<__half>(da_p * da_p);
    const unsigned int qblk = static_cast<unsigned int>((da_p * da_p + kBlockThreads - 1) / kBlockThreads);
    split_pad_mat_fp16x2_f32_kernel<<<qblk, kBlockThreads, 0, ctx.stream()>>>(
        d_Q_A, d_a, d_a, d_a, da_p, da_p, nullptr, d_QAh, d_QAl);

    const unsigned int nb_red = calc_reduce_blocks(tot_v);
    float* d_mp = ctx.arena().alloc<float>(nb_red);
    int* d_eV = ctx.arena().alloc<int>(1);
    max_abs_partials_f32_kernel<<<nb_red, kBlockThreads, 0, ctx.stream()>>>(d_V_amg, tot_v, d_mp);
    finalize_exp_from_maxabs_f32_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_mp, nb_red, d_eV);

    const std::size_t N_tot = M * d_g;
    // Keep C_tile (da_p * N_chunk * 4 bytes) L2-resident (~4 MB on T4, ~16 MB on L4/A100/H100):
    const std::size_t target_c = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (16ULL << 20) : (4ULL << 20);
    const std::size_t N_chunk = std::max<std::size_t>(
        512u, std::min<std::size_t>(N_tot, (target_c / (da_p * sizeof(float))) & ~7ULL));
    for (std::size_t j0 = 0; j0 < N_tot; j0 += N_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t nc = std::min(N_chunk, N_tot - j0);
      const std::size_t nc_p = ((nc + 7u) / 8u) * 8u;
      auto* d_Vh = ctx.arena().alloc<__half>(da_p * nc_p);
      auto* d_Vl = ctx.arena().alloc<__half>(da_p * nc_p);
      float* d_Ctile = ctx.arena().alloc<float>(da_p * nc_p);
      const unsigned int sblk = static_cast<unsigned int>((da_p * nc_p + kBlockThreads - 1) / kBlockThreads);
      split_pad_mat_fp16x2_f32_kernel<<<sblk, kBlockThreads, 0, ctx.stream()>>>(
          d_V_amg + j0, d_a, nc, N_tot, da_p, nc_p, d_eV, d_Vh, d_Vl);
      FERMINET_CUBLAS_CHECK(cublasGemmEx(
          ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc_p), static_cast<int>(da_p),
          static_cast<int>(da_p), &one, d_Vh, CUDA_R_16F, static_cast<int>(nc_p), d_QAh, CUDA_R_16F,
          static_cast<int>(da_p), &zero, d_Ctile, CUDA_R_32F, static_cast<int>(nc_p),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(
          ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc_p), static_cast<int>(da_p),
          static_cast<int>(da_p), &inv2048, d_Vl, CUDA_R_16F, static_cast<int>(nc_p), d_QAh,
          CUDA_R_16F, static_cast<int>(da_p), &one, d_Ctile, CUDA_R_32F, static_cast<int>(nc_p),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(
          ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc_p), static_cast<int>(da_p),
          static_cast<int>(da_p), &inv2048, d_Vh, CUDA_R_16F, static_cast<int>(nc_p), d_QAl,
          CUDA_R_16F, static_cast<int>(da_p), &one, d_Ctile, CUDA_R_32F, static_cast<int>(nc_p),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int ublk = static_cast<unsigned int>((d_a * nc + kBlockThreads - 1) / kBlockThreads);
      unpad_rescale_mat_f32_kernel<<<ublk, kBlockThreads, 0, ctx.stream()>>>(
          d_Ctile, d_a, nc, nc_p, d_eV, d_tmp_amg + j0, N_tot);
    }
  }

  // Step 2: d_V_amg[d_a*M, d_g] = d_tmp_amg[d_a*M, d_g] * Q_G[d_g, d_g]
  {
    DeviceArenaScope qg_scope(ctx.arena());
    auto* d_QGh = ctx.arena().alloc<__half>(dg_p * dg_p);
    auto* d_QGl = ctx.arena().alloc<__half>(dg_p * dg_p);
    const unsigned int qblk = static_cast<unsigned int>((dg_p * dg_p + kBlockThreads - 1) / kBlockThreads);
    split_pad_mat_fp16x2_f32_kernel<<<qblk, kBlockThreads, 0, ctx.stream()>>>(
        d_Q_G, d_g, d_g, d_g, dg_p, dg_p, nullptr, d_QGh, d_QGl);

    const unsigned int nb_red = calc_reduce_blocks(tot_v);
    float* d_mp = ctx.arena().alloc<float>(nb_red);
    int* d_eT = ctx.arena().alloc<int>(1);
    max_abs_partials_f32_kernel<<<nb_red, kBlockThreads, 0, ctx.stream()>>>(d_tmp_amg, tot_v, d_mp);
    finalize_exp_from_maxabs_f32_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_mp, nb_red, d_eT);

    const std::size_t M_tot = d_a * M;
    const std::size_t target_c = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (16ULL << 20) : (4ULL << 20);
    const std::size_t M_chunk = std::max<std::size_t>(
        512u, std::min<std::size_t>(M_tot, (target_c / (dg_p * sizeof(float))) & ~7ULL));
    for (std::size_t m0 = 0; m0 < M_tot; m0 += M_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t mc = std::min(M_chunk, M_tot - m0);
      const std::size_t mc_p = ((mc + 7u) / 8u) * 8u;
      auto* d_Th = ctx.arena().alloc<__half>(mc_p * dg_p);
      auto* d_Tl = ctx.arena().alloc<__half>(mc_p * dg_p);
      float* d_Ctile = ctx.arena().alloc<float>(mc_p * dg_p);
      const unsigned int sblk = static_cast<unsigned int>((mc_p * dg_p + kBlockThreads - 1) / kBlockThreads);
      split_pad_mat_fp16x2_f32_kernel<<<sblk, kBlockThreads, 0, ctx.stream()>>>(
          d_tmp_amg + m0 * d_g, mc, d_g, d_g, mc_p, dg_p, d_eT, d_Th, d_Tl);
      FERMINET_CUBLAS_CHECK(cublasGemmEx(
          ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(dg_p), static_cast<int>(mc_p),
          static_cast<int>(dg_p), &one, d_QGh, CUDA_R_16F, static_cast<int>(dg_p), d_Th, CUDA_R_16F,
          static_cast<int>(dg_p), &zero, d_Ctile, CUDA_R_32F, static_cast<int>(dg_p),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(
          ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(dg_p), static_cast<int>(mc_p),
          static_cast<int>(dg_p), &inv2048, d_QGh, CUDA_R_16F, static_cast<int>(dg_p), d_Tl,
          CUDA_R_16F, static_cast<int>(dg_p), &one, d_Ctile, CUDA_R_32F, static_cast<int>(dg_p),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(
          ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(dg_p), static_cast<int>(mc_p),
          static_cast<int>(dg_p), &inv2048, d_QGl, CUDA_R_16F, static_cast<int>(dg_p), d_Th,
          CUDA_R_16F, static_cast<int>(dg_p), &one, d_Ctile, CUDA_R_32F, static_cast<int>(dg_p),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int ublk = static_cast<unsigned int>((mc * d_g + kBlockThreads - 1) / kBlockThreads);
      unpad_rescale_mat_f32_kernel<<<ublk, kBlockThreads, 0, ctx.stream()>>>(
          d_Ctile, mc, d_g, dg_p, d_eT, d_V_amg + m0 * d_g, d_g);
    }
  }
}

/// Accelerated AMG Kronecker projection pair `d_V_amg = (Q_A^T * d_V_amg) * Q_G` in-place
/// (using `d_tmp_amg` scratch): dispatches to Ozaki-II INT8 TC / IEEE FP64 DMMA / 3x-FP16 TC!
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
    ScopedFp64Dmma dmma(ctx);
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
      } else {
        const unsigned int blk = static_cast<unsigned int>((N * N + kBlockThreads - 1) / kBlockThreads);
        mirror_upper_to_lower_rowmajor_kernel<T>
            <<<blk, kBlockThreads, 0, ctx.stream()>>>(d_C, N, ldc);
      }
    }
  };

  if constexpr (std::is_same_v<T, double>) {
    ScopedFp64Dmma dmma(ctx);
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
  const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
  row_dots_2vec_finalize_kernel<T, kSplitK>
      <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_part, B, beta, d_y0, d_y1);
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

__global__ void apply_complex_gauge_to_obar_f64_kernel(double* o_bar_phi_f64,
                                                       const double* sol_f64_3col,
                                                       std::size_t M,
                                                       double neg_lam_a0,
                                                       double neg_lam_a1) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < M) {
    o_bar_phi_f64[i] += neg_lam_a0 * sol_f64_3col[3 * i + 1] +
                        neg_lam_a1 * sol_f64_3col[3 * i + 2];
  }
}

}  // namespace

// =============================================================================
// GPU Cubic Newton-Schulz Spherical Isotropy Target (`NullspaceSpherical`)
// =============================================================================

template <typename T>
void build_spherical_isotropy_target_gpu(CudaContext& ctx,
                                         const T* d_params,
                                         const std::vector<ParamBlockMeta>& blocks,
                                         std::size_t num_params,
                                         T* d_g_sph_out) {
  if (num_params == 0) return;
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_g_sph_out, 0, num_params * sizeof(T), ctx.stream()));
  DeviceBuffer<double> d_sc(4, false, ctx.stream());

  for (const auto& blk : blocks) {
    if (path_excludes_wd_host(blk.name)) continue;
    std::size_t m = 0, n = 0;
    const std::size_t w_off = blk.offset;
    if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
      m = blk.in_dim;
      n = blk.out_dim;
    } else if (blk.shape.size() >= 2 && blk.size > 0) {
      m = blk.shape[0];
      n = blk.size / std::max<std::size_t>(m, 1);
    } else if (blk.weight_decay && blk.in_dim > 0 && blk.out_dim > 0) {
      m = blk.in_dim;
      n = blk.out_dim;
    }
    const std::size_t sz = m * n;
    if (m < 1 || n < 1 || sz <= 1 || w_off + sz > num_params ||
        !(blk.weight_decay || blk.shape.size() >= 2 || (blk.in_dim > 1 && blk.out_dim > 1))) {
      continue;
    }

    const T* d_W = d_params + w_off;
    const double w_norm_sq = dot_fp64_to_host<T>(ctx, sz, d_W, nullptr, d_sc);
    if (w_norm_sq <= 1.0e-24) continue;
    const double w_norm = std::sqrt(w_norm_sq);

    DeviceArenaScope scope(ctx.arena());
    T* d_What = ctx.arena().alloc<T>(sz);
    T* d_Wns = ctx.arena().alloc<T>(sz);
    const unsigned int nb = static_cast<unsigned int>((sz + kBlockThreads - 1) / kBlockThreads);
    scale_copy_vec_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(d_W, 1.0 / w_norm, d_What, sz);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_Wns, d_What, sz * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));

    if (m >= n) {
      T* d_gram = ctx.arena().alloc<T>(n * n);
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, n, n, m, T(1), d_What,
                    n, d_What, n, T(0), d_gram, n);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m, n, n, T(-0.5),
                    d_What, n, d_gram, n, T(1.5), d_Wns, n);
    } else {
      T* d_gram = ctx.arena().alloc<T>(m * m);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, m, m, n, T(1), d_What,
                    n, d_What, n, T(0), d_gram, m);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m, n, m, T(-0.5),
                    d_gram, m, d_What, n, T(1.5), d_Wns, n);
    }

    const double y_norm_sq = dot_fp64_to_host<T>(ctx, sz, d_Wns, nullptr, d_sc);
    const double scale_ns = w_norm / std::sqrt(std::max(y_norm_sq, 1.0e-24));
    const double dot_raw = dot_fp64_to_host<T>(ctx, sz, d_Wns, d_W, d_sc);
    const double proj = (scale_ns * dot_raw) / w_norm_sq;
    spherical_project_kernel<T>
        <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_W, d_Wns, scale_ns, proj, d_g_sph_out + w_off, sz);
  }
}

// =============================================================================
// 1. GpuAdamOptimizer<T> & GpuLambOptimizer<T>
// =============================================================================

template <typename T>
GpuAdamOptimizer<T>::GpuAdamOptimizer(ferminet::opt::AdamConfig cfg,
                                      std::size_t num_params,
                                      double max_grad_norm)
    : cfg_(cfg), max_grad_norm_(max_grad_norm), num_params_(num_params) {}

template <typename T>
GpuAdamOptimizer<T>::GpuAdamOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                      std::size_t num_params,
                                      double max_grad_norm)
    : max_grad_norm_(max_grad_norm), num_params_(num_params) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.adam;
}

template <typename T>
void GpuAdamOptimizer<T>::init(CudaContext& ctx, std::size_t num_params) {
  step_ = 0;
  num_params_ = num_params;
  d_mu_.resize(num_params, true, ctx.stream());
  d_nu_.resize(num_params, true, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuAdamOptimizer<T>::step(CudaContext& ctx,
                                                            T* d_params_inout,
                                                            const T* d_grad,
                                                            std::size_t num_params,
                                                            double loss_re,
                                                            double variance) {
  if (d_mu_.size() != num_params || d_nu_.size() != num_params) {
    init(ctx, num_params);
  }

  const std::int64_t t = step_;
  const double lr_t = cfg_.lr.eval(t);

  const double count_inc = static_cast<double>(t + 1);
  const double inv_bc1 = 1.0 / (1.0 - std::pow(cfg_.b1, count_inc));
  const double inv_bc2 = 1.0 / (1.0 - std::pow(cfg_.b2, count_inc));

  double stats[2] = {0.0, 1.0};
  if (num_params > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params);
    double* d_part = ctx.arena().alloc<double>(nb);
    const bool clip = max_grad_norm_ > 0.0;
    if (clip) {
      compute_clip<false, T>(ctx, num_params, d_grad, nullptr, max_grad_norm_, lr_t,
                             d_scalars_.data(), d_part);
    }
    adam_step_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_grad, d_mu_.data(), d_nu_.data(), num_params,
        clip ? d_scalars_.data() + 1 : nullptr, cfg_.b1, cfg_.b2,
        inv_bc1, inv_bc2, cfg_.eps, cfg_.eps_root, lr_t, d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(stats, clip ? 2 : 1, ctx.stream());
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.trust_scale = stats[1];
  st.step_norm = std::sqrt(std::max(stats[0], 0.0));

  ++step_;
  return st;
}

template <typename T>
void GpuAdamOptimizer<T>::upload_state(CudaContext& ctx, const ferminet::opt::AdamState& state) {
  step_ = state.step;
  num_params_ = state.mu.size();
  d_mu_.upload(state.mu.data(), num_params_, ctx.stream());
  d_nu_.upload(state.nu.data(), num_params_, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
}

template <typename T>
ferminet::opt::AdamState GpuAdamOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::AdamState st;
  st.step = step_;
  st.mu.resize(num_params_, 0.0);
  st.nu.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    d_mu_.download(st.mu.data(), num_params_, ctx.stream());
    d_nu_.download(st.nu.data(), num_params_, ctx.stream());
    ctx.synchronize();
  }
  return st;
}

// -----------------------------------------------------------------------------
// GpuLambOptimizer<T>
// -----------------------------------------------------------------------------

template <typename T>
GpuLambOptimizer<T>::GpuLambOptimizer(ferminet::opt::LambConfig cfg,
                                      std::vector<ParamBlockMeta> blocks,
                                      std::size_t num_params)
    : cfg_(cfg), blocks_(std::move(blocks)), num_params_(num_params) {}

template <typename T>
GpuLambOptimizer<T>::GpuLambOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                      std::vector<ParamBlockMeta> blocks,
                                      std::size_t num_params)
    : blocks_(std::move(blocks)), num_params_(num_params) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.lamb;
}

template <typename T>
void GpuLambOptimizer<T>::rebuild_leaves(std::size_t num_params) {
  host_leaves_.clear();
  std::vector<int> p_leaf(num_params, -1);

  auto add_leaf = [&](std::size_t off, std::size_t len) {
    if (len == 0 || off >= num_params) return;
    const std::size_t real_len = std::min(len, num_params - off);
    const int lid = static_cast<int>(host_leaves_.size());
    host_leaves_.push_back(GpuLeafSpan{off, real_len});
    for (std::size_t j = 0; j < real_len; ++j) {
      p_leaf[off + j] = lid;
    }
  };

  if (blocks_.empty()) {
    add_leaf(0, num_params);
  } else {
    for (const auto& blk : blocks_) {
      if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
        add_leaf(blk.offset, blk.in_dim * blk.out_dim);
        add_leaf(blk.bias_offset, blk.out_dim);
      } else {
        add_leaf(blk.offset, blk.size);
      }
    }
    std::size_t idx = 0;
    while (idx < num_params) {
      if (p_leaf[idx] >= 0) {
        ++idx;
        continue;
      }
      const std::size_t start = idx;
      while (idx < num_params && p_leaf[idx] < 0) ++idx;
      add_leaf(start, idx - start);
    }
  }

  d_leaves_.upload(host_leaves_.data(), host_leaves_.size());
  d_param_leaf_idx_.upload(p_leaf.data(), p_leaf.size());
  d_leaf_ratios_.resize(std::max<std::size_t>(host_leaves_.size(), 1), true);
}

template <typename T>
void GpuLambOptimizer<T>::init(CudaContext& ctx, std::size_t num_params) {
  step_ = 0;
  num_params_ = num_params;
  d_mu_.resize(num_params, true, ctx.stream());
  d_nu_.resize(num_params, true, ctx.stream());
  d_u_.resize(num_params, true, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
  rebuild_leaves(num_params);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuLambOptimizer<T>::step(CudaContext& ctx,
                                                            T* d_params_inout,
                                                            const T* d_grad,
                                                            std::size_t num_params,
                                                            double loss_re,
                                                            double variance) {
  if (d_mu_.size() != num_params || d_param_leaf_idx_.size() != num_params) {
    init(ctx, num_params);
  }

  const std::int64_t t = step_;
  const double lr_t = cfg_.lr.eval(t);

  const double count_inc = static_cast<double>(t + 1);
  const double inv_bc1 = 1.0 / (1.0 - std::pow(cfg_.b1, count_inc));
  const double inv_bc2 = 1.0 / (1.0 - std::pow(cfg_.b2, count_inc));

  double stats[2] = {0.0, 1.0};
  if (num_params > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params);
    double* d_part = ctx.arena().alloc<double>(nb);
    const bool clip = cfg_.global_grad_clip > 0.0;
    if (clip) {
      compute_clip<false, T>(ctx, num_params, d_grad, nullptr, cfg_.global_grad_clip, lr_t,
                             d_scalars_.data(), d_part);
    }
    const unsigned int full_blk =
        static_cast<unsigned int>((num_params + kBlockThreads - 1) / kBlockThreads);
    lamb_adam_direction_kernel<T><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_grad, d_mu_.data(), d_nu_.data(), d_u_.data(), num_params,
        clip ? d_scalars_.data() + 1 : nullptr, cfg_.b1, cfg_.b2,
        inv_bc1, inv_bc2, cfg_.eps);

    if (!host_leaves_.empty()) {
      lamb_leaf_trust_ratios_kernel<T, GpuLeafSpan>
          <<<static_cast<unsigned int>(host_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
              d_params_inout, d_u_.data(), d_leaves_.data(), host_leaves_.size(),
              d_leaf_ratios_.data());
    }

    lamb_apply_update_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_u_.data(), d_param_leaf_idx_.data(), d_leaf_ratios_.data(), num_params,
        lr_t, d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(stats, clip ? 2 : 1, ctx.stream());
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.trust_scale = stats[1];
  st.step_norm = std::sqrt(std::max(stats[0], 0.0));

  ++step_;
  return st;
}

template <typename T>
void GpuLambOptimizer<T>::upload_state(CudaContext& ctx, const ferminet::opt::AdamState& state) {
  init(ctx, state.mu.size());
  step_ = state.step;
  d_mu_.upload(state.mu.data(), num_params_, ctx.stream());
  d_nu_.upload(state.nu.data(), num_params_, ctx.stream());
}

template <typename T>
ferminet::opt::AdamState GpuLambOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::AdamState st;
  st.step = step_;
  st.mu.resize(num_params_, 0.0);
  st.nu.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    d_mu_.download(st.mu.data(), num_params_, ctx.stream());
    d_nu_.download(st.nu.data(), num_params_, ctx.stream());
    ctx.synchronize();
  }
  return st;
}

// =============================================================================
// 2. GpuKfacStats<T> & GpuKfacOptimizer<T>
// =============================================================================

template <typename T>
GpuKfacStats<T>::GpuKfacStats(CudaContext& ctx,
                              const std::vector<ParamBlockMeta>& blocks,
                              std::size_t num_params) {
  init(ctx, blocks, num_params);
}

template <typename T>
void GpuKfacStats<T>::init(CudaContext& ctx,
                           const std::vector<ParamBlockMeta>& blocks,
                           std::size_t /*num_params*/) {
  blocks_ = blocks;
  bufs_.clear();
  bufs_.resize(blocks_.size());
  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    const ParamBlockMeta& m = blocks_[bi];
    BlockBuffers& bb = bufs_[bi];
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      bb.d_a = m.in_dim + (m.has_bias ? 1 : 0);
      bb.d_g = m.out_dim;
      bb.n_sub = 1;
      bb.buf_a.resize(bb.d_a * bb.d_a, true, ctx.stream());
      bb.buf_g.resize(bb.d_g * bb.d_g, true, ctx.stream());
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      bb.d_a = 3;
      bb.d_g = m.out_dim;
      bb.n_sub = std::max<std::size_t>(m.repeat_count, 1);
      bb.buf_a.resize(bb.n_sub * bb.d_a * bb.d_a, true, ctx.stream());
      bb.buf_g.resize(bb.n_sub * bb.d_g * bb.d_g, true, ctx.stream());
    } else {
      bb.buf_diag.resize(m.size, true, ctx.stream());
    }
  }
}

template <typename T>
void GpuKfacStats<T>::zero_batch(CudaContext& ctx) {
  for (auto& bb : bufs_) {
    bb.buf_a.zero(ctx.stream());
    bb.buf_g.zero(ctx.stream());
    bb.buf_diag.zero(ctx.stream());
  }
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::dense_A_view(std::size_t bi) {
  BlockBuffers& bb = bufs_.at(bi);
  return bb.buf_a.matrix_view(bb.d_a, bb.d_a);
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::dense_G_view(std::size_t bi) {
  BlockBuffers& bb = bufs_.at(bi);
  return bb.buf_g.matrix_view(bb.d_g, bb.d_g);
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::qmc_atom_A_view(std::size_t bi, std::size_t atom_j) {
  BlockBuffers& bb = bufs_.at(bi);
  assert(atom_j < bb.n_sub);
  return DeviceMatrixView<T>(bb.buf_a.data() + atom_j * bb.d_a * bb.d_a, bb.d_a, bb.d_a);
}

template <typename T>
DeviceMatrixView<T> GpuKfacStats<T>::qmc_atom_G_view(std::size_t bi, std::size_t atom_j) {
  BlockBuffers& bb = bufs_.at(bi);
  assert(atom_j < bb.n_sub);
  return DeviceMatrixView<T>(bb.buf_g.data() + atom_j * bb.d_g * bb.d_g, bb.d_g, bb.d_g);
}

template <typename T>
T* GpuKfacStats<T>::diag_ptr(std::size_t bi) {
  return bufs_.at(bi).buf_diag.data();
}

template <typename T>
void GpuKfacStats<T>::accumulate_diagonal_from_scores(CudaContext& ctx,
                                                      std::size_t bi,
                                                      ConstDeviceMatrixView<T> d_scores_b_x_sz,
                                                      bool normalize_by_batch) {
  BlockBuffers& bb = bufs_.at(bi);
  if (d_scores_b_x_sz.empty() || bb.buf_diag.empty()) return;
  const double scale =
      normalize_by_batch ? (1.0 / static_cast<double>(d_scores_b_x_sz.rows())) : 1.0;
  const unsigned int blk =
      static_cast<unsigned int>((d_scores_b_x_sz.cols() + kBlockThreads - 1) / kBlockThreads);
  accum_diag_from_scores_kernel<T>
      <<<blk, kBlockThreads, 0, ctx.stream()>>>(d_scores_b_x_sz, bb.buf_diag.data(), scale);
}

template <typename T>
std::vector<GpuKfacBlockInput<T>> GpuKfacStats<T>::views(double scale) const {
  std::vector<GpuKfacBlockInput<T>> out(blocks_.size());
  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    const ParamBlockMeta& m = blocks_[bi];
    const BlockBuffers& bb = bufs_[bi];
    GpuKfacBlockInput<T>& v = out[bi];
    v.batch_scale = scale;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      v.d_A = bb.buf_a.data();
      v.d_G = bb.buf_g.data();
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      v.d_A = bb.buf_a.data();
      v.d_G = bb.buf_g.data();
      v.sub_A.resize(bb.n_sub);
      v.sub_G.resize(bb.n_sub);
      for (std::size_t j = 0; j < bb.n_sub; ++j) {
        v.sub_A[j] = bb.buf_a.data() + j * bb.d_a * bb.d_a;
        v.sub_G[j] = bb.buf_g.data() + j * bb.d_g * bb.d_g;
      }
    } else {
      v.d_diag = bb.buf_diag.data();
    }
  }
  return out;
}

template <typename T>
GpuKfacOptimizer<T>::GpuKfacOptimizer(ferminet::opt::KfacConfig cfg,
                                      const std::vector<ParamBlockMeta>& blocks,
                                      std::size_t num_params,
                                      CudaContext* init_ctx)
    : cfg_(cfg), blocks_(blocks), num_params_(num_params) {
  if (init_ctx != nullptr) {
    init(*init_ctx, blocks_, num_params_);
  }
}

template <typename T>
GpuKfacOptimizer<T>::GpuKfacOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                      const std::vector<ParamBlockMeta>& blocks,
                                      std::size_t num_params,
                                      CudaContext* init_ctx)
    : blocks_(blocks), num_params_(num_params) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.kfac;
  if (init_ctx != nullptr) {
    init(*init_ctx, blocks_, num_params_);
  }
}

template <typename T>
void GpuKfacOptimizer<T>::init(CudaContext& ctx,
                               const std::vector<ParamBlockMeta>& blocks,
                               std::size_t num_params) {
  blocks_ = blocks;
  num_params_ = num_params;
  step_ = 0;
  data_seen_ = 0;
  inverses_ready_ = false;

  states_.clear();
  states_.resize(blocks_.size());
  std::vector<std::uint8_t> h_cov(num_params, 0);

  auto mark_range = [&](std::size_t off, std::size_t len) {
    const std::size_t end = std::min(off + len, num_params);
    for (std::size_t idx = off; idx < end; ++idx) h_cov[idx] = 1;
  };

  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    const ParamBlockMeta& m = blocks_[bi];
    BlockStateGpu& st = states_[bi];
    st.meta = m;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const std::size_t d_a = m.in_dim + (m.has_bias ? 1 : 0);
      const std::size_t d_g = m.out_dim;
      st.kron.resize(1);
      SubKroneckerGpu& sk = st.kron[0];
      sk.d_a = d_a;
      sk.d_g = d_g;
      sk.d_ema_a.resize(d_a * d_a, true, ctx.stream());
      sk.d_ema_g.resize(d_g * d_g, true, ctx.stream());
      sk.d_inv_a_scaled.resize(d_a * d_a, true, ctx.stream());
      const std::size_t g_cap = prefer_chol_solve_g(d_a, d_g) ? (d_g * d_g + 1) : (d_g * d_g);
      sk.d_inv_g_scaled.resize(g_cap, true, ctx.stream());
      sk.d_inv_g_scaled.resize(d_g * d_g, false, ctx.stream());
      mark_range(m.offset, m.in_dim * m.out_dim);
      if (m.has_bias) mark_range(m.bias_offset, m.out_dim);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = std::max<std::size_t>(m.repeat_count, 1);
      const std::size_t d_a = 3;
      const std::size_t d_g = m.out_dim;
      const std::size_t g_cap = prefer_chol_solve_g(d_a, d_g) ? (d_g * d_g + 1) : (d_g * d_g);
      st.kron.resize(n_atoms);
      for (std::size_t j = 0; j < n_atoms; ++j) {
        SubKroneckerGpu& sk = st.kron[j];
        sk.d_a = d_a;
        sk.d_g = d_g;
        sk.d_ema_a.resize(d_a * d_a, true, ctx.stream());
        sk.d_ema_g.resize(d_g * d_g, true, ctx.stream());
        sk.d_inv_a_scaled.resize(d_a * d_a, true, ctx.stream());
        sk.d_inv_g_scaled.resize(g_cap, true, ctx.stream());
        sk.d_inv_g_scaled.resize(d_g * d_g, false, ctx.stream());
      }
      mark_range(m.offset, m.size);
    } else {
      st.d_ema_diag.resize(m.size, true, ctx.stream());
      st.d_inv_diag.resize(m.size, true, ctx.stream());
      mark_range(m.offset, m.size);
    }
  }

  d_covered_mask_.upload(h_cov.data(), num_params, ctx.stream());
  d_velocities_.resize(num_params, true, ctx.stream());
  d_pgrad_.resize(num_params, true, ctx.stream());
  d_scalars_.resize(4, false, ctx.stream());
  d_info_.resize(2, false, ctx.stream());
  initialized_ = true;
  eigenbases_ready_ = false;
  rebuild_cached_descriptors(ctx);
}

template <typename T>
GpuKfacOptimizer<T> GpuKfacOptimizer<T>::clone(CudaContext& ctx) const {
  GpuKfacOptimizer result(cfg_, blocks_, num_params_, &ctx);
  auto copy = [&](const auto& src, auto& dest) {
    dest.resize(src.size());
    if (src.size()) FERMINET_CUDA_CHECK(cudaMemcpyAsync(dest.data(), src.data(),
        src.size() * sizeof(*src.data()), cudaMemcpyDeviceToDevice, ctx.stream()));
  };
  result.step_ = step_;
  result.data_seen_ = data_seen_;
  result.inverses_ready_ = inverses_ready_;
  result.eigenbases_ready_ = eigenbases_ready_;
  result.has_centered_diag_ = has_centered_diag_;
  result.centered_marginal_mode_ = centered_marginal_mode_;
  result.last_identity_weight_ = last_identity_weight_;
  copy(d_velocities_, result.d_velocities_);
  for (std::size_t i = 0; i < states_.size(); ++i) {
    const auto& src = states_[i];
    auto& dst = result.states_[i];
    dst.weight_diag = src.weight_diag;
    copy(src.d_ema_diag, dst.d_ema_diag);
    copy(src.d_inv_diag, dst.d_inv_diag);
    for (std::size_t j = 0; j < src.kron.size(); ++j) {
      const auto& a = src.kron[j];
      auto& b = dst.kron[j];
      b.weight_a = a.weight_a;
      b.weight_g = a.weight_g;
      copy(a.d_ema_a, b.d_ema_a); copy(a.d_ema_g, b.d_ema_g);
      copy(a.d_inv_a_scaled, b.d_inv_a_scaled); copy(a.d_inv_g_scaled, b.d_inv_g_scaled);
      copy(a.d_eig_q_a, b.d_eig_q_a); copy(a.d_eig_q_g, b.d_eig_q_g);
      copy(a.d_eig_s_a, b.d_eig_s_a); copy(a.d_eig_s_g, b.d_eig_s_g);
    }
  }
  result.rebuild_cached_descriptors(ctx);
  copy(d_kron_eig_means_, result.d_kron_eig_means_);
  if (result.eigenbases_ready_) {
    result.refresh_kron_eig_ptrs(ctx);
  }
  return result;
}

namespace {

template <typename T>
struct WmaUpdateItem {
  double* ema;
  const T* stat;
  const T* diag_mean;  // optional: if non-null, subtracts `2 * diag_mean[i]^2` for centered Fisher `2*Var(O)`
  std::size_t sz;
  double eta_old;
  double eta_new_scaled;
};

struct WmaTileItem {
  std::uint32_t item_idx;
  std::uint32_t elem_off;
  std::uint32_t elem_cnt;
};

template <typename T>
__global__ void wma_update_batched_tiled_kernel(const WmaUpdateItem<T>* items,
                                                const WmaTileItem* tiles,
                                                std::size_t num_tiles) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const WmaTileItem t = tiles[tid];
  const WmaUpdateItem<T> it = items[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  double* ema = it.ema + base;
  const T* stat = it.stat + base;
  const T* dmean = (it.diag_mean != nullptr) ? (it.diag_mean + base) : nullptr;
  const double eo = it.eta_old;
  const double en = it.eta_new_scaled;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    double s = static_cast<double>(stat[i]);
    if (dmean != nullptr) {
      const double mu = static_cast<double>(dmean[i]);
      s = fmax(s - 2.0 * mu * mu, 0.0);
    }
    ema[i] = fma(eo, ema[i], en * s);
  }
}

}  // namespace

template <typename T>
void GpuKfacOptimizer<T>::update_ema(CudaContext& ctx,
                                     const std::vector<GpuKfacBlockInput<T>>& block_inputs,
                                     double cov_ema_decay) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }
  if (block_inputs.empty()) return;

  std::vector<WmaUpdateItem<T>> h_items;
  h_items.reserve(2 * states_.size());
  auto add_wma = [&](double& weight, DeviceBuffer<double>& d_ema, const T* d_stat,
                     std::size_t sz, double bscale, const T* d_mean = nullptr) {
    if (d_stat == nullptr || sz == 0) return;
    weight = cov_ema_decay * weight + 1.0;
    const double safe_w = std::max(weight, 1.0e-30);
    const double eta_old = 1.0 - (1.0 / safe_w);
    const double eta_new_scaled = bscale / safe_w;
    h_items.push_back(WmaUpdateItem<T>{d_ema.data(), d_stat, d_mean, sz, eta_old, eta_new_scaled});
  };

  const std::size_t nb = std::min(states_.size(), block_inputs.size());
  for (std::size_t bi = 0; bi < nb; ++bi) {
    BlockStateGpu& st = states_[bi];
    const GpuKfacBlockInput<T>& inp = block_inputs[bi];
    if (st.meta.kfac_type == ParamBlockType::DenseKronecker ||
        st.meta.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      SubKroneckerGpu& sk = st.kron[0];
      add_wma(sk.weight_a, sk.d_ema_a, inp.d_A, sk.d_a * sk.d_a, inp.batch_scale);
      add_wma(sk.weight_g, sk.d_ema_g, inp.d_G, sk.d_g * sk.d_g, inp.batch_scale);
    } else if (st.meta.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        SubKroneckerGpu& sk = st.kron[j];
        const T* ptr_a = (j < inp.sub_A.size() && inp.sub_A[j] != nullptr)
                             ? inp.sub_A[j]
                             : (inp.d_A != nullptr ? inp.d_A + j * sk.d_a * sk.d_a : nullptr);
        const T* ptr_g = (j < inp.sub_G.size() && inp.sub_G[j] != nullptr)
                             ? inp.sub_G[j]
                             : (inp.d_G != nullptr ? inp.d_G + j * sk.d_g * sk.d_g : nullptr);
        add_wma(sk.weight_a, sk.d_ema_a, ptr_a, sk.d_a * sk.d_a, inp.batch_scale);
        add_wma(sk.weight_g, sk.d_ema_g, ptr_g, sk.d_g * sk.d_g, inp.batch_scale);
      }
    } else {
      const T* d_mean = cfg_.center_diag ? inp.d_diag_sum : nullptr;
      if (d_mean != nullptr && inp.d_diag != nullptr && st.meta.size > 0) {
        has_centered_diag_ = true;
      }
      add_wma(st.weight_diag, st.d_ema_diag, inp.d_diag, st.meta.size, inp.batch_scale, d_mean);
    }
  }
  if (h_items.empty()) return;

  constexpr std::size_t kWmaTile = 4096;
  std::vector<WmaTileItem> h_tiles;
  h_tiles.reserve(h_items.size() * 4);
  for (std::size_t idx = 0; idx < h_items.size(); ++idx) {
    const std::size_t sz = h_items[idx].sz;
    for (std::size_t off = 0; off < sz; off += kWmaTile) {
      const std::size_t cnt = std::min(kWmaTile, sz - off);
      h_tiles.push_back(WmaTileItem{static_cast<std::uint32_t>(idx),
                                    static_cast<std::uint32_t>(off),
                                    static_cast<std::uint32_t>(cnt)});
    }
  }

  DeviceArenaScope scope(ctx.arena());
  const std::size_t items_bytes = ((h_items.size() * sizeof(WmaUpdateItem<T>) + 15) / 16) * 16;
  const std::size_t tiles_bytes = ((h_tiles.size() * sizeof(WmaTileItem) + 15) / 16) * 16;
  const std::size_t tot_bytes = items_bytes + tiles_bytes;
  std::vector<std::uint8_t> h_stg(tot_bytes);
  std::uint8_t* d_buf = ctx.arena().alloc<std::uint8_t>(tot_bytes);
  std::memcpy(h_stg.data(), h_items.data(), h_items.size() * sizeof(WmaUpdateItem<T>));
  std::memcpy(h_stg.data() + items_bytes, h_tiles.data(), h_tiles.size() * sizeof(WmaTileItem));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_buf, h_stg.data(), tot_bytes, cudaMemcpyHostToDevice, ctx.stream()));

  auto* d_items = reinterpret_cast<const WmaUpdateItem<T>*>(d_buf);
  auto* d_tiles = reinterpret_cast<const WmaTileItem*>(d_buf + items_bytes);
  wma_update_batched_tiled_kernel<T>
      <<<static_cast<unsigned int>(h_tiles.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_items, d_tiles, h_tiles.size());
}

template <typename T>
void GpuKfacOptimizer<T>::update_inverses(CudaContext& ctx, double identity_weight) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }
  const double id_safe = std::max(identity_weight, 1.0e-30);
  last_identity_weight_ = id_safe;

  // Asynchronous pipelined native-T (`SpotrfBatched`+`StrsmBatched` for `float`, `DpotrfBatched`+`DtrsmBatched`
  // for `double`) batched Cholesky inversion across all Kronecker factors, with automatic per-factor
  // FP64 `invert_psd_scaled_fp64_on_gpu` (`Dsyevd`) fallback if any factor fails Cholesky or pivot check:
  struct PendingMat {
    SubKroneckerGpu* sk = nullptr;
    bool is_a = true;
    bool chol_only = false;
    std::size_t n = 0;
    double inv_sqrt_s = 1.0;
    T* d_chol = nullptr;
    T* d_X = nullptr;
  };

  DeviceArenaScope scope(ctx.arena());
  std::vector<PendingMat> mats;
  for (auto& st : states_) {
    if (!st.kron.empty()) {
      const double inv_sqrt_s = 1.0 / std::sqrt(st.meta.fixed_scale());
      for (auto& sk : st.kron) {
        if (sk.d_a == 0 || sk.d_g == 0) continue;
        const bool g_chol_only = prefer_chol_solve_g(sk.d_a, sk.d_g);
        mats.push_back(PendingMat{&sk, true, false, sk.d_a, inv_sqrt_s, nullptr, nullptr});
        mats.push_back(PendingMat{&sk, false, g_chol_only, sk.d_g, inv_sqrt_s, nullptr, nullptr});
      }
    } else if (st.meta.size > 0) {
      const unsigned int blk =
          static_cast<unsigned int>((st.meta.size + kBlockThreads - 1) / kBlockThreads);
      compute_diag_inv_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          st.d_ema_diag.data(), st.d_inv_diag.data(), st.meta.size, st.meta.fixed_scale(), id_safe);
    }
  }

  if (!mats.empty()) {
    const std::size_t nm = mats.size();
    const std::size_t num_pairs = nm / 2;
    int* d_oks = ctx.arena().alloc<int>(nm);

    // 1. Launch ALL `pi_adjusted_2d_batched_kernel<T>` pairs in ONE single kernel launch.
    //    When `mg.chol_only` (`d_g >= 4 * d_a && d_g >= 1024`), factor `U` (`G_hat = U^T U`) directly
    //    into `sk.d_inv_g_scaled` (tagged via `size() == d_g * d_g + 1`), skipping dense `[d_g, d_g]`
    //    `d_chol` + `d_X` arena allocations and skipping `2x trsm(d_g, d_g)`!
    std::vector<PiPairDesc<T>> h_pairs(num_pairs);
    for (std::size_t p = 0; p < num_pairs; ++p) {
      PendingMat& ma = mats[2 * p];
      PendingMat& mg = mats[2 * p + 1];
      SubKroneckerGpu& sk = *ma.sk;
      const double s = 1.0 / (ma.inv_sqrt_s * ma.inv_sqrt_s);
      ma.d_chol = ctx.arena().alloc<T>(ma.n * ma.n);
      if (mg.chol_only) {
        sk.d_inv_g_scaled.resize(mg.n * mg.n + 1, false, ctx.stream());
        mg.d_chol = sk.d_inv_g_scaled.data();
      } else {
        mg.d_chol = ctx.arena().alloc<T>(mg.n * mg.n);
      }
      h_pairs[p] = PiPairDesc<T>{sk.d_ema_a.data(), sk.d_ema_g.data(), ma.n, mg.n,
                                 id_safe / s, ma.d_chol, mg.d_chol};
    }

    // Group factors by `(n, chol_only)` on CPU first so we upload ALL metadata in ONE pinned H2D copy:
    struct DimGroup {
      std::size_t n = 0;
      bool chol_only = false;
      std::vector<std::size_t> indices;
    };
    std::vector<DimGroup> groups;
    std::vector<std::size_t> ones_indices;
    std::vector<bool> handled(nm, false);
    std::size_t total_grp_elems = 0;
    for (std::size_t idx = 0; idx < nm; ++idx) {
      if (handled[idx]) continue;
      const std::size_t n = mats[idx].n;
      const bool chol_only = mats[idx].chol_only;
      if (n == 1) {
        handled[idx] = true;
        ones_indices.push_back(idx);
        continue;
      }
      DimGroup dg;
      dg.n = n;
      dg.chol_only = chol_only;
      for (std::size_t k = idx; k < nm; ++k) {
        if (!handled[k] && mats[k].n == n && mats[k].chol_only == chol_only) {
          handled[k] = true;
          dg.indices.push_back(k);
        }
      }
      total_grp_elems += dg.indices.size();
      groups.push_back(std::move(dg));
    }

    // Pack `h_pairs` + all group arrays (`chol_ptrs`, `x_ptrs`, `out_ptrs`, `diags`, `orig_idx`)
    // into pinned staging for a SINGLE asynchronous H2D transfer!
    const std::size_t pairs_bytes = ((num_pairs * sizeof(PiPairDesc<T>) + 15) / 16) * 16;
    const std::size_t ptrs_bytes = ((total_grp_elems * sizeof(T*) + 15) / 16) * 16;
    const std::size_t diags_bytes = ((total_grp_elems * sizeof(T) + 15) / 16) * 16;
    const std::size_t idx_bytes = ((total_grp_elems * sizeof(std::size_t) + 15) / 16) * 16;
    const std::size_t total_meta_bytes =
        pairs_bytes + 3 * ptrs_bytes + diags_bytes + idx_bytes;

    std::uint8_t* h_meta = ctx.staging_ptr<std::uint8_t>(std::max<std::size_t>(total_meta_bytes, 16));
    std::uint8_t* d_meta = ctx.arena().alloc<std::uint8_t>(std::max<std::size_t>(total_meta_bytes, 16));

    std::memcpy(h_meta, h_pairs.data(), num_pairs * sizeof(PiPairDesc<T>));
    auto* h_chol_all = reinterpret_cast<T**>(h_meta + pairs_bytes);
    auto* h_x_all = reinterpret_cast<T**>(h_meta + pairs_bytes + ptrs_bytes);
    auto* h_out_all = reinterpret_cast<T**>(h_meta + pairs_bytes + 2 * ptrs_bytes);
    auto* h_diag_all = reinterpret_cast<T*>(h_meta + pairs_bytes + 3 * ptrs_bytes);
    auto* h_orig_all = reinterpret_cast<std::size_t*>(h_meta + pairs_bytes + 3 * ptrs_bytes + diags_bytes);

    auto* d_pairs = reinterpret_cast<PiPairDesc<T>*>(d_meta);
    auto* d_chol_all = reinterpret_cast<T**>(d_meta + pairs_bytes);
    auto* d_x_all = reinterpret_cast<T**>(d_meta + pairs_bytes + ptrs_bytes);
    auto* d_out_all = reinterpret_cast<T**>(d_meta + pairs_bytes + 2 * ptrs_bytes);
    auto* d_diag_all = reinterpret_cast<T*>(d_meta + pairs_bytes + 3 * ptrs_bytes);
    auto* d_orig_all = reinterpret_cast<std::size_t*>(d_meta + pairs_bytes + 3 * ptrs_bytes + diags_bytes);

    std::size_t cursor = 0;
    for (const auto& dg : groups) {
      const std::size_t nn = dg.n * dg.n;
      for (std::size_t g = 0; g < dg.indices.size(); ++g) {
        PendingMat& pm = mats[dg.indices[g]];
        DeviceBuffer<T>& out_buf = pm.is_a ? pm.sk->d_inv_a_scaled : pm.sk->d_inv_g_scaled;
        if (dg.chol_only) {
          pm.d_X = nullptr;
        } else {
          out_buf.resize(nn, false, ctx.stream());
          pm.d_X = ctx.arena().alloc<T>(nn);
        }
        h_chol_all[cursor + g] = pm.d_chol;
        h_x_all[cursor + g] = pm.d_X;
        h_out_all[cursor + g] = out_buf.data();
        h_diag_all[cursor + g] = static_cast<T>(pm.inv_sqrt_s);
        h_orig_all[cursor + g] = dg.indices[g];
      }
      cursor += dg.indices.size();
    }

    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_meta, h_meta, total_meta_bytes, cudaMemcpyHostToDevice, ctx.stream()));

    double* d_pair_scales = ctx.arena().alloc<double>(4 * num_pairs);
    pi_adjusted_2d_batched_kernel<T>
        <<<static_cast<unsigned int>(num_pairs), kBlockThreads, 0, ctx.stream()>>>(
            d_pairs, num_pairs, d_pair_scales);
    for (std::size_t idx = 0; idx < nm; ++idx) {
      const PendingMat& pm = mats[idx];
      if (pm.n > kSmallBatchCholMaxN) {
        const std::size_t p = idx / 2;
        const double* src_f64 = pm.is_a ? pm.sk->d_ema_a.data() : pm.sk->d_ema_g.data();
        const unsigned int ntiles = static_cast<unsigned int>((pm.n + 31) / 32);
        pi_symmetrize_scale_large_tiled_kernel<T>
            <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                src_f64, pm.n, d_pair_scales + 4 * p + (pm.is_a ? 0 : 2), pm.d_chol);
      }
    }

    fill_const_kernel<int>
        <<<static_cast<unsigned int>((nm + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
           ctx.stream()>>>(d_oks, nm, 1);
    for (std::size_t idx : ones_indices) {
      PendingMat& pm = mats[idx];
      DeviceBuffer<T>& out_buf = pm.is_a ? pm.sk->d_inv_a_scaled : pm.sk->d_inv_g_scaled;
      out_buf.resize(1, false, ctx.stream());
      invert_1x1_scaled_kernel<T, T>
          <<<1, 1, 0, ctx.stream()>>>(pm.d_chol, out_buf.data(), pm.inv_sqrt_s);
    }

    // 2. Execute grouped Cholesky + TRSM in native `T`:
    //    - Small matrices (`n <= 128`): single-launch batched `potrfBatched` + `trsmBatched`.
    //    - Large matrices (`n > 128`, e.g. `orbital_1e` `1600..4800`): full multi-SM `potrf` + `trsm`!
    int* d_all_infos = (total_grp_elems > 0) ? ctx.arena().alloc<int>(total_grp_elems) : nullptr;
    cursor = 0;
    for (const auto& dg : groups) {
      const std::size_t n = dg.n;
      const std::size_t bsz = dg.indices.size();
      const std::size_t nn = n * n;
      const int ni = static_cast<int>(n);
      const unsigned int blk = static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);

      T** d_chol_array = d_chol_all + cursor;
      T** d_x_array = d_x_all + cursor;
      T** d_out_array = d_out_all + cursor;
      T* d_diags = d_diag_all + cursor;
      std::size_t* d_orig_idx = d_orig_all + cursor;
      int* d_grp_infos = d_all_infos + cursor;
      cursor += bsz;

      if (!dg.chol_only) {
        set_scaled_identity_batched_kernel<T>
            <<<dim3(blk, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                d_x_array, d_diags, n, bsz);
      }

      if (n <= kSmallBatchCholMaxN) {
        if constexpr (std::is_same_v<T, float>) {
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrfBatched(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol_array, ni, d_grp_infos,
              static_cast<int>(bsz)));
          check_chol_lower_batched_kernel<float>
              <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, n, 1.0e-5f, d_grp_infos, d_orig_idx, d_oks, bsz);
          const float one = 1.0f;
          FERMINET_CUBLAS_CHECK(cublasStrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const float* const*>(d_chol_array), ni,
              d_x_array, ni, static_cast<int>(bsz)));
          FERMINET_CUBLAS_CHECK(cublasStrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const float* const*>(d_chol_array), ni,
              d_x_array, ni, static_cast<int>(bsz)));
        } else {
          FERMINET_CUSOLVER_CHECK(cusolverDnDpotrfBatched(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol_array, ni, d_grp_infos,
              static_cast<int>(bsz)));
          check_chol_lower_batched_kernel<double>
              <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, n, 1.0e-30, d_grp_infos, d_orig_idx, d_oks, bsz);
          const double one = 1.0;
          FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const double* const*>(d_chol_array),
              ni, d_x_array, ni, static_cast<int>(bsz)));
          FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
              ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
              CUBLAS_DIAG_NON_UNIT, ni, ni, &one, const_cast<const double* const*>(d_chol_array),
              ni, d_x_array, ni, static_cast<int>(bsz)));
        }

        symmetrize_cast_batched_kernel<T, T>
            <<<dim3(blk, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                const_cast<const T* const*>(d_x_array), d_out_array, n, bsz);
      } else {
        DeviceArenaScope work_scope(ctx.arena());
        int lwork = 0;
        const T* const* x_check_ptrs =
            dg.chol_only ? nullptr : const_cast<const T* const*>(d_x_array);
        if constexpr (std::is_same_v<T, float>) {
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, mats[dg.indices[0]].d_chol, ni, &lwork));
          float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));
          const float one = 1.0f;
          for (std::size_t g = 0; g < bsz; ++g) {
            PendingMat& pm = mats[dg.indices[g]];
            FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni,
                                                     pm.d_chol, ni, d_work, lwork,
                                                     d_grp_infos + g));
            if (!dg.chol_only) {
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
            }
          }
          const unsigned int chk_blks = std::min<unsigned int>(blk, 512u);
          check_chol_lower_large_batched_kernel<float>
              <<<dim3(chk_blks, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, x_check_ptrs, n, 1.0e-12f,
                  d_grp_infos, d_orig_idx, d_oks, bsz);
        } else {
          FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, mats[dg.indices[0]].d_chol, ni, &lwork));
          double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
          const double one = 1.0;
          for (std::size_t g = 0; g < bsz; ++g) {
            PendingMat& pm = mats[dg.indices[g]];
            FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni,
                                                     pm.d_chol, ni, d_work, lwork,
                                                     d_grp_infos + g));
            if (!dg.chol_only) {
              FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
            }
          }
          const unsigned int chk_blks = std::min<unsigned int>(blk, 512u);
          check_chol_lower_large_batched_kernel<double>
              <<<dim3(chk_blks, static_cast<unsigned int>(bsz)), kBlockThreads, 0, ctx.stream()>>>(
                  d_chol_array, x_check_ptrs, n, 1.0e-30,
                  d_grp_infos, d_orig_idx, d_oks, bsz);
        }

        if (!dg.chol_only) {
          const unsigned int ntiles = static_cast<unsigned int>((n + 31) / 32);
          symmetrize_cast_large_tiled_kernel<T, T>
              <<<dim3(ntiles, ntiles, static_cast<unsigned int>(bsz)), dim3(32, 8), 0,
                 ctx.stream()>>>(const_cast<const T* const*>(d_x_array), d_out_array, n, bsz);
        }
      }
    }

    // 3. Single batch check of `d_oks[0..nm-1]`:
    //    - For large FP32 Kronecker factors (`n > 128`, e.g. `orbital_1e` `3200x3200` / `4800x4800`),
    //      if FP32 Gram accumulation introduced tiny negative rounding eigenvalues (`Spotrf` `info > 0`),
    //      rescue via adaptive geometric diagonal-jitter multi-SM `Spotrf` + `Strsm` (~20-100 ms instead
    //      of multi-second FP64 `Dsyevd`!).
    //    - Otherwise fall back to exact FP64 `invert_psd_scaled_fp64_on_gpu`.
    std::vector<int> h_oks_vec(nm, 1);
    {
      int* h_oks_stg = ctx.staging_ptr<int>(nm);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(h_oks_stg, d_oks, nm * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      std::memcpy(h_oks_vec.data(), h_oks_stg, nm * sizeof(int));
    }
    for (std::size_t idx = 0; idx < nm; ++idx) {
      if (h_oks_vec[idx] != 1) {
        const std::size_t p = idx / 2;
        PendingMat& ma = mats[2 * p];
        PendingMat& mg = mats[2 * p + 1];
        PendingMat& pm = mats[idx];
        SubKroneckerGpu& sk = *ma.sk;
        DeviceBuffer<T>& out_buf = pm.is_a ? pm.sk->d_inv_a_scaled : pm.sk->d_inv_g_scaled;

        if constexpr (std::is_same_v<T, float>) {
          if (pm.n > kSmallBatchCholMaxN) {
            DeviceArenaScope rescue_scope(ctx.arena());
            const double* src_f64 = pm.is_a ? sk.d_ema_a.data() : sk.d_ema_g.data();
            double* d_sc_tmp = ctx.arena().alloc<double>(3);
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(
                d_sc_tmp, d_pair_scales + 4 * p + (pm.is_a ? 0 : 2), 2 * sizeof(double),
                cudaMemcpyDeviceToDevice, ctx.stream()));
            diag_mean_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(src_f64, pm.n, d_sc_tmp + 2);
            double h_sc[3] = {0.0, 0.0, 0.0};
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sc, d_sc_tmp, 3 * sizeof(double),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();

            const double scale_m = h_sc[0];
            const double diag_m = h_sc[1];
            const double mean_eig = std::max({scale_m * std::max(h_sc[2], 0.0) + diag_m, diag_m, 1.0e-12});
            const int ni = static_cast<int>(pm.n);
            const std::size_t nn = pm.n * pm.n;
            const unsigned int blk_nn = static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);
            const unsigned int ntiles = static_cast<unsigned int>((pm.n + 31) / 32);
            if (d_info_.size() < 2) d_info_.resize(2, false, ctx.stream());

            int lwork = 0;
            FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(
                ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, pm.d_chol, ni, &lwork));
            float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));

            // Jump first rescue jitter above FP32 `syrk` nullspace rounding noise
            // (`~ eps_fp32 * tr(G_hat) = 1.2e-7 * n * mean_eig`, up to `~2e-6 * n * mean_eig`
            // when a single determinant dominates) so rank-deficient `3200^2`/`4800^2` factors
            // succeed on the first rescue `Spotrf` instead of 4 failed geometric steps:
            const double rel_j0 = std::max(1.0e-3, 2.5e-6 * static_cast<double>(pm.n));
            const double rel_jitters[4] = {
                rel_j0,
                std::min(10.0 * rel_j0, 1.0),
                std::min(100.0 * rel_j0, 1.0),
                1.0,
            };
            bool rescued = false;
            double prev_j = 0.0;
            for (double rel_j : rel_jitters) {
              if (rel_j <= prev_j) continue;
              prev_j = rel_j;
              const double h_try[2] = {scale_m, diag_m + rel_j * mean_eig};
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sc_tmp, h_try, 2 * sizeof(double),
                                                  cudaMemcpyHostToDevice, ctx.stream()));
              pi_symmetrize_scale_large_tiled_kernel<float>
                  <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                      src_f64, pm.n, d_sc_tmp, pm.d_chol);
              FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni,
                                                       pm.d_chol, ni, d_work, lwork,
                                                       d_info_.data()));
              if (pm.chol_only) {
                fill_const_kernel<int><<<1, 1, 0, ctx.stream()>>>(d_info_.data() + 1, 1, 1);
                check_chol_lower_single_large_kernel<float>
                    <<<std::min<unsigned int>(blk_nn, 512u), kBlockThreads, 0, ctx.stream()>>>(
                        pm.d_chol, pm.n, 1.0e-12f, d_info_.data(), d_info_.data() + 1);
                int h_res[2] = {-1, 0};
                FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_res, d_info_.data(), 2 * sizeof(int),
                                                    cudaMemcpyDeviceToHost, ctx.stream()));
                ctx.synchronize();
                if (h_res[0] == 0 && h_res[1] == 1) {
                  rescued = true;
                  break;
                }
                continue;
              }

              int h_info = -1;
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_info, d_info_.data(), sizeof(int),
                                                  cudaMemcpyDeviceToHost, ctx.stream()));
              ctx.synchronize();
              if (h_info != 0) continue;

              set_scaled_identity_single_kernel<float>
                  <<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(
                      pm.d_X, pm.n, static_cast<float>(pm.inv_sqrt_s));
              const float one = 1.0f;
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT,
                                                CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                                CUBLAS_DIAG_NON_UNIT, ni, ni, &one, pm.d_chol, ni,
                                                pm.d_X, ni));
              fill_const_kernel<int><<<1, 1, 0, ctx.stream()>>>(d_info_.data() + 1, 1, 1);
              check_array_finite_multi_cta_kernel<float>
                  <<<std::min<unsigned int>(blk_nn, 512u), kBlockThreads, 0, ctx.stream()>>>(
                      pm.d_X, nn, d_info_.data() + 1);
              int h_fin = 0;
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_fin, d_info_.data() + 1, sizeof(int),
                                                  cudaMemcpyDeviceToHost, ctx.stream()));
              ctx.synchronize();
              if (h_fin == 1) {
                symmetrize_cast_single_large_tiled_kernel<float, float>
                    <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                        pm.d_X, out_buf.data(), pm.n);
                rescued = true;
                break;
              }
            }
            if (rescued) continue;
          }
        }

        DeviceArenaScope fb_scope(ctx.arena());
        double* d_hat_f64 = ctx.arena().alloc<double>(pm.n * pm.n);
        if (pm.n > kSmallBatchCholMaxN) {
          const double* src_f64 = pm.is_a ? sk.d_ema_a.data() : sk.d_ema_g.data();
          const unsigned int ntiles = static_cast<unsigned int>((pm.n + 31) / 32);
          pi_symmetrize_scale_large_tiled_kernel<double>
              <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(
                  src_f64, pm.n, d_pair_scales + 4 * p + (pm.is_a ? 0 : 2), d_hat_f64);
        } else {
          const double s = 1.0 / (ma.inv_sqrt_s * ma.inv_sqrt_s);
          double* d_other_f64 = ctx.arena().alloc<double>((pm.is_a ? mg.n : ma.n) * (pm.is_a ? mg.n : ma.n));
          pi_adjusted_2d_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
              sk.d_ema_a.data(), ma.n, sk.d_ema_g.data(), mg.n, id_safe / s,
              pm.is_a ? d_hat_f64 : d_other_f64, pm.is_a ? d_other_f64 : d_hat_f64);
        }
        invert_psd_scaled_fp64_on_gpu<T>(ctx, d_hat_f64, pm.n, pm.inv_sqrt_s, out_buf, d_info_);
      }
    }
  }
  inverses_ready_ = true;
}

template <typename T>
void GpuKfacOptimizer<T>::apply_inverse(CudaContext& ctx, const T* d_grad_in, T* d_precond_out) {
  assert(inverses_ready_);
  if (num_params_ == 0) return;

  const double id_safe = std::max(last_identity_weight_, 1.0e-30);
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  apply_uncovered_inv_kernel<T><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_grad_in, d_precond_out, d_covered_mask_.data(), num_params_, static_cast<T>(1.0 / id_safe));

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      DeviceArenaScope scope(ctx.arena());
      if (!m.has_bias) {
        if (g_is_chol) {
          T* d_dst = (d_grad_in == d_precond_out) ? ctx.arena().alloc<T>(sk.d_a * sk.d_g)
                                                  : (d_precond_out + m.offset);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_grad_in + m.offset,
                        sk.d_g, T(0), d_dst, sk.d_g);
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, sk.d_a,
                                            inv_sqrt_s, d_dst);
          if (d_dst != d_precond_out + m.offset) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_precond_out + m.offset, d_dst,
                                                sk.d_a * sk.d_g * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          }
        } else {
          T* d_tmp = ctx.arena().alloc<T>(sk.d_a * sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_grad_in + m.offset,
                        sk.d_g, T(0), d_tmp, sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_tmp, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0),
                        d_precond_out + m.offset, sk.d_g);
        }
      } else {
        const std::size_t tot = sk.d_a * sk.d_g;
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_Gtheta = ctx.arena().alloc<T>(tot);
        T* d_Ptheta = ctx.arena().alloc<T>(tot);
        pack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_grad_in, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_Gtheta);
        if (g_is_chol) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Gtheta, sk.d_g, T(0),
                        d_Ptheta, sk.d_g);
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, sk.d_a,
                                            inv_sqrt_s, d_Ptheta);
        } else {
          T* d_tmp = ctx.arena().alloc<T>(tot);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Gtheta, sk.d_g, T(0),
                        d_tmp, sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_tmp, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0),
                        d_Ptheta, sk.d_g);
        }
        unpack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_Ptheta, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_precond_out);
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
        DeviceArenaScope scope(ctx.arena());
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_Sin = ctx.arena().alloc<T>(tot);
        T* d_Sout = ctx.arena().alloc<T>(tot);
        pack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_grad_in, m.offset, n_atoms, j, n_orb, d_Sin);
        if (g_is_chol) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Sin, sk.d_g, T(0), d_Sout,
                        sk.d_g);
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, sk.d_a,
                                            inv_sqrt_s, d_Sout);
        } else {
          T* d_tmp = ctx.arena().alloc<T>(tot);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                        sk.d_a, T(1), sk.d_inv_a_scaled.data(), sk.d_a, d_Sin, sk.d_g, T(0), d_tmp,
                        sk.d_g);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_tmp, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0), d_Sout,
                        sk.d_g);
        }
        unpack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_Sout, m.offset, n_atoms, j, n_orb, d_precond_out);
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        apply_diag_block_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_grad_in, st.d_inv_diag.data(), d_precond_out, m.offset, len);
      }
    }
  }
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuKfacOptimizer<T>::step(
    CudaContext& ctx,
    T* d_params_inout,
    const T* d_grad,
    const std::vector<GpuKfacBlockInput<T>>& block_inputs,
    std::size_t batch_walkers,
    double loss_re,
    double variance) {
  if (!initialized_ || d_velocities_.size() != num_params_) {
    init(ctx, blocks_, num_params_);
  }

  const double lr_t = cfg_.lr.eval(step_);
  const double damp = cfg_.damping;
  const double id_weight = damp + cfg_.l2_reg;

  if (!block_inputs.empty() && batch_walkers > 0 &&
      (step_ % std::max(cfg_.cov_update_every, 1) == 0)) {
    update_ema(ctx, block_inputs, cfg_.cov_ema_decay);
  }

  if (!inverses_ready_ || step_ == 0 || (step_ % std::max(cfg_.invert_every, 1) == 0)) {
    update_inverses(ctx, id_weight);
  }

  apply_inverse(ctx, d_grad, d_pgrad_.data());

  double metrics[3] = {0.0, 1.0, 0.0};
  if (num_params_ > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params_);
    double* d_part = ctx.arena().alloc<double>(nb);
    compute_clip<true>(ctx, num_params_, d_pgrad_.data(), d_grad, cfg_.norm_constraint,
                       lr_t, d_scalars_.data(), d_part);
    kfac_momentum_update_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_velocities_.data(), d_pgrad_.data(), num_params_, -lr_t,
        d_scalars_.data() + 1, cfg_.momentum, d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(metrics, 3, ctx.stream());
    ctx.synchronize();
  }

  data_seen_ += batch_walkers;

  ferminet::opt::OptimizerStepStats stats;
  stats.step = step_;
  stats.loss_re = loss_re;
  stats.variance = variance;
  stats.learning_rate = lr_t;
  stats.damping = damp;
  stats.momentum = cfg_.momentum;
  stats.trust_scale = metrics[1];
  stats.norm_constraint = cfg_.norm_constraint;
  stats.precond_norm_sq = metrics[2];
  stats.step_norm = std::sqrt(std::max(metrics[0], 0.0));

  ++step_;
  return stats;
}

template <typename T>
void GpuKfacOptimizer<T>::download_velocities(CudaContext& ctx, double* host_vel_out) const {
  if (num_params_ == 0) return;
  if constexpr (std::is_same_v<T, double>) {
    d_velocities_.download(host_vel_out, num_params_, ctx.stream());
    ctx.synchronize();
  } else {
    std::vector<float> tmp(num_params_);
    d_velocities_.download(tmp.data(), num_params_, ctx.stream());
    ctx.synchronize();
    for (std::size_t j = 0; j < num_params_; ++j) host_vel_out[j] = static_cast<double>(tmp[j]);
  }
}

template <typename T>
void GpuKfacOptimizer<T>::upload_velocities(CudaContext& ctx, const double* host_vel_in) {
  if (num_params_ == 0) return;
  if constexpr (std::is_same_v<T, double>) {
    d_velocities_.upload(host_vel_in, num_params_, ctx.stream());
  } else {
    std::vector<float> tmp(num_params_);
    for (std::size_t j = 0; j < num_params_; ++j) tmp[j] = static_cast<float>(host_vel_in[j]);
    d_velocities_.upload(tmp.data(), num_params_, ctx.stream());
  }
}

template <typename T>
void GpuKfacOptimizer<T>::reset_velocity(CudaContext& ctx) {
  if (num_params_ > 0 && d_velocities_.size() == num_params_) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_velocities_.data(), 0, num_params_ * sizeof(T), ctx.stream()));
  }
}

namespace {

// -----------------------------------------------------------------------------
// Batched Kronecker Pack/Unpack & EKFAC Eigenbasis Kernels (EK-SPRING v2 & K-SPRING)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void pack_dense_batch_kernel(ConstDeviceMatrixView<T> O_m_x_p,
                                        std::size_t w_off,
                                        std::size_t b_off,
                                        bool has_bias,
                                        std::size_t d_in,
                                        std::size_t d_out,
                                        T* mat_out_m_x_da_x_dg) {
  const std::size_t m = blockIdx.y;
  const std::size_t d_a = d_in + (has_bias ? 1 : 0);
  const std::size_t tot = d_a * d_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= O_m_x_p.rows() || idx >= tot) return;
  const T* row = O_m_x_p.row_ptr(m);
  const std::size_t w_sz = d_in * d_out;
  T* dst = mat_out_m_x_da_x_dg + m * tot;
  if (idx < w_sz) {
    dst[idx] = row[w_off + idx];
  } else {
    dst[idx] = row[b_off + (idx - w_sz)];
  }
}

template <typename T>
__global__ void unpack_dense_batch_kernel(const T* mat_in_m_x_da_x_dg,
                                          std::size_t M,
                                          std::size_t w_off,
                                          std::size_t b_off,
                                          bool has_bias,
                                          std::size_t d_in,
                                          std::size_t d_out,
                                          DeviceMatrixView<T> Z_m_x_p) {
  const std::size_t m = blockIdx.y;
  const std::size_t d_a = d_in + (has_bias ? 1 : 0);
  const std::size_t tot = d_a * d_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= tot) return;
  const T* src = mat_in_m_x_da_x_dg + m * tot;
  T* row = Z_m_x_p.row_ptr(m);
  const std::size_t w_sz = d_in * d_out;
  if (idx < w_sz) {
    row[w_off + idx] = src[idx];
  } else {
    row[b_off + (idx - w_sz)] = src[idx];
  }
}

template <typename T>
__global__ void pack_qmc_atom_batch_kernel(ConstDeviceMatrixView<T> O_m_x_p,
                                           std::size_t offset,
                                           std::size_t n_atoms,
                                           std::size_t atom_j,
                                           std::size_t n_orb,
                                           T* s_out_m_x_3_x_3norb) {
  const std::size_t m_row = blockIdx.y;
  const std::size_t d_g = 3 * n_orb;
  const std::size_t tot = 3 * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m_row >= O_m_x_p.rows() || idx >= tot) return;
  const std::size_t k = idx / d_g;
  const std::size_t col = idx % d_g;
  const std::size_t m = col / n_orb;
  const std::size_t orb = col % n_orb;
  const T* row = O_m_x_p.row_ptr(m_row);
  s_out_m_x_3_x_3norb[m_row * tot + idx] =
      row[offset + ((k * 3 + m) * n_atoms + atom_j) * n_orb + orb];
}

template <typename T>
__global__ void unpack_qmc_atom_batch_kernel(const T* s_in_m_x_3_x_3norb,
                                             std::size_t M,
                                             std::size_t offset,
                                             std::size_t n_atoms,
                                             std::size_t atom_j,
                                             std::size_t n_orb,
                                             DeviceMatrixView<T> Z_m_x_p) {
  const std::size_t m_row = blockIdx.y;
  const std::size_t d_g = 3 * n_orb;
  const std::size_t tot = 3 * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m_row >= M || idx >= tot) return;
  const std::size_t k = idx / d_g;
  const std::size_t col = idx % d_g;
  const std::size_t m = col / n_orb;
  const std::size_t orb = col % n_orb;
  T* row = Z_m_x_p.row_ptr(m_row);
  row[offset + ((k * 3 + m) * n_atoms + atom_j) * n_orb + orb] =
      s_in_m_x_3_x_3norb[m_row * tot + idx];
}

template <typename T>
__global__ void apply_uncovered_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                             DeviceMatrixView<T> Z_out,
                                             const std::uint8_t* covered_mask,
                                             T inv_uncov) {
  const std::size_t m = blockIdx.y;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= O_in.rows() || j >= O_in.cols()) return;
  if (covered_mask[j] == 0) {
    Z_out(m, j) = inv_uncov * O_in(m, j);
  }
}

template <typename T>
__global__ void apply_diag_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                        const T* inv_diag,
                                        DeviceMatrixView<T> Z_out,
                                        std::size_t offset,
                                        std::size_t len) {
  const std::size_t m = blockIdx.y;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= O_in.rows() || idx >= len) return;
  Z_out(m, offset + idx) = inv_diag[idx] * O_in(m, offset + idx);
}

template <typename T>
__global__ void copy_matrix_kernel(ConstDeviceMatrixView<T> src, DeviceMatrixView<T> dst) {
  const std::size_t m = blockIdx.y;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m < src.rows() && j < src.cols()) {
    dst(m, j) = src(m, j);
  }
}

template <typename T>
__global__ void apply_damped_diag_fwd_kernel(const T* vec_in,
                                             const double* ema_diag,
                                             T* fv_out,
                                             std::size_t offset,
                                             std::size_t len,
                                             double s_scale,
                                             double id_w) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < len) {
    const double d = s_scale * ema_diag[idx] + id_w;
    fv_out[offset + idx] = static_cast<T>(d * static_cast<double>(vec_in[offset + idx]));
  }
}

__global__ void symmetrize_f64_inplace_kernel(const double* src, double* dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n) return;
  const std::size_t r = idx / n;
  const std::size_t c = idx % n;
  dst[idx] = 0.5 * (src[r * n + c] + src[c * n + r]);
}

__global__ void clamp_nonneg_f64_kernel(double* x, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    x[idx] = (isfinite(x[idx]) && x[idx] > 0.0) ? x[idx] : 0.0;
  }
}

__global__ void calibrate_ekfac_floor_f64_kernel(const double* ekfac_hat,
                                                 const double* kfac_diag,
                                                 double* out,
                                                 std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = fmax(ekfac_hat[j], kfac_diag[j]);
  }
}

template <typename T>
__global__ void flip_matrix_col_signs_kernel(T* mat, std::size_t n, const T* col_signs) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n) return;
  const std::size_t c = idx % n;
  mat[idx] *= col_signs[c];
}

}  // namespace

template <typename T>
void GpuKfacOptimizer<T>::apply_inverse_batch(CudaContext& ctx,
                                              ConstDeviceMatrixView<T> d_O_in,
                                              DeviceMatrixView<T> d_Z_out) {
  assert(inverses_ready_);
  const std::size_t M = d_O_in.rows();
  if (M == 0 || num_params_ == 0) return;

  const double id_safe = std::max(last_identity_weight_, 1.0e-30);
  {
    const unsigned int x_blk =
        static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
    const dim3 grid(x_blk, static_cast<unsigned int>(M));
    apply_uncovered_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_in, d_Z_out, d_covered_mask_.data(), static_cast<T>(1.0 / id_safe));
  }

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      DeviceArenaScope scope(ctx.arena());
      const std::size_t tot = sk.d_a * sk.d_g;
      T* d_Gtheta = ctx.arena().alloc<T>(M * tot);
      T* d_Ptheta = ctx.arena().alloc<T>(M * tot);
      const unsigned int x_blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
      const dim3 grid(x_blk, static_cast<unsigned int>(M));
      pack_dense_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_in, m.offset, m.bias_offset, m.has_bias, m.in_dim, m.out_dim, d_Gtheta);
      // 1. Right-apply `s^{-1/2} * G_hat^{-1}` across all `M * d_a` rows:
      T* d_mid = nullptr;
      if (g_is_chol) {
        solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, M * sk.d_a,
                                          inv_sqrt_s, d_Gtheta);
        d_mid = d_Gtheta;
      } else {
        T* d_tmp = ctx.arena().alloc<T>(M * tot);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, M * sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_Gtheta, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0), d_tmp,
                      sk.d_g);
        d_mid = d_tmp;
      }
      // 2. Left-multiply each `[d_a, d_g]` by `inv_a` in ONE strided-batched GEMM:
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g, sk.d_a, T(1),
          sk.d_inv_a_scaled.data(), sk.d_a, 0LL, d_mid, sk.d_g, static_cast<long long>(tot), T(0),
          d_Ptheta, sk.d_g, static_cast<long long>(tot), M);
      unpack_dense_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_Ptheta, M, m.offset, m.bias_offset, m.has_bias, m.in_dim, m.out_dim, d_Z_out);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      const double inv_sqrt_s = 1.0 / std::sqrt(m.fixed_scale());
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        const bool g_is_chol = (sk.d_inv_g_scaled.size() == sk.d_g * sk.d_g + 1);
        DeviceArenaScope scope(ctx.arena());
        T* d_Sin = ctx.arena().alloc<T>(M * tot);
        T* d_Sout = ctx.arena().alloc<T>(M * tot);
        const unsigned int x_blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(x_blk, static_cast<unsigned int>(M));
        pack_qmc_atom_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_O_in, m.offset, n_atoms, j, n_orb, d_Sin);
        T* d_mid = nullptr;
        if (g_is_chol) {
          solve_chol_upper_right_inplace<T>(ctx, sk.d_inv_g_scaled.data(), sk.d_g, M * sk.d_a,
                                            inv_sqrt_s, d_Sin);
          d_mid = d_Sin;
        } else {
          T* d_tmp = ctx.arena().alloc<T>(M * tot);
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, M * sk.d_a, sk.d_g,
                        sk.d_g, T(1), d_Sin, sk.d_g, sk.d_inv_g_scaled.data(), sk.d_g, T(0), d_tmp,
                        sk.d_g);
          d_mid = d_tmp;
        }
        blas::gemm_strided_batched<T>(
            ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g, sk.d_a, T(1),
            sk.d_inv_a_scaled.data(), sk.d_a, 0LL, d_mid, sk.d_g, static_cast<long long>(tot), T(0),
            d_Sout, sk.d_g, static_cast<long long>(tot), M);
        unpack_qmc_atom_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_Sout, M, m.offset, n_atoms, j, n_orb, d_Z_out);
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int x_blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(x_blk, static_cast<unsigned int>(M));
        apply_diag_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_O_in, st.d_inv_diag.data(), d_Z_out, m.offset, len);
      }
    }
  }
}

template <typename T>
void GpuKfacOptimizer<T>::apply_damped_forward(CudaContext& ctx,
                                               const T* d_vec_in,
                                               T* d_fv_out,
                                               double identity_weight) const {
  if (num_params_ == 0) return;
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  apply_uncovered_inv_kernel<T><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_vec_in, d_fv_out, d_covered_mask_.data(), num_params_, static_cast<T>(identity_weight));

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    const double s = m.fixed_scale();
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      DeviceArenaScope scope(ctx.arena());
      const std::size_t tot = sk.d_a * sk.d_g;
      const unsigned int blk_a = static_cast<unsigned int>((sk.d_a * sk.d_a + kBlockThreads - 1) / kBlockThreads);
      const unsigned int blk_g = static_cast<unsigned int>((sk.d_g * sk.d_g + kBlockThreads - 1) / kBlockThreads);
      const unsigned int blk_t = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
      T* d_A_t = ctx.arena().alloc<T>(sk.d_a * sk.d_a);
      T* d_G_t = ctx.arena().alloc<T>(sk.d_g * sk.d_g);
      cast_vec_kernel<double, T><<<blk_a, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_a.data(), d_A_t, sk.d_a * sk.d_a);
      cast_vec_kernel<double, T><<<blk_g, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_g.data(), d_G_t, sk.d_g * sk.d_g);

      T* d_V = ctx.arena().alloc<T>(tot);
      T* d_tmp = ctx.arena().alloc<T>(tot);
      T* d_Out = ctx.arena().alloc<T>(tot);
      if (!m.has_bias) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_V, d_vec_in + m.offset, tot * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        pack_dense_with_bias_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_vec_in, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_V);
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_Out, d_V, tot * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                    sk.d_a, static_cast<T>(s), d_A_t, sk.d_a, d_V, sk.d_g, T(0), d_tmp, sk.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                    sk.d_g, T(1), d_tmp, sk.d_g, d_G_t, sk.d_g, static_cast<T>(identity_weight),
                    d_Out, sk.d_g);
      if (!m.has_bias) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_fv_out + m.offset, d_Out, tot * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        unpack_dense_with_bias_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_Out, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_fv_out);
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        DeviceArenaScope scope(ctx.arena());
        const unsigned int blk_a = static_cast<unsigned int>((sk.d_a * sk.d_a + kBlockThreads - 1) / kBlockThreads);
        const unsigned int blk_g = static_cast<unsigned int>((sk.d_g * sk.d_g + kBlockThreads - 1) / kBlockThreads);
        const unsigned int blk_t = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_A_t = ctx.arena().alloc<T>(sk.d_a * sk.d_a);
        T* d_G_t = ctx.arena().alloc<T>(sk.d_g * sk.d_g);
        cast_vec_kernel<double, T><<<blk_a, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_a.data(), d_A_t, sk.d_a * sk.d_a);
        cast_vec_kernel<double, T><<<blk_g, kBlockThreads, 0, ctx.stream()>>>(sk.d_ema_g.data(), d_G_t, sk.d_g * sk.d_g);
        T* d_V = ctx.arena().alloc<T>(tot);
        T* d_tmp = ctx.arena().alloc<T>(tot);
        T* d_Out = ctx.arena().alloc<T>(tot);
        pack_qmc_atom_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_vec_in, m.offset, n_atoms, j, n_orb, d_V);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_Out, d_V, tot * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, static_cast<T>(s), d_A_t, sk.d_a, d_V, sk.d_g, T(0), d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, d_G_t, sk.d_g, static_cast<T>(identity_weight),
                      d_Out, sk.d_g);
        unpack_qmc_atom_kernel<T><<<blk_t, kBlockThreads, 0, ctx.stream()>>>(
            d_Out, m.offset, n_atoms, j, n_orb, d_fv_out);
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        apply_damped_diag_fwd_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_vec_in, st.d_ema_diag.data(), d_fv_out, m.offset, len, s, identity_weight);
      }
    }
  }
}

namespace {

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

// Offsets are shape-dependent; only the arena base addresses change at each projection.
template <typename T>
__global__ void projection_pointers_kernel(const std::size_t* offsets, std::size_t count,
                                            std::size_t stride, const T* in, T* tmp, T* out,
                                            T* out2, T** ptrs) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const std::size_t off = offsets[i];
  ptrs[i] = const_cast<T*>(in + off);
  ptrs[count + i] = tmp + off;
  ptrs[2 * count + i] = (out2 && off >= stride) ? out2 + (off - stride) : out + off;
}

template <typename T>
T** projection_pointers(CudaContext& ctx, const DeviceBuffer<std::size_t>& offsets,
                        std::size_t stride, const T* in, T* tmp, T* out, T* out2 = nullptr) {
  const std::size_t n = offsets.size() / 3;
  const std::size_t count = out2 ? 2 * n : n;
  T** ptrs = ctx.arena().alloc<T*>(3 * count);
  projection_pointers_kernel<<<(count + 255) / 256, 256, 0, ctx.stream()>>>(
      offsets.data() + (out2 ? n : 0), count, stride, in, tmp, out, out2, ptrs);
  return ptrs;
}

template <typename Task>
__global__ void eig_1x1_batched_kernel(const Task* items, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto it = items[i];
  const double raw = it.d_ema[0];
  const double clamped = (isfinite(raw) && raw > 0.0) ? raw : 0.0;
  it.d_q_out[0] = 1;
  it.d_s_out[0] = clamped;
  it.d_mean_out[0] = clamped;
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12060)
/// Scale the negative diagonal sentinel separating padding from physical eigenvalues.
template <typename Task>
__global__ void compute_eig_scales_batched_f64_kernel(const Task* tasks,
                                                      std::size_t bsz,
                                                      double* scales_out) {
  __shared__ double smem[8];
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= bsz) return;
  const std::size_t n = tasks[b].n;
  const double* src = tasks[b].d_ema;
  double tr_loc = 0.0;
  double mx_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    const double d = src[i * n + i];
    if (isfinite(d)) {
      if (d > 0.0) tr_loc += d;
      const double ad = fabs(d);
      if (ad > mx_loc) mx_loc = ad;
    }
  }
  const double tr = block_sum_f64(tr_loc, smem);
  for (int off = 16; off > 0; off >>= 1) {
    mx_loc = fmax(mx_loc, __shfl_xor_sync(kFullWarpMask, mx_loc, off));
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) smem[wid] = mx_loc;
  __syncthreads();
  if (threadIdx.x == 0) {
    double gmx = smem[0];
    const int nw = blockDim.x >> 5;
    for (int w = 1; w < nw; ++w) gmx = fmax(gmx, smem[w]);
    const double mean_d = (n > 0) ? (tr / static_cast<double>(n)) : 0.0;
    scales_out[b] = fmax(fmax(mean_d, gmx), 1.0e-30);
  }
}

/// Bucket-padded symmetric pack (`n <= n_pad`): embeds `A` (`n x n`) in top-left and `-10*scale*I`
/// on the remaining diagonal `[n..n_pad)` so ALL matrices in a size bucket run in ONE `XsyevBatched`!
template <typename Task>
__global__ void symmetrize_pack_batched_f64_kernel(const Task* tasks,
                                                   const double* scales,
                                                   double* packed_out,
                                                   std::size_t n_pad,
                                                   std::size_t bsz) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nn = n_pad * n_pad;
  if (b >= bsz || idx >= nn) return;
  const std::size_t n = tasks[b].n;
  const std::size_t r = idx / n_pad;
  const std::size_t c = idx % n_pad;
  if (r < n && c < n) {
    const double* src = tasks[b].d_ema;
    packed_out[b * nn + idx] = 0.5 * (src[r * n + c] + src[c * n + r]);
  } else if (r == c) {
    packed_out[b * nn + idx] = -10.0 * scales[b];
  } else {
    packed_out[b * nn + idx] = 0.0;
  }
}

template <typename DstT, typename Task>
__global__ void unpack_eig_q_batched_kernel(const double* packed_cm,
                                            const Task* tasks,
                                            std::size_t n_pad,
                                            std::size_t bsz) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= bsz) return;
  const std::size_t n = tasks[b].n;
  if (idx >= n * n) return;
  const std::size_t pad = n_pad - n;
  const std::size_t r = idx / n;
  const std::size_t c = idx % n;
  const std::size_t nn_pad = n_pad * n_pad;
  // Col-major column `(c + pad)` at `packed_cm[b * nn_pad + (c + pad) * n_pad + r]` -> row-major `(r, c)`.
  tasks[b].d_q_out[idx] = static_cast<DstT>(packed_cm[b * nn_pad + (c + pad) * n_pad + r]);
}

template <typename Task>
__global__ void unpack_eig_s_and_means_batched_kernel(const double* packed_w,
                                                      const double* scales,
                                                      const int* infos,
                                                      const Task* tasks,
                                                      int* fail_flags_out,
                                                      std::size_t n_pad,
                                                      std::size_t bsz) {
  __shared__ double smem[8];
  __shared__ int s_bad;
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= bsz) return;
  const std::size_t n = tasks[b].n;
  const std::size_t pad = n_pad - n;
  const double* w_all = packed_w + b * n_pad;
  const double* w_src = w_all + pad;
  if (threadIdx.x == 0) {
    int bad = (infos != nullptr && infos[b] != 0) ? 1 : 0;
    // Verify padded sentinel eigenvalues (-10 * scale) stayed strictly bracketed and separated:
    if (bad == 0 && pad > 0) {
      const double s = scales[b];
      const double w0 = static_cast<double>(w_all[0]);
      const double wp_last = static_cast<double>(w_all[pad - 1]);
      const double wr_first = (n > 0) ? static_cast<double>(w_src[0]) : 0.0;
      if (!isfinite(w0) || !isfinite(wp_last) || !isfinite(wr_first) ||
          w0 < -15.0 * s || wp_last >= -5.0 * s || (n > 0 && wr_first <= -5.0 * s)) {
        bad = 1;
      }
    }
    // For tiny rank-deficient matrices (e.g. `n <= 32` with >=2 degenerate zero eigenvalues),
    // fall back to `syevd_device<double>` to match LAPACK Householder/D&C nullspace basis!
    if (bad == 0 && n >= 2 && n <= 32) {
      const double w1 = static_cast<double>(w_src[1]);
      const double wmax = fmax(static_cast<double>(w_src[n - 1]), 1.0e-30);
      if (w1 <= 1.0e-6 * wmax) bad = 1;
    }
    s_bad = bad;
  }
  __syncthreads();

  double* s_dst = tasks[b].d_s_out;
  double sum_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    const double raw = w_src[i];
    if (!isfinite(raw)) {
      atomicOr(&s_bad, 1);
      s_dst[i] = 0.0;
    } else {
      const double v = (raw > 0.0) ? raw : 0.0;
      s_dst[i] = v;
      sum_loc += v;
    }
  }
  const double tot = block_sum_f64(sum_loc, smem);
  if (threadIdx.x == 0) {
    tasks[b].d_mean_out[0] = (n > 0) ? (tot / static_cast<double>(n)) : 0.0;
    if (fail_flags_out != nullptr) {
      fail_flags_out[b] = s_bad;
    }
  }
}
#endif

template <typename KronDesc>
__global__ void compute_kron_eig_means_from_s_kernel(const KronDesc* descs,
                                                     std::size_t num_kron,
                                                     double* means_2x_out) {
  __shared__ double smem[8];
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  if (k >= num_kron) return;
  const KronDesc d = descs[k];
  double ta = 0.0;
  for (std::size_t i = threadIdx.x; i < d.d_a; i += blockDim.x) ta += fmax(d.d_eig_s_a[i], 0.0);
  const double sa = block_sum_f64(ta, smem);
  __syncthreads();
  double tg = 0.0;
  for (std::size_t i = threadIdx.x; i < d.d_g; i += blockDim.x) tg += fmax(d.d_eig_s_g[i], 0.0);
  const double sg = block_sum_f64(tg, smem);
  if (threadIdx.x == 0) {
    means_2x_out[2 * k + 0] = (d.d_a > 0) ? (sa / static_cast<double>(d.d_a)) : 0.0;
    means_2x_out[2 * k + 1] = (d.d_g > 0) ? (sg / static_cast<double>(d.d_g)) : 0.0;
  }
}

template <typename KronDesc, typename DiagDesc, typename TileDesc>
__global__ void extract_kfac_diag_tiled_kernel(const KronDesc* kron_descs,
                                               const DiagDesc* diag_descs,
                                               const double* eig_means_2x,
                                               bool centered_marginal,
                                               const TileDesc* tiles,
                                               std::size_t num_tiles,
                                               double* kfac_diag_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  if (t.kind == 0u) {
    const KronDesc d = kron_descs[t.item_idx];
    const std::size_t dg = d.d_g;
    double s = d.scale;
    if (centered_marginal) {
      const double ta = static_cast<double>(d.d_a) * fmax(eig_means_2x[2 * t.item_idx + 0], 0.0);
      const double tg = static_cast<double>(d.d_g) * fmax(eig_means_2x[2 * t.item_idx + 1], 0.0);
      const double tr_c = sqrt(ta * tg);
      s = (tr_c > 1.0e-30) ? (1.0 / tr_c) : 0.0;
    }
    const double* sa = d.d_eig_s_a;
    const double* sg = d.d_eig_s_g;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t idx = base + i;
      const std::size_t r = idx / dg;
      const std::size_t c = idx % dg;
      const std::size_t p_idx = kron_sub_param_index(d, idx);
      kfac_diag_out[p_idx] = s * fmax(sa[r], 0.0) * fmax(sg[c], 0.0);
    }
  } else {
    const DiagDesc dd = diag_descs[t.item_idx];
    const double s = centered_marginal ? 1.0 : dd.scale;
    const double* ema = dd.d_ema_diag + base;
    double* dst = kfac_diag_out + dd.offset + base;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      dst[i] = s * fmax(ema[i], 0.0);
    }
  }
}

/// Precompute 4 scalars `[scale_a, add_a, scale_g, add_g]` per Kronecker sub-block (`scale_a < 0`
/// sentinel encodes constant `m_pi = add_a`) in 1 tiny launch (< 2 us).
template <typename KronDesc>
__global__ void compute_kron_pi_coeffs_kernel(const KronDesc* descs,
                                              const double* eig_means_2x,
                                              std::size_t num_kron,
                                              double id_w,
                                              bool centered_marginal,
                                              double* pi_coeffs_4x_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= num_kron) return;
  const KronDesc d = descs[k];
  const double n_a = eig_means_2x[2 * k + 0];
  const double n_g = eig_means_2x[2 * k + 1];

  if (centered_marginal) {
    const double ta = static_cast<double>(d.d_a) * fmax(n_a, 0.0);
    const double tg = static_cast<double>(d.d_g) * fmax(n_g, 0.0);
    const double tr_c = sqrt(ta * tg);
    if (d.d_a <= 1 || d.d_g <= 1 || tr_c <= 1.0e-30) {
      pi_coeffs_4x_out[4 * k + 0] = -1.0;
      pi_coeffs_4x_out[4 * k + 1] = id_w;
      pi_coeffs_4x_out[4 * k + 2] = 0.0;
      pi_coeffs_4x_out[4 * k + 3] = 0.0;
      return;
    }
    const double inv_sqrt_t = 1.0 / sqrt(tr_c);
    const double pi_c = sqrt(static_cast<double>(d.d_g) / static_cast<double>(d.d_a));
    const double sqrt_lam = sqrt(fmax(id_w, 1.0e-30));
    pi_coeffs_4x_out[4 * k + 0] = inv_sqrt_t;
    pi_coeffs_4x_out[4 * k + 1] = pi_c * sqrt_lam;
    pi_coeffs_4x_out[4 * k + 2] = inv_sqrt_t;
    pi_coeffs_4x_out[4 * k + 3] = (1.0 / pi_c) * sqrt_lam;
    return;
  }

  const double scale = d.scale;

  if (scale <= 1.0e-30) {
    pi_coeffs_4x_out[4 * k + 0] = -1.0;
    pi_coeffs_4x_out[4 * k + 1] = id_w;
    pi_coeffs_4x_out[4 * k + 2] = 0.0;
    pi_coeffs_4x_out[4 * k + 3] = 0.0;
    return;
  }
  const double d_safe = fmax(id_w / scale, 1.0e-30);
  if (n_a <= 0.0 || n_g <= 0.0) {
    pi_coeffs_4x_out[4 * k + 0] = -1.0;
    pi_coeffs_4x_out[4 * k + 1] = scale * d_safe;
    pi_coeffs_4x_out[4 * k + 2] = 0.0;
    pi_coeffs_4x_out[4 * k + 3] = 0.0;
    return;
  }
  const int num_non_scalars = (d.d_a > 1 ? 1 : 0) + (d.d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    pi_coeffs_4x_out[4 * k + 0] = -1.0;
    pi_coeffs_4x_out[4 * k + 1] = scale * (n_a * n_g + d_safe);
    pi_coeffs_4x_out[4 * k + 2] = 0.0;
    pi_coeffs_4x_out[4 * k + 3] = 0.0;
    return;
  }
  const double c_k = exp(0.5 * (log(n_a) + log(n_g)));
  double d_hat = sqrt(d_safe) / c_k;
  if (num_non_scalars == 1) d_hat = d_safe / (c_k * c_k);
  pi_coeffs_4x_out[4 * k + 0] = (d.d_a == 1) ? 0.0 : (c_k / n_a);
  pi_coeffs_4x_out[4 * k + 1] = (d.d_a == 1) ? c_k : (c_k * d_hat);
  pi_coeffs_4x_out[4 * k + 2] = (d.d_g == 1) ? 0.0 : (c_k / n_g);
  pi_coeffs_4x_out[4 * k + 3] = (d.d_g == 1) ? c_k : (c_k * d_hat);
}

template <typename KronDesc, typename DiagDesc, typename TileDesc>
__global__ void compute_m_cross_tiled_kernel(const KronDesc* kron_descs,
                                             const DiagDesc* diag_descs,
                                             const double* pi_coeffs_4x,
                                             const TileDesc* tiles,
                                             std::size_t num_tiles,
                                             const double* kfac_diag,
                                             double id_w,
                                             const double* cal_ratios_opt,
                                             bool centered_marginal,
                                             double* m_cross_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  if (t.kind != 0u) {
    if (centered_marginal) return;
    const DiagDesc dd = diag_descs[t.item_idx];
    const double s = dd.scale;
    const double* ema = dd.d_ema_diag + base;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t p_idx = dd.offset + base + i;
      const double mpi = s * fmax(ema[i], 0.0) + id_w;
      m_cross_out[p_idx] = fmax(mpi - kfac_diag[p_idx], id_w);
    }
    return;
  }
  const std::size_t k = t.item_idx;
  const KronDesc d = kron_descs[k];
  const double sc_a = pi_coeffs_4x[4 * k + 0];
  const double add_a = pi_coeffs_4x[4 * k + 1];
  const double sc_g = pi_coeffs_4x[4 * k + 2];
  const double add_g = pi_coeffs_4x[4 * k + 3];
  const double inv_r =
      (!centered_marginal && cal_ratios_opt != nullptr) ? cal_ratios_opt[d.cal_idx] : -1.0;
  const double pi_scale = (inv_r >= 0.0) ? sqrt(inv_r) : 1.0;

  if (sc_a < 0.0) {
    const double mpi = add_a;
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t p_idx = kron_sub_param_index(d, base + i);
      const double raw = fmax(mpi - kfac_diag[p_idx], id_w);
      m_cross_out[p_idx] = pi_scale * fmax(raw - id_w, 0.0) + id_w;
    }
    return;
  }

  const std::size_t dg = d.d_g;
  const double scale = d.scale;
  const double* sa = d.d_eig_s_a;
  const double* sg = d.d_eig_s_g;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t idx = base + i;
    const std::size_t r = idx / dg;
    const std::size_t c = idx % dg;
    const double va = (d.d_a == 1) ? add_a : (fmax(sa[r], 0.0) * sc_a + add_a);
    const double vg = (d.d_g == 1) ? add_g : (fmax(sg[c], 0.0) * sc_g + add_g);
    const double mpi = scale * va * vg;
    const std::size_t p_idx = kron_sub_param_index(d, idx);
    const double raw = fmax(mpi - kfac_diag[p_idx], id_w);
    m_cross_out[p_idx] = pi_scale * fmax(raw - id_w, 0.0) + id_w;
  }
}

template <typename CalDesc, typename TileDesc>
__global__ void calibrate_ekfac_trace_sum_tiled_kernel(const CalDesc* cal_blocks,
                                                       const TileDesc* tiles,
                                                       std::size_t num_tiles,
                                                       const double* ekfac_hat,
                                                       const double* kfac_diag,
                                                       double* tile_partials_2x) {
  __shared__ double smem[8];
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const CalDesc cb = cal_blocks[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  double tr_k = 0.0;
  double tr_e = 0.0;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t idx = base + i;
    const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
    tr_k += kfac_diag[p_idx];
    tr_e += ekfac_hat[p_idx];
  }
  const double sum_k = block_sum_f64(tr_k, smem);
  __syncthreads();
  const double sum_e = block_sum_f64(tr_e, smem);
  if (threadIdx.x == 0) {
    tile_partials_2x[2 * tid + 0] = sum_k;
    tile_partials_2x[2 * tid + 1] = sum_e;
  }
}

template <typename CalDesc, typename TileDesc>
__global__ void calibrate_ekfac_finalize_ratios_kernel(const CalDesc* cal_blocks,
                                                       std::size_t num_blocks,
                                                       const TileDesc* tiles,
                                                       std::size_t num_tiles,
                                                       const double* tile_partials_2x,
                                                       bool centered_shrink,
                                                       double* ratios_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= num_blocks) return;
  const CalDesc cb = cal_blocks[b];
  if (centered_shrink) {
    if (cb.is_kron == 0 || cb.l1 + cb.l2 == 0) {
      ratios_out[b] = -1.0;
      return;
    }
  } else if (cb.l1 + cb.l2 <= 1) {
    ratios_out[b] = -1.0;
    return;
  }
  double tr_k = 0.0;
  double tr_e = 0.0;
  // Tiles are sorted by `item_idx`; binary search start of block `b`:
  std::size_t lo = 0, hi = num_tiles;
  while (lo < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (tiles[mid].item_idx < b) lo = mid + 1;
    else hi = mid;
  }
  for (std::size_t ti = lo; ti < num_tiles && tiles[ti].item_idx == b; ++ti) {
    tr_k += tile_partials_2x[2 * ti + 0];
    tr_e += tile_partials_2x[2 * ti + 1];
  }
  if (centered_shrink) {
    ratios_out[b] = (tr_k > 1.0e-30 && tr_e > 0.0) ? (tr_e / tr_k) : -1.0;
  } else {
    const bool safe = (tr_e > 1.0e-12 * fmax(tr_k, 1.0));
    ratios_out[b] = safe ? (tr_k / fmax(tr_e, 1.0e-30)) : -1.0;
  }
}

template <typename CalDesc, typename TileDesc>
__global__ void calibrate_ekfac_trace_apply_tiled_kernel(const CalDesc* cal_blocks,
                                                         const TileDesc* tiles,
                                                         std::size_t num_tiles,
                                                         const double* ratios,
                                                         const double* ekfac_hat,
                                                         const double* kfac_diag,
                                                         bool centered_shrink,
                                                         double shrink_tau,
                                                         bool has_centered_diag,
                                                         double* out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  const CalDesc cb = cal_blocks[t.item_idx];
  const double r = ratios[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  if (centered_shrink) {
    if (cb.is_kron != 0) {
      for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        const std::size_t idx = base + i;
        const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
        const double ek = ekfac_hat[p_idx];
        out[p_idx] = (r >= 0.0) ? ((1.0 - shrink_tau) * ek + shrink_tau * (kfac_diag[p_idx] * r)) : ek;
      }
    } else {
      for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        const std::size_t idx = base + i;
        const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
        const double ek = ekfac_hat[p_idx];
        const double kf = kfac_diag[p_idx];
        out[p_idx] = (has_centered_diag && kf > 0.0) ? (0.5 * ek + 0.5 * (0.5 * kf)) : ek;
      }
    }
    return;
  }
  if (r >= 0.0) {
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t idx = base + i;
      const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
      out[p_idx] = ekfac_hat[p_idx] * r;
    }
  } else {
    for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
      const std::size_t idx = base + i;
      const std::size_t p_idx = (idx < cb.l1) ? (cb.o1 + idx) : (cb.o2 + (idx - cb.l1));
      out[p_idx] = kfac_diag[p_idx];
    }
  }
}

template <typename T, typename KronDesc, typename TileDesc>
__global__ void pack_kron_1or2_vecs_tiled_kernel(const KronDesc* kron_descs,
                                                 const TileDesc* tiles,
                                                 std::size_t num_tiles,
                                                 const T* v1_in,
                                                 const T* v2_in,
                                                 std::size_t total_kron,
                                                 T* packed_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  if (t.kind != 0u) return;
  const KronDesc d = kron_descs[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  T* dst1 = packed_out + d.packed_off + base;
  T* dst2 = (v2_in != nullptr) ? (packed_out + total_kron + d.packed_off + base) : nullptr;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t p_idx = kron_sub_param_index(d, base + i);
    dst1[i] = v1_in[p_idx];
    if (dst2 != nullptr) dst2[i] = v2_in[p_idx];
  }
}

template <typename T, typename KronDesc, typename TileDesc>
__global__ void unpack_kron_1or2_vecs_tiled_kernel(const KronDesc* kron_descs,
                                                   const TileDesc* tiles,
                                                   std::size_t num_tiles,
                                                   const T* packed_in,
                                                   std::size_t total_kron,
                                                   T* u1_out,
                                                   T* u2_out) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x);
  if (tid >= num_tiles) return;
  const TileDesc t = tiles[tid];
  if (t.kind != 0u) return;
  const KronDesc d = kron_descs[t.item_idx];
  const std::size_t base = static_cast<std::size_t>(t.elem_off);
  const std::size_t cnt = static_cast<std::size_t>(t.elem_cnt);
  const T* src1 = packed_in + d.packed_off + base;
  const T* src2 = (u2_out != nullptr) ? (packed_in + total_kron + d.packed_off + base) : nullptr;
  for (std::size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
    const std::size_t p_idx = kron_sub_param_index(d, base + i);
    u1_out[p_idx] = src1[i];
    if (src2 != nullptr) u2_out[p_idx] = src2[i];
  }
}

template <typename T>
__global__ void gather_nonkron_1or2_vecs_kernel(const std::uint32_t* nonkron_indices,
                                                std::size_t nnk,
                                                const T* v1_in,
                                                const T* v2_in,
                                                T* dst1_nk,
                                                T* dst2_nk) {
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= nnk) return;
  const std::size_t p_idx = static_cast<std::size_t>(nonkron_indices[q]);
  dst1_nk[q] = v1_in[p_idx];
  if (dst2_nk != nullptr) dst2_nk[q] = v2_in[p_idx];
}

/// Pack a single Kronecker sub-block (`[M, P]`) directly into `[d_a, M, d_g]` AMG layout so BOTH
/// `Q_A^T * V` (`[d_a, M*d_g]`) and `tmp * Q_G` (`[d_a*M, d_g]`) run as single huge dense GEMMs!
template <typename T, typename KronDesc>
__global__ void pack_kron_amg_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                           KronDesc sd,
                                           T* V_amg_out) {
  const std::size_t M = O_in.rows();
  const std::size_t m = blockIdx.y;
  const std::size_t tot = sd.d_a * sd.d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= tot) return;
  const std::size_t a = idx / sd.d_g;
  const std::size_t g = idx % sd.d_g;
  const std::size_t p_idx = kron_sub_param_index(sd, idx);
  V_amg_out[(a * M + m) * sd.d_g + g] = O_in(m, p_idx);
}

template <typename T, typename KronDesc>
__global__ void unpack_kron_amg_batch_kernel(const T* U_amg_in,
                                             std::size_t M,
                                             KronDesc sd,
                                             DeviceMatrixView<T> U_out) {
  const std::size_t m = blockIdx.y;
  const std::size_t tot = sd.d_a * sd.d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= tot) return;
  const std::size_t a = idx / sd.d_g;
  const std::size_t g = idx % sd.d_g;
  const std::size_t p_idx = kron_sub_param_index(sd, idx);
  U_out(m, p_idx) = U_amg_in[(a * M + m) * sd.d_g + g];
}

/// Pack/unpack a whole shape-group of `bsz` Kronecker sub-blocks sharing `(d_a, d_g)` in 1 launch!
template <typename T, typename KronDesc>
__global__ void pack_kron_group_amg_batch_kernel(ConstDeviceMatrixView<T> O_in,
                                                 const KronDesc* kron_descs,
                                                 const std::uint32_t* sub_indices,
                                                 std::size_t bsz,
                                                 std::size_t d_a,
                                                 std::size_t d_g,
                                                 T* V_amg_out) {
  const std::size_t M = O_in.rows();
  const std::size_t m = blockIdx.y;
  const std::size_t sub_tot = d_a * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= bsz * sub_tot) return;
  const std::size_t bi = idx / sub_tot;
  const std::size_t rem = idx % sub_tot;
  const std::size_t a = rem / d_g;
  const std::size_t g = rem % d_g;
  const KronDesc sd = kron_descs[sub_indices[bi]];
  const std::size_t p_idx = kron_sub_param_index(sd, rem);
  V_amg_out[bi * (M * sub_tot) + (a * M + m) * d_g + g] = O_in(m, p_idx);
}

template <typename T, typename KronDesc>
__global__ void unpack_kron_group_amg_batch_kernel(const T* U_amg_in,
                                                   std::size_t M,
                                                   const KronDesc* kron_descs,
                                                   const std::uint32_t* sub_indices,
                                                   std::size_t bsz,
                                                   std::size_t d_a,
                                                   std::size_t d_g,
                                                   DeviceMatrixView<T> U_out) {
  const std::size_t m = blockIdx.y;
  const std::size_t sub_tot = d_a * d_g;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M || idx >= bsz * sub_tot) return;
  const std::size_t bi = idx / sub_tot;
  const std::size_t rem = idx % sub_tot;
  const std::size_t a = rem / d_g;
  const std::size_t g = rem % d_g;
  const KronDesc sd = kron_descs[sub_indices[bi]];
  const std::size_t p_idx = kron_sub_param_index(sd, rem);
  U_out(m, p_idx) = U_amg_in[bi * (M * sub_tot) + (a * M + m) * d_g + g];
}

template <typename T>
void cublas_gemm_batched_rowmajor(CudaContext& ctx,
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
    ScopedFp64Dmma dmma(ctx);
    FERMINET_CUBLAS_CHECK(cublasDgemmBatched(
        ctx.cublas(), op_b, op_a, static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
        &alpha, d_B_arr, static_cast<int>(ldb), d_A_arr, static_cast<int>(lda), &beta, d_C_arr,
        static_cast<int>(ldc), static_cast<int>(batch_count)));
  }
}

}  // namespace

template <typename T>
void GpuKfacOptimizer<T>::rebuild_cached_descriptors(CudaContext& ctx) {
  eig_tasks_.clear();
  eig_groups_.clear();
  d_eig_tasks_.resize(0);
  eigenbasis_stats_ = {};
  host_kron_descs_.clear();
  host_diag_descs_.clear();
  host_cal_blocks_.clear();
  kron_shape_groups_.clear();
  host_nonkron_indices_.clear();
  total_kron_elems_ = 0;

  std::vector<std::uint8_t> is_kron_param(num_params_, 0);
  std::vector<std::uint8_t> covered_cnt(num_params_, 0);
  blocks_disjoint_ = true;

  auto touch_param = [&](std::size_t p_idx, bool as_kron) {
    if (p_idx >= num_params_) {
      blocks_disjoint_ = false;
      return;
    }
    if (covered_cnt[p_idx] > 0) blocks_disjoint_ = false;
    covered_cnt[p_idx] = 1;
    if (as_kron) is_kron_param[p_idx] = 1;
  };

  for (std::size_t bi = 0; bi < states_.size(); ++bi) {
    const auto& st = states_[bi];
    const ParamBlockMeta& m = st.meta;
    const double s = centered_marginal_mode_ ? 1.0 : m.fixed_scale();

    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      const std::size_t l1 = std::min(m.in_dim * m.out_dim,
                                      num_params_ > m.offset ? num_params_ - m.offset : 0);
      const std::size_t l2 =
          m.has_bias ? std::min(m.out_dim, num_params_ > m.bias_offset ? num_params_ - m.bias_offset : 0) : 0;
      const std::size_t cal_idx = host_cal_blocks_.size();
      host_cal_blocks_.push_back(CalBlockDesc{m.offset, l1, m.has_bias ? m.bias_offset : 0, l2, 1});
      if (sk.d_a > 0 && sk.d_g > 0) {
        KronSubDesc d;
        d.d_a = sk.d_a;
        d.d_g = sk.d_g;
        d.w_off = m.offset;
        d.b_off = m.has_bias ? m.bias_offset : 0;
        d.in_dim = m.in_dim;
        d.out_dim = m.out_dim;
        d.packed_off = total_kron_elems_;
        d.block_idx = bi;
        d.cal_idx = cal_idx;
        d.scale = s;
        d.has_bias = m.has_bias ? 1 : 0;
        d.is_qmc = 0;
        host_kron_descs_.push_back(d);
        const std::size_t tot = sk.d_a * sk.d_g;
        total_kron_elems_ += tot;
        const std::size_t w_sz = m.in_dim * m.out_dim;
        for (std::size_t i = 0; i < w_sz; ++i) touch_param(m.offset + i, true);
        if (m.has_bias) {
          for (std::size_t i = 0; i < m.out_dim; ++i) touch_param(m.bias_offset + i, true);
        }
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      const std::size_t cal_idx = host_cal_blocks_.size();
      if (len > 0) host_cal_blocks_.push_back(CalBlockDesc{m.offset, len, 0, 0, 1});
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        if (sk.d_a == 0 || sk.d_g == 0) continue;
        KronSubDesc d;
        d.d_a = sk.d_a;
        d.d_g = sk.d_g;
        d.w_off = m.offset;
        d.in_dim = 3;
        d.out_dim = m.out_dim;
        d.n_atoms = n_atoms;
        d.atom_j = j;
        d.n_orb = n_orb;
        d.packed_off = total_kron_elems_;
        d.block_idx = bi;
        d.cal_idx = cal_idx;
        d.scale = s;
        d.has_bias = 0;
        d.is_qmc = 1;
        host_kron_descs_.push_back(d);
        total_kron_elems_ += sk.d_a * sk.d_g;
      }
      for (std::size_t i = 0; i < len; ++i) touch_param(m.offset + i, true);
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        host_cal_blocks_.push_back(CalBlockDesc{m.offset, len, 0, 0, 0});
        DiagBlockDesc dd;
        dd.offset = m.offset;
        dd.len = len;
        dd.block_idx = bi;
        dd.scale = s;
        dd.d_ema_diag = st.d_ema_diag.data();
        host_diag_descs_.push_back(dd);
        for (std::size_t i = 0; i < len; ++i) touch_param(m.offset + i, false);
      }
    }
  }

  for (std::size_t j = 0; j < num_params_; ++j) {
    if (!is_kron_param[j]) {
      host_nonkron_indices_.push_back(static_cast<std::uint32_t>(j));
    }
  }
  if (total_kron_elems_ + host_nonkron_indices_.size() != num_params_) {
    blocks_disjoint_ = false;
  }

  // Group Kronecker sub-blocks by identical `(d_a, d_g)` shape for batched GEMMs:
  std::vector<bool> grouped(host_kron_descs_.size(), false);
  for (std::size_t i = 0; i < host_kron_descs_.size(); ++i) {
    if (grouped[i]) continue;
    KronShapeGroup grp;
    grp.d_a = host_kron_descs_[i].d_a;
    grp.d_g = host_kron_descs_[i].d_g;
    for (std::size_t k = i; k < host_kron_descs_.size(); ++k) {
      if (!grouped[k] && host_kron_descs_[k].d_a == grp.d_a && host_kron_descs_[k].d_g == grp.d_g) {
        grouped[k] = true;
        grp.sub_indices.push_back(k);
      }
    }
    kron_shape_groups_.push_back(std::move(grp));
  }

  // Build load-balanced 4096-element tiles for param kernels & calibration kernels:
  constexpr std::size_t kTileSize = 4096;
  std::vector<BlockTileDesc> h_param_tiles;
  for (std::size_t k = 0; k < host_kron_descs_.size(); ++k) {
    const std::size_t tot = host_kron_descs_[k].d_a * host_kron_descs_[k].d_g;
    for (std::size_t off = 0; off < tot; off += kTileSize) {
      h_param_tiles.push_back(BlockTileDesc{
          static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(off),
          static_cast<std::uint32_t>(std::min(kTileSize, tot - off)), 0u});
    }
  }
  for (std::size_t d = 0; d < host_diag_descs_.size(); ++d) {
    const std::size_t len = host_diag_descs_[d].len;
    for (std::size_t off = 0; off < len; off += kTileSize) {
      h_param_tiles.push_back(BlockTileDesc{
          static_cast<std::uint32_t>(d), static_cast<std::uint32_t>(off),
          static_cast<std::uint32_t>(std::min(kTileSize, len - off)), 1u});
    }
  }

  std::vector<BlockTileDesc> h_cal_tiles;
  for (std::size_t b = 0; b < host_cal_blocks_.size(); ++b) {
    const std::size_t tot = host_cal_blocks_[b].l1 + host_cal_blocks_[b].l2;
    for (std::size_t off = 0; off < tot; off += kTileSize) {
      h_cal_tiles.push_back(BlockTileDesc{
          static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(off),
          static_cast<std::uint32_t>(std::min(kTileSize, tot - off)), 0u});
    }
  }

  if (!host_kron_descs_.empty()) {
    d_kron_descs_.upload(host_kron_descs_.data(), host_kron_descs_.size(), ctx.stream());
    d_kron_eig_means_.resize(2 * host_kron_descs_.size(), true, ctx.stream());
    d_kron_pi_coeffs_.resize(4 * host_kron_descs_.size(), false, ctx.stream());
  } else {
    d_kron_descs_.resize(0);
    d_kron_eig_means_.resize(0);
    d_kron_pi_coeffs_.resize(0);
  }
  if (!host_diag_descs_.empty()) {
    d_diag_descs_.upload(host_diag_descs_.data(), host_diag_descs_.size(), ctx.stream());
  } else {
    d_diag_descs_.resize(0);
  }
  if (!host_cal_blocks_.empty()) {
    d_cal_blocks_.upload(host_cal_blocks_.data(), host_cal_blocks_.size(), ctx.stream());
    d_cal_traces_.resize(2 * host_cal_blocks_.size(), false, ctx.stream());
    d_cal_ratios_.resize(host_cal_blocks_.size(), false, ctx.stream());
  } else {
    d_cal_blocks_.resize(0);
    d_cal_traces_.resize(0);
    d_cal_ratios_.resize(0);
  }
  // upload() only grows buffers. A smaller reinitialized optimizer must
  // not launch tiles left over from the previous parameter layout.
  d_param_tiles_.resize(h_param_tiles.size());
  d_param_tiles_.upload(h_param_tiles.data(), h_param_tiles.size(), ctx.stream());
  d_cal_tiles_.resize(h_cal_tiles.size());
  d_cal_tiles_.upload(h_cal_tiles.data(), h_cal_tiles.size(), ctx.stream());
  if (!host_nonkron_indices_.empty()) {
    d_nonkron_indices_.upload(host_nonkron_indices_.data(), host_nonkron_indices_.size(), ctx.stream());
  } else {
    d_nonkron_indices_.resize(0);
  }
  kron_eig_ptrs_dirty_ = true;
}

template <typename T>
void GpuKfacOptimizer<T>::refresh_kron_eig_ptrs(CudaContext& ctx) {
  if (!kron_eig_ptrs_dirty_) return;
  if (host_kron_descs_.empty()) {
    kron_eig_ptrs_dirty_ = false;
    return;
  }
  std::size_t k = 0;
  for (std::size_t bi = 0; bi < states_.size(); ++bi) {
    const auto& st = states_[bi];
    for (const auto& sk : st.kron) {
      if (sk.d_a == 0 || sk.d_g == 0) continue;
      host_kron_descs_[k].d_eig_q_a = sk.d_eig_q_a.data();
      host_kron_descs_[k].d_eig_q_g = sk.d_eig_q_g.data();
      host_kron_descs_[k].d_eig_s_a = sk.d_eig_s_a.data();
      host_kron_descs_[k].d_eig_s_g = sk.d_eig_s_g.data();
      ++k;
    }
  }
  d_kron_descs_.upload(host_kron_descs_.data(), host_kron_descs_.size(), ctx.stream());

  // Also upload persistent group-ordered `Q_A` / `Q_G` pointer tables (2x replicated for 2-vec batch!):
  std::vector<std::size_t> offsets;
  offsets.reserve(3 * host_kron_descs_.size());
  for (const auto& grp : kron_shape_groups_) {
    for (const auto si : grp.sub_indices) offsets.push_back(host_kron_descs_[si].packed_off);
  }
  std::vector<T*> h_qa_ptrs;
  std::vector<T*> h_qg_ptrs;
  h_qa_ptrs.reserve(2 * host_kron_descs_.size());
  h_qg_ptrs.reserve(2 * host_kron_descs_.size());
  for (const auto& grp : kron_shape_groups_) {
    for (int rep = 0; rep < 2; ++rep) {
      for (std::size_t si : grp.sub_indices) {
        offsets.push_back(rep * total_kron_elems_ + host_kron_descs_[si].packed_off);
        h_qa_ptrs.push_back(const_cast<T*>(host_kron_descs_[si].d_eig_q_a));
        h_qg_ptrs.push_back(const_cast<T*>(host_kron_descs_[si].d_eig_q_g));
      }
    }
  }
  d_projection_offsets_.resize(offsets.size());
  d_projection_offsets_.upload(offsets.data(), offsets.size(), ctx.stream());
  d_batched_qa_ptrs_.upload(h_qa_ptrs.data(), h_qa_ptrs.size(), ctx.stream());
  d_batched_qg_ptrs_.upload(h_qg_ptrs.data(), h_qg_ptrs.size(), ctx.stream());
  kron_eig_ptrs_dirty_ = false;
}

template <typename T>
void GpuKfacOptimizer<T>::set_centered_marginal_mode(CudaContext& ctx, bool enabled) {
  if (centered_marginal_mode_ == enabled) return;
  centered_marginal_mode_ = enabled;
  if (initialized_) {
    rebuild_cached_descriptors(ctx);
    if (eigenbases_ready_) refresh_kron_eig_ptrs(ctx);
  }
}

template <typename T>
void GpuKfacOptimizer<T>::update_kron_pi_coeffs(CudaContext& ctx, double id_w) const {
  if (host_kron_descs_.empty()) return;
  const std::size_t nk = host_kron_descs_.size();
  const unsigned int blk = static_cast<unsigned int>((nk + kBlockThreads - 1) / kBlockThreads);
  compute_kron_pi_coeffs_kernel<KronSubDesc><<<blk, kBlockThreads, 0, ctx.stream()>>>(
      d_kron_descs_.data(), d_kron_eig_means_.data(), nk, id_w, centered_marginal_mode_,
      d_kron_pi_coeffs_.data());
}

template <typename T>
void GpuKfacOptimizer<T>::update_eigenbases(CudaContext& ctx) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }

  auto& tasks = eig_tasks_;
  auto& groups = eig_groups_;
  // Storage addresses are stable until init()/clone() rebuilds the descriptors.
  // Cache only the factor locations and shapes, never the numerical EMA values.
  if (d_eig_tasks_.empty() && !host_kron_descs_.empty()) {
    tasks.clear();
    groups.clear();
    tasks.reserve(2 * host_kron_descs_.size());
    std::size_t k_sub = 0;
    for (auto& st : states_) {
      for (auto& sk : st.kron) {
        if (sk.d_a == 0 || sk.d_g == 0) continue;
        sk.d_eig_q_a.resize(sk.d_a * sk.d_a, false, ctx.stream());
        sk.d_eig_s_a.resize(sk.d_a, false, ctx.stream());
        sk.d_eig_q_g.resize(sk.d_g * sk.d_g, false, ctx.stream());
        sk.d_eig_s_g.resize(sk.d_g, false, ctx.stream());
        tasks.push_back(EigTask{sk.d_ema_a.data(), sk.d_a, sk.d_eig_q_a.data(),
                                sk.d_eig_s_a.data(), d_kron_eig_means_.data() + 2 * k_sub + 0});
        tasks.push_back(EigTask{sk.d_ema_g.data(), sk.d_g, sk.d_eig_q_g.data(),
                                sk.d_eig_s_g.data(), d_kron_eig_means_.data() + 2 * k_sub + 1});
        ++k_sub;
      }
    }
    auto bucket_key_of = [](std::size_t n) -> std::size_t {
      if (n == 1) return 1;
      if (n <= 64) return 64;
      if (n <= 128) return 128;
      if (n <= 256) return 256;  // keep aligned 256x256 matrices separate from odd 257x257!
      if (n <= 264) return 264;
      if (n <= 392) return 392;
      if (n <= 520) return 520;
      return n;  // large matrices (`> 520`): exact size
    };
    std::stable_sort(tasks.begin(), tasks.end(), [&](const EigTask& a, const EigTask& b) {
      return bucket_key_of(a.n) < bucket_key_of(b.n);
    });
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      const auto n = tasks[i].n;
      if (n == 1) continue;
      if (groups.empty() || bucket_key_of(n) != bucket_key_of(groups.back().n_pad)) {
        groups.push_back({i, 0, n});
      }
      ++groups.back().count;
      groups.back().n_pad = std::max(groups.back().n_pad, n);
    }
    d_eig_tasks_.upload(tasks.data(), tasks.size(), ctx.stream());
    ++eigenbasis_stats_.plan_uploads;
  }
  refresh_kron_eig_ptrs(ctx);
  const std::size_t ones = groups.empty() ? tasks.size() : groups.front().start;
  if (ones > 0) {
    const unsigned int blk = static_cast<unsigned int>((ones + kBlockThreads - 1) / kBlockThreads);
    eig_1x1_batched_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(d_eig_tasks_.data(), ones);
  }

  auto fallback_single_f64 = [&](const EigTask& tk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t n = tk.n;
    const std::size_t nn = n * n;
    const unsigned int blk_nn = static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);
    const unsigned int blk_n = static_cast<unsigned int>((n + kBlockThreads - 1) / kBlockThreads);
    double* d_sym = ctx.arena().alloc<double>(nn);
    double* d_q_f64 = ctx.arena().alloc<double>(nn);
    symmetrize_f64_inplace_kernel<<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(tk.d_ema, d_sym, n);
    const int info = blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_sym, n, n, n),
                                                 tk.d_s_out, DeviceMatrixView<double>(d_q_f64, n, n, n));
    if (info != 0) {
      throw std::runtime_error("KFAC eigensolve failed: n=" + std::to_string(n) +
                               ", info=" + std::to_string(info));
    }
    clamp_nonneg_f64_kernel<<<blk_n, kBlockThreads, 0, ctx.stream()>>>(tk.d_s_out, n);
    cast_vec_kernel<double, T><<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(d_q_f64, tk.d_q_out, nn);
  };

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12060)
  if (!groups.empty()) {
    cusolverDnParams_t syev_params = nullptr;
    FERMINET_CUSOLVER_CHECK(cusolverDnCreateParams(&syev_params));
    DeviceArenaScope all_fail_scope(ctx.arena());
    const auto n_solve = tasks.size() - ones;
    int* d_all_fails = ctx.arena().alloc<int>(n_solve);

    for (const auto& grp : groups) {
      const std::size_t n_pad = grp.n_pad;
      const std::size_t nn_pad = n_pad * n_pad;
      // Chunk large batches to bound cuSOLVER scratch memory (~<= 256 MiB):
      const std::size_t max_chunk = (n_pad >= 512) ? 8 : ((n_pad >= 200) ? 64 : 128);
      for (std::size_t off = 0; off < grp.count; off += max_chunk) {
        const std::size_t bsz = std::min(max_chunk, grp.count - off);
        const auto* d_tasks = d_eig_tasks_.data() + grp.start + off;
        DeviceArenaScope scope(ctx.arena());
        int* d_infos = ctx.arena().alloc<int>(bsz);
        double* d_scales = ctx.arena().alloc<double>(bsz);
        compute_eig_scales_batched_f64_kernel
            <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                d_tasks, bsz, d_scales);

        const unsigned int blk_nn = static_cast<unsigned int>((nn_pad + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid_nn(blk_nn, static_cast<unsigned int>(bsz));

        // Always eigensolve KFAC covariances in IEEE FP64 (`CUDA_R_64F`) for BOTH `T=double` and
        // `T=float`: real NodusFormer KFAC blocks are ill-conditioned (`cond >> 1e7`), so FP32
        // eigensolves swamp tail eigenvalues and rotate near-degenerate eigenbases. Cast `Q` to
        // `T` only during unpack!
        double* d_A = ctx.arena().alloc<double>(bsz * nn_pad);
        double* d_W = ctx.arena().alloc<double>(bsz * n_pad);
        symmetrize_pack_batched_f64_kernel<<<grid_nn, kBlockThreads, 0, ctx.stream()>>>(
            d_tasks, d_scales, d_A, n_pad, bsz);

        std::size_t dev_bytes = 0, host_bytes = 0;
        FERMINET_CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
            ctx.cusolver(), syev_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<std::int64_t>(n_pad), CUDA_R_64F, d_A, static_cast<std::int64_t>(n_pad),
            CUDA_R_64F, d_W, CUDA_R_64F, &dev_bytes, &host_bytes,
            static_cast<std::int64_t>(bsz)));
        void* d_work = (dev_bytes > 0) ? ctx.arena().allocate_bytes(dev_bytes) : nullptr;
        std::vector<std::uint8_t> h_work(host_bytes);
        FERMINET_CUSOLVER_CHECK(cusolverDnXsyevBatched(
            ctx.cusolver(), syev_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
            static_cast<std::int64_t>(n_pad), CUDA_R_64F, d_A, static_cast<std::int64_t>(n_pad),
            CUDA_R_64F, d_W, CUDA_R_64F, d_work, dev_bytes,
            host_bytes > 0 ? h_work.data() : nullptr, host_bytes, d_infos,
            static_cast<std::int64_t>(bsz)));

        eigenbasis_stats_.batched_matrices += bsz;
        unpack_eig_q_batched_kernel<T>
            <<<grid_nn, kBlockThreads, 0, ctx.stream()>>>(d_A, d_tasks, n_pad, bsz);
        unpack_eig_s_and_means_batched_kernel
            <<<static_cast<unsigned int>(bsz), kBlockThreads, 0, ctx.stream()>>>(
                d_W, d_scales, d_infos, d_tasks, d_all_fails + (grp.start - ones + off), n_pad, bsz);
      }
    }
    FERMINET_CUSOLVER_CHECK(cusolverDnDestroyParams(syev_params));

    // One status download across all buckets. Do not retain the shared staging
    // pointer across fallbacks, which may themselves borrow the staging buffer.
    int* h_fails = ctx.staging_ptr<int>(n_solve);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_fails, d_all_fails, n_solve * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    ++eigenbasis_stats_.status_downloads;
    std::vector<std::size_t> failed;
    for (std::size_t i = 0; i < n_solve; ++i) {
      if (h_fails[i] != 0) failed.push_back(ones + i);
    }
    for (const auto i : failed) fallback_single_f64(tasks[i]);
    eigenbasis_stats_.fallback_matrices += failed.size();
    if (!failed.empty()) {
      compute_kron_eig_means_from_s_kernel<KronSubDesc>
          <<<static_cast<unsigned int>(host_kron_descs_.size()), kBlockThreads, 0, ctx.stream()>>>(
              d_kron_descs_.data(), host_kron_descs_.size(), d_kron_eig_means_.data());
    }
  }
#else
  // Before CUDA 12.6 there is no XsyevBatched. Optionally solve small
  // factors with FP64 LAPACK, amortizing both stream fences across a batch.
  const bool host_eigh = env_flag_override("FERMINET_EKFAC_HOST_EIGH", false);
  for (const auto& grp : groups) {
    if (!host_eigh || grp.n_pad > 512) {
      for (std::size_t b = 0; b < grp.count; ++b) fallback_single_f64(tasks[grp.start + b]);
      continue;
    }
    const std::size_t stride = grp.n_pad * (grp.n_pad + 1);
    const std::size_t cap = (32u << 20) / (stride * sizeof(double));
    for (std::size_t off = 0; off < grp.count; off += cap) {
      const auto count = std::min(cap, grp.count - off);
      double* h = ctx.staging_ptr<double>(stride * count);
      for (std::size_t b = 0; b < count; ++b) {
        const auto& tk = tasks[grp.start + off + b];
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h + b * stride, tk.d_ema, tk.n * tk.n * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
      }
      ctx.synchronize();
      for (std::size_t b = 0; b < count; ++b) {
        const auto& tk = tasks[grp.start + off + b];
        const auto n = tk.n;
        double* a = h + b * stride;
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < i; ++j) {
            a[i * n + j] = a[j * n + i] = 0.5 * (a[i * n + j] + a[j * n + i]);
          }
        }
        const int info = core::linalg::eigh_symmetric(core::ConstMatrixView(a, n, n), a + n * n,
                                                      core::MatrixView<double>(a, n, n));
        if (info != 0) throw std::runtime_error("KFAC LAPACK eigensolve failed, info=" +
                                                std::to_string(info));
      }
      DeviceArenaScope scope(ctx.arena());
      double* d_q = ctx.arena().alloc<double>(grp.n_pad * grp.n_pad);
      for (std::size_t b = 0; b < count; ++b) {
        const auto& tk = tasks[grp.start + off + b];
        const auto n = tk.n;
        const double* a = h + b * stride;
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_q, a, n * n * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(tk.d_s_out, a + n * n, n * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        cast_vec_kernel<double, T><<<(n * n + 255) / 256, 256, 0, ctx.stream()>>>(d_q, tk.d_q_out, n * n);
        clamp_nonneg_f64_kernel<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(tk.d_s_out, n);
      }
      ctx.synchronize();
    }
  }
  if (!host_kron_descs_.empty()) {
    compute_kron_eig_means_from_s_kernel<KronSubDesc>
        <<<static_cast<unsigned int>(host_kron_descs_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_kron_descs_.data(), host_kron_descs_.size(), d_kron_eig_means_.data());
  }
#endif

  eigenbases_ready_ = true;
  ++eigenbasis_stats_.refreshes;
}

template <typename T>
void GpuKfacOptimizer<T>::extract_kfac_diag(CudaContext& ctx, double* d_kfac_diag_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_kfac_diag_out, 0, num_params_ * sizeof(double), ctx.stream()));
  if (d_param_tiles_.empty()) return;
  extract_kfac_diag_tiled_kernel<KronSubDesc, DiagBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_diag_descs_.data(), d_kron_eig_means_.data(),
          centered_marginal_mode_, d_param_tiles_.data(), d_param_tiles_.size(), d_kfac_diag_out);
}

template <typename T>
void GpuKfacOptimizer<T>::compute_pi_damping_cross(CudaContext& ctx,
                                                   const double* d_kfac_diag,
                                                   double identity_weight,
                                                   double* d_m_cross_out,
                                                   bool use_centered_ratios) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  const double id_w = std::max(identity_weight, 1.0e-30);
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  // Diagonal / ScaleShift / uncovered parameters all have `m_pi - kfac_diag == id_w`:
  fill_const_kernel<double><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(d_m_cross_out, num_params_, id_w);
  if (d_param_tiles_.empty()) return;

  if (!host_kron_descs_.empty()) {
    update_kron_pi_coeffs(ctx, id_w);
  }
  const double* cal_ratios_opt =
      (!centered_marginal_mode_ && use_centered_ratios && !d_cal_ratios_.empty())
          ? d_cal_ratios_.data()
          : nullptr;
  compute_m_cross_tiled_kernel<KronSubDesc, DiagBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_diag_descs_.data(), d_kron_pi_coeffs_.data(),
          d_param_tiles_.data(), d_param_tiles_.size(), d_kfac_diag, id_w, cal_ratios_opt,
          centered_marginal_mode_, d_m_cross_out);
}

template <typename T>
void GpuKfacOptimizer<T>::calibrate_ekfac_diag(CudaContext& ctx,
                                               const double* d_ekfac_hat,
                                               const double* d_kfac_diag,
                                               ferminet::opt::EkfacMode mode,
                                               double* d_calibrated_out,
                                               double shrink_tau) const {
  if (num_params_ == 0) return;
  if (mode == ferminet::opt::EkfacMode::Raw) {
    if (d_calibrated_out != d_ekfac_hat) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_calibrated_out, d_ekfac_hat,
                                          num_params_ * sizeof(double), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
    }
    return;
  }
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  if (mode == ferminet::opt::EkfacMode::FloorKfac) {
    calibrate_ekfac_floor_f64_kernel<<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ekfac_hat, d_kfac_diag, d_calibrated_out, num_params_);
    return;
  }

  const bool centered_shrink = (mode == ferminet::opt::EkfacMode::CenteredShrink);
  const double tau = std::clamp(shrink_tau, 0.0, 1.0);
  // Initialize uncovered params: `ekfac_hat` for `CenteredShrink`, `kfac_diag` for `TraceMatched`.
  const double* d_init_src = centered_shrink ? d_ekfac_hat : d_kfac_diag;
  if (d_calibrated_out != d_init_src) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_calibrated_out, d_init_src, num_params_ * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_cal_tiles_.empty() || host_cal_blocks_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t n_tiles = d_cal_tiles_.size();
  const std::size_t n_blks = host_cal_blocks_.size();
  double* d_tile_partials = ctx.arena().alloc<double>(2 * n_tiles);
  calibrate_ekfac_trace_sum_tiled_kernel<CalBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(n_tiles), kBlockThreads, 0, ctx.stream()>>>(
          d_cal_blocks_.data(), d_cal_tiles_.data(), n_tiles, d_ekfac_hat, d_kfac_diag,
          d_tile_partials);
  const unsigned int nb_grid = static_cast<unsigned int>((n_blks + kBlockThreads - 1) / kBlockThreads);
  calibrate_ekfac_finalize_ratios_kernel<CalBlockDesc, BlockTileDesc>
      <<<nb_grid, kBlockThreads, 0, ctx.stream()>>>(
          d_cal_blocks_.data(), n_blks, d_cal_tiles_.data(), n_tiles, d_tile_partials,
          centered_shrink, d_cal_ratios_.data());
  calibrate_ekfac_trace_apply_tiled_kernel<CalBlockDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(n_tiles), kBlockThreads, 0, ctx.stream()>>>(
          d_cal_blocks_.data(), d_cal_tiles_.data(), n_tiles, d_cal_ratios_.data(), d_ekfac_hat,
          d_kfac_diag, centered_shrink, tau, has_centered_diag_, d_calibrated_out);
}

template <typename T>
void GpuKfacOptimizer<T>::project_2vecs_to_eigenbasis(CudaContext& ctx,
                                                      const T* d_v1_in,
                                                      const T* d_v2_in,
                                                      T* d_u1_out,
                                                      T* d_u2_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  const bool two = (d_v2_in != nullptr && d_u2_out != nullptr);
  if (d_u1_out != d_v1_in) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_u1_out, d_v1_in, num_params_ * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (two && d_u2_out != d_v2_in) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_u2_out, d_v2_in, num_params_ * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t nvecs = two ? 2 : 1;
  T* d_V = ctx.arena().alloc<T>(nvecs * total_kron_elems_);
  T* d_tmp = ctx.arena().alloc<T>(nvecs * total_kron_elems_);
  T* d_U = ctx.arena().alloc<T>(nvecs * total_kron_elems_);

  // 1. Pack ALL Kronecker sub-blocks for 1 or 2 vectors in ONE single kernel launch:
  pack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_v1_in,
          two ? d_v2_in : nullptr, total_kron_elems_, d_V);

  auto** d_v_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_V, d_tmp, d_U, two ? d_U + total_kron_elems_ : nullptr);
  auto** d_t_arr = d_v_arr + nvecs * host_kron_descs_.size();
  auto** d_u_arr = d_t_arr + nvecs * host_kron_descs_.size();

  // 3. Execute grouped batched GEMMs: `tmp = Q_A^T * V`, `U = tmp * Q_G`
  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = nvecs * grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_V + sd.packed_off, grp.d_g, T(0),
                    d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_U + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_v_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_u_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * grp.sub_indices.size();
  }

  // 4. Unpack ALL Kronecker sub-blocks in ONE single kernel launch:
  unpack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_U,
          total_kron_elems_, d_u1_out, two ? d_u2_out : nullptr);
}

template <typename T>
void GpuKfacOptimizer<T>::project_2vecs_to_packed_eigenbasis(CudaContext& ctx,
                                                             const T* d_v1_in,
                                                             const T* d_v2_in,
                                                             T* d_u1_packed_out,
                                                             T* d_u2_packed_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  const bool two = (d_v2_in != nullptr && d_u2_packed_out != nullptr);
  const std::size_t nnk = host_nonkron_indices_.size();
  if (nnk > 0) {
    const unsigned int nk_blk = static_cast<unsigned int>((nnk + kBlockThreads - 1) / kBlockThreads);
    gather_nonkron_1or2_vecs_kernel<T><<<nk_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_nonkron_indices_.data(), nnk, d_v1_in, two ? d_v2_in : nullptr,
        d_u1_packed_out + total_kron_elems_,
        two ? (d_u2_packed_out + total_kron_elems_) : nullptr);
  }
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t nvecs = two ? 2 : 1;
  T* d_V = ctx.arena().alloc<T>(nvecs * total_kron_elems_);
  T* d_tmp = ctx.arena().alloc<T>(nvecs * total_kron_elems_);

  pack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_v1_in,
          two ? d_v2_in : nullptr, total_kron_elems_, d_V);

  auto** d_v_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_V, d_tmp, d_u1_packed_out, two ? d_u2_packed_out : nullptr);
  auto** d_t_arr = d_v_arr + nvecs * host_kron_descs_.size();
  auto** d_u_arr = d_t_arr + nvecs * host_kron_descs_.size();

  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = nvecs * grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_V + sd.packed_off, grp.d_g, T(0),
                    d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_u1_packed_out + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_v_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_u_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * grp.sub_indices.size();
  }
}

template <typename T>
void GpuKfacOptimizer<T>::project_to_eigenbasis(CudaContext& ctx,
                                                const T* d_v_in,
                                                T* d_u_out) const {
  project_2vecs_to_eigenbasis(ctx, d_v_in, nullptr, d_u_out, nullptr);
}

template <typename T>
void GpuKfacOptimizer<T>::project_batch_to_eigenbasis(CudaContext& ctx,
                                                      ConstDeviceMatrixView<T> d_O_in,
                                                      DeviceMatrixView<T> d_U_out) const {
  assert(eigenbases_ready_);
  const std::size_t M = d_O_in.rows();
  if (M == 0 || num_params_ == 0) return;

  if (d_U_out.data() != d_O_in.data()) {
    const unsigned int x_blk =
        static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
    const dim3 grid(x_blk, static_cast<unsigned int>(M));
    copy_matrix_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(d_O_in, d_U_out);
  }
  if (host_kron_descs_.empty()) return;

  // AMG 3D layout `[d_a, M, d_g]`:
  //   1) `tmp = Q_A^T * V_amg` (`[d_a, M*d_g] = [d_a, d_a] * [d_a, M*d_g]`) — 1 single large GEMM!
  //   2) `U_amg = tmp * Q_G`   (`[d_a*M, d_g] = [d_a*M, d_g] * [d_g, d_g]`) — 1 single large GEMM!
  // Small same-shape groups (e.g. `QmcBlockedDense` atoms) run as batched GEMMs in 1 launch.
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = grp.sub_indices.size();
    const std::size_t sub_tot = grp.d_a * grp.d_g;
    if (sub_tot == 0) {
      q_off += 2 * bsz;
      continue;
    }
    const std::size_t grp_bytes = bsz * M * sub_tot * sizeof(T);
    if (bsz > 1 && grp_bytes <= (64ULL << 20)) {
      DeviceArenaScope scope(ctx.arena());
      T* d_V = ctx.arena().alloc<T>(bsz * M * sub_tot);
      T* d_tmp = ctx.arena().alloc<T>(bsz * M * sub_tot);
      const std::size_t idx_bytes = ((bsz * sizeof(std::uint32_t) + 15) / 16) * 16;
      const std::size_t ptr_bytes = ((bsz * sizeof(T*) + 15) / 16) * 16;
      std::vector<std::uint8_t> h_buf_vec(idx_bytes + 2 * ptr_bytes);
      auto* h_buf = h_buf_vec.data();
      auto* d_buf = ctx.arena().alloc<std::uint8_t>(idx_bytes + 2 * ptr_bytes);
      auto* h_si = reinterpret_cast<std::uint32_t*>(h_buf);
      auto** h_v_arr = reinterpret_cast<T**>(h_buf + idx_bytes);
      auto** h_t_arr = reinterpret_cast<T**>(h_buf + idx_bytes + ptr_bytes);
      for (std::size_t bi = 0; bi < bsz; ++bi) {
        h_si[bi] = static_cast<std::uint32_t>(grp.sub_indices[bi]);
        h_v_arr[bi] = d_V + bi * (M * sub_tot);
        h_t_arr[bi] = d_tmp + bi * (M * sub_tot);
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_buf, h_buf, idx_bytes + 2 * ptr_bytes,
                                          cudaMemcpyHostToDevice, ctx.stream()));
      const auto* d_si = reinterpret_cast<const std::uint32_t*>(d_buf);
      auto* const* d_v_arr = reinterpret_cast<T* const*>(d_buf + idx_bytes);
      auto* const* d_t_arr = reinterpret_cast<T* const*>(d_buf + idx_bytes + ptr_bytes);
      const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
      const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);

      const unsigned int x_blk =
          static_cast<unsigned int>((bsz * sub_tot + kBlockThreads - 1) / kBlockThreads);
      const dim3 grid(x_blk, static_cast<unsigned int>(M));
      pack_kron_group_amg_batch_kernel<T, KronSubDesc><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_in, d_kron_descs_.data(), d_si, bsz, grp.d_a, grp.d_g, d_V);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, M * grp.d_g, grp.d_a, T(1), qa, grp.d_a, d_v_arr,
                                      M * grp.d_g, T(0), d_t_arr, M * grp.d_g, bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a * M, grp.d_g, grp.d_g, T(1), d_t_arr, grp.d_g, qg,
                                      grp.d_g, T(0), d_v_arr, grp.d_g, bsz);
      unpack_kron_group_amg_batch_kernel<T, KronSubDesc><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_V, M, d_kron_descs_.data(), d_si, bsz, grp.d_a, grp.d_g, d_U_out);
    } else {
      for (std::size_t si : grp.sub_indices) {
        const KronSubDesc& sd = host_kron_descs_[si];
        DeviceArenaScope scope(ctx.arena());
        T* d_V = ctx.arena().alloc<T>(M * sub_tot);
        T* d_tmp = ctx.arena().alloc<T>(M * sub_tot);
        const unsigned int x_blk =
            static_cast<unsigned int>((sub_tot + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(x_blk, static_cast<unsigned int>(M));
        pack_kron_amg_batch_kernel<T, KronSubDesc>
            <<<grid, kBlockThreads, 0, ctx.stream()>>>(d_O_in, sd, d_V);
        kron_amg_gemm_pair<T>(ctx, sd.d_a, sd.d_g, M, sd.d_eig_q_a, sd.d_eig_q_g, d_V, d_tmp);
        unpack_kron_amg_batch_kernel<T, KronSubDesc>
            <<<grid, kBlockThreads, 0, ctx.stream()>>>(d_V, M, sd, d_U_out);
      }
    }
    q_off += 2 * bsz;
  }
}

template <typename T>
void GpuKfacOptimizer<T>::lift_from_packed_eigenbasis(CudaContext& ctx,
                                                      const T* d_u_kron_packed,
                                                      T* d_v_global_out) const {
  assert(eigenbases_ready_);
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  T* d_tmp = ctx.arena().alloc<T>(total_kron_elems_);
  T* d_V = ctx.arena().alloc<T>(total_kron_elems_);

  auto** d_u_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_u_kron_packed, d_tmp, d_V);
  auto** d_t_arr = d_u_arr + host_kron_descs_.size();
  auto** d_v_arr = d_t_arr + host_kron_descs_.size();

  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_u_kron_packed + sd.packed_off, grp.d_g,
                    T(0), d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_V + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_u_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_v_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * bsz;
  }

  unpack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_V,
          total_kron_elems_, d_v_global_out, nullptr);
}

template <typename T>
void GpuKfacOptimizer<T>::lift_from_eigenbasis(CudaContext& ctx,
                                               const T* d_u_in,
                                               T* d_v_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  if (d_v_out != d_u_in) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_v_out, d_u_in, num_params_ * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (total_kron_elems_ == 0 || host_kron_descs_.empty()) return;

  DeviceArenaScope scope(ctx.arena());
  T* d_U = ctx.arena().alloc<T>(total_kron_elems_);
  T* d_tmp = ctx.arena().alloc<T>(total_kron_elems_);
  T* d_V = ctx.arena().alloc<T>(total_kron_elems_);

  pack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_u_in, nullptr,
          total_kron_elems_, d_U);

  auto** d_u_arr = projection_pointers(ctx, d_projection_offsets_, total_kron_elems_,
                                       d_U, d_tmp, d_V);
  auto** d_t_arr = d_u_arr + host_kron_descs_.size();
  auto** d_v_arr = d_t_arr + host_kron_descs_.size();

  // Execute grouped batched GEMMs: `tmp = Q_A * U`, `V = tmp * Q_G^T`
  std::size_t grp_off = 0;
  std::size_t q_off = 0;
  for (const auto& grp : kron_shape_groups_) {
    const std::size_t bsz = grp.sub_indices.size();
    const T* const* qa = reinterpret_cast<const T* const*>(d_batched_qa_ptrs_.data() + q_off);
    const T* const* qg = reinterpret_cast<const T* const*>(d_batched_qg_ptrs_.data() + q_off);
    if (bsz == 1) {
      const KronSubDesc& sd = host_kron_descs_[grp.sub_indices[0]];
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, grp.d_a, grp.d_g,
                    grp.d_a, T(1), sd.d_eig_q_a, grp.d_a, d_U + sd.packed_off, grp.d_g, T(0),
                    d_tmp + sd.packed_off, grp.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, grp.d_a, grp.d_g,
                    grp.d_g, T(1), d_tmp + sd.packed_off, grp.d_g, sd.d_eig_q_g, grp.d_g, T(0),
                    d_V + sd.packed_off, grp.d_g);
    } else {
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                      grp.d_a, grp.d_g, grp.d_a, T(1), qa, grp.d_a,
                                      d_u_arr + grp_off, grp.d_g, T(0), d_t_arr + grp_off, grp.d_g,
                                      bsz);
      cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans,
                                      grp.d_a, grp.d_g, grp.d_g, T(1), d_t_arr + grp_off, grp.d_g,
                                      qg, grp.d_g, T(0), d_v_arr + grp_off, grp.d_g, bsz);
    }
    grp_off += bsz;
    q_off += 2 * bsz;
  }

  unpack_kron_1or2_vecs_tiled_kernel<T, KronSubDesc, BlockTileDesc>
      <<<static_cast<unsigned int>(d_param_tiles_.size()), kBlockThreads, 0, ctx.stream()>>>(
          d_kron_descs_.data(), d_param_tiles_.data(), d_param_tiles_.size(), d_V,
          total_kron_elems_, d_v_out, nullptr);
}

template <typename T>
void GpuKfacOptimizer<T>::flip_eigenbasis_signs_for_test(CudaContext& ctx,
                                                         std::size_t block_idx,
                                                         std::uint64_t seed) {
  if (!eigenbases_ready_ || block_idx >= states_.size()) return;
  core::PCG64 rng(seed);
  for (auto& sk : states_[block_idx].kron) {
    if (sk.d_a > 0) {
      std::vector<T> sa(sk.d_a);
      for (std::size_t c = 0; c < sk.d_a; ++c) sa[c] = (rng.next_u64() & 1ULL) ? T(1) : T(-1);
      DeviceBuffer<T> d_sa;
      d_sa.upload(sa.data(), sk.d_a, ctx.stream());
      const unsigned int blk = static_cast<unsigned int>((sk.d_a * sk.d_a + kBlockThreads - 1) / kBlockThreads);
      flip_matrix_col_signs_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(sk.d_eig_q_a.data(), sk.d_a, d_sa.data());
    }
    if (sk.d_g > 0) {
      std::vector<T> sg(sk.d_g);
      for (std::size_t c = 0; c < sk.d_g; ++c) sg[c] = (rng.next_u64() & 1ULL) ? T(1) : T(-1);
      DeviceBuffer<T> d_sg;
      d_sg.upload(sg.data(), sk.d_g, ctx.stream());
      const unsigned int blk = static_cast<unsigned int>((sk.d_g * sk.d_g + kBlockThreads - 1) / kBlockThreads);
      flip_matrix_col_signs_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(sk.d_eig_q_g.data(), sk.d_g, d_sg.data());
    }
  }
  ctx.synchronize();
}

// =============================================================================
// 3. GpuSpringOptimizer<T> (VRAM-Resident P-SPRING / minSR with FP64 Gram Solve)
// =============================================================================
#include "opt_robust_adaptive.cuh"
#include "opt_round2.cuh"

std::vector<double> compute_history_geodesic_weights_host(std::size_t H_cur,
                                                          const double* cum_fs_ages,
                                                          double gamma,
                                                          double sigma_fs) {
  return round2_detail::compute_history_geodesic_weights_host(H_cur, cum_fs_ages, gamma, sigma_fs);
}

double eval_two_way_damping_host(double lambda_0,
                                 double energy_var,
                                 const ferminet::opt::Round2OptConfig& r2,
                                 ferminet::opt::Round2AdaptiveState& st,
                                 bool hold_rprog_unity) noexcept {
  return round2_detail::eval_two_way_damping_host(lambda_0, energy_var, r2, st, hold_rprog_unity);
}

double eval_snr_trust_region_nc_host(std::int64_t step,
                                     double base_nc,
                                     const ferminet::opt::Round2OptConfig& r2,
                                     ferminet::opt::Round2AdaptiveState& st) noexcept {
  return round2_detail::eval_snr_trust_region_nc_host(step, base_nc, r2, st);
}

void update_snr_trust_region_host(double cos_t,
                                  double kappa_oos,
                                  double r_spike,
                                  const ferminet::opt::Round2OptConfig& r2,
                                  ferminet::opt::Round2AdaptiveState& st) noexcept {
  round2_detail::update_snr_trust_region_host(cos_t, kappa_oos, r_spike, r2, st);
}

template <typename T>
GpuSpringOptimizer<T>::GpuSpringOptimizer(ferminet::opt::SpringConfig cfg,
                                          std::vector<ParamBlockMeta> blocks)
    : cfg_(cfg), blocks_(std::move(blocks)) {}

template <typename T>
GpuSpringOptimizer<T>::GpuSpringOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                          std::vector<ParamBlockMeta> blocks)
    : blocks_(std::move(blocks)) {
  ferminet::opt::FermiNetConfig synced = full_cfg;
  synced.sync_subconfigs();
  cfg_ = synced.optim.spring;
}

template <typename T>
void GpuSpringOptimizer<T>::init(CudaContext& ctx, std::size_t num_params, const T* d_init_params) {
  step_ = 0;
  num_params_ = num_params;
  adaptive_var_ = ferminet::opt::AdaptiveVarState{};
  r2_state_ = ferminet::opt::Round2AdaptiveState{};
  prime_mu_ = -1.0;
  last_ms_lambda_ = 0.0;

  d_phi_.resize(num_params, true, ctx.stream());
  d_diag_ema_.resize(num_params, true, ctx.stream());
  d_ema_backup_.resize(num_params, true, ctx.stream());

  const std::vector<double> h_wd = ferminet::opt::build_weight_decay_mask(blocks_, num_params);
  if constexpr (std::is_same_v<T, double>) {
    d_wd_mask_.upload(h_wd.data(), num_params, ctx.stream());
  } else {
    std::vector<float> h_wd_f32(num_params);
    for (std::size_t j = 0; j < num_params; ++j) h_wd_f32[j] = static_cast<float>(h_wd[j]);
    d_wd_mask_.upload(h_wd_f32.data(), num_params, ctx.stream());
  }

  if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
      d_init_params != nullptr && num_params > 0) {
    d_anchor_params_.resize(num_params, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_anchor_params_.data(), d_init_params,
                                        num_params * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
  } else {
    d_anchor_params_.resize(0);
  }

  precond_leaves_.clear();
  for (const auto& blk : blocks_) {
    if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
      const std::size_t w_sz = blk.in_dim * blk.out_dim;
      if (blk.offset + w_sz <= num_params && w_sz > 0) {
        precond_leaves_.push_back(GpuLeafSpan{blk.offset, w_sz});
      }
      if (blk.bias_offset + blk.out_dim <= num_params && blk.out_dim > 0) {
        precond_leaves_.push_back(GpuLeafSpan{blk.bias_offset, blk.out_dim});
      }
    } else if (blk.size > 0 && blk.offset + blk.size <= num_params) {
      precond_leaves_.push_back(GpuLeafSpan{blk.offset, blk.size});
    }
  }
  if (!precond_leaves_.empty()) {
    d_precond_leaves_.upload(precond_leaves_.data(), precond_leaves_.size(), ctx.stream());
  }

  d_mu_.resize(num_params, false, ctx.stream());
  d_batch_diag_.resize(num_params, false, ctx.stream());
  d_f_eff_.resize(num_params, false, ctx.stream());
  d_D_.resize(num_params, false, ctx.stream());
  d_D_inv_sqrt_.resize(num_params, false, ctx.stream());
  d_work_p1_.resize(num_params, false, ctx.stream());
  d_work_p2_.resize(num_params, false, ctx.stream());
  d_backproj_pk_.resize(2 * num_params, false, ctx.stream());
  d_scalars_.resize(8, false, ctx.stream());
  d_info_.resize(4, false, ctx.stream());
  initialized_ = true;
}

template <typename T>
void GpuSpringOptimizer<T>::clip_local_energy_on_device(CudaContext& ctx,
                                                        const T* d_local_energy,
                                                        const T* d_walker_weights,
                                                        std::size_t B,
                                                        double& mean_re_out,
                                                        double& variance_out) {
  d_weights_b_.resize(B, false, ctx.stream());
  d_eps_bar_b_.resize(B, false, ctx.stream());
  if (B == 0) {
    mean_re_out = 0.0;
    variance_out = 0.0;
    return;
  }

  if (!cfg_.clip_from_median || cfg_.clip_local_energy <= 0.0) {
    clip_local_energy_mean_tv_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_local_energy, d_walker_weights, B, cfg_.clip_local_energy, cfg_.center_at_clipped_energy,
        d_weights_b_.data(), d_eps_bar_b_.data(), d_scalars_.data());
    double h_st[2]{0.0, 0.0};
    d_scalars_.download(h_st, 2, ctx.stream());
    ctx.synchronize();
    mean_re_out = h_st[0];
    variance_out = h_st[1];
    return;
  }

  // Exact median clipping (`B <= 4096` -> `<= 32 KB` host/device transfer, bit-exact tie-breaking):
  std::vector<T> h_el_t(B);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_local_energy, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  std::vector<double> h_w(B, 1.0);
  if (d_walker_weights != nullptr) {
    std::vector<T> h_wt(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_walker_weights, B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t i = 0; i < B; ++i) h_w[i] = static_cast<double>(h_wt[i]);
  } else {
    ctx.synchronize();
  }
  std::vector<double> h_el(B);
  for (std::size_t i = 0; i < B; ++i) h_el[i] = static_cast<double>(h_el_t[i]);

  const ferminet::opt::LocalEnergyClipResult clip = ferminet::opt::clip_and_center_local_energies(
      h_el.data(), nullptr, B, false, cfg_.clip_local_energy, true, cfg_.center_at_clipped_energy,
      d_walker_weights != nullptr ? h_w.data() : nullptr);
  mean_re_out = clip.mean_re;
  variance_out = clip.variance;

  if constexpr (std::is_same_v<T, double>) {
    d_weights_b_.upload(clip.weights.data(), B, ctx.stream());
    d_eps_bar_b_.upload(clip.eps_bar.data(), B, ctx.stream());
  } else {
    std::vector<float> w_f(B), eps_f(B);
    for (std::size_t i = 0; i < B; ++i) {
      w_f[i] = static_cast<float>(clip.weights[i]);
      eps_f[i] = static_cast<float>(clip.eps_bar[i]);
    }
    d_weights_b_.upload(w_f.data(), B, ctx.stream());
    d_eps_bar_b_.upload(eps_f.data(), B, ctx.stream());
  }
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::finish_gram_and_update(
    CudaContext& ctx,
    T* d_params_inout,
    std::size_t B,
    std::size_t P,
    double loss_re,
    double variance,
    double eff_lr,
    double mu_t,
    double gram_trace,
    bool need_o_prev,
    bool use_gauge,
    std::function<void(const T* d_vec_p, T* d_out_b)> multiply_o_bar_fn,
    std::function<void(ConstDeviceMatrixView<T> d_vecs_b_x_k, DeviceMatrixView<T> d_out_p_x_k)>
        multiply_o_tilde_T_fn,
    const T* d_raw_local_energy,
    ConstDeviceMatrixView<T> d_O_tilde_opt,
    std::function<void(const double* d_ps_q, const double* d_ps_wshift)> recompute_ema_fn) {
  const std::int64_t t = step_;
  const auto adaptive_var_backup = adaptive_var_;
  const auto r2_state_backup = r2_state_;
  const double prime_mu_backup = prime_mu_;
  const double last_ms_lambda_backup = last_ms_lambda_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double nc_eff = (nc_override_ > 0.0) ? nc_override_ : cfg_.norm_constraint;

  d_G_f64_.resize(B * B, false, ctx.stream());
  d_G_chol_f64_.resize(B * B, false, ctx.stream());
  d_rhs_f64_.resize(2 * B, false, ctx.stream());
  d_dual_bk_.resize(3 * B, false, ctx.stream());
  d_o_bar_phi_f64_.resize(B, false, ctx.stream());

  const unsigned int bb_blk =
      static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
  const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);

  // ---------------------------------------------------------------------------
  // #1. Optional PS-Clip / Huber-IRLS Joint Score+Energy Robust Weighting
  //     Exact algebraic re-centering `O_tilde^(p~) = (I - u u^T) Q O_tilde` in O(B^2).
  // ---------------------------------------------------------------------------
  DeviceArenaScope robust_scope(ctx.arena());
  double ps_clip_ess_ratio = 1.0;
  bool ps_clip_reweighted = false;
  double* d_ps_q = nullptr;
  double* d_ps_u = nullptr;
  const T* d_mu_active = d_mu_.data();

  if (cfg_.robust.ps_clip && B > 0) {
    double* d_gdiag = ctx.arena().alloc<double>(B);
    robust_detail::extract_gram_diag_f64_kernel<T>
        <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_t_.data(), B, d_gdiag);

    std::vector<double> h_gdiag(B, 0.0);
    std::vector<T> h_wt(B), h_el_t(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, B * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_weights_b_.data(), B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    if (d_raw_local_energy != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_raw_local_energy, B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_eps_bar_b_.data(), B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    }
    ctx.synchronize();

    std::vector<double> h_p(B, 0.0), h_s(B, 0.0), h_el(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      h_p[b] = static_cast<double>(h_wt[b]);
      h_s[b] = (h_p[b] > 1.0e-30 && h_gdiag[b] > 0.0) ? std::sqrt(h_gdiag[b] / h_p[b]) : 0.0;
      if (d_raw_local_energy != nullptr) {
        h_el[b] = static_cast<double>(h_el_t[b]);
      } else {
        h_el[b] = (h_p[b] > 1.0e-30) ? (static_cast<double>(h_el_t[b]) / std::sqrt(h_p[b])) : 0.0;
      }
    }

    const auto ps = robust_detail::compute_ps_clip_weights_host(
        h_p.data(), h_s.data(), h_el.data(), B, cfg_.robust.ps_clip_c_o, cfg_.robust.ps_clip_c_e,
        cfg_.robust.ps_clip_ess_min);
    ps_clip_ess_ratio = ps.ess_ratio;

    if (ps.any_downweighted) {
      ps_clip_reweighted = true;
      d_ps_q = ctx.arena().alloc<double>(B);
      d_ps_u = ctx.arena().alloc<double>(B);
      double* d_ps_wshift = ctx.arena().alloc<double>(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));

      // Promote pure symmetrized Gram `G_c` into `d_G_f64_` first:
      symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, 0.0);

      // Update gauge vector `mu_O^(p~) = mu_O + D^{1/2} O_tilde^T w_shift` & `h_re += G_c w_shift`:
      if (use_gauge) {
        double* d_gc_wshift = ctx.arena().alloc<double>(B);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B,
                           d_ps_wshift, 0.0, d_gc_wshift);
        robust_detail::add_f64_to_t_vec_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_gc_wshift, B, d_proj_bk_.data() + B);

        T* d_wshift_t = ctx.arena().alloc<T>(B);
        T* d_ot_wshift = ctx.arena().alloc<T>(P);
        T* d_mu_eff = ctx.arena().alloc<T>(P);
        cast_vec_kernel<double, T>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_wshift, d_wshift_t, B);
        multiply_o_tilde_T_fn(ConstDeviceMatrixView<T>(d_wshift_t, 1, B, B),
                              DeviceMatrixView<T>(d_ot_wshift, 1, P, P));
        robust_detail::ps_clip_update_mu_gauge_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_mu_.data(), d_D_.data(), d_ot_wshift, P,
                                                        d_mu_eff);
        d_mu_active = d_mu_eff;
      }

      // Exact O(B^2) Gram re-centering: `G^(p~) = (I - u u^T) Q G Q (I - u u^T)`:
      robust_detail::ps_clip_scale_gram_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_f64_.data(), d_ps_q, B);
      double* d_gqu = ctx.arena().alloc<double>(B);
      double* d_utgqu = ctx.arena().alloc<double>(1);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_ps_u,
                         0.0, d_gqu);
      {
        const unsigned int nb_b = calc_reduce_blocks(B);
        double* d_part_b = ctx.arena().alloc<double>(nb_b);
        dot_partials_f64_kernel<double>
            <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, d_gqu, B, d_part_b);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_b, nb_b, 1,
                                                                          d_utgqu);
      }
      robust_detail::ps_clip_recenter_gram_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_f64_.data(), nullptr, d_ps_u, d_gqu, d_utgqu, B, 0.0);

      // Update `gram_trace` consistently for `TraceScaled` damping:
      double h_utgqu = 0.0;
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_utgqu, d_utgqu, sizeof(double), cudaMemcpyDeviceToHost,
                                          ctx.stream()));
      ctx.synchronize();
      double tr_q = 0.0;
      for (std::size_t b = 0; b < B; ++b) tr_q += ps.q[b] * ps.q[b] * h_gdiag[b];
      gram_trace = std::max(tr_q - h_utgqu, 0.0);

      // Transform `o_prev` and `h_re` by `(I - u u^T) Q`:
      if (need_o_prev) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data(), d_ps_q, d_ps_u, B, d_proj_bk_.data());
      }
      if (use_gauge) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_ps_q, d_ps_u, B, d_proj_bk_.data() + B);
      }

      // Feed `p_tilde` consistently to `eps_bar` (strictly preserves exact zero-variance!):
      if (d_raw_local_energy != nullptr) {
        std::vector<double> h_eps_new;
        double mean_ps = 0.0, var_ps = 0.0;
        robust_detail::compute_reweighted_eps_bar_host(
            h_el.data(), ps.p_tilde.data(), B, cfg_.clip_local_energy, cfg_.clip_from_median,
            cfg_.center_at_clipped_energy, h_eps_new, mean_ps, var_ps);
        if constexpr (std::is_same_v<T, double>) {
          d_eps_bar_b_.upload(h_eps_new.data(), B, ctx.stream());
        } else {
          std::vector<float> h_eps_f(B);
          for (std::size_t b = 0; b < B; ++b) h_eps_f[b] = static_cast<float>(h_eps_new[b]);
          d_eps_bar_b_.upload(h_eps_f.data(), B, ctx.stream());
        }
      } else {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_eps_bar_b_.data(), d_ps_q, d_ps_u, B, d_eps_bar_b_.data());
      }

      // Protect persistent diagonal Fisher EMA from rank-1 nodal score spikes:
      if (recompute_ema_fn) {
        recompute_ema_fn(d_ps_q, d_ps_wshift);
      } else if (!d_O_tilde_opt.empty() && P > 0) {
        robust_detail::ps_clip_recompute_spring_ema_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_O_tilde_opt, d_D_.data(), d_ps_q, d_ps_wshift, cfg_.precond.ema_decay,
                d_ema_backup_.data(), d_diag_ema_.data());
      }
    }
  }

  auto eff_mul_o_bar = [&](const T* d_vec_p, T* d_out_b) {
    multiply_o_bar_fn(d_vec_p, d_out_b);
    if (ps_clip_reweighted) {
      robust_detail::ps_clip_apply_proj_q_vec_kernel<T>
          <<<1, kBlockThreads, 0, ctx.stream()>>>(d_out_b, d_ps_q, d_ps_u, B, d_out_b);
    }
  };
  auto eff_mul_otilde_T = [&](ConstDeviceMatrixView<T> vecs_kb, DeviceMatrixView<T> out_kp) {
    if (!ps_clip_reweighted) {
      multiply_o_tilde_T_fn(vecs_kb, out_kp);
      return;
    }
    DeviceArenaScope map_scope(ctx.arena());
    const std::size_t k = vecs_kb.rows();
    T* d_mapped = ctx.arena().alloc<T>(k * B);
    DeviceMatrixView<T> mapped_v(d_mapped, k, B, B);
    robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T>
        <<<static_cast<unsigned int>(k), kBlockThreads, 0, ctx.stream()>>>(vecs_kb, d_ps_q, d_ps_u,
                                                                           mapped_v);
    multiply_o_tilde_T_fn(ConstDeviceMatrixView<T>(d_mapped, k, B, B), out_kp);
  };

  // Persistent `AdaptiveVarState` fix (honors optional CS-LM-TR damping override & Round-2 #R3):
  const double gram_trace_mean =
      ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, B, false);
  const bool bypass_ratchet =
      cfg_.round2.two_way_damping &&
      (cfg_.damping.mode == ferminet::opt::DampingMode::Adaptive);
  const double damping_sched = ferminet::opt::compute_damping(
      cfg_.damping, t, gram_trace_mean, variance, bypass_ratchet ? nullptr : &adaptive_var_);
  const double damping_base =
      (damping_override_ > 0.0)
          ? damping_override_
          : (cfg_.round2.two_way_damping
                 ? round2_detail::eval_two_way_damping_host(damping_sched, variance, cfg_.round2,
                                                            r2_state_)
                 : damping_sched);
  double lambda_safe = std::max(damping_base, 1.0e-30);
  double damping_reported = damping_base;

  // ---------------------------------------------------------------------------
  // FP64-Stabilized `[B, B]` Dual Gram Solve + Optional #3 PRIME-SR & MS-SR
  // ---------------------------------------------------------------------------
  const bool use_ms_sr = cfg_.robust.ms_sr && B > 0;
  const bool use_prime = cfg_.robust.prime_momentum && B > 0;
  const bool force_eigh = use_ms_sr || use_prime;

  if (!ps_clip_reweighted) {
    symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, lambda_safe);
  } else if (!force_eigh) {
    robust_detail::copy_add_diag_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_f64_.data(), d_G_chol_f64_.data(), B, lambda_safe);
  }

  const std::size_t k_rhs = use_gauge ? 2 : 1;
  bool used_cholesky = false;
  bool used_f32_cholesky = false;
  DeviceArenaScope chol_f32_scope(ctx.arena());
  float* d_G_chol_f32 = nullptr;

  double prime_rho_range = 0.0;
  double prime_cos_theta = 0.0;
  double prime_d_eff = 0.0;
  double ms_sr_lambda_bar = 0.0;

  auto solve_f32_refined_f64 = [&](double* d_b_inout, std::size_t nrhs) {
    ScopedHighPrecisionMatmul hp_mm(ctx);
    DeviceArenaScope ref_scope(ctx.arena());
    const std::size_t tot_rhs = B * nrhs;
    const unsigned int rhs_blk =
        static_cast<unsigned int>((tot_rhs + kBlockThreads - 1) / kBlockThreads);
    const int bi = static_cast<int>(B);
    const int kr = static_cast<int>(nrhs);
    double* d_x = ctx.arena().alloc_zero<double>(tot_rhs, ctx.stream());
    double* d_r = ctx.arena().alloc<double>(tot_rhs);
    float* d_d_f32 = ctx.arena().alloc<float>(tot_rhs);
    const float one_f = 1.0f;

    for (int it = 0; it < 3; ++it) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_r, d_b_inout, tot_rhs * sizeof(double),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      if (it > 0) {
        blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, nrhs, B,
                           -1.0, d_G_chol_f64_.data(), B, d_x, nrhs, 1.0, d_r, nrhs);
      }
      cast_vec_kernel<double, float>
          <<<rhs_blk, kBlockThreads, 0, ctx.stream()>>>(d_r, d_d_f32, tot_rhs);
      FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                        CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, kr, bi, &one_f,
                                        d_G_chol_f32, bi, d_d_f32, kr));
      FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                        CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, kr, bi, &one_f,
                                        d_G_chol_f32, bi, d_d_f32, kr));
      add_f32_to_f64_kernel<<<rhs_blk, kBlockThreads, 0, ctx.stream()>>>(d_d_f32, d_x, tot_rhs);
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_b_inout, d_x, tot_rhs * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  };

  if (force_eigh) {
    // FP64 eigenspace `G_c = V diag(sigma) V^T` (shared by PRIME-SR, MS-SR, gauge, WD, FS-SGLD):
    d_eigvals_f64_.resize(B, false, ctx.stream());
    blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), B, B, B),
                               d_eigvals_f64_.data(),
                               DeviceMatrixView<double>(d_G_chol_f64_.data(), B, B, B));
    std::vector<double> h_sigma(B, 0.0);
    d_eigvals_f64_.download(h_sigma.data(), B, ctx.stream());
    ctx.synchronize();
    for (double& sv : h_sigma) sv = (std::isfinite(sv) && sv > 0.0) ? sv : 0.0;

    if (use_prime) {
      if (prime_mu_ < 0.0) {
        prime_mu_ = std::clamp(mu_t, 0.0, cfg_.robust.prime_mu_max);
      }
      DeviceArenaScope pr_scope(ctx.arena());
      double prev_d_norm_sq = 0.0;
      double h_dots[3]{0.0, 0.0, 0.0};
      std::vector<double> h_vt_oprev(B, 0.0);
      if (P > 0 && need_o_prev) {
        const unsigned int nb_p = calc_reduce_blocks(P);
        double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
        spring_phi_norms_partials_kernel<T>
            <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_phi_.data(), d_D_.data(), P, d_part_p);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_p, nb_p, 1,
                                                                          d_scalars_.data());
        robust_detail::vec_pair_dots_f64_kernel<T, T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data(), d_eps_bar_b_.data(), B, d_scalars_.data() + 1);

        double* d_oprev_f64 = ctx.arena().alloc<double>(B);
        double* d_vt_oprev = ctx.arena().alloc<double>(B);
        cast_vec_kernel<T, double>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_proj_bk_.data(), d_oprev_f64, B);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_oprev_f64, 0.0, d_vt_oprev);
        double h_pr[4]{0.0, 0.0, 0.0, 0.0};
        d_scalars_.download(h_pr, 4, ctx.stream());
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_vt_oprev.data(), d_vt_oprev, B * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        prev_d_norm_sq = h_pr[0];
        h_dots[0] = h_pr[1];
        h_dots[1] = h_pr[2];
        h_dots[2] = h_pr[3];
      }
      double lam_ref = lambda_safe;
      if (use_ms_sr) {
        if (last_ms_lambda_ > 0.0) {
          lam_ref = last_ms_lambda_;
        } else {
          const auto sh0 = robust_detail::build_ms_sr_shifts_host(
              h_sigma, cfg_.robust.ms_sr_k, cfg_.robust.ms_sr_lambda_min, lambda_safe);
          lam_ref = sh0[sh0.size() / 2];
        }
      }
      const auto pr = robust_detail::compute_prime_sr_momentum_host(
          h_sigma, h_vt_oprev, prev_d_norm_sq, h_dots[0], h_dots[1], h_dots[2], lam_ref, prime_mu_,
          cfg_.robust);
      mu_t = pr.mu_new;
      prime_mu_ = pr.mu_new;
      prime_rho_range = pr.rho_range;
      prime_cos_theta = pr.cos_theta;
      prime_d_eff = pr.d_eff;
      need_o_prev = need_o_prev && (mu_t != 0.0);
    }

    build_dual_rhs_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_proj_bk_.data(), d_proj_bk_.data() + B, B, mu_t, need_o_prev,
        use_gauge, d_rhs_f64_.data());

    if (use_ms_sr) {
      DeviceArenaScope ms_scope(ctx.arena());
      double* d_rhs_c = ctx.arena().alloc<double>(B);
      if (use_gauge) {
        robust_detail::extract_strided_f64_kernel<<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_rhs_f64_.data(), B, 2, 0, d_rhs_c);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_rhs_c, d_rhs_f64_.data(), B * sizeof(double),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      const auto ms = robust_detail::run_ms_sr_eigenspace_f64(
          ctx, d_G_chol_f64_.data(), d_eigvals_f64_.data(), h_sigma, d_rhs_c, B, lambda_safe,
          cfg_.robust, d_rhs_f64_.data(), use_gauge ? 2 : 1);
      lambda_safe = ms.lambda_bar;
      damping_reported = ms.lambda_bar;
      last_ms_lambda_ = ms.lambda_bar;
      ms_sr_lambda_bar = ms.lambda_bar;

      if (use_gauge) {
        double* d_h_col = ctx.arena().alloc<double>(B);
        double* d_vt_h = ctx.arena().alloc<double>(B);
        double* d_Vs = ctx.arena().alloc<double>(B * B);
        robust_detail::extract_strided_f64_kernel<<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_rhs_f64_.data(), B, 2, 1, d_h_col);
        scale_eigvecs_inv_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_h_col, 0.0, d_vt_h);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_Vs, B, d_vt_h, 0.0,
                           d_h_col);
        robust_detail::scatter_strided_f64_kernel<<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_h_col, B, 2, 1, d_rhs_f64_.data());
      }
    } else {
      DeviceArenaScope eig_scope(ctx.arena());
      double* d_vt_rhs = ctx.arena().alloc<double>(B * k_rhs);
      double* d_Vs = ctx.arena().alloc<double>(B * B);
      scale_eigvecs_inv_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
      blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                         d_G_chol_f64_.data(), B, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, k_rhs, B,
                         1.0, d_Vs, B, d_vt_rhs, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);
    }
  } else {
    build_dual_rhs_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_proj_bk_.data(), d_proj_bk_.data() + B, B, mu_t, need_o_prev,
        use_gauge, d_rhs_f64_.data());

    if constexpr (std::is_same_v<T, float>) {
      if (cfg_.gram.solver == ferminet::opt::SolverType::Cholesky && B >= 128) {
        d_G_chol_f32 = ctx.arena().alloc<float>(B * B);
        cast_vec_kernel<double, float><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f64_.data(), d_G_chol_f32, B * B);
        {
          DeviceArenaScope work_s(ctx.arena());
          const int bi = static_cast<int>(B);
          int lwork = 0;
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(
              ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, d_G_chol_f32, bi, &lwork));
          float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));
          FERMINET_CUSOLVER_CHECK(cusolverDnSpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi,
                                                   d_G_chol_f32, bi, d_work, lwork, d_info_.data()));
        }
        const float min_piv_f32 = static_cast<float>(0.5 * std::sqrt(lambda_safe));
        check_chol_lower_f32_single_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f32, B, min_piv_f32, d_info_.data(), d_info_.data() + 1);
        int h_ok = 0;
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_.data() + 1, sizeof(int),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        if (h_ok == 1) {
          used_cholesky = true;
          used_f32_cholesky = true;
          solve_f32_refined_f64(d_rhs_f64_.data(), k_rhs);
        }
      }
    }

    if (!used_cholesky && cfg_.gram.solver == ferminet::opt::SolverType::Cholesky) {
      DeviceArenaScope scope(ctx.arena());
      const int bi = static_cast<int>(B);
      int lwork = 0;
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
          ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, d_G_chol_f64_.data(), bi, &lwork));
      double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi,
                                               d_G_chol_f64_.data(), bi, d_work, lwork,
                                               d_info_.data()));
      const double min_pivot = 0.5 * std::sqrt(lambda_safe);
      check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_G_chol_f64_.data(), B, min_pivot, d_info_.data(), d_info_.data() + 1);
      int h_ok = 0;
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_.data() + 1, sizeof(int),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      if (h_ok == 1) {
        used_cholesky = true;
        const double one = 1.0;
        const int kr = static_cast<int>(k_rhs);
        if (k_rhs == 1) {
          FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, 1,
                                                   d_G_chol_f64_.data(), bi, d_rhs_f64_.data(), bi,
                                                   d_info_.data()));
        } else {
          FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                            CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, kr, bi, &one,
                                            d_G_chol_f64_.data(), bi, d_rhs_f64_.data(), kr));
          FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                            CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, kr, bi, &one,
                                            d_G_chol_f64_.data(), bi, d_rhs_f64_.data(), kr));
        }
      }
    }

    if (!used_cholesky) {
      d_eigvals_f64_.resize(B, false, ctx.stream());
      blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), B, B, B),
                                 d_eigvals_f64_.data(),
                                 DeviceMatrixView<double>(d_G_chol_f64_.data(), B, B, B));
      DeviceArenaScope scope(ctx.arena());
      double* d_vt_rhs = ctx.arena().alloc<double>(B * k_rhs);
      double* d_Vs = ctx.arena().alloc<double>(B * B);
      scale_eigvecs_inv_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
      blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                         d_G_chol_f64_.data(), B, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, k_rhs, B,
                         1.0, d_Vs, B, d_vt_rhs, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);
    }
  }

  // Extract FP64 `dual_c` column & cast `[dual_c, u_re]` to contiguous planes `[0..B)`, `[B..2B)`:
  double u_re_re = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    double* d_c_col_f64 = ctx.arena().alloc<double>(B);
    extract_dual_sol_and_cast_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_rhs_f64_.data(), B, use_gauge, d_c_col_f64, d_dual_bk_.data(), d_dual_bk_.data() + B,
        d_scalars_.data());

    // Exact FP64 `o_bar_phi = mu_t * o_prev + G_c * dual_c` (avoids FP32 cancellation!):
    blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_c_col_f64,
                       0.0, d_o_bar_phi_f64_.data());
    if (need_o_prev) {
      add_mu_oprev_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_proj_bk_.data(), B, mu_t);
    }
    if (use_gauge) {
      d_scalars_.download(&u_re_re, 1, ctx.stream());
    }
  }

  // ---------------------------------------------------------------------------
  // #4. Optional FS-SGLD: draw z ~ N(0, I_B), solve c_noise = (G_c + lam I)^{-1} z
  //     reusing existing factor, and merge into the SINGLE `O_tilde^T` lift below!
  // ---------------------------------------------------------------------------
  double fs_noise_radius = 0.0;
  if (cfg_.robust.fs_sgld && sgdr.sigma_fs > 0.0 && nc_eff > 0.0 && B > 0) {
    fs_noise_radius = sgdr.sigma_fs * std::sqrt(nc_eff);
    if (cfg_.robust.fs_sgld_max_radius > 0.0) {
      fs_noise_radius = std::min(fs_noise_radius, cfg_.robust.fs_sgld_max_radius);
    }
  }
  const bool do_fs_sgld = (fs_noise_radius > 1.0e-15);
  double* d_z_noise_f64 = nullptr;
  double* d_c_noise_f64 = nullptr;
  if (do_fs_sgld) {
    d_z_noise_f64 = ctx.arena().alloc<double>(B);
    d_c_noise_f64 = ctx.arena().alloc<double>(B);
    std::vector<double> h_z(B, 0.0);
    core::PCG64 noise_rng = core::PCG64::for_walker(
        cfg_.robust.fs_sgld_seed ^ (rng_seed_ * 0x9E3779B97F4A7C15ULL),
        static_cast<std::uint64_t>(t), 0x561DULL);
    for (std::size_t b = 0; b < B; ++b) h_z[b] = noise_rng.normal();
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_z_noise_f64, h_z.data(), B * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_c_noise_f64, d_z_noise_f64, B * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    const int bi = static_cast<int>(B);
    if (used_f32_cholesky) {
      solve_f32_refined_f64(d_c_noise_f64, 1);
    } else if (used_cholesky) {
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, 1,
                                               d_G_chol_f64_.data(), bi, d_c_noise_f64, bi,
                                               d_info_.data()));
    } else {
      DeviceArenaScope n_scope(ctx.arena());
      double* d_vt_z = ctx.arena().alloc<double>(B);
      double* d_Vs = ctx.arena().alloc<double>(B * B);
      scale_eigvecs_inv_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
      blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                         d_c_noise_f64, 0.0, d_vt_z);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_Vs, B, d_vt_z, 0.0,
                         d_c_noise_f64);
    }
    cast_vec_kernel<double, T>
        <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_c_noise_f64, d_dual_bk_.data() + k_rhs * B, B);
  }

  // Back-project `[dual_c, (u_re), (c_noise)]` in ONE single pass over `O_tilde`!
  const std::size_t n_lift = k_rhs + (do_fs_sgld ? 1 : 0);
  d_backproj_pk_.resize(P * std::max<std::size_t>(n_lift, 2), false, ctx.stream());
  eff_mul_otilde_T(ConstDeviceMatrixView<T>(d_dual_bk_.data(), n_lift, B, B),
                   DeviceMatrixView<T>(d_backproj_pk_.data(), n_lift, P, P));

  // Assemble `phi_new` (`d_work_p1_`) and gauge vector `vg_re` (`d_work_p2_`):
  double gauge_denom = 1.0;
  double gauge_alpha_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(2 * nb);
    spring_assemble_phi_and_gauge_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_active, d_backproj_pk_.data(),
        d_backproj_pk_.data() + P, P, mu_t, use_gauge, d_work_p1_.data(), d_work_p2_.data(), d_part);
    if (use_gauge) {
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 2,
                                                                        d_scalars_.data());
      double h_gm[2]{0.0, 0.0};  // [z_re_re, mu_dot_phi]
      d_scalars_.download(h_gm, 2, ctx.stream());
      ctx.synchronize();
      gauge_denom = std::max(lambda_safe / cfg_.gram.mean_score_weight + lambda_safe * u_re_re +
                                 h_gm[0],
                             1.0e-30);
      const double alpha = h_gm[1] / gauge_denom;
      gauge_alpha_norm_sq = alpha * alpha;
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha), d_work_p2_.data(), d_work_p1_.data());
      apply_gauge_to_obar_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_rhs_f64_.data(), B, -lambda_safe * alpha);
    }
  }

  // Finish FS-SGLD noise vector `xi_t` (+ gauge lock) & exact O(B) FS norm `||O_bar xi_t||_2`:
  T* d_xi_noise = nullptr;
  double fs_noise_scale = 0.0;
  double actual_fs_sgld_radius = 0.0;
  if (do_fs_sgld && P > 0) {
    d_xi_noise = ctx.arena().alloc<T>(P);
    robust_detail::spring_scale_noise_xi_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_D_inv_sqrt_.data(), d_backproj_pk_.data() + k_rhs * P, P, d_xi_noise);
    double alpha_noise = 0.0;
    if (use_gauge) {
      const double mu_dot_xi = dot_fp64_to_host<T>(ctx, P, d_mu_active, d_xi_noise, d_scalars_);
      alpha_noise = mu_dot_xi / gauge_denom;
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha_noise), d_work_p2_.data(), d_xi_noise);
    }
    robust_detail::spring_noise_obar_norm_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_z_noise_f64, d_c_noise_f64, use_gauge ? d_rhs_f64_.data() : nullptr, B, lambda_safe,
        use_gauge, -lambda_safe * alpha_noise, d_scalars_.data());
    double xi_obar_sq = 0.0;
    d_scalars_.download(&xi_obar_sq, 1, ctx.stream());
    ctx.synchronize();
    const double xi_obar_norm = std::sqrt(std::max(xi_obar_sq, 0.0));
    if (std::isfinite(xi_obar_norm) && xi_obar_norm > 1.0e-30) {
      fs_noise_scale = fs_noise_radius / xi_obar_norm;
      actual_fs_sgld_radius = fs_noise_radius;
    }
  }

  // Dual trust-region norms `(fs_norm_sq, precond_norm_sq, phi_norm_sq)` in FP64:
  double fs_norm_sq = 0.0, precond_norm_sq = 0.0, phi_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb_b = calc_reduce_blocks(B);
    const unsigned int nb_p = calc_reduce_blocks(P);
    double* d_part_b = ctx.arena().alloc<double>(nb_b);
    double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
    dot_partials_f64_kernel<double>
        <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_o_bar_phi_f64_.data(), nullptr, B, d_part_b);
    spring_phi_norms_partials_kernel<T>
        <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), d_D_.data(), P, d_part_p);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_b, nb_b, 1,
                                                                      d_scalars_.data());
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_p, nb_p, 2,
                                                                      d_scalars_.data() + 1);
    double h_norms[3]{0.0, 0.0, 0.0};
    d_scalars_.download(h_norms, 3, ctx.stream());
    ctx.synchronize();
    fs_norm_sq = h_norms[0];
    precond_norm_sq = h_norms[1];
    phi_norm_sq = h_norms[2];
  }

  const ferminet::opt::TrustRegionResult tr = ferminet::opt::compute_trust_region_scale(
      eff_lr, nc_eff, cfg_.trust_region_metric, fs_norm_sq, precond_norm_sq,
      phi_norm_sq);

  // Optional Decoupled / Nullspace Weight Decay (reusing already-factored FP64 `(G_c + lam I)`!):
  DeviceArenaScope wd_scope(ctx.arena());
  T* d_v_wd = nullptr;
  double wd_coeff = 0.0;
  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None) {
    wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    T* d_w_wd = ctx.arena().alloc<T>(P);
    d_v_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params_inout, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
           d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_wd_mask_.data(), d_anchor_params_.data(), use_anchor, P, d_w_wd);
    }

    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::Decoupled) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_v_wd, d_w_wd, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      T* d_qw_t = ctx.arena().alloc<T>(B);
      double* d_cw_f64 = ctx.arena().alloc<double>(B);
      T* d_cw_t = ctx.arena().alloc<T>(B);
      T* d_ot_cw = ctx.arena().alloc<T>(P);
      eff_mul_o_bar(d_w_wd, d_qw_t);

      cast_vec_kernel<T, double><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_qw_t, d_cw_f64, B);
      const int bi = static_cast<int>(B);
      if (used_f32_cholesky) {
        solve_f32_refined_f64(d_cw_f64, 1);
      } else if (used_cholesky) {
        FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, bi, 1,
                                                 d_G_chol_f64_.data(), bi, d_cw_f64, bi,
                                                 d_info_.data()));
      } else {
        double* d_vt_q = ctx.arena().alloc<double>(B);
        double* d_Vs = ctx.arena().alloc<double>(B * B);
        scale_eigvecs_inv_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_cw_f64, 0.0, d_vt_q);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_Vs, B, d_vt_q, 0.0,
                           d_cw_f64);
      }
      cast_vec_kernel<double, T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_cw_f64, d_cw_t, B);
      eff_mul_otilde_T(ConstDeviceMatrixView<T>(d_cw_t, 1, B, B),
                       DeviceMatrixView<T>(d_ot_cw, 1, P, P));
      compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
      if (use_gauge) {
        const double rhs_wd = dot_fp64_to_host<T>(ctx, P, d_mu_active, d_v_wd, d_scalars_);
        const double alpha_wd = rhs_wd / gauge_denom;
        blas::axpy<T>(ctx, P, static_cast<T>(-alpha_wd), d_work_p2_.data(), d_v_wd);
      }
    }
  }

  // NaN Rollback Guard:
  int h_bad = (!std::isfinite(loss_re) || !std::isfinite(tr.step_norm)) ? 1 : 0;
  if (h_bad == 0 && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data(), 0, sizeof(int), ctx.stream()));
    const unsigned int nb = calc_reduce_blocks(P);
    check_all_finite_kernel<T>
        <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), P, d_info_.data());
    if (d_v_wd != nullptr) {
      check_all_finite_kernel<T>
          <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_v_wd, P, d_info_.data());
    }
    if (d_xi_noise != nullptr && fs_noise_scale != 0.0) {
      check_all_finite_kernel<T>
          <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_xi_noise, P, d_info_.data());
    }
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(&h_bad, d_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats stats;
  stats.step = t;
  stats.loss_re = loss_re;
  stats.variance = variance;
  stats.learning_rate = eff_lr;
  stats.damping = damping_reported;
  stats.momentum = mu_t;
  stats.trust_scale = tr.trust_scale;
  stats.norm_constraint = nc_eff;
  stats.step_norm = tr.step_norm;
  stats.fs_norm_sq = fs_norm_sq;
  stats.precond_norm_sq = precond_norm_sq;
  stats.phi_norm_sq = phi_norm_sq;
  stats.gram_trace_mean = gram_trace_mean;
  stats.gauge_alpha_norm_sq = gauge_alpha_norm_sq;
  stats.ps_clip_ess_ratio = ps_clip_ess_ratio;
  stats.prime_rho_range = prime_rho_range;
  stats.prime_cos_theta = prime_cos_theta;
  stats.prime_d_eff = prime_d_eff;
  stats.ms_sr_lambda_bar = ms_sr_lambda_bar;
  stats.fs_sgld_radius = actual_fs_sgld_radius;
  stats.r2_r_spike = r2_state_.initialized ? r2_state_.last_r_spike : 1.0;
  stats.r2_r_prog = r2_state_.initialized ? r2_state_.last_r_prog : 1.0;

  if (h_bad == 0) {
    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    if (d_xi_noise != nullptr && fs_noise_scale != 0.0) {
      robust_detail::spring_apply_step_with_noise_kernel<T>
          <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_params_inout, d_phi_.data(),
                                                      d_work_p1_.data(), d_v_wd, d_xi_noise, P,
                                                      scale_1, wd_coeff, fs_noise_scale, mom_scale);
    } else {
      spring_apply_step_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_phi_.data(), d_work_p1_.data(), d_v_wd, P, scale_1, wd_coeff,
          mom_scale);
    }
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    adaptive_var_ = adaptive_var_backup;
    r2_state_ = r2_state_backup;
    prime_mu_ = prime_mu_backup;
    last_ms_lambda_ = last_ms_lambda_backup;
    stats.nan_rolled_back = true;
  }

  ++step_;
  return stats;
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_from_centered_energy_inplace(
    CudaContext& ctx,
    T* d_params_inout,
    DeviceMatrixView<T> d_O_inout,
    const T* d_eps_bar,
    double loss_re,
    double variance,
    const T* d_walker_weights,
    const T* d_raw_local_energy) {
  const std::size_t B = d_O_inout.rows();
  const std::size_t P = d_O_inout.cols();
  if (!initialized_ || d_phi_.size() != P) {
    init(ctx, P, d_params_inout);
  }
  if (B == 0 || P == 0) return ferminet::opt::OptimizerStepStats{};

  const std::int64_t t = step_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0) || (cfg_.robust.prime_momentum && t > 0);
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  if (d_eps_bar != d_eps_bar_b_.data()) {
    d_eps_bar_b_.resize(B, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_eps_bar_b_.data(), d_eps_bar, B * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_weights_b_.size() != B || d_walker_weights == nullptr ||
      d_walker_weights != d_weights_b_.data()) {
    d_weights_b_.resize(B, false, ctx.stream());
    init_normalized_weights_kernel<T>
        <<<1, kBlockThreads, 0, ctx.stream()>>>(d_walker_weights, d_weights_b_.data(), B);
  }
  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);

  // 1. Coalesced column stats & `m2` + FP64 EMA update:
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  spring_col_stats_ema_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_O_inout, d_weights_b_.data(), d_w_ratio_b_.data(), gamma_f, 1.0 / bias_corr, d_mu_.data(),
      d_batch_diag_.data(), d_diag_ema_.data(), d_ema_backup_.data(), d_f_eff_.data());

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
  }

  // 2. Diagonal preconditioner `(D, D^{-1/2})`, `gram_trace`, `d_sqrt_prev`, `m_tilde`:
  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    // Exact FP64 sum of `f_eff` when normalizing:
    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                        d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                        d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, need_o_prev, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }

  // 3. Center & scale `d_O_inout` IN-PLACE into `O_tilde` (`0` extra `[B, P]` VRAM!):
  {
    const dim3 grid(p_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_inout, d_sqrt_weights_b_.data(), d_mu_.data(), d_D_inv_sqrt_.data(), d_O_inout);
  }

  // 4. Project `o_prev = O_tilde * d_sqrt_prev` (`[0..B)`) and `h_re = O_tilde * m_tilde` (`[B..2B)`)
  //    in ONE single high-occupancy coalesced pass over `O_tilde` (avoids `cublasSgemv(OP_T)` 1-SM stall!):
  d_proj_bk_.resize(2 * B, true, ctx.stream());
  if (need_o_prev || use_gauge) {
    launch_row_dots_2vec<T>(ctx, d_O_inout, need_o_prev ? d_work_p1_.data() : nullptr,
                            use_gauge ? d_work_p2_.data() : nullptr, T(0),
                            need_o_prev ? d_proj_bk_.data() : nullptr,
                            use_gauge ? (d_proj_bk_.data() + B) : nullptr);
  }

  // 5. `[B, B]` Gram `d_G_t_ = O_tilde * O_tilde^T` via Split-K / `syrk`:
  d_G_t_.resize(B * B, false, ctx.stream());
  launch_gram_syrk_fast<T>(ctx, d_O_inout.data(), B, P, d_O_inout.ld(), T(0), d_G_t_.data());

  auto mul_o_bar = [&](const T* d_vec_p, T* d_out_b) {
    DeviceArenaScope scope(ctx.arena());
    T* d_tmp = ctx.arena().alloc<T>(P);
    mul_sqrt_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data(), d_vec_p, d_tmp, P);
    launch_row_dots_2vec<T>(ctx, d_O_inout, d_tmp, nullptr, T(0), d_out_b, nullptr);
  };

  auto mul_otilde_T = [&](ConstDeviceMatrixView<T> vecs_kb, DeviceMatrixView<T> out_kp) {
    // Single-pass coalesced transpose back-projection for 1, 2, or 3 vectors simultaneously!
    const bool has1 = (vecs_kb.rows() >= 2);
    const bool has2 = (vecs_kb.rows() >= 3);
    if (has2) {
      robust_detail::col_dots_1to3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, vecs_kb.row_ptr(0), vecs_kb.row_ptr(1), vecs_kb.row_ptr(2), out_kp.row_ptr(0),
          out_kp.row_ptr(1), out_kp.row_ptr(2));
    } else {
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, vecs_kb.row_ptr(0), has1 ? vecs_kb.row_ptr(1) : nullptr, out_kp.row_ptr(0),
          has1 ? out_kp.row_ptr(1) : nullptr);
    }
  };

  return finish_gram_and_update(
      ctx, d_params_inout, B, P, loss_re, variance, eff_lr, mu_t, gram_trace, need_o_prev,
      use_gauge, mul_o_bar, mul_otilde_T, d_raw_local_energy,
      ConstDeviceMatrixView<T>(d_O_inout.data(), B, P, d_O_inout.ld()));
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_inplace(
    CudaContext& ctx,
    T* d_params_inout,
    DeviceMatrixView<T> d_O_inout,
    const T* d_local_energy,
    const T* d_walker_weights) {
  const std::size_t B = d_O_inout.rows();
  const std::size_t P = d_O_inout.cols();
  if (!initialized_ || d_phi_.size() != P) {
    init(ctx, P, d_params_inout);
  }
  double mean_re = 0.0, variance = 0.0;
  clip_local_energy_on_device(ctx, d_local_energy, d_walker_weights, B, mean_re, variance);
  return step_from_centered_energy_inplace(ctx, d_params_inout, d_O_inout, d_eps_bar_b_.data(),
                                           mean_re, variance, d_weights_b_.data(), d_local_energy);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step(
    CudaContext& ctx,
    T* d_params_inout,
    ConstDeviceMatrixView<T> d_O,
    const T* d_local_energy,
    const T* d_walker_weights) {
  const std::size_t B = d_O.rows();
  const std::size_t P = d_O.cols();
  const std::size_t total_bytes = B * P * sizeof(T);
  constexpr std::size_t kMaxDenseScratchBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // 4 GiB

  if (total_bytes <= kMaxDenseScratchBytes) {
    d_O_tilde_scratch_.resize(B * P, false, ctx.stream());
    if (d_O.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_O_tilde_scratch_.data(), d_O.data(), total_bytes,
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          d_O_tilde_scratch_.data(), P * sizeof(T), d_O.data(), d_O.ld() * sizeof(T),
          P * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return step_inplace(ctx, d_params_inout, d_O_tilde_scratch_.matrix_view(B, P), d_local_energy,
                        d_walker_weights);
  }

  // Large `[B, P]` non-destructive path: stream column shards directly from `d_O`!
  const std::size_t shard_cols =
      std::max<std::size_t>(65536, (1ULL << 30) / std::max<std::size_t>(B * sizeof(T), 1));
  return step_column_sharded(
      ctx, d_params_inout, B, P,
      [&](CudaContext& c, std::size_t c0, std::size_t nc, DeviceMatrixView<T> dst) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(dst.data(), dst.ld() * sizeof(T), d_O.data() + c0,
                                              d_O.ld() * sizeof(T), nc * sizeof(T), B,
                                              cudaMemcpyDeviceToDevice, c.stream()));
      },
      d_local_energy, d_walker_weights, shard_cols);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_column_sharded(
    CudaContext& ctx,
    T* d_params_inout,
    std::size_t B,
    std::size_t P,
    const GpuScoreColumnShardFn<T>& shard_fn,
    const T* d_local_energy,
    const T* d_walker_weights,
    std::size_t shard_cols) {
  if (!initialized_ || d_phi_.size() != P) {
    init(ctx, P, d_params_inout);
  }
  if (B == 0 || P == 0) return ferminet::opt::OptimizerStepStats{};

  double mean_re = 0.0, variance = 0.0;
  clip_local_energy_on_device(ctx, d_local_energy, d_walker_weights, B, mean_re, variance);
  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);

  const std::int64_t t = step_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0) || (cfg_.robust.prime_momentum && t > 0);
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  const std::size_t sc = std::min(std::max<std::size_t>(shard_cols, 1), P);
  DeviceBuffer<T> d_slab(B * sc, false, ctx.stream());

  // Pass 1: per-shard Welford stats + EMA update
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  for (std::size_t c0 = 0; c0 < P; c0 += sc) {
    const std::size_t nc = std::min(sc, P - c0);
    DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
    shard_fn(ctx, c0, nc, sub);
    const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
    spring_col_stats_ema_kernel<T><<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
        sub, d_weights_b_.data(), d_w_ratio_b_.data(), gamma_f, 1.0 / bias_corr, d_mu_.data() + c0,
        d_batch_diag_.data() + c0, d_diag_ema_.data() + c0, d_ema_backup_.data() + c0,
        d_f_eff_.data() + c0);
  }

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
  }

  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                        d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                        d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, need_o_prev, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }

  // Pass 2: accumulate `[B, B]` `syrk` & `[o_prev, h_re]` across shards
  d_proj_bk_.resize(2 * B, true, ctx.stream());
  d_G_t_.resize(B * B, true, ctx.stream());

  const bool single_shard = (sc >= P);
  for (std::size_t c0 = 0; c0 < P; c0 += sc) {
    const std::size_t nc = std::min(sc, P - c0);
    DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
    if (!single_shard) {
      shard_fn(ctx, c0, nc, sub);
    }
    const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
    const dim3 grid(c_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);

    const T beta = (c0 == 0) ? T(0) : T(1);
    if (need_o_prev || use_gauge) {
      launch_row_dots_2vec<T>(ctx, sub, need_o_prev ? (d_work_p1_.data() + c0) : nullptr,
                              use_gauge ? (d_work_p2_.data() + c0) : nullptr, beta,
                              need_o_prev ? d_proj_bk_.data() : nullptr,
                              use_gauge ? (d_proj_bk_.data() + B) : nullptr);
    }

    launch_gram_syrk_fast<T>(ctx, sub.data(), B, nc, nc, beta, d_G_t_.data());
  }

  auto mul_o_bar = [&](const T* d_vec_p, T* d_out_b) {
    for (std::size_t c0 = 0; c0 < P; c0 += sc) {
      const std::size_t nc = std::min(sc, P - c0);
      DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
      if (!single_shard) {
        shard_fn(ctx, c0, nc, sub);
        const unsigned int c_blk =
            static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(c_blk, static_cast<unsigned int>(B));
        spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);
      }
      DeviceArenaScope scope(ctx.arena());
      T* d_tmp = ctx.arena().alloc<T>(nc);
      const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
      mul_sqrt_vec_kernel<T>
          <<<c_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data() + c0, d_vec_p + c0, d_tmp, nc);
      launch_row_dots_2vec<T>(ctx, sub, d_tmp, nullptr, (c0 == 0) ? T(0) : T(1), d_out_b, nullptr);
    }
  };

  auto mul_otilde_T = [&](ConstDeviceMatrixView<T> vecs_kb, DeviceMatrixView<T> out_kp) {
    const bool has1 = (vecs_kb.rows() >= 2);
    const bool has2 = (vecs_kb.rows() >= 3);
    for (std::size_t c0 = 0; c0 < P; c0 += sc) {
      const std::size_t nc = std::min(sc, P - c0);
      DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
      const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
      if (!single_shard) {
        shard_fn(ctx, c0, nc, sub);
        const dim3 grid(c_blk, static_cast<unsigned int>(B));
        spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);
      }
      if (has2) {
        robust_detail::col_dots_1to3_kernel<T><<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
            sub, vecs_kb.row_ptr(0), vecs_kb.row_ptr(1), vecs_kb.row_ptr(2),
            out_kp.row_ptr(0) + c0, out_kp.row_ptr(1) + c0, out_kp.row_ptr(2) + c0);
      } else {
        col_dots_1or2_kernel<T><<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
            sub, vecs_kb.row_ptr(0), has1 ? vecs_kb.row_ptr(1) : nullptr, out_kp.row_ptr(0) + c0,
            has1 ? (out_kp.row_ptr(1) + c0) : nullptr);
      }
    }
  };

  auto recompute_ema_sharded = [&](const double* d_ps_q_in, const double* d_ps_wshift_in) {
    for (std::size_t c0 = 0; c0 < P; c0 += sc) {
      const std::size_t nc = std::min(sc, P - c0);
      DeviceMatrixView<T> sub(d_slab.data(), B, nc, nc);
      const unsigned int c_blk = static_cast<unsigned int>((nc + kBlockThreads - 1) / kBlockThreads);
      if (!single_shard) {
        shard_fn(ctx, c0, nc, sub);
        const dim3 grid(c_blk, static_cast<unsigned int>(B));
        spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            sub, d_sqrt_weights_b_.data(), d_mu_.data() + c0, d_D_inv_sqrt_.data() + c0, sub);
      }
      robust_detail::ps_clip_recompute_spring_ema_kernel<T>
          <<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
              ConstDeviceMatrixView<T>(sub.data(), B, nc, nc), d_D_.data() + c0, d_ps_q_in,
              d_ps_wshift_in, cfg_.precond.ema_decay, d_ema_backup_.data() + c0,
              d_diag_ema_.data() + c0);
    }
  };

  return finish_gram_and_update(ctx, d_params_inout, B, P, mean_re, variance, eff_lr, mu_t,
                                gram_trace, need_o_prev, use_gauge, mul_o_bar, mul_otilde_T,
                                d_local_energy, ConstDeviceMatrixView<T>{}, recompute_ema_sharded);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_complex_inplace(
    CudaContext& ctx,
    T* d_params_inout,
    DeviceMatrixView<T> d_O_re_inout,
    DeviceMatrixView<T> d_O_im_inout,
    const T* d_local_energy_re,
    const T* d_local_energy_im,
    const T* d_walker_weights) {
  const std::size_t B = d_O_re_inout.rows();
  const std::size_t M = 2 * B;
  const std::size_t P = d_O_re_inout.cols();
  assert(d_O_im_inout.rows() == B && d_O_im_inout.cols() == P);

  if (!initialized_ || d_phi_.size() != P) {
    init(ctx, P, d_params_inout);
  }
  if (B == 0 || P == 0) return ferminet::opt::OptimizerStepStats{};

  // 1. Download `[B]` complex local energies & clip with independent real/imag medians (`spring.py`):
  std::vector<T> h_er_t(B), h_ei_t(B);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_er_t.data(), d_local_energy_re, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ei_t.data(), d_local_energy_im, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  std::vector<double> h_w(B, 1.0);
  if (d_walker_weights != nullptr) {
    std::vector<T> h_wt(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_walker_weights, B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t i = 0; i < B; ++i) h_w[i] = static_cast<double>(h_wt[i]);
  } else {
    ctx.synchronize();
  }
  std::vector<double> h_er(B), h_ei(B);
  for (std::size_t i = 0; i < B; ++i) {
    h_er[i] = static_cast<double>(h_er_t[i]);
    h_ei[i] = static_cast<double>(h_ei_t[i]);
  }

  const ferminet::opt::LocalEnergyClipResult clip = ferminet::opt::clip_and_center_local_energies(
      h_er.data(), h_ei.data(), B, /*is_complex=*/true,
      cfg_.clip_local_energy, cfg_.clip_from_median, cfg_.center_at_clipped_energy,
      d_walker_weights != nullptr ? h_w.data() : nullptr);

  d_weights_b_.resize(B, false, ctx.stream());
  d_eps_bar_b_.resize(M, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_weights_b_.upload(clip.weights.data(), B, ctx.stream());
    d_eps_bar_b_.upload(clip.eps_bar.data(), M, ctx.stream());
  } else {
    std::vector<float> wf(B), ef(M);
    for (std::size_t i = 0; i < B; ++i) wf[i] = static_cast<float>(clip.weights[i]);
    for (std::size_t i = 0; i < M; ++i) ef[i] = static_cast<float>(clip.eps_bar[i]);
    d_weights_b_.upload(wf.data(), B, ctx.stream());
    d_eps_bar_b_.upload(ef.data(), M, ctx.stream());
  }

  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);

  const std::int64_t t = step_;
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0);
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  DeviceArenaScope outer_scope(ctx.arena());
  T* d_mu_im = ctx.arena().alloc<T>(P);

  // 2. Column stats (`mu_re`, `mu_im`, `m2 = m2_re + m2_im`) + FP64 EMA update:
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  spring_col_stats_ema_complex_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_O_re_inout, d_O_im_inout, d_weights_b_.data(), d_w_ratio_b_.data(),
      gamma_f, 1.0 / bias_corr, d_mu_.data(), d_mu_im,
      d_batch_diag_.data(), d_diag_ema_.data(), d_ema_backup_.data(), d_f_eff_.data());

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
  }

  // 3. Diagonal preconditioner `(D_t, D_t^{-1/2})` & `gram_trace`:
  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_part, nb, 1, d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_part, nb, 1, d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, need_o_prev, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_part, nb, 1, d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }

  T* d_m_tilde_im = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  if (use_gauge) {
    mul_vec_elem_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_D_inv_sqrt_.data(), d_mu_im, d_m_tilde_im, P);
  }

  // 4. Center & scale `d_O_re_inout` and `d_O_im_inout` IN-PLACE, then stack into `[M, P]` `O_tilde`:
  {
    const dim3 grid(p_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_re_inout, d_sqrt_weights_b_.data(), d_mu_.data(), d_D_inv_sqrt_.data(), d_O_re_inout);
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_im_inout, d_sqrt_weights_b_.data(), d_mu_im, d_D_inv_sqrt_.data(), d_O_im_inout);
  }

  d_O_tilde_scratch_.resize(M * P, false, ctx.stream());
  if (d_O_re_inout.is_contiguous()) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_O_tilde_scratch_.data(), d_O_re_inout.data(),
                                        B * P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
        d_O_tilde_scratch_.data(), P * sizeof(T), d_O_re_inout.data(), d_O_re_inout.ld() * sizeof(T),
        P * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_O_im_inout.is_contiguous()) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_O_tilde_scratch_.data() + B * P, d_O_im_inout.data(),
                                        B * P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
        d_O_tilde_scratch_.data() + B * P, P * sizeof(T), d_O_im_inout.data(),
        d_O_im_inout.ld() * sizeof(T), P * sizeof(T), B, cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  ConstDeviceMatrixView<T> O_tilde_mp(d_O_tilde_scratch_.data(), M, P, P);

  // 5. Row projections `o_prev`, `h_re`, `h_im` (`[M]`):
  T* d_o_prev_m = need_o_prev ? ctx.arena().alloc<T>(M) : nullptr;
  T* d_h_re_m = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  T* d_h_im_m = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  if (need_o_prev || use_gauge) {
    launch_row_dots_2vec<T>(ctx, O_tilde_mp, need_o_prev ? d_work_p1_.data() : nullptr,
                            use_gauge ? d_work_p2_.data() : nullptr, T(0), d_o_prev_m, d_h_re_m);
  }
  if (use_gauge) {
    launch_row_dots_2vec<T>(ctx, O_tilde_mp, d_m_tilde_im, nullptr, T(0), d_h_im_m, nullptr);
  }

  // 6. `[M, M]` Gram `G_c = O_tilde * O_tilde^T`:
  d_G_t_.resize(M * M, false, ctx.stream());
  launch_gram_syrk_fast<T>(ctx, O_tilde_mp.data(), M, P, P, T(0), d_G_t_.data());

  const std::size_t k_rhs = use_gauge ? 3 : 1;
  d_G_f64_.resize(M * M, false, ctx.stream());
  d_G_chol_f64_.resize(M * M, false, ctx.stream());
  d_rhs_f64_.resize(M * k_rhs, false, ctx.stream());
  d_o_bar_phi_f64_.resize(M, false, ctx.stream());

  // 6B. Optional #1 PS-Clip / Huber-IRLS Joint Score+Energy Robust Weighting for Complex SPRING:
  //     Block-diagonal re-centering `P_{2B} = diag((I - u u^T) Q, (I - u u^T) Q)` in O(B^2).
  double ps_clip_ess_ratio = 1.0;
  bool ps_clip_reweighted = false;
  double* d_ps_q = nullptr;
  double* d_ps_u = nullptr;
  const T* d_mu_re_active = d_mu_.data();
  const T* d_mu_im_active = d_mu_im;

  auto apply_p2b = [&](const T* src_2b, T* dst_2b) {
    robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        src_2b, d_ps_q, d_ps_u, B, dst_2b);
    robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        src_2b + B, d_ps_q, d_ps_u, B, dst_2b + B);
  };
  auto apply_p2b_T = [&](const T* src_2b, T* dst_2b) {
    robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(src_2b, 1, B, B), d_ps_q, d_ps_u,
        DeviceMatrixView<T>(dst_2b, 1, B, B));
    robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(src_2b + B, 1, B, B), d_ps_q, d_ps_u,
        DeviceMatrixView<T>(dst_2b + B, 1, B, B));
  };

  if (cfg_.robust.ps_clip && B > 0) {
    const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
    const unsigned int mm_blk =
        static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
    const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);

    double* d_gdiag = ctx.arena().alloc<double>(M);
    robust_detail::extract_gram_diag_f64_kernel<T>
        <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_t_.data(), M, d_gdiag);
    std::vector<double> h_gdiag(M, 0.0);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, M * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();

    std::vector<double> h_s(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      const double pb = clip.weights[b];
      const double g_sum = h_gdiag[b] + h_gdiag[B + b];
      h_s[b] = (pb > 1.0e-30 && g_sum > 0.0) ? std::sqrt(g_sum / pb) : 0.0;
    }

    const auto ps = robust_detail::compute_ps_clip_weights_host(
        clip.weights.data(), h_s.data(), h_er.data(), B, cfg_.robust.ps_clip_c_o,
        cfg_.robust.ps_clip_c_e, cfg_.robust.ps_clip_ess_min, h_ei.data());
    ps_clip_ess_ratio = ps.ess_ratio;

    if (ps.any_downweighted) {
      ps_clip_reweighted = true;
      d_ps_q = ctx.arena().alloc<double>(B);
      d_ps_u = ctx.arena().alloc<double>(B);
      double* d_ps_wshift = ctx.arena().alloc<double>(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));

      // Promote pure symmetrized complex Gram `G_c` (`[2B, 2B]`) into `d_G_f64_`:
      symmetrize_promote_gram_f64_kernel<T><<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), M, 0.0);

      // Update complex gauge vectors `(mu_re, mu_im)` and `(h_re, h_im)` before P_{2B}:
      if (use_gauge) {
        double* d_w_re_2b = ctx.arena().alloc<double>(M);
        double* d_w_im_2b = ctx.arena().alloc<double>(M);
        double* d_gc_wre = ctx.arena().alloc<double>(M);
        double* d_gc_wim = ctx.arena().alloc<double>(M);
        robust_detail::ps_clip_pack_wshift_complex_f64_kernel
            <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_wshift, B, d_w_re_2b, d_w_im_2b);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_G_f64_.data(), M,
                           d_w_re_2b, 0.0, d_gc_wre);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_G_f64_.data(), M,
                           d_w_im_2b, 0.0, d_gc_wim);
        robust_detail::add_f64_to_t_vec_kernel<T>
            <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_h_re_m, d_gc_wre, M, d_h_re_m);
        robust_detail::add_f64_to_t_vec_kernel<T>
            <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_h_im_m, d_gc_wim, M, d_h_im_m);

        T* d_wshift_t = ctx.arena().alloc<T>(B);
        T* d_ot_ws_re = ctx.arena().alloc<T>(P);
        T* d_ot_ws_im = ctx.arena().alloc<T>(P);
        T* d_mu_re_eff = ctx.arena().alloc<T>(P);
        T* d_mu_im_eff = ctx.arena().alloc<T>(P);
        cast_vec_kernel<double, T>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_wshift, d_wshift_t, B);
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            ConstDeviceMatrixView<T>(O_tilde_mp.data(), B, P, P), d_wshift_t, nullptr, d_ot_ws_re,
            nullptr);
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            ConstDeviceMatrixView<T>(O_tilde_mp.data() + B * P, B, P, P), d_wshift_t, nullptr,
            d_ot_ws_im, nullptr);
        robust_detail::ps_clip_update_mu_gauge_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_mu_.data(), d_D_.data(), d_ot_ws_re, P, d_mu_re_eff);
        robust_detail::ps_clip_update_mu_gauge_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_mu_im, d_D_.data(), d_ot_ws_im, P, d_mu_im_eff);
        d_mu_re_active = d_mu_re_eff;
        d_mu_im_active = d_mu_im_eff;
      }

      // Exact O(B^2) complex Gram re-centering: `G^(p~) = (I - U U^T) diag(Q,Q) G diag(Q,Q) (I - U U^T)`:
      robust_detail::ps_clip_scale_gram_complex_f64_kernel
          <<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_f64_.data(), d_ps_q, B);
      double* d_U_m2 = ctx.arena().alloc<double>(M * 2);
      double* d_GU_m2 = ctx.arena().alloc<double>(M * 2);
      double* d_UtGU_22 = ctx.arena().alloc<double>(4);
      robust_detail::ps_clip_build_u_complex_f64_kernel
          <<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, B, d_U_m2);
      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M, 2, M, 1.0,
                         d_G_f64_.data(), M, d_U_m2, 2, 0.0, d_GU_m2, 2);
      blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, 2, 2, M, 1.0,
                         d_U_m2, 2, d_GU_m2, 2, 0.0, d_UtGU_22, 2);
      robust_detail::ps_clip_recenter_gram_complex_f64_kernel
          <<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_f64_.data(), nullptr, d_ps_u, d_GU_m2,
                                                       d_UtGU_22, B, 0.0);

      double h_utgu[4]{0.0, 0.0, 0.0, 0.0};
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_utgu, d_UtGU_22, 4 * sizeof(double),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      double tr_q = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        tr_q += ps.q[b] * ps.q[b] * (h_gdiag[b] + h_gdiag[B + b]);
      }
      gram_trace = std::max(tr_q - h_utgu[0] - h_utgu[3], 0.0);

      // Transform `o_prev`, `h_re`, `h_im` by `P_{2B}`:
      if (need_o_prev) apply_p2b(d_o_prev_m, d_o_prev_m);
      if (use_gauge) {
        apply_p2b(d_h_re_m, d_h_re_m);
        apply_p2b(d_h_im_m, d_h_im_m);
      }

      // Feed `p_tilde` consistently to complex `eps_bar` (strictly preserves zero-variance!):
      const ferminet::opt::LocalEnergyClipResult clip_ps =
          ferminet::opt::clip_and_center_local_energies(
              h_er.data(), h_ei.data(), B, /*is_complex=*/true, cfg_.clip_local_energy,
              cfg_.clip_from_median, cfg_.center_at_clipped_energy, ps.p_tilde.data());
      if constexpr (std::is_same_v<T, double>) {
        d_eps_bar_b_.upload(clip_ps.eps_bar.data(), M, ctx.stream());
      } else {
        std::vector<float> ef(M);
        for (std::size_t i = 0; i < M; ++i) ef[i] = static_cast<float>(clip_ps.eps_bar[i]);
        d_eps_bar_b_.upload(ef.data(), M, ctx.stream());
      }

      // Recompute clean Huber-IRLS complex diagonal Fisher EMA:
      robust_detail::ps_clip_recompute_spring_complex_ema_kernel<T>
          <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(O_tilde_mp, B, d_D_.data(), d_ps_q,
                                                      d_ps_wshift, gamma_f, d_ema_backup_.data(),
                                                      d_diag_ema_.data());
    }
  }

  const auto adaptive_var_backup = adaptive_var_;
  const double gram_trace_mean =
      ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, M, /*is_complex=*/true);
  const double damping =
      ferminet::opt::compute_damping(cfg_.damping, t, gram_trace_mean, clip.variance, &adaptive_var_);
  const double lambda_safe = std::max(damping, 1.0e-30);

  // 7. FP64 `[M, M]` Dual Gram Solve (`k_rhs = 1` or `3`):
  {
    const unsigned int mm_blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
    if (!ps_clip_reweighted) {
      symmetrize_promote_gram_f64_kernel<T><<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), M, lambda_safe);
    } else {
      robust_detail::copy_add_diag_f64_kernel<<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_f64_.data(), d_G_chol_f64_.data(), M, lambda_safe);
    }

    const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
    build_dual_rhs_complex_f64_kernel<T><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_o_prev_m, d_h_re_m, d_h_im_m, M, mu_t, need_o_prev, use_gauge,
        d_rhs_f64_.data());
  }

  bool used_cholesky = false;
  if (cfg_.gram.solver == ferminet::opt::SolverType::Cholesky) {
    DeviceArenaScope scope(ctx.arena());
    const int mi = static_cast<int>(M);
    int lwork = 0;
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
        ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi, d_G_chol_f64_.data(), mi, &lwork));
    double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi,
                                             d_G_chol_f64_.data(), mi, d_work, lwork,
                                             d_info_.data()));
    const double min_pivot = 0.5 * std::sqrt(lambda_safe);
    check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_G_chol_f64_.data(), M, min_pivot, d_info_.data(), d_info_.data() + 1);
    int h_ok = 0;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_.data() + 1, sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    if (h_ok == 1) {
      used_cholesky = true;
      const double one = 1.0;
      const int kr = static_cast<int>(k_rhs);
      if (k_rhs == 1) {
        FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi, 1,
                                                 d_G_chol_f64_.data(), mi, d_rhs_f64_.data(), mi,
                                                 d_info_.data()));
      } else {
        FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                          CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, kr, mi, &one,
                                          d_G_chol_f64_.data(), mi, d_rhs_f64_.data(), kr));
        FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                          CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, kr, mi, &one,
                                          d_G_chol_f64_.data(), mi, d_rhs_f64_.data(), kr));
      }
    }
  }

  if (!used_cholesky) {
    d_eigvals_f64_.resize(M, false, ctx.stream());
    blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), M, M, M),
                               d_eigvals_f64_.data(),
                               DeviceMatrixView<double>(d_G_chol_f64_.data(), M, M, M));
    DeviceArenaScope scope(ctx.arena());
    double* d_vt_rhs = ctx.arena().alloc<double>(M * k_rhs);
    double* d_Vs = ctx.arena().alloc<double>(M * M);
    const unsigned int mm_blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
    scale_eigvecs_inv_f64_kernel<<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, M, 1.0, 0.0, lambda_safe);
    blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, M, k_rhs, M, 1.0,
                       d_G_chol_f64_.data(), M, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M, k_rhs, M, 1.0,
                       d_Vs, M, d_vt_rhs, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);
  }

  double u_dots[3]{0.0, 0.0, 0.0};
  T* d_dual_c_t = ctx.arena().alloc<T>(M);
  T* d_u_re_t = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  T* d_u_im_t = use_gauge ? ctx.arena().alloc<T>(M) : nullptr;
  {
    DeviceArenaScope scope(ctx.arena());
    double* d_c_col_f64 = ctx.arena().alloc<double>(M);
    extract_dual_sol_complex_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_rhs_f64_.data(), M, use_gauge, d_c_col_f64, d_dual_c_t, d_u_re_t, d_u_im_t,
        d_scalars_.data());
    blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_G_f64_.data(), M, d_c_col_f64,
                       0.0, d_o_bar_phi_f64_.data());
    if (need_o_prev) {
      const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
      add_mu_oprev_f64_kernel<T><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_o_prev_m, M, mu_t);
    }
    if (use_gauge) {
      d_scalars_.download(u_dots, 3, ctx.stream());
    }
  }

  // 8. Back-project `ot_c = O_tilde^T * dual_c` (and `ot_ur`, `ot_ui` if `use_gauge`):
  T* d_ot_c = ctx.arena().alloc<T>(P);
  T* d_ot_ur = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  T* d_ot_ui = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  if (ps_clip_reweighted) {
    apply_p2b_T(d_dual_c_t, d_dual_c_t);
    if (use_gauge) {
      apply_p2b_T(d_u_re_t, d_u_re_t);
      apply_p2b_T(d_u_im_t, d_u_im_t);
    }
  }
  col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      O_tilde_mp, d_dual_c_t, use_gauge ? d_u_re_t : nullptr, d_ot_c, d_ot_ur);
  if (use_gauge) {
    col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        O_tilde_mp, d_u_im_t, nullptr, d_ot_ui, nullptr);
  }

  // 9. Assemble `phi_new` (`d_work_p1_`) + complex `2 x 2` SMW gauge lock:
  T* d_vg_im = use_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  double c2x2_00 = 1.0, c2x2_01 = 0.0, c2x2_11 = 1.0, c2x2_det = 1.0;
  double gauge_alpha_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(5 * nb);
    assemble_phi_and_complex_gauge_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_re_active, d_mu_im_active, d_ot_c, d_ot_ur,
        d_ot_ui, P, mu_t, use_gauge, d_work_p1_.data(), d_work_p2_.data(), d_vg_im, d_part);
    if (use_gauge) {
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_part, nb, 5, d_scalars_.data());
      double h_gm[5]{0.0, 0.0, 0.0, 0.0, 0.0};
      d_scalars_.download(h_gm, 5, ctx.stream());
      ctx.synchronize();
      const double ridge = lambda_safe / cfg_.gram.mean_score_weight;
      c2x2_00 = ridge + lambda_safe * u_dots[0] + h_gm[0];
      c2x2_01 = lambda_safe * u_dots[1] + h_gm[1];
      c2x2_11 = ridge + lambda_safe * u_dots[2] + h_gm[2];
      c2x2_det = std::max(c2x2_00 * c2x2_11 - c2x2_01 * c2x2_01, 1.0e-60);
      const double alpha0 = (c2x2_11 * h_gm[3] - c2x2_01 * h_gm[4]) / c2x2_det;
      const double alpha1 = (-c2x2_01 * h_gm[3] + c2x2_00 * h_gm[4]) / c2x2_det;
      gauge_alpha_norm_sq = alpha0 * alpha0 + alpha1 * alpha1;
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha0), d_work_p2_.data(), d_work_p1_.data());
      blas::axpy<T>(ctx, P, static_cast<T>(-alpha1), d_vg_im, d_work_p1_.data());
      const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
      apply_complex_gauge_to_obar_f64_kernel<<<m_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_rhs_f64_.data(), M, -lambda_safe * alpha0,
          -lambda_safe * alpha1);
    }
  }

  // 10. Dual trust-region norms:
  double fs_norm_sq = 0.0, precond_norm_sq = 0.0, phi_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb_m = calc_reduce_blocks(M);
    const unsigned int nb_p = calc_reduce_blocks(P);
    double* d_part_m = ctx.arena().alloc<double>(nb_m);
    double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
    dot_partials_f64_kernel<double>
        <<<nb_m, kBlockThreads, 0, ctx.stream()>>>(d_o_bar_phi_f64_.data(), nullptr, M, d_part_m);
    spring_phi_norms_partials_kernel<T>
        <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), d_D_.data(), P, d_part_p);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_part_m, nb_m, 1, d_scalars_.data());
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_part_p, nb_p, 2, d_scalars_.data() + 1);
    double h_norms[3]{0.0, 0.0, 0.0};
    d_scalars_.download(h_norms, 3, ctx.stream());
    ctx.synchronize();
    fs_norm_sq = h_norms[0];
    precond_norm_sq = h_norms[1];
    phi_norm_sq = h_norms[2];
  }

  const ferminet::opt::TrustRegionResult tr = ferminet::opt::compute_trust_region_scale(
      eff_lr, cfg_.norm_constraint, cfg_.trust_region_metric, fs_norm_sq, precond_norm_sq,
      phi_norm_sq);

  // 11. Optional Decoupled / Nullspace / Spherical Weight Decay:
  T* d_v_wd = nullptr;
  double wd_coeff = 0.0;
  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None) {
    wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    T* d_w_wd = ctx.arena().alloc<T>(P);
    d_v_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params_inout, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
           d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_wd_mask_.data(), d_anchor_params_.data(), use_anchor, P, d_w_wd);
    }

    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::Decoupled) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_v_wd, d_w_wd, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      T* d_tmp_p = ctx.arena().alloc<T>(P);
      T* d_qw_t = ctx.arena().alloc<T>(M);
      double* d_cw_f64 = ctx.arena().alloc<double>(M);
      T* d_cw_t = ctx.arena().alloc<T>(M);
      T* d_ot_cw = ctx.arena().alloc<T>(P);
      mul_sqrt_vec_kernel<T>
          <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data(), d_w_wd, d_tmp_p, P);
      launch_row_dots_2vec<T>(ctx, O_tilde_mp, d_tmp_p, nullptr, T(0), d_qw_t, nullptr);
      if (ps_clip_reweighted) apply_p2b(d_qw_t, d_qw_t);

      const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
      cast_vec_kernel<T, double><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_qw_t, d_cw_f64, M);
      const int mi = static_cast<int>(M);
      if (used_cholesky) {
        FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, mi, 1,
                                                 d_G_chol_f64_.data(), mi, d_cw_f64, mi,
                                                 d_info_.data()));
      } else {
        double* d_vt_q = ctx.arena().alloc<double>(M);
        double* d_Vs = ctx.arena().alloc<double>(M * M);
        const unsigned int mm_blk =
            static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
        scale_eigvecs_inv_f64_kernel<<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, M, 1.0, 0.0, lambda_safe);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, M, M, 1.0, d_G_chol_f64_.data(), M,
                           d_cw_f64, 0.0, d_vt_q);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, M, M, 1.0, d_Vs, M, d_vt_q, 0.0,
                           d_cw_f64);
      }
      cast_vec_kernel<double, T><<<m_blk, kBlockThreads, 0, ctx.stream()>>>(d_cw_f64, d_cw_t, M);
      if (ps_clip_reweighted) apply_p2b_T(d_cw_t, d_cw_t);
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          O_tilde_mp, d_cw_t, nullptr, d_ot_cw, nullptr);
      compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
      if (use_gauge) {
        const double rhs0 = dot_fp64_to_host<T>(ctx, P, d_mu_re_active, d_v_wd, d_scalars_);
        const double rhs1 = dot_fp64_to_host<T>(ctx, P, d_mu_im_active, d_v_wd, d_scalars_);
        const double a0 = (c2x2_11 * rhs0 - c2x2_01 * rhs1) / c2x2_det;
        const double a1 = (-c2x2_01 * rhs0 + c2x2_00 * rhs1) / c2x2_det;
        blas::axpy<T>(ctx, P, static_cast<T>(-a0), d_work_p2_.data(), d_v_wd);
        blas::axpy<T>(ctx, P, static_cast<T>(-a1), d_vg_im, d_v_wd);
      }
    }
  }

  // 12. NaN Rollback Guard & Parameter Update:
  int h_bad = (!std::isfinite(clip.mean_re) || !std::isfinite(clip.mean_im) ||
               !std::isfinite(tr.step_norm))
                  ? 1
                  : 0;
  if (h_bad == 0 && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data(), 0, sizeof(int), ctx.stream()));
    const unsigned int nb = calc_reduce_blocks(P);
    check_all_finite_kernel<T>
        <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), P, d_info_.data());
    if (d_v_wd != nullptr) {
      check_all_finite_kernel<T>
          <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_v_wd, P, d_info_.data());
    }
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(&h_bad, d_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats stats;
  stats.step = t;
  stats.loss_re = clip.mean_re;
  stats.loss_im = clip.mean_im;
  stats.variance = clip.variance;
  stats.learning_rate = eff_lr;
  stats.damping = damping;
  stats.momentum = mu_t;
  stats.trust_scale = tr.trust_scale;
  stats.norm_constraint = cfg_.norm_constraint;
  stats.step_norm = tr.step_norm;
  stats.fs_norm_sq = fs_norm_sq;
  stats.precond_norm_sq = precond_norm_sq;
  stats.phi_norm_sq = phi_norm_sq;
  stats.gram_trace_mean = gram_trace_mean;
  stats.gauge_alpha_norm_sq = gauge_alpha_norm_sq;
  stats.ps_clip_ess_ratio = ps_clip_ess_ratio;

  if (h_bad == 0) {
    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    spring_apply_step_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_phi_.data(), d_work_p1_.data(), d_v_wd, P, scale_1, wd_coeff, mom_scale);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    adaptive_var_ = adaptive_var_backup;
    stats.nan_rolled_back = true;
  }

  ++step_;
  return stats;
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuSpringOptimizer<T>::step_complex(
    CudaContext& ctx,
    T* d_params_inout,
    ConstDeviceMatrixView<T> d_O_re,
    ConstDeviceMatrixView<T> d_O_im,
    const T* d_local_energy_re,
    const T* d_local_energy_im,
    const T* d_walker_weights) {
  const std::size_t B = d_O_re.rows();
  const std::size_t P = d_O_re.cols();
  assert(d_O_im.rows() == B && d_O_im.cols() == P);
  DeviceBuffer<T> d_re_tmp(B * P, false, ctx.stream());
  DeviceBuffer<T> d_im_tmp(B * P, false, ctx.stream());
  if (B * P > 0) {
    if (d_O_re.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_re_tmp.data(), d_O_re.data(), B * P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_re_tmp.data(), P * sizeof(T), d_O_re.data(),
                                            d_O_re.ld() * sizeof(T), P * sizeof(T), B,
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (d_O_im.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_im_tmp.data(), d_O_im.data(), B * P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_im_tmp.data(), P * sizeof(T), d_O_im.data(),
                                            d_O_im.ld() * sizeof(T), P * sizeof(T), B,
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  }
  return step_complex_inplace(ctx, d_params_inout, d_re_tmp.matrix_view(B, P),
                              d_im_tmp.matrix_view(B, P), d_local_energy_re, d_local_energy_im,
                              d_walker_weights);
}

template <typename T>
void GpuSpringOptimizer<T>::reset_velocity(CudaContext& ctx) {
  if (num_params_ > 0 && d_phi_.size() == num_params_) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_phi_.data(), 0, num_params_ * sizeof(T), ctx.stream()));
  }
  prime_mu_ = -1.0;
  pending_prime_mu_ = -1.0;
  has_pending_prime_mu_ = false;
}

namespace {

__global__ void scale_eig_rhs_f64_kernel(const double* vt_rhs,
                                         const double* eigs,
                                         double* out,
                                         std::size_t B,
                                         std::size_t nrhs,
                                         double lam) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * nrhs) return;
  const std::size_t row = idx / nrhs;
  const double ev = fmax(eigs[row], 0.0);
  out[idx] = vt_rhs[idx] / fmax(ev + lam, 1.0e-30);
}

template <typename T>
__global__ void spring_grad_and_precond_kernel(const T* ot_eps,
                                               const T* d_vec,
                                               const T* d_inv_sqrt,
                                               std::size_t P,
                                               T* g_1x_out,
                                               T* precond_grad_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double oe = static_cast<double>(ot_eps[j]);
  if (g_1x_out != nullptr) {
    g_1x_out[j] = static_cast<T>(sqrt(fmax(static_cast<double>(d_vec[j]), 0.0)) * oe);
  }
  if (precond_grad_out != nullptr) {
    precond_grad_out[j] = static_cast<T>(static_cast<double>(d_inv_sqrt[j]) * oe);
  }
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
__global__ void scale_rows_by_sqrt_d_kernel(const T* d_vec,
                                            ConstDeviceMatrixView<T> V_kp,
                                            DeviceMatrixView<T> out_kp) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = blockIdx.y;
  if (r >= V_kp.rows() || j >= V_kp.cols()) return;
  const double sd = sqrt(fmax(static_cast<double>(d_vec[j]), 0.0));
  out_kp(r, j) = static_cast<T>(sd * static_cast<double>(V_kp(r, j)));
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

}  // namespace

template <typename T>
std::vector<SecondOrderCandidateOut> GpuSpringOptimizer<T>::prepare_and_generate_candidates_inplace(
    CudaContext& ctx,
    const T* d_params,
    DeviceMatrixView<T> d_O_inout,
    const T* d_eps_bar,
    double loss_re,
    double variance,
    const T* d_walker_weights,
    const std::vector<SecondOrderCandidateSpec>& specs,
    T* const* d_deltas_out,
    T* const* d_phis_out,
    T* d_precond_grad_out,
    T* d_g_1x_out,
    const T* d_raw_local_energy) {
  const std::size_t B = d_O_inout.rows();
  const std::size_t P = d_O_inout.cols();
  const std::size_t M = specs.size();
  std::vector<SecondOrderCandidateOut> results(M);
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (!initialized_ || d_phi_.size() != P) {
    init(ctx, P, d_params);
  }
  if (B == 0 || P == 0) return results;

  const std::int64_t t = step_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult;
  double mu_t = cfg_.momentum.eval(t);
  const bool use_prime = cfg_.robust.prime_momentum && B > 0;
  const bool any_spec_mom = std::any_of(specs.begin(), specs.end(),
                                        [](const SecondOrderCandidateSpec& s) {
                                          return s.include_momentum;
                                        });
  const bool any_mom = any_spec_mom && (mu_t != 0.0 || (use_prime && t > 0));
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  if (d_eps_bar != d_eps_bar_b_.data()) {
    d_eps_bar_b_.resize(B, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_eps_bar_b_.data(), d_eps_bar, B * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_weights_b_.size() != B || d_walker_weights == nullptr ||
      d_walker_weights != d_weights_b_.data()) {
    d_weights_b_.resize(B, false, ctx.stream());
    init_normalized_weights_kernel<T>
        <<<1, kBlockThreads, 0, ctx.stream()>>>(d_walker_weights, d_weights_b_.data(), B);
  }
  d_sqrt_weights_b_.resize(B, false, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_w_ratio_b_.resize(B, false, ctx.stream());
  }
  precompute_walker_weight_tables_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
      d_weights_b_.data(), d_sqrt_weights_b_.data(),
      std::is_same_v<T, double> ? d_w_ratio_b_.data() : nullptr, B);

  // 1. Coalesced column stats + FP64 diagonal Fisher EMA (saved in `d_ema_backup_`):
  const double gamma_f = cfg_.precond.ema_decay;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(t + 1)), 1.0e-8);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
  spring_col_stats_ema_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_O_inout, d_weights_b_.data(), d_w_ratio_b_.data(), gamma_f, 1.0 / bias_corr, d_mu_.data(),
      d_batch_diag_.data(), d_diag_ema_.data(), d_ema_backup_.data(), d_f_eff_.data());

  if (cfg_.precond.per_leaf_rms && !precond_leaves_.empty()) {
    spring_per_leaf_rms_kernel<GpuLeafSpan>
        <<<static_cast<unsigned int>(precond_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
            d_f_eff_.data(), d_precond_leaves_.data(), precond_leaves_.size());
  }

  // 2. Diagonal preconditioner `(D, D^{-1/2})`, `gram_trace`, `d_sqrt_prev`, `m_tilde`:
  double gram_trace = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(nb);
    double inv_d_mean = 1.0;
    const double* d_src_for_precond = d_f_eff_.data();

    if (cfg_.precond.beta != 0.0 && cfg_.precond.normalize) {
      double* d_draw = ctx.arena().alloc<double>(P);
      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, true, 1.0, 0.0, 1.0, d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                        d_scalars_.data());
      double f_sum = 0.0;
      d_scalars_.download(&f_sum, 1, ctx.stream());
      ctx.synchronize();
      const double f_mean = f_sum / static_cast<double>(P);
      const bool use_rel = (f_mean > 1.0e-30);
      const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

      spring_d_raw_partials_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_f_eff_.data(), d_draw, P, use_rel, inv_f_mean, cfg_.precond.eps, cfg_.precond.beta,
          d_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                        d_scalars_.data());
      double d_raw_sum = 0.0;
      d_scalars_.download(&d_raw_sum, 1, ctx.stream());
      ctx.synchronize();
      inv_d_mean = 1.0 / std::max(d_raw_sum / static_cast<double>(P), 1.0e-30);
      d_src_for_precond = d_draw;
    }

    spring_finalize_precond_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_src_for_precond, d_batch_diag_.data(), d_phi_.data(), d_mu_.data(), P, cfg_.precond.beta,
        cfg_.precond.normalize, inv_d_mean, cfg_.precond.eps, any_mom, use_gauge, d_D_.data(),
        d_D_inv_sqrt_.data(), d_work_p1_.data(), d_work_p2_.data(), d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&gram_trace, 1, ctx.stream());
    ctx.synchronize();
  }
  double gram_trace_mean = ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, B, false);

  // 3. Center & scale `d_O_inout` IN-PLACE into `O_tilde`:
  {
    const dim3 grid(p_blk, static_cast<unsigned int>(B));
    spring_center_scale_otilde_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_inout, d_sqrt_weights_b_.data(), d_mu_.data(), d_D_inv_sqrt_.data(), d_O_inout);
  }

  // 4. Project `o_prev = O_tilde * d_sqrt_prev` and `h_re = O_tilde * m_tilde`:
  d_proj_bk_.resize(2 * B, true, ctx.stream());
  if (any_mom || use_gauge) {
    launch_row_dots_2vec<T>(ctx, d_O_inout, any_mom ? d_work_p1_.data() : nullptr,
                            use_gauge ? d_work_p2_.data() : nullptr, T(0),
                            any_mom ? d_proj_bk_.data() : nullptr,
                            use_gauge ? (d_proj_bk_.data() + B) : nullptr);
  }

  // 5. Compute `g_1x = O_bar^T * eps_bar = D^{1/2} O_tilde^T * eps_bar` & optional `D^{-1} g_1x`:
  DeviceArenaScope cand_scope(ctx.arena());
  T* d_g_1x = (d_g_1x_out != nullptr) ? d_g_1x_out : ctx.arena().alloc<T>(P);
  {
    DeviceArenaScope g_scope(ctx.arena());
    T* d_ot_eps = ctx.arena().alloc<T>(P);
    col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_O_inout, d_eps_bar_b_.data(), nullptr, d_ot_eps, nullptr);
    spring_grad_and_precond_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ot_eps, d_D_.data(), d_D_inv_sqrt_.data(), P, d_g_1x, d_precond_grad_out);
  }

  if (M == 0) return results;

  // 6. `[B, B]` Gram `G_c = O_tilde * O_tilde^T` + ONE FP64 eigendecomposition `G_c = V diag(sigma) V^T`:
  d_G_t_.resize(B * B, false, ctx.stream());
  launch_gram_syrk_fast<T>(ctx, d_O_inout.data(), B, P, d_O_inout.ld(), T(0), d_G_t_.data());

  d_G_f64_.resize(B * B, false, ctx.stream());
  d_G_chol_f64_.resize(B * B, false, ctx.stream());
  d_eigvals_f64_.resize(B, false, ctx.stream());
  d_rhs_f64_.resize(2 * B, false, ctx.stream());
  d_dual_bk_.resize(2 * B, false, ctx.stream());
  d_o_bar_phi_f64_.resize(B, false, ctx.stream());
  d_backproj_pk_.resize(2 * P, false, ctx.stream());

  // Optional #1 PS-Clip / Huber-IRLS algebraic O(B^2) re-centering (keeps `d_O_inout` untouched
  // so SLM's `apply_o_bar_basis` stays exact on base weights `p_b`!):
  const unsigned int bb_blk = static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
  double ps_clip_ess_ratio = 1.0;
  bool ps_clip_reweighted = false;
  double* d_ps_q = nullptr;
  double* d_ps_u = nullptr;
  const T* d_mu_active = d_mu_.data();

  if (cfg_.robust.ps_clip && B > 0) {
    double* d_gdiag = ctx.arena().alloc<double>(B);
    robust_detail::extract_gram_diag_f64_kernel<T>
        <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_t_.data(), B, d_gdiag);
    std::vector<double> h_gdiag(B, 0.0);
    std::vector<T> h_wt(B), h_el_t(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, B * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_wt.data(), d_weights_b_.data(), B * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    if (d_raw_local_energy != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_raw_local_energy, B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_eps_bar_b_.data(), B * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    }
    ctx.synchronize();

    std::vector<double> h_p(B, 0.0), h_s(B, 0.0), h_el(B, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      h_p[b] = static_cast<double>(h_wt[b]);
      h_s[b] = (h_p[b] > 1.0e-30 && h_gdiag[b] > 0.0) ? std::sqrt(h_gdiag[b] / h_p[b]) : 0.0;
      if (d_raw_local_energy != nullptr) {
        h_el[b] = static_cast<double>(h_el_t[b]);
      } else {
        h_el[b] = (h_p[b] > 1.0e-30) ? (static_cast<double>(h_el_t[b]) / std::sqrt(h_p[b])) : 0.0;
      }
    }

    const auto ps = robust_detail::compute_ps_clip_weights_host(
        h_p.data(), h_s.data(), h_el.data(), B, cfg_.robust.ps_clip_c_o, cfg_.robust.ps_clip_c_e,
        cfg_.robust.ps_clip_ess_min);
    ps_clip_ess_ratio = ps.ess_ratio;

    if (ps.any_downweighted) {
      ps_clip_reweighted = true;
      d_ps_q = ctx.arena().alloc<double>(B);
      d_ps_u = ctx.arena().alloc<double>(B);
      double* d_ps_wshift = ctx.arena().alloc<double>(B);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), B * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));

      symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, 0.0);

      if (use_gauge) {
        T* d_mu_eff = ctx.arena().alloc<T>(P);
        DeviceArenaScope gm_scope(ctx.arena());
        double* d_gc_wshift = ctx.arena().alloc<double>(B);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B,
                           d_ps_wshift, 0.0, d_gc_wshift);
        robust_detail::add_f64_to_t_vec_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_gc_wshift, B, d_proj_bk_.data() + B);

        T* d_wshift_t = ctx.arena().alloc<T>(B);
        T* d_ot_wshift = ctx.arena().alloc<T>(P);
        cast_vec_kernel<double, T>
            <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_ps_wshift, d_wshift_t, B);
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_O_inout, d_wshift_t, nullptr, d_ot_wshift, nullptr);
        robust_detail::ps_clip_update_mu_gauge_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_mu_.data(), d_D_.data(), d_ot_wshift, P,
                                                        d_mu_eff);
        d_mu_active = d_mu_eff;
      }

      robust_detail::ps_clip_scale_gram_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_f64_.data(), d_ps_q, B);
      {
        DeviceArenaScope rc_scope(ctx.arena());
        double* d_gqu = ctx.arena().alloc<double>(B);
        double* d_utgqu = ctx.arena().alloc<double>(1);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_ps_u,
                           0.0, d_gqu);
        const unsigned int nb_b = calc_reduce_blocks(B);
        double* d_part_b = ctx.arena().alloc<double>(nb_b);
        dot_partials_f64_kernel<double>
            <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, d_gqu, B, d_part_b);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_b, nb_b, 1,
                                                                          d_utgqu);
        robust_detail::ps_clip_recenter_gram_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_f64_.data(), nullptr, d_ps_u, d_gqu, d_utgqu, B, 0.0);
        double h_utgqu = 0.0;
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_utgqu, d_utgqu, sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        double tr_q = 0.0;
        for (std::size_t b = 0; b < B; ++b) tr_q += ps.q[b] * ps.q[b] * h_gdiag[b];
        gram_trace = std::max(tr_q - h_utgqu, 0.0);
        gram_trace_mean = ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, B, false);
      }

      if (any_mom) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data(), d_ps_q, d_ps_u, B, d_proj_bk_.data());
      }
      if (use_gauge) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_proj_bk_.data() + B, d_ps_q, d_ps_u, B, d_proj_bk_.data() + B);
      }

      if (d_raw_local_energy != nullptr) {
        std::vector<double> h_eps_new;
        double mean_ps = 0.0, var_ps = 0.0;
        robust_detail::compute_reweighted_eps_bar_host(
            h_el.data(), ps.p_tilde.data(), B, cfg_.clip_local_energy, cfg_.clip_from_median,
            cfg_.center_at_clipped_energy, h_eps_new, mean_ps, var_ps);
        if constexpr (std::is_same_v<T, double>) {
          d_eps_bar_b_.upload(h_eps_new.data(), B, ctx.stream());
        } else {
          std::vector<float> h_eps_f(B);
          for (std::size_t b = 0; b < B; ++b) h_eps_f[b] = static_cast<float>(h_eps_new[b]);
          d_eps_bar_b_.upload(h_eps_f.data(), B, ctx.stream());
        }
      } else {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_eps_bar_b_.data(), d_ps_q, d_ps_u, B, d_eps_bar_b_.data());
      }

      if (P > 0) {
        robust_detail::ps_clip_recompute_spring_ema_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                ConstDeviceMatrixView<T>(d_O_inout.data(), B, P, d_O_inout.ld()), d_D_.data(),
                d_ps_q, d_ps_wshift, cfg_.precond.ema_decay, d_ema_backup_.data(),
                d_diag_ema_.data());
      }
    }
  }

  if (!ps_clip_reweighted) {
    symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, 0.0);
  }
  blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_f64_.data(), B, B, B),
                             d_eigvals_f64_.data(),
                             DeviceMatrixView<double>(d_G_chol_f64_.data(), B, B, B));

  // Optional #3 PRIME-SR adaptive momentum (reuses the already-computed FP64 eigendecomposition;
  // stored in `pending_prime_mu_` so `reject_step()` preserves `prime_mu_` bit-for-bit!):
  double prime_rho_range = 0.0;
  double prime_cos_theta = 0.0;
  double prime_d_eff = 0.0;
  if (use_prime && any_spec_mom) {
    std::vector<double> h_sigma(B, 0.0);
    d_eigvals_f64_.download(h_sigma.data(), B, ctx.stream());
    ctx.synchronize();
    for (double& sv : h_sigma) sv = (std::isfinite(sv) && sv > 0.0) ? sv : 0.0;

    const double base_prime_mu =
        (prime_mu_ < 0.0) ? std::clamp(mu_t, 0.0, cfg_.robust.prime_mu_max) : prime_mu_;
    double prev_d_norm_sq = 0.0;
    double h_dots[3]{0.0, 0.0, 0.0};
    std::vector<double> h_vt_oprev(B, 0.0);
    if (P > 0 && any_mom) {
      DeviceArenaScope pr_scope(ctx.arena());
      const unsigned int nb_p = calc_reduce_blocks(P);
      double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
      spring_phi_norms_partials_kernel<T>
          <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_phi_.data(), d_D_.data(), P, d_part_p);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_p, nb_p, 1,
                                                                        d_scalars_.data());
      robust_detail::vec_pair_dots_f64_kernel<T, T><<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_proj_bk_.data(), d_eps_bar_b_.data(), B, d_scalars_.data() + 1);
      double* d_oprev_f64 = ctx.arena().alloc<double>(B);
      double* d_vt_oprev = ctx.arena().alloc<double>(B);
      cast_vec_kernel<T, double>
          <<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_proj_bk_.data(), d_oprev_f64, B);
      blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                         d_oprev_f64, 0.0, d_vt_oprev);
      double h_pr[4]{0.0, 0.0, 0.0, 0.0};
      d_scalars_.download(h_pr, 4, ctx.stream());
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_vt_oprev.data(), d_vt_oprev, B * sizeof(double),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      prev_d_norm_sq = h_pr[0];
      h_dots[0] = h_pr[1];
      h_dots[1] = h_pr[2];
      h_dots[2] = h_pr[3];
    }
    const double lam_ref =
        (cfg_.robust.ms_sr && last_ms_lambda_ > 0.0)
            ? last_ms_lambda_
            : std::max(specs[M / 2].damping, 1.0e-30);
    const auto pr = robust_detail::compute_prime_sr_momentum_host(
        h_sigma, h_vt_oprev, prev_d_norm_sq, h_dots[0], h_dots[1], h_dots[2], lam_ref,
        base_prime_mu, cfg_.robust);
    mu_t = pr.mu_new;
    pending_prime_mu_ = pr.mu_new;
    has_pending_prime_mu_ = true;
    prime_rho_range = pr.rho_range;
    prime_cos_theta = pr.cos_theta;
    prime_d_eff = pr.d_eff;
  }

  // Optional WD target vector (shared across candidates that enable WD):
  const bool need_any_wd =
      (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None &&
       std::any_of(specs.begin(), specs.end(), [](const SecondOrderCandidateSpec& s) { return s.apply_wd; }));
  T* d_w_wd = nullptr;
  double* d_vt_qwd_f64 = nullptr;
  const double wd_coeff_base = need_any_wd ? std::min(eff_lr * cfg_.weight_decay, 0.5) : 0.0;
  if (need_any_wd) {
    d_w_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
           d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params, d_wd_mask_.data(), d_anchor_params_.data(), use_anchor, P, d_w_wd);
    }
    if (cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::Decoupled) {
      // Allocate `d_vt_qwd_f64` in outer `cand_scope` BEFORE opening `wd_prep_scope` so it persists
      // across the candidate loop below!
      d_vt_qwd_f64 = ctx.arena().alloc<double>(B);
      DeviceArenaScope wd_prep_scope(ctx.arena());
      T* d_tmp_p = ctx.arena().alloc<T>(P);
      T* d_qw_t = ctx.arena().alloc<T>(B);
      double* d_qw_f64 = ctx.arena().alloc<double>(B);
      mul_sqrt_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_D_.data(), d_w_wd, d_tmp_p, P);
      launch_row_dots_2vec<T>(ctx, d_O_inout, d_tmp_p, nullptr, T(0), d_qw_t, nullptr);
      if (ps_clip_reweighted) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_qw_t, d_ps_q, d_ps_u, B, d_qw_t);
      }
      cast_vec_kernel<T, double><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_qw_t, d_qw_f64, B);
      blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                         d_qw_f64, 0.0, d_vt_qwd_f64);
    }
  }

  const std::size_t k_rhs = use_gauge ? 2 : 1;
  double* d_vt_rhs = ctx.arena().alloc<double>(B * k_rhs);
  double* d_vt_scaled = ctx.arena().alloc<double>(B * k_rhs);
  double* d_c_col_f64 = ctx.arena().alloc<double>(B);
  T* d_v_wd = need_any_wd ? ctx.arena().alloc<T>(P) : nullptr;

  for (std::size_t m = 0; m < M; ++m) {
    const SecondOrderCandidateSpec& spec = specs[m];
    const double lam_m = std::max(spec.damping, 1.0e-30);
    const double mu_m = spec.include_momentum ? mu_t : 0.0;
    const bool need_oprev_m = (mu_m != 0.0);

    build_dual_rhs_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_proj_bk_.data(), d_proj_bk_.data() + B, B, mu_m, need_oprev_m,
        use_gauge, d_rhs_f64_.data());

    // Fast O(B^2 k_rhs) spectral solve using the already-computed FP64 eigenbasis:
    blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                       d_G_chol_f64_.data(), B, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
    {
      const unsigned int rk_blk =
          static_cast<unsigned int>((B * k_rhs + kBlockThreads - 1) / kBlockThreads);
      scale_eig_rhs_f64_kernel<<<rk_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_vt_rhs, d_eigvals_f64_.data(), d_vt_scaled, B, k_rhs, lam_m);
    }
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                       d_G_chol_f64_.data(), B, d_vt_scaled, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);

    double u_re_re = 0.0;
    extract_dual_sol_and_cast_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_rhs_f64_.data(), B, use_gauge, d_c_col_f64, d_dual_bk_.data(), d_dual_bk_.data() + B,
        d_scalars_.data());
    blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_f64_.data(), B, d_c_col_f64,
                       0.0, d_o_bar_phi_f64_.data());
    if (need_oprev_m) {
      add_mu_oprev_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_proj_bk_.data(), B, mu_m);
    }
    if (use_gauge) {
      d_scalars_.download(&u_re_re, 1, ctx.stream());
    }

    // Back-project `[dual_c, u_re]` through `O_tilde^(p~)^T`:
    if (ps_clip_reweighted) {
      DeviceArenaScope bp_ps_scope(ctx.arena());
      T* d_dual_bp = ctx.arena().alloc<T>(k_rhs * B);
      robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T>
          <<<static_cast<unsigned int>(k_rhs), kBlockThreads, 0, ctx.stream()>>>(
              ConstDeviceMatrixView<T>(d_dual_bk_.data(), k_rhs, B, B), d_ps_q, d_ps_u,
              DeviceMatrixView<T>(d_dual_bp, k_rhs, B, B));
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, d_dual_bp, use_gauge ? (d_dual_bp + B) : nullptr,
          d_backproj_pk_.data(), use_gauge ? (d_backproj_pk_.data() + P) : nullptr);
    } else {
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_inout, d_dual_bk_.data(), use_gauge ? (d_dual_bk_.data() + B) : nullptr,
          d_backproj_pk_.data(), use_gauge ? (d_backproj_pk_.data() + P) : nullptr);
    }

    double gauge_denom = 1.0;
    double gauge_alpha_norm_sq = 0.0;
    {
      DeviceArenaScope g_scope(ctx.arena());
      const unsigned int nb = calc_reduce_blocks(P);
      double* d_part = ctx.arena().alloc<double>(2 * nb);
      spring_assemble_phi_and_gauge_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_active, d_backproj_pk_.data(),
          d_backproj_pk_.data() + P, P, mu_m, use_gauge, d_work_p1_.data(), d_work_p2_.data(),
          d_part);
      if (use_gauge) {
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 2,
                                                                          d_scalars_.data());
        double h_gm[2]{0.0, 0.0};
        d_scalars_.download(h_gm, 2, ctx.stream());
        ctx.synchronize();
        gauge_denom = std::max(lam_m / cfg_.gram.mean_score_weight + lam_m * u_re_re + h_gm[0],
                               1.0e-30);
        const double alpha = h_gm[1] / gauge_denom;
        gauge_alpha_norm_sq = alpha * alpha;
        blas::axpy<T>(ctx, P, static_cast<T>(-alpha), d_work_p2_.data(), d_work_p1_.data());
        apply_gauge_to_obar_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_o_bar_phi_f64_.data(), d_rhs_f64_.data(), B, -lam_m * alpha);
      }
    }

    double fs_norm_sq = 0.0, precond_norm_sq = 0.0, phi_norm_sq = 0.0;
    {
      DeviceArenaScope n_scope(ctx.arena());
      const unsigned int nb_b = calc_reduce_blocks(B);
      const unsigned int nb_p = calc_reduce_blocks(P);
      double* d_part_b = ctx.arena().alloc<double>(nb_b);
      double* d_part_p = ctx.arena().alloc<double>(2 * nb_p);
      dot_partials_f64_kernel<double>
          <<<nb_b, kBlockThreads, 0, ctx.stream()>>>(d_o_bar_phi_f64_.data(), nullptr, B, d_part_b);
      spring_phi_norms_partials_kernel<T>
          <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_work_p1_.data(), d_D_.data(), P, d_part_p);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_b, nb_b, 1,
                                                                        d_scalars_.data());
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_p, nb_p, 2,
                                                                        d_scalars_.data() + 1);
      double h_norms[3]{0.0, 0.0, 0.0};
      d_scalars_.download(h_norms, 3, ctx.stream());
      ctx.synchronize();
      fs_norm_sq = h_norms[0];
      precond_norm_sq = h_norms[1];
      phi_norm_sq = h_norms[2];
    }

    const ferminet::opt::TrustRegionResult tr = ferminet::opt::compute_trust_region_scale(
        eff_lr, spec.nc, cfg_.trust_region_metric, fs_norm_sq, precond_norm_sq, phi_norm_sq);

    const bool use_wd_m = need_any_wd && spec.apply_wd && (wd_coeff_base > 0.0);
    if (use_wd_m) {
      if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::Decoupled) {
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(d_v_wd, d_w_wd, P * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        DeviceArenaScope wd_m_scope(ctx.arena());
        double* d_z_wd = ctx.arena().alloc<double>(B);
        double* d_cw_f64 = ctx.arena().alloc<double>(B);
        T* d_cw_t = ctx.arena().alloc<T>(B);
        T* d_ot_cw = ctx.arena().alloc<T>(P);
        scale_eig_rhs_f64_kernel<<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_vt_qwd_f64, d_eigvals_f64_.data(), d_z_wd, B, 1, lam_m);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_z_wd, 0.0, d_cw_f64);
        cast_vec_kernel<double, T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_cw_f64, d_cw_t, B);
        const T* d_cw_bp = d_cw_t;
        if (ps_clip_reweighted) {
          T* d_cw_mapped = ctx.arena().alloc<T>(B);
          robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
              ConstDeviceMatrixView<T>(d_cw_t, 1, B, B), d_ps_q, d_ps_u,
              DeviceMatrixView<T>(d_cw_mapped, 1, B, B));
          d_cw_bp = d_cw_mapped;
        }
        col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_O_inout, d_cw_bp, nullptr, d_ot_cw, nullptr);
        compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
        if (use_gauge) {
          const double rhs_wd = dot_fp64_to_host<T>(ctx, P, d_mu_active, d_v_wd, d_scalars_);
          const double alpha_wd = rhs_wd / gauge_denom;
          blas::axpy<T>(ctx, P, static_cast<T>(-alpha_wd), d_work_p2_.data(), d_v_wd);
        }
      }
    }

    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    const double vel_scale =
        cfg_.constrain_momentum ? std::min(1.0, spec.scale_mult * mom_scale) : mom_scale;
    T* d_phi_dst = (d_phis_out != nullptr) ? d_phis_out[m] : nullptr;
    spring_write_candidate_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_work_p1_.data(), use_wd_m ? d_v_wd : nullptr, P, scale_1,
        use_wd_m ? wd_coeff_base : 0.0, spec.scale_mult, vel_scale, d_deltas_out[m], d_phi_dst);

    int h_bad = (!std::isfinite(loss_re) || !std::isfinite(tr.step_norm)) ? 1 : 0;
    if (h_bad == 0 && P > 0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data(), 0, sizeof(int), ctx.stream()));
      const unsigned int nb_fin = calc_reduce_blocks(P);
      check_all_finite_kernel<T>
          <<<nb_fin, kBlockThreads, 0, ctx.stream()>>>(d_deltas_out[m], P, d_info_.data());
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(&h_bad, d_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
    }
    const bool fin_ok = (h_bad == 0);
    const double g_dot_d =
        fin_ok ? dot_fp64_to_host<T>(ctx, P, d_g_1x, d_deltas_out[m], d_scalars_) : 0.0;

    SecondOrderCandidateOut& out = results[m];
    out.valid = fin_ok && std::isfinite(g_dot_d);
    out.grad_dot_delta_1x = g_dot_d;
    out.stats.step = t;
    out.stats.loss_re = loss_re;
    out.stats.variance = variance;
    out.stats.learning_rate = eff_lr;
    out.stats.damping = lam_m;
    out.stats.momentum = mu_m;
    out.stats.trust_scale = tr.trust_scale * spec.scale_mult;
    out.stats.norm_constraint = spec.nc;
    out.stats.step_norm = tr.step_norm * std::abs(spec.scale_mult);
    out.stats.fs_norm_sq = fs_norm_sq;
    out.stats.precond_norm_sq = precond_norm_sq;
    out.stats.phi_norm_sq = phi_norm_sq;
    out.stats.gram_trace_mean = gram_trace_mean;
    out.stats.gauge_alpha_norm_sq = gauge_alpha_norm_sq;
    out.stats.ps_clip_ess_ratio = ps_clip_ess_ratio;
    out.stats.prime_rho_range = prime_rho_range;
    out.stats.prime_cos_theta = prime_cos_theta;
    out.stats.prime_d_eff = prime_d_eff;
    out.stats.nan_rolled_back = !out.valid;
  }

  return results;
}

template <typename T>
void GpuSpringOptimizer<T>::apply_o_bar_basis(CudaContext& ctx,
                                              ConstDeviceMatrixView<T> d_O_tilde,
                                              ConstDeviceMatrixView<T> d_V_k_x_p,
                                              DeviceMatrixView<T> d_Y_b_x_k) const {
  const std::size_t B = d_O_tilde.rows();
  const std::size_t P = d_O_tilde.cols();
  const std::size_t k = d_V_k_x_p.rows();
  if (B == 0 || P == 0 || k == 0) return;
  DeviceArenaScope scope(ctx.arena());
  T* d_scaled_v = ctx.arena().alloc<T>(k * P);
  DeviceMatrixView<T> scaled_v(d_scaled_v, k, P, P);
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const dim3 grid(p_blk, static_cast<unsigned int>(k));
  scale_rows_by_sqrt_d_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
      d_D_.data(), d_V_k_x_p, scaled_v);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B, k, P, T(1),
                d_O_tilde.data(), d_O_tilde.ld(), d_scaled_v, P, T(0), d_Y_b_x_k.data(),
                d_Y_b_x_k.ld());
}

template <typename T>
void GpuSpringOptimizer<T>::commit_candidate(CudaContext& ctx,
                                             T* d_params_inout,
                                             const T* d_delta,
                                             const T* d_phi_next,
                                             double velocity_damp_if_null,
                                             bool advance_step) {
  const std::size_t P = num_params_;
  if (P > 0 && d_delta != nullptr) {
    blas::axpy<T>(ctx, P, T(1), d_delta, d_params_inout);
  }
  if (P > 0) {
    if (d_phi_next != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_phi_.data(), d_phi_next, P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      if (has_pending_prime_mu_) prime_mu_ = pending_prime_mu_;
    } else if (velocity_damp_if_null == 0.0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_phi_.data(), 0, P * sizeof(T), ctx.stream()));
      prime_mu_ = -1.0;
    } else if (velocity_damp_if_null != 1.0) {
      blas::scal<T>(ctx, P, static_cast<T>(velocity_damp_if_null), d_phi_.data());
      if (has_pending_prime_mu_) prime_mu_ = pending_prime_mu_;
    } else if (has_pending_prime_mu_) {
      prime_mu_ = pending_prime_mu_;
    }
  }
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (advance_step) ++step_;
}

template <typename T>
void GpuSpringOptimizer<T>::reject_step(CudaContext& ctx, bool rollback_ema, bool advance_step) {
  if (rollback_ema && num_params_ > 0 && d_diag_ema_.size() == num_params_ &&
      d_ema_backup_.size() == num_params_) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        num_params_ * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
  }
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (advance_step) ++step_;
}

template <typename T>
void GpuSpringOptimizer<T>::upload_state(CudaContext& ctx,
                                         const ferminet::opt::SpringState& host_state) {
  const std::size_t P = host_state.phi.size();
  init(ctx, P, nullptr);
  step_ = host_state.step;
  adaptive_var_ = host_state.adaptive_var;
  r2_state_ = ferminet::opt::Round2AdaptiveState{};
  prime_mu_ = host_state.prime_mu;
  pending_prime_mu_ = -1.0;
  has_pending_prime_mu_ = false;
  last_ms_lambda_ = host_state.last_ms_lambda;
  d_diag_ema_.upload(host_state.diag_fisher_ema.data(), P, ctx.stream());
  if constexpr (std::is_same_v<T, double>) {
    d_phi_.upload(host_state.phi.data(), P, ctx.stream());
    if (!host_state.anchor_params.empty()) {
      d_anchor_params_.upload(host_state.anchor_params.data(), host_state.anchor_params.size(),
                              ctx.stream());
    }
  } else {
    std::vector<float> tmp(P);
    for (std::size_t j = 0; j < P; ++j) tmp[j] = static_cast<float>(host_state.phi[j]);
    d_phi_.upload(tmp.data(), P, ctx.stream());
    if (!host_state.anchor_params.empty()) {
      tmp.resize(host_state.anchor_params.size());
      for (std::size_t j = 0; j < tmp.size(); ++j) {
        tmp[j] = static_cast<float>(host_state.anchor_params[j]);
      }
      d_anchor_params_.upload(tmp.data(), tmp.size(), ctx.stream());
    }
  }
}

template <typename T>
ferminet::opt::SpringState GpuSpringOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::SpringState st;
  st.step = step_;
  st.adaptive_var = adaptive_var_;
  st.prime_mu = prime_mu_;
  st.last_ms_lambda = last_ms_lambda_;
  st.phi.resize(num_params_, 0.0);
  st.diag_fisher_ema.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    d_diag_ema_.download(st.diag_fisher_ema.data(), num_params_, ctx.stream());
    if constexpr (std::is_same_v<T, double>) {
      d_phi_.download(st.phi.data(), num_params_, ctx.stream());
      if (!d_anchor_params_.empty()) {
        st.anchor_params.resize(d_anchor_params_.size());
        d_anchor_params_.download(st.anchor_params.data(), d_anchor_params_.size(), ctx.stream());
      }
      ctx.synchronize();
    } else {
      std::vector<float> tmp(num_params_);
      d_phi_.download(tmp.data(), num_params_, ctx.stream());
      ctx.synchronize();
      for (std::size_t j = 0; j < num_params_; ++j) st.phi[j] = static_cast<double>(tmp[j]);
      if (!d_anchor_params_.empty()) {
        tmp.resize(d_anchor_params_.size());
        d_anchor_params_.download(tmp.data(), tmp.size(), ctx.stream());
        ctx.synchronize();
        st.anchor_params.resize(tmp.size());
        for (std::size_t j = 0; j < tmp.size(); ++j) {
          st.anchor_params[j] = static_cast<double>(tmp[j]);
        }
      }
    }
  }
  return st;
}

// =============================================================================
// 4. Shared GPU Subsample / FP64 SPD Factor Helpers for K-SPRING & EK-SPRING v2
// =============================================================================

namespace {

template <typename T>
__device__ __forceinline__ T fma_native(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>) {
    return fmaf(a, b, c);
  } else {
    return fma(a, b, c);
  }
}

template <typename T>
__global__ void subsample_col_mean_kernel(ConstDeviceMatrixView<T> O_sub,
                                          T* mu_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = O_sub.rows();
  if (j >= O_sub.cols() || r == 0) return;
  const T* col_ptr = O_sub.data() + j;
  const std::size_t ld = O_sub.ld();
  double acc = 0.0;
  for (std::size_t i = 0; i < r; ++i) {
    acc += static_cast<double>(col_ptr[i * ld]);
  }
  mu_out[j] = static_cast<T>(acc / static_cast<double>(r));
}

template <typename T>
__global__ void subsample_center_scale_native_kernel(ConstDeviceMatrixView<T> O_sub,
                                                     const T* mu,
                                                     T inv_sqrt_r,
                                                     DeviceMatrixView<T> O_bar_out) {
  const std::size_t i = blockIdx.y;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= O_sub.rows() || j >= O_sub.cols()) return;
  O_bar_out(i, j) = (O_sub(i, j) - mu[j]) * inv_sqrt_r;
}

template <typename T>
__global__ void ekfac_sbatch_and_ema_pingpong_kernel(ConstDeviceMatrixView<T> U_proj,
                                                     const double* ekfac_ema_in,
                                                     double* ekfac_ema_next_out,
                                                     double* ekfac_hat_out,
                                                     double beta_ek,
                                                     double inv_bias_ek) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = U_proj.rows();
  if (j >= U_proj.cols()) return;
  const T* col_ptr = U_proj.data() + j;
  const std::size_t ld = U_proj.ld();
  double s_b = 0.0;
  if constexpr (std::is_same_v<T, float>) {
    for (std::size_t i0 = 0; i0 < r; i0 += 16) {
      const std::size_t i_end = (i0 + 16 < r) ? (i0 + 16) : r;
      float c = 0.0f;
      for (std::size_t i = i0; i < i_end; ++i) {
        const float u = col_ptr[i * ld];
        c = fmaf(u, u, c);
      }
      s_b += static_cast<double>(c);
    }
  } else {
    for (std::size_t i = 0; i < r; ++i) {
      const double u = col_ptr[i * ld];
      s_b = fma(u, u, s_b);
    }
  }
  const double ema = beta_ek * ekfac_ema_in[j] + (1.0 - beta_ek) * s_b;
  ekfac_ema_next_out[j] = ema;
  ekfac_hat_out[j] = ema * inv_bias_ek;
}

template <typename T>
__global__ void ekspring_compute_m_and_proj_vecs_kernel(const double* diag_eig,
                                                        const double* ekfac_hat,
                                                        const double* m_cross,
                                                        const std::uint8_t* diag_mask,
                                                        const double* damp_mult,
                                                        const T* g_eig,
                                                        const T* v_eig,
                                                        double id_w,
                                                        bool use_pi_damping,
                                                        bool diag_raw_ekfac,
                                                        bool use_ekfac,
                                                        bool has_v_prev,
                                                        std::size_t P,
                                                        T* m_inv_sqrt_out,
                                                        T* g_tilde_out,
                                                        T* u_prev_out,
                                                        double* m_diag_out = nullptr) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  double deig = diag_eig[j];
  double mc = use_pi_damping ? m_cross[j] : id_w;
  const double mult = (damp_mult != nullptr) ? damp_mult[j] : 1.0;
  if (diag_raw_ekfac && diag_mask != nullptr && diag_mask[j] != 0u) {
    deig = (use_ekfac && ekfac_hat != nullptr) ? ekfac_hat[j] : deig;
    mc = mult * id_w;
  } else if (damp_mult != nullptr && mult != 1.0) {
    mc = fmax(mc - id_w, 0.0) + mult * id_w;
  }
  const double mj = fmax(deig + mc, 1.0e-30);
  const double s = sqrt(mj);
  const double inv_s = 1.0 / s;
  if (m_diag_out != nullptr) m_diag_out[j] = mj;
  m_inv_sqrt_out[j] = static_cast<T>(inv_s);
  g_tilde_out[j] = static_cast<T>(static_cast<double>(g_eig[j]) * inv_s);
  u_prev_out[j] = has_v_prev ? static_cast<T>(static_cast<double>(v_eig[j]) * s) : T(0);
}

/// Fused in-place native-`T` row whitening `A(m, j) *= m_inv_sqrt[j]` + deterministic 2-stage FP64
/// dot products `ar_g[m] = dot(A[m,:], g_tilde)` and `ar_uprev[m] = dot(A[m,:], u_prev)`.
template <typename T, unsigned int kSplitK = 16>
__global__ void mat_whiten_inplace_2dot_partials_kernel(DeviceMatrixView<T> A_inout,
                                                        const T* m_inv_sqrt,
                                                        const T* g_tilde,
                                                        const T* u_prev,
                                                        bool need_uprev,
                                                        double* partials_r_x_split_x_2) {
  __shared__ double smem[8];
  const std::size_t row = blockIdx.y;
  const std::size_t split = blockIdx.x;
  const std::size_t nc = A_inout.cols();
  if (row >= A_inout.rows()) return;

  T* a_row = A_inout.row_ptr(row);
  double s0 = 0.0;
  double s1 = 0.0;
  const std::size_t stride = static_cast<std::size_t>(kSplitK) * blockDim.x;
  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kChunk = 64;
    if (need_uprev) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc;) {
        float c0 = 0.0f, c1 = 0.0f;
        for (std::size_t u = 0; u < kChunk && j < nc; ++u, j += stride) {
          const float val = a_row[j] * m_inv_sqrt[j];
          a_row[j] = val;
          c0 = fmaf(val, g_tilde[j], c0);
          c1 = fmaf(val, u_prev[j], c1);
        }
        s0 += static_cast<double>(c0);
        s1 += static_cast<double>(c1);
      }
    } else {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc;) {
        float c0 = 0.0f;
        for (std::size_t u = 0; u < kChunk && j < nc; ++u, j += stride) {
          const float val = a_row[j] * m_inv_sqrt[j];
          a_row[j] = val;
          c0 = fmaf(val, g_tilde[j], c0);
        }
        s0 += static_cast<double>(c0);
      }
    }
  } else {
    if (need_uprev) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc; j += stride) {
        const double val = a_row[j] * m_inv_sqrt[j];
        a_row[j] = val;
        s0 = fma(val, g_tilde[j], s0);
        s1 = fma(val, u_prev[j], s1);
      }
    } else {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < nc; j += stride) {
        const double val = a_row[j] * m_inv_sqrt[j];
        a_row[j] = val;
        s0 = fma(val, g_tilde[j], s0);
      }
    }
  }

  const double tot0 = block_sum_f64(s0, smem);
  __syncthreads();
  const double tot1 = block_sum_f64(s1, smem);
  if (threadIdx.x == 0) {
    const std::size_t base = (row * kSplitK + split) * 2;
    partials_r_x_split_x_2[base + 0] = tot0;
    partials_r_x_split_x_2[base + 1] = tot1;
  }
}

__global__ void accumulate_row_dot_partials_f64_kernel(const double* partials_r_x_ntiles_x_2,
                                                       std::size_t r,
                                                       std::size_t n_tiles,
                                                       bool need_uprev,
                                                       bool overwrite,
                                                       double* ar_g_f64,
                                                       double* ar_uprev_f64) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= r) return;
  double s0 = 0.0, s1 = 0.0;
  const std::size_t base = row * n_tiles * 2;
  for (std::size_t t = 0; t < n_tiles; ++t) {
    s0 += partials_r_x_ntiles_x_2[base + 2 * t + 0];
    if (need_uprev) s1 += partials_r_x_ntiles_x_2[base + 2 * t + 1];
  }
  if (overwrite) {
    ar_g_f64[row] = s0;
    if (ar_uprev_f64 != nullptr) ar_uprev_f64[row] = need_uprev ? s1 : 0.0;
  } else {
    ar_g_f64[row] += s0;
    if (need_uprev && ar_uprev_f64 != nullptr) ar_uprev_f64[row] += s1;
  }
}

/// Path 2A fused kernel 1: compute FP64 column mean + center & scale in native `T` + pack into
/// `[n_sub, d_a, r, d_g]` AMG layout (handles both `DenseKronecker` `n_sub=1` & `QmcBlockedDense` `n_sub=n_atoms`).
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

/// Path 2A fused kernel 2: compute `s_batch = sum_m U_amg^2`, update ping-pong EKFAC EMA, and
/// accumulate per-CTA `(tr_k, tr_e)` trace partials while `U_amg` is still hot in L2 cache!
template <typename T, typename KronDesc>
__global__ void slab_amg_sbatch_ema_trace_kernel(const T* U_amg,
                                                 std::size_t r,
                                                 const KronDesc* kron_descs,
                                                 std::size_t sub0,
                                                 std::size_t n_sub,
                                                 std::size_t d_a,
                                                 std::size_t d_g,
                                                 const double* ekfac_ema_in,
                                                 double* ekfac_ema_next_out,
                                                 const double* kfac_diag,
                                                 double beta_ek,
                                                 double inv_bias_ek,
                                                 bool need_trace_match,
                                                 double* ekfac_hat_blk_out,
                                                 double* trace_partials_2x) {
  __shared__ double smem[8];
  const std::size_t sub_tot = d_a * d_g;
  const std::size_t tot_blk = n_sub * sub_tot;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  double kf_val = 0.0;
  double ek_hat_val = 0.0;
  if (idx < tot_blk) {
    const std::size_t s = (n_sub == 1) ? 0 : (idx / sub_tot);
    const std::size_t rem = (n_sub == 1) ? idx : (idx - s * sub_tot);
    const std::size_t a = rem / d_g;
    const std::size_t g = rem - a * d_g;
    const T* src_base = U_amg + s * (r * sub_tot) + a * (r * d_g) + g;
    double s_b = 0.0;
    if constexpr (std::is_same_v<T, float>) {
      for (std::size_t m0 = 0; m0 < r; m0 += 16) {
        const std::size_t m_end = (m0 + 16 < r) ? (m0 + 16) : r;
        float c = 0.0f;
        for (std::size_t m = m0; m < m_end; ++m) {
          const float u = src_base[m * d_g];
          c = fmaf(u, u, c);
        }
        s_b += static_cast<double>(c);
      }
    } else {
      for (std::size_t m = 0; m < r; ++m) {
        const double u = src_base[m * d_g];
        s_b = fma(u, u, s_b);
      }
    }
    const KronDesc sd = kron_descs[sub0 + s];
    const std::size_t p_idx = kron_sub_param_index(sd, rem);
    const double ema = beta_ek * ekfac_ema_in[p_idx] + (1.0 - beta_ek) * s_b;
    ekfac_ema_next_out[p_idx] = ema;
    ek_hat_val = ema * inv_bias_ek;
    ekfac_hat_blk_out[idx] = ek_hat_val;
    if (need_trace_match) kf_val = kfac_diag[p_idx];
  }

  if (need_trace_match) {
    const double sum_k = block_sum_f64(kf_val, smem);
    __syncthreads();
    const double sum_e = block_sum_f64(ek_hat_val, smem);
    if (threadIdx.x == 0) {
      trace_partials_2x[2 * blockIdx.x + 0] = sum_k;
      trace_partials_2x[2 * blockIdx.x + 1] = sum_e;
    }
  }
}

__global__ void finalize_1block_trace_ratio_kernel(const double* trace_partials_2x,
                                                   std::size_t n_ctas,
                                                   std::size_t tot_blk,
                                                   bool centered_shrink,
                                                   double* ratio_out) {
  __shared__ double smem[8];
  if (!centered_shrink && tot_blk <= 1) {
    if (threadIdx.x == 0) *ratio_out = -1.0;
    return;
  }
  double tr_k = 0.0, tr_e = 0.0;
  for (std::size_t b = threadIdx.x; b < n_ctas; b += blockDim.x) {
    tr_k += trace_partials_2x[2 * b + 0];
    tr_e += trace_partials_2x[2 * b + 1];
  }
  const double sum_k = block_sum_f64(tr_k, smem);
  __syncthreads();
  const double sum_e = block_sum_f64(tr_e, smem);
  if (threadIdx.x == 0) {
    if (centered_shrink) {
      *ratio_out = (sum_k > 1.0e-30 && sum_e > 0.0) ? (sum_e / sum_k) : -1.0;
    } else {
      const bool safe = (sum_e > 1.0e-12 * fmax(sum_k, 1.0));
      *ratio_out = safe ? (sum_k / fmax(sum_e, 1.0e-30)) : -1.0;
    }
  }
}

/// Path 2A fused kernel 3: apply calibration (`Raw`/`FloorKfac`/`TraceMatched`/`CenteredShrink`),
/// compute 1D pi-adjusted cross damping on the fly, and output packed `(m_inv_sqrt, g_tilde, u_prev)`!
template <typename T, typename KronDesc>
__global__ void slab_amg_finalize_m_kernel(const KronDesc* kron_descs,
                                           const double* pi_coeffs_4x,
                                           std::size_t sub0,
                                           std::size_t n_sub,
                                           std::size_t d_a,
                                           std::size_t d_g,
                                           std::size_t col0_blk,
                                           const double* ekfac_hat_blk,
                                           const double* kfac_diag,
                                           const double* ratio_ptr,
                                           int ekfac_mode_int,
                                           double shrink_tau,
                                           bool use_ekfac,
                                           bool use_pi_damping,
                                           bool use_centered_pi,
                                           double id_w,
                                           bool has_v_prev,
                                           const T* g_eig_packed,
                                           const T* v_eig_packed,
                                           T* m_inv_sqrt_packed,
                                           T* g_tilde_packed,
                                           T* u_prev_packed,
                                           double* m_diag_packed = nullptr) {
  const std::size_t sub_tot = d_a * d_g;
  const std::size_t tot_blk = n_sub * sub_tot;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot_blk) return;

  const std::size_t s = (n_sub == 1) ? 0 : (idx / sub_tot);
  const std::size_t rem = (n_sub == 1) ? idx : (idx - s * sub_tot);
  const std::size_t a = rem / d_g;
  const std::size_t g = rem - a * d_g;
  const std::size_t k = sub0 + s;
  const KronDesc d = kron_descs[k];
  const std::size_t p_idx = kron_sub_param_index(d, rem);
  const double kf = kfac_diag[p_idx];

  double diag_eig = kf;
  double pi_scale = 1.0;
  if (use_ekfac) {
    const double ek = ekfac_hat_blk[idx];
    if (ekfac_mode_int == 0) {         // Raw
      diag_eig = ek;
    } else if (ekfac_mode_int == 1) {  // FloorKfac
      diag_eig = fmax(ek, kf);
    } else if (ekfac_mode_int == 3) {  // CenteredShrink
      const double inv_r = *ratio_ptr;
      diag_eig = (inv_r >= 0.0) ? ((1.0 - shrink_tau) * ek + shrink_tau * (kf * inv_r)) : ek;
      if (use_centered_pi && inv_r >= 0.0) pi_scale = sqrt(inv_r);
    } else {                           // TraceMatched
      const double ratio = *ratio_ptr;
      diag_eig = (ratio >= 0.0) ? (ek * ratio) : kf;
    }
  }

  double m_cross = id_w;
  if (use_pi_damping) {
    const double sc_a = pi_coeffs_4x[4 * k + 0];
    const double add_a = pi_coeffs_4x[4 * k + 1];
    if (sc_a < 0.0) {
      m_cross = fmax(add_a - kf, id_w);
    } else {
      const double sc_g = pi_coeffs_4x[4 * k + 2];
      const double add_g = pi_coeffs_4x[4 * k + 3];
      const double va = (d.d_a == 1) ? add_a : (fmax(d.d_eig_s_a[a], 0.0) * sc_a + add_a);
      const double vg = (d.d_g == 1) ? add_g : (fmax(d.d_eig_s_g[g], 0.0) * sc_g + add_g);
      m_cross = fmax(d.scale * va * vg - kf, id_w);
    }
    if (pi_scale != 1.0) {
      m_cross = pi_scale * fmax(m_cross - id_w, 0.0) + id_w;
    }
  }

  const double mj = fmax(diag_eig + m_cross, 1.0e-30);
  const double sq = sqrt(mj);
  const double inv_sq = 1.0 / sq;
  const std::size_t col = col0_blk + idx;
  if (m_diag_packed != nullptr) m_diag_packed[col] = mj;
  m_inv_sqrt_packed[col] = static_cast<T>(inv_sq);
  g_tilde_packed[col] = static_cast<T>(static_cast<double>(g_eig_packed[col]) * inv_sq);
  u_prev_packed[col] = has_v_prev ? static_cast<T>(static_cast<double>(v_eig_packed[col]) * sq) : T(0);
}

/// Path 2A fused kernel 4a (fast row-per-CTA path for `n_sub == 1 && d_g >= 64`):
/// Grid `dim3(r, d_a)` (`m = blockIdx.x`, `a = blockIdx.y`): consecutive CTAs share the SAME `a`
/// row so `(m_inv_sqrt, g_tilde, u_prev)` stay 100% L1/L2 hot across all `r` walkers, ZERO integer
/// division, 100% coalesced reads/writes, and native-`T` reduction (zero FP64 stalls in FP32)!
template <typename T>
__global__ void slab_amg_whiten_row_2dot_kernel(const T* U_amg,
                                                std::size_t r,
                                                std::size_t d_a,
                                                std::size_t d_g,
                                                const T* m_inv_sqrt_blk,
                                                const T* g_tilde_blk,
                                                const T* u_prev_blk,
                                                bool need_uprev,
                                                T* A_slab,
                                                std::size_t K_slab,
                                                std::size_t blk_local_off,
                                                double* dot_partials_2x) {
  const std::size_t m = blockIdx.x;
  const std::size_t a = blockIdx.y;
  if (a >= d_a || m >= r) return;

  const std::size_t a_off = a * d_g;
  const T* u_row = U_amg + (a * r + m) * d_g;
  T* dst_row = A_slab + m * K_slab + blk_local_off + a_off;
  const T* mis_row = m_inv_sqrt_blk + a_off;
  const T* gt_row = g_tilde_blk + a_off;
  const T* up_row = need_uprev ? (u_prev_blk + a_off) : nullptr;

  if constexpr (std::is_same_v<T, float>) {
    __shared__ float smem_f[8];
    float s0 = 0.0f, s1 = 0.0f;
    for (std::size_t g = threadIdx.x; g < d_g; g += blockDim.x) {
      const float val = u_row[g] * mis_row[g];
      dst_row[g] = val;
      s0 = fmaf(val, gt_row[g], s0);
      if (need_uprev) s1 = fmaf(val, up_row[g], s1);
    }
    const float tot0 = block_sum_f32(s0, smem_f);
    float tot1 = 0.0f;
    if (need_uprev) {
      __syncthreads();
      tot1 = block_sum_f32(s1, smem_f);
    }
    if (threadIdx.x == 0) {
      const std::size_t base = (m * d_a + a) * 2;
      dot_partials_2x[base + 0] = static_cast<double>(tot0);
      dot_partials_2x[base + 1] = static_cast<double>(tot1);
    }
  } else {
    __shared__ double smem_d[8];
    double s0 = 0.0, s1 = 0.0;
    for (std::size_t g = threadIdx.x; g < d_g; g += blockDim.x) {
      const double val = u_row[g] * mis_row[g];
      dst_row[g] = val;
      s0 = fma(val, gt_row[g], s0);
      if (need_uprev) s1 = fma(val, up_row[g], s1);
    }
    const double tot0 = block_sum_f64(s0, smem_d);
    double tot1 = 0.0;
    if (need_uprev) {
      __syncthreads();
      tot1 = block_sum_f64(s1, smem_d);
    }
    if (threadIdx.x == 0) {
      const std::size_t base = (m * d_a + a) * 2;
      dot_partials_2x[base + 0] = tot0;
      dot_partials_2x[base + 1] = tot1;
    }
  }
}

/// Path 2A fused kernel 4b (general 2D-grid path for `n_sub > 1 || d_g < 64`):
template <typename T>
__global__ void slab_amg_whiten_transpose_2dot_kernel(const T* U_amg,
                                                      std::size_t r,
                                                      std::size_t d_a,
                                                      std::size_t d_g,
                                                      std::size_t n_sub,
                                                      const T* m_inv_sqrt_blk,
                                                      const T* g_tilde_blk,
                                                      const T* u_prev_blk,
                                                      bool need_uprev,
                                                      T* A_slab,
                                                      std::size_t K_slab,
                                                      std::size_t blk_local_off,
                                                      double* dot_partials_2x) {
  const std::size_t m = blockIdx.y;
  if (m >= r) return;
  const std::uint32_t dg32 = static_cast<std::uint32_t>(d_g);
  const std::uint32_t sub_tot32 = static_cast<std::uint32_t>(d_a * d_g);
  const std::uint32_t tot_blk32 = static_cast<std::uint32_t>(n_sub * d_a * d_g);
  const std::size_t tile = blockIdx.x;
  const std::size_t n_tiles = gridDim.x;
  const std::size_t tile_base = tile * (4 * kBlockThreads);
  T* a_dst_row = A_slab + m * K_slab + blk_local_off;

  T cf0 = T(0), cf1 = T(0);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const std::size_t idx = tile_base + static_cast<std::size_t>(u) * kBlockThreads + threadIdx.x;
    if (idx < tot_blk32) {
      const std::uint32_t idx32 = static_cast<std::uint32_t>(idx);
      std::size_t src_idx;
      if (n_sub == 1) {
        const std::uint32_t a = idx32 / dg32;
        const std::uint32_t g = idx32 - a * dg32;
        src_idx = (static_cast<std::size_t>(a) * r + m) * d_g + g;
      } else {
        const std::uint32_t s = idx32 / sub_tot32;
        const std::uint32_t rem = idx32 - s * sub_tot32;
        const std::uint32_t a = rem / dg32;
        const std::uint32_t g = rem - a * dg32;
        src_idx = static_cast<std::size_t>(s) * (r * static_cast<std::size_t>(sub_tot32)) +
                  (static_cast<std::size_t>(a) * r + m) * d_g + g;
      }
      const T val = U_amg[src_idx] * m_inv_sqrt_blk[idx];
      a_dst_row[idx] = val;
      cf0 = fma_native(val, g_tilde_blk[idx], cf0);
      if (need_uprev) cf1 = fma_native(val, u_prev_blk[idx], cf1);
    }
  }

  if constexpr (std::is_same_v<T, float>) {
    __shared__ float smem_f[8];
    const float tot0 = block_sum_f32(cf0, smem_f);
    float tot1 = 0.0f;
    if (need_uprev) {
      __syncthreads();
      tot1 = block_sum_f32(cf1, smem_f);
    }
    if (threadIdx.x == 0) {
      const std::size_t base = (m * n_tiles + tile) * 2;
      dot_partials_2x[base + 0] = static_cast<double>(tot0);
      dot_partials_2x[base + 1] = static_cast<double>(tot1);
    }
  } else {
    __shared__ double smem_d[8];
    const double tot0 = block_sum_f64(cf0, smem_d);
    double tot1 = 0.0;
    if (need_uprev) {
      __syncthreads();
      tot1 = block_sum_f64(cf1, smem_d);
    }
    if (threadIdx.x == 0) {
      const std::size_t base = (m * n_tiles + tile) * 2;
      dot_partials_2x[base + 0] = tot0;
      dot_partials_2x[base + 1] = tot1;
    }
  }
}

/// Non-Kronecker fused mean + center/scale + pack + `s_batch` + ping-pong EMA!
template <typename T>
__global__ void nonkron_center_sbatch_ema_kernel(ConstDeviceMatrixView<T> O_sub,
                                                 const std::uint32_t* nonkron_indices,
                                                 std::size_t nnk,
                                                 double inv_r,
                                                 T inv_sqrt_r,
                                                 const double* ekfac_ema_in,
                                                 double* ekfac_ema_next_out,
                                                 double beta_ek,
                                                 double inv_bias_ek,
                                                 T* A_nk_out,
                                                 double* ekfac_hat_global_out,
                                                 double* diag_eig_global_out,
                                                 double* m_cross_global_out,
                                                 double id_w,
                                                 const double* kfac_diag,
                                                 int ekfac_mode_int,
                                                 bool has_centered_diag,
                                                 bool use_ekfac,
                                                 const std::uint8_t* diag_mask,
                                                 bool diag_raw_ekfac) {
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = O_sub.rows();
  if (q >= nnk || r == 0) return;

  const std::size_t p_idx = static_cast<std::size_t>(nonkron_indices[q]);
  const T* col_ptr = O_sub.data() + p_idx;
  const std::size_t ld = O_sub.ld();
  double acc = 0.0;
  for (std::size_t m = 0; m < r; ++m) {
    acc += static_cast<double>(col_ptr[m * ld]);
  }
  const T mu_t = static_cast<T>(acc * inv_r);

  double s_b = 0.0;
  if constexpr (std::is_same_v<T, float>) {
    for (std::size_t m0 = 0; m0 < r; m0 += 16) {
      const std::size_t m_end = (m0 + 16 < r) ? (m0 + 16) : r;
      float c = 0.0f;
      for (std::size_t m = m0; m < m_end; ++m) {
        const float u = (col_ptr[m * ld] - mu_t) * inv_sqrt_r;
        A_nk_out[m * nnk + q] = u;
        c = fmaf(u, u, c);
      }
      s_b += static_cast<double>(c);
    }
  } else {
    for (std::size_t m = 0; m < r; ++m) {
      const double u = (col_ptr[m * ld] - mu_t) * inv_sqrt_r;
      A_nk_out[m * nnk + q] = u;
      s_b = fma(u, u, s_b);
    }
  }

  const double ema = beta_ek * ekfac_ema_in[p_idx] + (1.0 - beta_ek) * s_b;
  ekfac_ema_next_out[p_idx] = ema;
  const double ek_hat = ema * inv_bias_ek;
  ekfac_hat_global_out[p_idx] = ek_hat;
  m_cross_global_out[p_idx] = id_w;
  const double kf = kfac_diag[p_idx];
  if (!use_ekfac) {
    diag_eig_global_out[p_idx] = kf;
  } else if (diag_raw_ekfac && diag_mask != nullptr && diag_mask[p_idx] != 0u) {
    diag_eig_global_out[p_idx] = ek_hat;
  } else if (ekfac_mode_int == 0) {
    diag_eig_global_out[p_idx] = ek_hat;
  } else if (ekfac_mode_int == 1) {
    diag_eig_global_out[p_idx] = fmax(ek_hat, kf);
  } else if (ekfac_mode_int == 3) {
    diag_eig_global_out[p_idx] =
        (has_centered_diag && kf > 0.0) ? (0.5 * ek_hat + 0.5 * (0.5 * kf)) : ek_hat;
  } else {
    diag_eig_global_out[p_idx] = kf;  // overwritten by `nonkron_diag_tracematch_kernel` for covered Diag blocks
  }
}

template <typename DiagDesc>
__global__ void nonkron_diag_tracematch_kernel(const DiagDesc* diag_descs,
                                               std::size_t n_diag,
                                               const double* ekfac_hat_global,
                                               const double* kfac_diag,
                                               bool need_tm,
                                               bool use_pi_damping,
                                               double id_w,
                                               double* diag_eig_global_out,
                                               double* m_cross_global_out) {
  __shared__ double smem[8];
  __shared__ double s_ratio;
  const std::size_t bi = blockIdx.x;
  if (bi >= n_diag) return;
  const DiagDesc dd = diag_descs[bi];
  if (use_pi_damping) {
    const double s = dd.scale;
    for (std::size_t i = threadIdx.x; i < dd.len; i += blockDim.x) {
      const std::size_t p_idx = dd.offset + i;
      const double mpi = s * fmax(dd.d_ema_diag[i], 0.0) + id_w;
      m_cross_global_out[p_idx] = fmax(mpi - kfac_diag[p_idx], id_w);
    }
  }
  if (!need_tm || dd.len <= 1) return;
  double tr_k = 0.0, tr_e = 0.0;
  for (std::size_t i = threadIdx.x; i < dd.len; i += blockDim.x) {
    tr_k += kfac_diag[dd.offset + i];
    tr_e += ekfac_hat_global[dd.offset + i];
  }
  const double sum_k = block_sum_f64(tr_k, smem);
  __syncthreads();
  const double sum_e = block_sum_f64(tr_e, smem);
  if (threadIdx.x == 0) {
    const bool safe = (sum_e > 1.0e-12 * fmax(sum_k, 1.0));
    s_ratio = safe ? (sum_k / fmax(sum_e, 1.0e-30)) : -1.0;
  }
  __syncthreads();
  if (s_ratio >= 0.0) {
    for (std::size_t i = threadIdx.x; i < dd.len; i += blockDim.x) {
      diag_eig_global_out[dd.offset + i] = ekfac_hat_global[dd.offset + i] * s_ratio;
    }
  }
}

template <typename T>
__global__ void nonkron_finalize_m_kernel(const std::uint32_t* nonkron_indices,
                                          std::size_t nnk,
                                          std::size_t total_kron,
                                          const double* diag_eig_global,
                                          const double* m_cross_global,
                                          const double* damp_mult_global,
                                          double id_w,
                                          bool has_v_prev,
                                          const T* g_eig_packed,
                                          const T* v_eig_packed,
                                          T* m_inv_sqrt_packed,
                                          T* g_tilde_packed,
                                          T* u_prev_packed,
                                          double* m_diag_packed = nullptr) {
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= nnk) return;
  const std::size_t p_idx = static_cast<std::size_t>(nonkron_indices[q]);
  double mc = m_cross_global[p_idx];
  if (damp_mult_global != nullptr) {
    const double mult = damp_mult_global[p_idx];
    if (mult != 1.0) {
      mc = fmax(mc - id_w, 0.0) + mult * id_w;
    }
  }
  const double mj = fmax(diag_eig_global[p_idx] + mc, 1.0e-30);
  const double sq = sqrt(mj);
  const double inv_sq = 1.0 / sq;
  const std::size_t col = total_kron + q;
  if (m_diag_packed != nullptr) m_diag_packed[col] = mj;
  m_inv_sqrt_packed[col] = static_cast<T>(inv_sq);
  g_tilde_packed[col] = static_cast<T>(static_cast<double>(g_eig_packed[col]) * inv_sq);
  u_prev_packed[col] = has_v_prev ? static_cast<T>(static_cast<double>(v_eig_packed[col]) * sq) : T(0);
}

struct EkSlabDesc {
  std::size_t col0 = 0;
  std::size_t K = 0;
  std::uint32_t tile0 = 0;
  std::uint32_t ntiles = 0;
};

/// Fused Path 2A back-projection across ALL packed slabs `[r, K_s]` + `u_k` assembly + `u_unw`
/// output directly into packed Kronecker & global non-Kronecker buffers + `||u_k||^2` partials!
template <typename T>
__global__ void ekspring_slabs_backproj_combine_uk_kernel(const T* A_r_base,
                                                          std::size_t r,
                                                          const EkSlabDesc* slabs,
                                                          std::size_t num_slabs,
                                                          const T* w1,
                                                          const T* u_prev_packed,
                                                          double mu_t,
                                                          const T* g_tilde_packed,
                                                          double s_g,
                                                          const T* m_inv_sqrt_packed,
                                                          std::size_t total_kron,
                                                          const std::uint32_t* nonkron_indices,
                                                          T* u_unw_kron_packed_out,
                                                          T* v_raw_global_out,
                                                          double* u_norm_partials,
                                                          double* cos_dot_partials = nullptr,
                                                          double* uprev_norm_partials = nullptr) {
  __shared__ T s_w[kBlockThreads];
  __shared__ double smem[8];

  const std::uint32_t bid = blockIdx.x;
  std::size_t lo = 0, hi = num_slabs;
  while (lo + 1 < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (slabs[mid].tile0 <= bid) lo = mid;
    else hi = mid;
  }
  const EkSlabDesc sb = slabs[lo];
  const std::size_t lc = static_cast<std::size_t>(bid - sb.tile0) * blockDim.x + threadIdx.x;
  const bool active = (lc < sb.K);
  const T* col_ptr = A_r_base + r * sb.col0 + lc;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < r; m0 += kBlockThreads) {
    const std::size_t chunk = ((r - m0) < kBlockThreads) ? (r - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_w[threadIdx.x] = w1[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_w[k], col_ptr[(m0 + k) * sb.K], cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_w[k], col_ptr[(m0 + k) * sb.K], acc);
        }
      }
    }
    __syncthreads();
  }

  double u_sq_i = 0.0;
  double cos_dot_i = 0.0;
  double up_sq_i = 0.0;
  if (active) {
    const std::size_t col = sb.col0 + lc;
    const double up = static_cast<double>(u_prev_packed[col]);
    const double uk = mu_t * up + s_g * static_cast<double>(g_tilde_packed[col]) - acc;
    u_sq_i = uk * uk;
    cos_dot_i = uk * up;
    up_sq_i = up * up;
    const T u_unw = static_cast<T>(static_cast<double>(m_inv_sqrt_packed[col]) * uk);
    if (col < total_kron) {
      u_unw_kron_packed_out[col] = u_unw;
    } else {
      v_raw_global_out[nonkron_indices[col - total_kron]] = u_unw;
    }
  }
  const double bsum = block_sum_f64(u_sq_i, smem);
  if (threadIdx.x == 0) u_norm_partials[bid] = bsum;
  if (cos_dot_partials != nullptr) {
    __syncthreads();
    const double bdot = block_sum_f64(cos_dot_i, smem);
    if (threadIdx.x == 0) cos_dot_partials[bid] = bdot;
  }
  if (uprev_norm_partials != nullptr) {
    __syncthreads();
    const double bup = block_sum_f64(up_sq_i, smem);
    if (threadIdx.x == 0) uprev_norm_partials[bid] = bup;
  }
}

/// Fused Path 2B back-projection on contiguous `[r, P]` `A_r` + `u_k` + `u_unw` + `||u_k||^2` partials!
template <typename T>
__global__ void ekspring_mat_backproj_combine_uk_kernel(ConstDeviceMatrixView<T> A_r,
                                                        const T* w1,
                                                        const T* u_prev,
                                                        double mu_t,
                                                        const T* g_tilde,
                                                        double s_g,
                                                        const T* m_inv_sqrt,
                                                        T* u_unw_out,
                                                        double* u_norm_partials,
                                                        double* cos_dot_partials = nullptr,
                                                        double* uprev_norm_partials = nullptr) {
  __shared__ T s_w[kBlockThreads];
  __shared__ double smem[8];

  const std::size_t r = A_r.rows();
  const std::size_t P = A_r.cols();
  const std::size_t ld = A_r.ld();
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = (j < P);
  const T* col_ptr = A_r.data() + j;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < r; m0 += kBlockThreads) {
    const std::size_t chunk = ((r - m0) < kBlockThreads) ? (r - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_w[threadIdx.x] = w1[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_w[k], col_ptr[(m0 + k) * ld], cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_w[k], col_ptr[(m0 + k) * ld], acc);
        }
      }
    }
    __syncthreads();
  }

  double u_sq_i = 0.0;
  double cos_dot_i = 0.0;
  double up_sq_i = 0.0;
  if (active) {
    const double up = static_cast<double>(u_prev[j]);
    const double uk = mu_t * up + s_g * static_cast<double>(g_tilde[j]) - acc;
    u_sq_i = uk * uk;
    cos_dot_i = uk * up;
    up_sq_i = up * up;
    u_unw_out[j] = static_cast<T>(static_cast<double>(m_inv_sqrt[j]) * uk);
  }
  const double bsum = block_sum_f64(u_sq_i, smem);
  if (threadIdx.x == 0) u_norm_partials[blockIdx.x] = bsum;
  if (cos_dot_partials != nullptr) {
    __syncthreads();
    const double bdot = block_sum_f64(cos_dot_i, smem);
    if (threadIdx.x == 0) cos_dot_partials[blockIdx.x] = bdot;
  }
  if (uprev_norm_partials != nullptr) {
    __syncthreads();
    const double bup = block_sum_f64(up_sq_i, smem);
    if (threadIdx.x == 0) uprev_norm_partials[blockIdx.x] = bup;
  }
}

/// Geodesic fused Path 2A back-projection `u2 = -A_r^T * c2`, unscaled `u2_unw = m_inv_sqrt * u2`,
/// and `||u2||^2` partials!
template <typename T>
__global__ void ekspring_slabs_backproj_u2_kernel(const T* A_r_base,
                                                  std::size_t r,
                                                  const EkSlabDesc* slabs,
                                                  std::size_t num_slabs,
                                                  const T* c2,
                                                  const T* m_inv_sqrt_packed,
                                                  T* u2_unw_packed_out,
                                                  double* u2_norm_partials) {
  __shared__ T s_c[kBlockThreads];
  __shared__ double smem[8];

  const std::uint32_t bid = blockIdx.x;
  std::size_t lo = 0, hi = num_slabs;
  while (lo + 1 < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (slabs[mid].tile0 <= bid) lo = mid;
    else hi = mid;
  }
  const EkSlabDesc sb = slabs[lo];
  const std::size_t lc = static_cast<std::size_t>(bid - sb.tile0) * blockDim.x + threadIdx.x;
  const bool active = (lc < sb.K);
  const T* col_ptr = A_r_base + r * sb.col0 + lc;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < r; m0 += kBlockThreads) {
    const std::size_t chunk = ((r - m0) < kBlockThreads) ? (r - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_c[threadIdx.x] = c2[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_c[k], col_ptr[(m0 + k) * sb.K], cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_c[k], col_ptr[(m0 + k) * sb.K], acc);
        }
      }
    }
    __syncthreads();
  }

  double u2_sq_i = 0.0;
  if (active) {
    const std::size_t col = sb.col0 + lc;
    const double u2 = -acc;
    u2_sq_i = u2 * u2;
    u2_unw_packed_out[col] = static_cast<T>(static_cast<double>(m_inv_sqrt_packed[col]) * u2);
  }
  const double bsum = block_sum_f64(u2_sq_i, smem);
  if (threadIdx.x == 0) u2_norm_partials[bid] = bsum;
}

template <typename T>
__global__ void ekspring_mat_backproj_u2_kernel(ConstDeviceMatrixView<T> A_r,
                                                const T* c2,
                                                const T* m_inv_sqrt,
                                                T* u2_unw_out,
                                                double* u2_norm_partials) {
  __shared__ T s_c[kBlockThreads];
  __shared__ double smem[8];

  const std::size_t r = A_r.rows();
  const std::size_t P = A_r.cols();
  const std::size_t ld = A_r.ld();
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = (j < P);
  const T* col_ptr = A_r.data() + j;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < r; m0 += kBlockThreads) {
    const std::size_t chunk = ((r - m0) < kBlockThreads) ? (r - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_c[threadIdx.x] = c2[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_c[k], col_ptr[(m0 + k) * ld], cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_c[k], col_ptr[(m0 + k) * ld], acc);
        }
      }
    }
    __syncthreads();
  }

  double u2_sq_i = 0.0;
  if (active) {
    const double u2 = -acc;
    u2_sq_i = u2 * u2;
    u2_unw_out[j] = static_cast<T>(static_cast<double>(m_inv_sqrt[j]) * u2);
  }
  const double bsum = block_sum_f64(u2_sq_i, smem);
  if (threadIdx.x == 0) u2_norm_partials[blockIdx.x] = bsum;
}

/// Full-batch VJP geodesic Path 2A back-projection:
/// `u2 = -(1 / (1 - alpha)) * (g_geo_tilde - A_r^T * c2)`, `u2_unw = m_inv_sqrt * u2`,
/// and exact `F_eff`-norm partials `-u2^T * g_geo_tilde`.
template <typename T>
__global__ void ekspring_slabs_backproj_vjp_u2_kernel(const T* A_r_base,
                                                      std::size_t r,
                                                      const EkSlabDesc* slabs,
                                                      std::size_t num_slabs,
                                                      const T* c2,
                                                      const T* g_geo_tilde_packed,
                                                      double inv_one_m_alpha,
                                                      const T* m_inv_sqrt_packed,
                                                      T* u2_unw_packed_out,
                                                      double* v2_feff_partials) {
  __shared__ T s_c[kBlockThreads];
  __shared__ double smem[8];

  const std::uint32_t bid = blockIdx.x;
  std::size_t lo = 0, hi = num_slabs;
  while (lo + 1 < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (slabs[mid].tile0 <= bid) lo = mid;
    else hi = mid;
  }
  const EkSlabDesc sb = slabs[lo];
  const std::size_t lc = static_cast<std::size_t>(bid - sb.tile0) * blockDim.x + threadIdx.x;
  const bool active = (lc < sb.K);
  const T* col_ptr = A_r_base + r * sb.col0 + lc;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < r; m0 += kBlockThreads) {
    const std::size_t chunk = ((r - m0) < kBlockThreads) ? (r - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_c[threadIdx.x] = c2[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_c[k], col_ptr[(m0 + k) * sb.K], cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_c[k], col_ptr[(m0 + k) * sb.K], acc);
        }
      }
    }
    __syncthreads();
  }

  double v2_sq_i = 0.0;
  if (active) {
    const std::size_t col = sb.col0 + lc;
    const double ggt = static_cast<double>(g_geo_tilde_packed[col]);
    const double u2 = -inv_one_m_alpha * (ggt - acc);
    v2_sq_i = -u2 * ggt;
    u2_unw_packed_out[col] = static_cast<T>(static_cast<double>(m_inv_sqrt_packed[col]) * u2);
  }
  const double bsum = block_sum_f64(v2_sq_i, smem);
  if (threadIdx.x == 0) v2_feff_partials[bid] = bsum;
}

template <typename T>
__global__ void ekspring_mat_backproj_vjp_u2_kernel(ConstDeviceMatrixView<T> A_r,
                                                    const T* c2,
                                                    const T* g_geo_tilde,
                                                    double inv_one_m_alpha,
                                                    const T* m_inv_sqrt,
                                                    T* u2_unw_out,
                                                    double* v2_feff_partials) {
  __shared__ T s_c[kBlockThreads];
  __shared__ double smem[8];

  const std::size_t r = A_r.rows();
  const std::size_t P = A_r.cols();
  const std::size_t ld = A_r.ld();
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = (j < P);
  const T* col_ptr = A_r.data() + j;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < r; m0 += kBlockThreads) {
    const std::size_t chunk = ((r - m0) < kBlockThreads) ? (r - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_c[threadIdx.x] = c2[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_c[k], col_ptr[(m0 + k) * ld], cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_c[k], col_ptr[(m0 + k) * ld], acc);
        }
      }
    }
    __syncthreads();
  }

  double v2_sq_i = 0.0;
  if (active) {
    const double ggt = static_cast<double>(g_geo_tilde[j]);
    const double u2 = -inv_one_m_alpha * (ggt - acc);
    v2_sq_i = -u2 * ggt;
    u2_unw_out[j] = static_cast<T>(static_cast<double>(m_inv_sqrt[j]) * u2);
  }
  const double bsum = block_sum_f64(v2_sq_i, smem);
  if (threadIdx.x == 0) v2_feff_partials[blockIdx.x] = bsum;
}

template <typename T>
__global__ void scatter_scaled_nonkron_kernel(const T* src_nk,
                                              double scale,
                                              const std::uint32_t* nonkron_indices,
                                              std::size_t nnk,
                                              T* dst_global) {
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q < nnk) {
    dst_global[nonkron_indices[q]] = static_cast<T>(scale * static_cast<double>(src_nk[q]));
  }
}

/// Fused norm-squared + finiteness check (and optional `u_prev`, `vel` norms for geodesic) in 1 pass!
template <typename T>
__global__ void ekspring_norms_and_finite_partials_kernel(const T* v_raw,
                                                          const T* u_prev,
                                                          const T* velocity,
                                                          bool need_geo_norms,
                                                          std::size_t P,
                                                          double* partials_3x,
                                                          int* v_raw_bad_flag) {
  __shared__ double smem[8];
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  double sv = 0.0, su = 0.0, svel = 0.0;
  int bad = 0;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    const T vr = v_raw[j];
    if (!isfinite(vr)) bad = 1;
    const double vrd = static_cast<double>(vr);
    sv = fma(vrd, vrd, sv);
    if (need_geo_norms) {
      const double upd = static_cast<double>(u_prev[j]);
      const double veld = static_cast<double>(velocity[j]);
      su = fma(upd, upd, su);
      svel = fma(veld, veld, svel);
    }
  }
  if (bad) *v_raw_bad_flag = 1;
  const std::size_t nb = gridDim.x;
  const double bv = block_sum_f64(sv, smem);
  if (threadIdx.x == 0) partials_3x[0 * nb + blockIdx.x] = bv;
  if (need_geo_norms) {
    __syncthreads();
    const double bu = block_sum_f64(su, smem);
    if (threadIdx.x == 0) partials_3x[1 * nb + blockIdx.x] = bu;
    __syncthreads();
    const double bvel = block_sum_f64(svel, smem);
    if (threadIdx.x == 0) partials_3x[2 * nb + blockIdx.x] = bvel;
  }
}

template <typename T>
__global__ void small_vec_norm_f64_kernel(const T* x, std::size_t n, double* out) {
  __shared__ double smem[8];
  double s = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    const double v = static_cast<double>(x[i]);
    s = fma(v, v, s);
  }
  const double tot = block_sum_f64(s, smem);
  if (threadIdx.x == 0) *out = tot;
}

__global__ void pack_flags_to_scalars_kernel(const int* d_chol_ok,
                                             const int* d_vraw_bad,
                                             double* out_chol_ok,
                                             double* out_vraw_bad) {
  if (threadIdx.x == 0) {
    *out_chol_ok = static_cast<double>(*d_chol_ok);
    *out_vraw_bad = static_cast<double>(*d_vraw_bad);
  }
}

__global__ void build_rhs1_f64_kernel(const double* ar_g,
                                      double s_g,
                                      const double* ar_uprev,
                                      double mu_t,
                                      std::size_t r,
                                      double* rhs_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < r) rhs_out[i] = s_g * ar_g[i] + mu_t * ar_uprev[i];
}

template <typename T>
__global__ void ekspring_commit_params_vel_kernel(T* params_inout,
                                                  T* velocity_out,
                                                  const T* v_raw,
                                                  double scale_1,
                                                  double s_buf,
                                                  std::size_t P) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    const double vr = static_cast<double>(v_raw[j]);
    params_inout[j] = static_cast<T>(static_cast<double>(params_inout[j]) + scale_1 * vr);
    velocity_out[j] = static_cast<T>(s_buf * vr);
  }
}

template <typename T>
__global__ void ekspring_commit_delta_vel_kernel(T* params_inout,
                                                 T* velocity_out,
                                                 const T* delta_theta,
                                                 const T* v_raw,
                                                 double s_buf,
                                                 std::size_t P) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    params_inout[j] = static_cast<T>(static_cast<double>(params_inout[j]) +
                                     static_cast<double>(delta_theta[j]));
    velocity_out[j] = static_cast<T>(s_buf * static_cast<double>(v_raw[j]));
  }
}

template <typename T>
__global__ void build_2_perturbed_params_kernel(const T* params,
                                                const T* v_raw,
                                                double step_dir,
                                                std::size_t P,
                                                T* p_plus,
                                                T* p_minus) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    const double p = static_cast<double>(params[j]);
    const double v = static_cast<double>(v_raw[j]);
    p_plus[j] = static_cast<T>(fma(+step_dir, v, p));
    p_minus[j] = static_cast<T>(fma(-step_dir, v, p));
  }
}

template <typename T>
__global__ void build_4_perturbed_params_kernel(const T* params,
                                                const T* vel,
                                                double ca,
                                                const T* delta1,
                                                double cb,
                                                std::size_t P,
                                                T* p_pp,
                                                T* p_pm,
                                                T* p_mp,
                                                T* p_mm) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    const double p = static_cast<double>(params[j]);
    const double v = static_cast<double>(vel[j]);
    const double d = static_cast<double>(delta1[j]);
    p_pp[j] = static_cast<T>(fma(+cb, d, fma(+ca, v, p)));
    p_pm[j] = static_cast<T>(fma(-cb, d, fma(+ca, v, p)));
    p_mp[j] = static_cast<T>(fma(+cb, d, fma(-ca, v, p)));
    p_mm[j] = static_cast<T>(fma(-cb, d, fma(-ca, v, p)));
  }
}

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
    } else {
      symmetrize_promote_gram_f64_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t, d_G_sym, d_factor, r, diag_reg);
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
    check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_factor, r, min_pivot, d_info.data(), d_info.data() + 1);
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
    const unsigned int blk = static_cast<unsigned int>((r * r + kBlockThreads - 1) / kBlockThreads);
    robust_detail::copy_add_diag_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_sym, d_factor, r, diag_reg);
    DeviceArenaScope scope(ctx.arena());
    const int ri = static_cast<int>(r);
    int lwork = 0;
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
        ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri, d_factor, ri, &lwork));
    double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri,
                                             d_factor, ri, d_work, lwork, d_info.data()));
    const double min_pivot = 0.5 * std::sqrt(diag_reg);
    check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_factor, r, min_pivot, d_info.data(), d_info.data() + 1);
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
    } else {
      symmetrize_promote_gram_f64_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_t, d_G_sym, d_factor, r, diag_reg);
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
      const unsigned int blk_rr = static_cast<unsigned int>((r * r + kBlockThreads - 1) / kBlockThreads);
      scale_eigvecs_inv_f64_kernel<<<blk_rr, kBlockThreads, 0, ctx.stream()>>>(
          d_factor, d_eigs, d_Vs, r, 1.0, 0.0, diag_reg);
      blas::gemv<double>(ctx, blas::Transpose::kTrans, r, r, 1.0, d_factor, r, d_b, 0.0, d_vt_b);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, r, r, 1.0, d_Vs, r, d_vt_b, 0.0, d_b);
    }
    if (d_sol_f64_opt != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sol_f64_opt, d_b, r * sizeof(double),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    const unsigned int blk_r = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);
    cast_vec_kernel<double, T><<<blk_r, kBlockThreads, 0, ctx.stream()>>>(d_b, d_sol_t, r);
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
  int h_bad = 0;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_info.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  return h_bad == 0;
}

}  // namespace

// =============================================================================
// 5. GpuKSpringOptimizer<T> (VRAM-Resident Convex Woodbury K-SPRING)
// =============================================================================

template <typename T>
GpuKSpringOptimizer<T>::GpuKSpringOptimizer(ferminet::opt::KSpringConfig cfg,
                                            const std::vector<ParamBlockMeta>& blocks,
                                            std::size_t num_params,
                                            CudaContext* init_ctx,
                                            const T* d_init_params)
    : cfg_(cfg),
      blocks_(blocks),
      num_params_(num_params),
      curv_([&]() {
        ferminet::opt::KfacConfig kc;
        kc.damping = cfg.damping.damping;
        kc.l2_reg = cfg.l2_reg;
        kc.cov_ema_decay = cfg.cov_ema_decay;
        kc.cov_update_every = cfg.cov_update_every;
        kc.invert_every = cfg.invert_every;
        return kc;
      }(), blocks, num_params, init_ctx) {
  if (init_ctx != nullptr) {
    init(*init_ctx, num_params, d_init_params);
  }
}

template <typename T>
GpuKSpringOptimizer<T>::GpuKSpringOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                            const std::vector<ParamBlockMeta>& blocks,
                                            std::size_t num_params,
                                            CudaContext* init_ctx,
                                            const T* d_init_params)
    : GpuKSpringOptimizer([&]() {
        ferminet::opt::FermiNetConfig synced = full_cfg;
        synced.sync_subconfigs();
        return synced.optim.kspring;
      }(), blocks, num_params, init_ctx, d_init_params) {}

template <typename T>
void GpuKSpringOptimizer<T>::init(CudaContext& ctx, std::size_t num_params, const T* d_init_params) {
  num_params_ = num_params;
  step_ = 0;
  curv_.init(ctx, blocks_, num_params_);
  d_velocity_.resize(num_params_, true, ctx.stream());
  const std::vector<double> h_wd = ferminet::opt::build_weight_decay_mask(blocks_, num_params_);
  std::vector<T> h_wd_t(num_params_);
  for (std::size_t j = 0; j < num_params_; ++j) h_wd_t[j] = static_cast<T>(h_wd[j]);
  d_wd_mask_.upload(h_wd_t.data(), num_params_, ctx.stream());
  if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
      d_init_params != nullptr && num_params_ > 0) {
    d_anchor_params_.resize(num_params_, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_anchor_params_.data(), d_init_params,
                                        num_params_ * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  } else {
    d_anchor_params_.resize(0);
  }
  d_scalars_.resize(8, false, ctx.stream());
  d_info_.resize(4, false, ctx.stream());
  initialized_ = true;
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuKSpringOptimizer<T>::step_from_subsample(
    CudaContext& ctx,
    T* d_params_inout,
    const T* d_grad_all,
    ConstDeviceMatrixView<T> d_O_sub_r_x_p,
    const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
    std::size_t full_batch_walkers,
    double loss_re,
    double variance) {
  const std::size_t P = d_O_sub_r_x_p.cols();
  const std::size_t r = d_O_sub_r_x_p.rows();
  if (!initialized_ || d_velocity_.size() != P) {
    init(ctx, P, d_params_inout);
  }

  const std::int64_t t = step_;
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale;
  const double alpha_t = std::clamp(cfg_.alpha.eval(t), 1.0e-7, 1.0 - 1.0e-6);
  const double one_m_alpha = 1.0 - alpha_t;
  const double c_t = one_m_alpha / alpha_t;
  const double lam_t = ferminet::opt::compute_damping(cfg_.damping, t, 0.0, variance, nullptr);
  const double id_weight = lam_t + cfg_.l2_reg;

  if (!kfac_inputs.empty() && full_batch_walkers > 0 &&
      (t % std::max(cfg_.cov_update_every, 1) == 0)) {
    curv_.update_ema(ctx, kfac_inputs, cfg_.cov_ema_decay);
  }
  if (!curv_.inverses_ready() || t == 0 || (t % std::max(cfg_.invert_every, 1) == 0)) {
    curv_.update_inverses(ctx, id_weight);
  }

  DeviceArenaScope scope(ctx.arena());
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int r_blk = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);

  // Center subsample Jacobian `O_bar_r` (`[r, P]`) and mean score `mu_r` (`[P]`):
  T* d_mu = ctx.arena().alloc<T>(P);
  T* d_O_bar = ctx.arena().alloc<T>(r * P);
  T* d_Z_r = ctx.arena().alloc<T>(r * P);
  T* d_G_K = ctx.arena().alloc<T>(r * r);
  DeviceMatrixView<T> O_bar_v(d_O_bar, r, P, P);
  DeviceMatrixView<T> Z_r_v(d_Z_r, r, P, P);

  subsample_col_mean_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_O_sub_r_x_p, d_mu);
  {
    const T inv_sqrt_r = static_cast<T>(1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r, 1))));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r, O_bar_v);
  }

  // `Z_r = K_t^{-1} O_bar_r^T`, `G_K = O_bar_r Z_r^T` (`[r, r]`):
  curv_.apply_inverse_batch(ctx, O_bar_v, Z_r_v);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, r, r, P, T(1),
                d_O_bar, P, d_Z_r, P, T(0), d_G_K, r);

  GpuSpdFactorF64 ak_factor;
  ak_factor.attach(ctx.arena().alloc<double>(r * r), ctx.arena().alloc<double>(r * r),
                   ctx.arena().alloc<double>(r));
  ak_factor.factor(ctx, d_G_K, r, c_t, cfg_.solver, d_info_);

  T* d_p_kfac = ctx.arena().alloc<T>(P);
  T* d_ob_pk = ctx.arena().alloc<T>(r);
  T* d_y = ctx.arena().alloc<T>(r);
  T* d_zt_y = ctx.arena().alloc<T>(P);
  const double inv_oma = 1.0 / one_m_alpha;

  auto apply_feff0_inv = [&](const T* d_rhs_p, T* d_sol_p) {
    curv_.apply_inverse(ctx, d_rhs_p, d_p_kfac);
    blas::gemv<T>(ctx, blas::Transpose::kNoTrans, r, P, T(1), d_O_bar, P, d_p_kfac, T(0), d_ob_pk);
    ak_factor.solve_vec(ctx, d_ob_pk, d_y, d_info_);
    blas::gemv<T>(ctx, blas::Transpose::kTrans, r, P, T(1), d_Z_r, P, d_y, T(0), d_zt_y);
    linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_p_kfac, inv_oma, d_zt_y, -inv_oma, d_sol_p, P);
  };

  T* d_d1 = ctx.arena().alloc<T>(P);
  apply_feff0_inv(d_grad_all, d_d1);

  const double gamma = cfg_.mean_score_weight;
  if (gamma > 0.0) {
    T* d_q_m = ctx.arena().alloc<T>(P);
    apply_feff0_inv(d_mu, d_q_m);
    const double c00 = std::max((1.0 / gamma) + dot_fp64_to_host<T>(ctx, P, d_mu, d_q_m, d_scalars_), 1.0e-30);
    const double a0 = dot_fp64_to_host<T>(ctx, P, d_mu, d_d1, d_scalars_) / c00;
    blas::axpy<T>(ctx, P, static_cast<T>(-a0), d_q_m, d_d1);
  }

  // Heavy-ball velocity `v_t = mu * v_{t-1} + d1`:
  T* d_v_t = ctx.arena().alloc<T>(P);
  linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_velocity_.data(), cfg_.momentum, d_d1, 1.0, d_v_t, P);

  T* d_ob_vt = ctx.arena().alloc<T>(r);
  blas::gemv<T>(ctx, blas::Transpose::kNoTrans, r, P, T(1), d_O_bar, P, d_v_t, T(0), d_ob_vt);
  const double fs_sq = dot_fp64_to_host<T>(ctx, r, d_ob_vt, nullptr, d_scalars_);
  const double param_sq = dot_fp64_to_host<T>(ctx, P, d_v_t, nullptr, d_scalars_);

  double feff_sq = fs_sq;
  if (cfg_.trust_region_metric == ferminet::opt::TrustRegionMetric::Feff) {
    T* d_kt_vt = ctx.arena().alloc<T>(P);
    curv_.apply_damped_forward(ctx, d_v_t, d_kt_vt, id_weight);
    const double k_quad = std::max(dot_fp64_to_host<T>(ctx, P, d_v_t, d_kt_vt, d_scalars_), 0.0);
    double g_quad = 0.0;
    if (gamma > 0.0) {
      const double mr0 = dot_fp64_to_host<T>(ctx, P, d_mu, d_v_t, d_scalars_);
      g_quad = gamma * mr0 * mr0;
    }
    feff_sq = one_m_alpha * k_quad + alpha_t * fs_sq + g_quad;
  }

  const ferminet::opt::TrustRegionResult tr = ferminet::opt::compute_trust_region_scale(
      eff_lr, cfg_.norm_constraint, cfg_.trust_region_metric, fs_sq, feff_sq, param_sq);

  T* d_delta = ctx.arena().alloc<T>(P);
  scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_v_t, -eff_lr * tr.trust_scale, d_delta, P);

  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None) {
    T* d_w_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params_inout, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor) &&
          (d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_wd_mask_.data(), use_anchor ? d_anchor_params_.data() : nullptr,
          use_anchor, P, d_w_wd);
    }
    const double wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    blas::axpy<T>(ctx, P, static_cast<T>(-wd_coeff), d_w_wd, d_delta);
  }

  const bool finite_ok = std::isfinite(loss_re) &&
                         check_vec_all_finite_gpu<T>(ctx, d_delta, P, d_info_) &&
                         check_vec_all_finite_gpu<T>(ctx, d_v_t, P, d_info_);

  const double v_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
  if (finite_ok) {
    blas::axpy<T>(ctx, P, T(1), d_delta, d_params_inout);
    scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_v_t, v_scale, d_velocity_.data(), P);
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = eff_lr;
  st.damping = lam_t;
  st.momentum = cfg_.momentum;
  st.alpha = alpha_t;
  st.trust_scale = tr.trust_scale;
  st.norm_constraint = cfg_.norm_constraint;
  st.step_norm = tr.step_norm;
  st.fs_norm_sq = fs_sq;
  st.precond_norm_sq = feff_sq;
  st.phi_norm_sq = param_sq;
  st.nan_rolled_back = !finite_ok;

  (void)r_blk;
  ++step_;
  return st;
}

template <typename T>
void GpuKSpringOptimizer<T>::reset_velocity(CudaContext& ctx) {
  if (num_params_ > 0 && d_velocity_.size() == num_params_) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_velocity_.data(), 0, num_params_ * sizeof(T), ctx.stream()));
  }
}

template <typename T>
void GpuKSpringOptimizer<T>::upload_state(CudaContext& ctx,
                                          const ferminet::opt::KSpringState& host_state) {
  const std::size_t P = host_state.velocity.size();
  if (!initialized_ || d_velocity_.size() != P) init(ctx, P, nullptr);
  step_ = host_state.step;
  if (P > 0) {
    std::vector<T> tmp(P);
    for (std::size_t j = 0; j < P; ++j) tmp[j] = static_cast<T>(host_state.velocity[j]);
    d_velocity_.upload(tmp.data(), P, ctx.stream());
    if (!host_state.anchor_params.empty()) {
      tmp.resize(host_state.anchor_params.size());
      for (std::size_t j = 0; j < tmp.size(); ++j) tmp[j] = static_cast<T>(host_state.anchor_params[j]);
      d_anchor_params_.upload(tmp.data(), tmp.size(), ctx.stream());
    }
  }
}

template <typename T>
ferminet::opt::KSpringState GpuKSpringOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::KSpringState st;
  st.step = step_;
  st.velocity.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    std::vector<T> tmp(num_params_);
    d_velocity_.download(tmp.data(), num_params_, ctx.stream());
    ctx.synchronize();
    for (std::size_t j = 0; j < num_params_; ++j) st.velocity[j] = static_cast<double>(tmp[j]);
    if (!d_anchor_params_.empty()) {
      tmp.resize(d_anchor_params_.size());
      d_anchor_params_.download(tmp.data(), tmp.size(), ctx.stream());
      ctx.synchronize();
      st.anchor_params.resize(tmp.size());
      for (std::size_t j = 0; j < tmp.size(); ++j) st.anchor_params[j] = static_cast<double>(tmp[j]);
    }
  }
  return st;
}

namespace {

// --- Centered Kronecker-Marginal (`CK-EKFAC`) & BF16/FP64 Geodesic Ring Kernels ---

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

template <typename T, typename RingElemT>
__device__ __forceinline__ RingElemT to_ring_elem(T v) {
  if constexpr (std::is_same_v<T, float>) {
    const __nv_bfloat16 b = __float2bfloat16(v);
    std::uint16_t bits;
    memcpy(&bits, &b, sizeof(bits));
    return bits;
  } else {
    return static_cast<RingElemT>(v);
  }
}

template <typename T, typename RingElemT>
__device__ __forceinline__ T from_ring_elem(RingElemT e) {
  if constexpr (std::is_same_v<T, float> && std::is_same_v<RingElemT, std::uint16_t>) {
    __nv_bfloat16 b;
    memcpy(&b, &e, sizeof(b));
    return __bfloat162float(b);
  } else {
    return static_cast<T>(e);
  }
}

template <typename T, typename RingElemT>
__global__ void pack_slabs_to_ring_slot_kernel(const T* A_r_base,
                                               std::size_t r,
                                               const EkSlabDesc* slabs,
                                               std::size_t num_slabs,
                                               std::size_t ring_ld,
                                               RingElemT* slot_out) {
  const std::uint32_t bid = blockIdx.x;
  const std::size_t row = blockIdx.y;
  if (row >= r) return;
  std::size_t lo = 0, hi = num_slabs;
  while (lo + 1 < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (slabs[mid].tile0 <= bid) lo = mid;
    else hi = mid;
  }
  const EkSlabDesc sb = slabs[lo];
  const std::size_t lc = static_cast<std::size_t>(bid - sb.tile0) * blockDim.x + threadIdx.x;
  if (lc < sb.K) {
    const T val = A_r_base[r * sb.col0 + row * sb.K + lc];
    slot_out[row * ring_ld + sb.col0 + lc] = to_ring_elem<T, RingElemT>(val);
  }
}

template <typename RingElemT>
__global__ void zero_ring_slot_pad_kernel(std::size_t r,
                                          std::size_t P,
                                          std::size_t ring_ld,
                                          RingElemT* slot_out) {
  const std::size_t row = blockIdx.x;
  const std::size_t col = P + threadIdx.x;
  if (row < r && col < ring_ld) {
    slot_out[row * ring_ld + col] = static_cast<RingElemT>(0);
  }
}

template <typename T, typename RingElemT>
__global__ void copy_mat_to_ring_slot_kernel(const T* A_r,
                                             std::size_t r,
                                             std::size_t P,
                                             std::size_t ring_ld,
                                             RingElemT* slot_out) {
  const std::size_t row = blockIdx.y;
  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < r && col < ring_ld) {
    slot_out[row * ring_ld + col] =
        (col < P) ? to_ring_elem<T, RingElemT>(A_r[row * P + col]) : static_cast<RingElemT>(0);
  }
}

template <typename CT>
__global__ void ring_scatter_gram_block_kernel(const CT* C_r_x_Ract,
                                               std::size_t r,
                                               std::size_t s_cur,
                                               std::size_t R_act,
                                               std::size_t R_cap,
                                               double* G_raw) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= r * R_act) return;
  const std::size_t i = idx / R_act;
  const std::size_t col = idx - i * R_act;
  const std::size_t r0 = s_cur * r;
  const std::size_t row = r0 + i;
  if (col >= r0 && col < r0 + r) {
    const double v1 = static_cast<double>(C_r_x_Ract[i * R_act + col]);
    const double v2 = static_cast<double>(C_r_x_Ract[(col - r0) * R_act + row]);
    G_raw[row * R_cap + col] = 0.5 * (v1 + v2);
  } else {
    const double v = static_cast<double>(C_r_x_Ract[idx]);
    G_raw[row * R_cap + col] = v;
    G_raw[col * R_cap + row] = v;
  }
}

__global__ void ring_weight_gram_f64_kernel(const double* G_raw,
                                            std::size_t R_cap,
                                            std::size_t R_act,
                                            std::size_t r,
                                            const double* sw,
                                            double* G_sym_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= R_act * R_act) return;
  const std::size_t i = idx / R_act;
  const std::size_t j = idx - i * R_act;
  G_sym_out[idx] = sw[i / r] * sw[j / r] * G_raw[i * R_cap + j];
}

template <typename T, typename RingElemT, unsigned int kSplitK = 16>
__global__ void ring_mat_2vec_partials_kernel(const RingElemT* ring_A,
                                              std::size_t R_act,
                                              std::size_t P,
                                              std::size_t ring_ld,
                                              const T* g_tilde,
                                              const T* u_prev,
                                              bool need_uprev,
                                              double* partials_R_x_split_x_2) {
  __shared__ double smem[8];
  const std::size_t row = blockIdx.y;
  const std::size_t split = blockIdx.x;
  if (row >= R_act) return;
  const RingElemT* a_row = ring_A + row * ring_ld;
  double s0 = 0.0, s1 = 0.0;
  const std::size_t stride = static_cast<std::size_t>(kSplitK) * blockDim.x;
  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kChunk = 64;
    if (need_uprev) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < P;) {
        float c0 = 0.0f, c1 = 0.0f;
        for (std::size_t u = 0; u < kChunk && j < P; ++u, j += stride) {
          const float val = from_ring_elem<T, RingElemT>(a_row[j]);
          c0 = fmaf(val, g_tilde[j], c0);
          c1 = fmaf(val, u_prev[j], c1);
        }
        s0 += static_cast<double>(c0);
        s1 += static_cast<double>(c1);
      }
    } else {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < P;) {
        float c0 = 0.0f;
        for (std::size_t u = 0; u < kChunk && j < P; ++u, j += stride) {
          const float val = from_ring_elem<T, RingElemT>(a_row[j]);
          c0 = fmaf(val, g_tilde[j], c0);
        }
        s0 += static_cast<double>(c0);
      }
    }
  } else {
    if (need_uprev) {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < P; j += stride) {
        const double val = from_ring_elem<T, RingElemT>(a_row[j]);
        s0 = fma(val, g_tilde[j], s0);
        s1 = fma(val, u_prev[j], s1);
      }
    } else {
      for (std::size_t j = split * blockDim.x + threadIdx.x; j < P; j += stride) {
        const double val = from_ring_elem<T, RingElemT>(a_row[j]);
        s0 = fma(val, g_tilde[j], s0);
      }
    }
  }
  const double tot0 = block_sum_f64(s0, smem);
  __syncthreads();
  const double tot1 = need_uprev ? block_sum_f64(s1, smem) : 0.0;
  if (threadIdx.x == 0) {
    const std::size_t base = (row * kSplitK + split) * 2;
    partials_R_x_split_x_2[base + 0] = tot0;
    partials_R_x_split_x_2[base + 1] = tot1;
  }
}

__global__ void ring_build_rhs1_f64_kernel(const double* ar_g,
                                           double s_g,
                                           const double* ar_uprev,
                                           double mu_t,
                                           const double* sw,
                                           std::size_t r,
                                           std::size_t R_act,
                                           double* rhs_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < R_act) {
    rhs_out[i] = sw[i / r] * (s_g * ar_g[i] + mu_t * ar_uprev[i]);
  }
}

template <typename T>
__global__ void ring_scale_by_sw_kernel(const double* w_tilde_f64,
                                        const double* sw,
                                        std::size_t r,
                                        std::size_t R_act,
                                        T* w_weighted_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < R_act) {
    w_weighted_out[i] = static_cast<T>(sw[i / r] * w_tilde_f64[i]);
  }
}

__global__ void ring_weighted_vec_norm_f64_kernel(const double* v,
                                                  const double* sw,
                                                  std::size_t r,
                                                  std::size_t R_act,
                                                  double* out_sq) {
  __shared__ double smem[8];
  double acc = 0.0;
  for (std::size_t i = threadIdx.x; i < R_act; i += blockDim.x) {
    const double x = sw[i / r] * v[i];
    acc = fma(x, x, acc);
  }
  const double tot = block_sum_f64(acc, smem);
  if (threadIdx.x == 0) *out_sq = tot;
}

template <typename T>
__global__ void ring_place_geo_rhs_f64_kernel(const T* F2_bar,
                                              double sw_cur,
                                              std::size_t r,
                                              std::size_t cur_off,
                                              double* rhs2_f64) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < r) {
    // Exact Woodbury inverse scaling: A_tilde = diag(sw) * A_ring, so
    // (rho_t I + A_tilde^T A_tilde) u2 = -A_tilde^T rhs2 = -sw_cur * A_cur^T rhs2_cur.
    // Dividing by sw_cur recovers exact unbiased -A_cur^T F2_bar (matching H=1 and #R2).
    const double inv_sw = 1.0 / ((sw_cur > 1.0e-12) ? sw_cur : 1.0e-12);
    rhs2_f64[cur_off + i] = inv_sw * static_cast<double>(F2_bar[i]);
  }
}

__global__ void ring_scale_f64_by_sw_kernel(const double* in_f64,
                                            const double* sw,
                                            std::size_t r,
                                            std::size_t R_act,
                                            double* out_f64) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < R_act) {
    out_f64[i] = sw[i / r] * in_f64[i];
  }
}

__global__ void ring_m_diag_log_drift_partials_kernel(const double* m_cur,
                                                      const double* m_ref,
                                                      std::size_t P,
                                                      double* partials) {
  __shared__ double smem[8];
  double acc = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < P;
       j += stride) {
    const double mc = m_cur[j];
    const double mr = m_ref[j];
    const double a = (mc > 1.0e-30) ? mc : (isfinite(mc) ? 1.0e-30 : mc);
    const double b = (mr > 1.0e-30) ? mr : (isfinite(mr) ? 1.0e-30 : mr);
    const double d = log(a / b);
    acc = fma(d, d, acc);
  }
  const double bsum = block_sum_f64(acc, smem);
  if (threadIdx.x == 0) partials[blockIdx.x] = bsum;
}

template <typename T, typename RingElemT>
__global__ void ekspring_ring_backproj_combine_uk_kernel(const RingElemT* ring_A,
                                                         std::size_t R_act,
                                                         std::size_t P,
                                                         std::size_t ring_ld,
                                                         const T* w1_weighted,
                                                         const T* u_prev,
                                                         double mu_t,
                                                         const T* g_tilde,
                                                         double s_g,
                                                         const T* m_inv_sqrt,
                                                         bool packed_layout,
                                                         std::size_t total_kron,
                                                         const std::uint32_t* nonkron_indices,
                                                         T* u_unw_out,
                                                         T* v_raw_global_out,
                                                         double* u_norm_partials) {
  __shared__ T s_w[kBlockThreads];
  __shared__ double smem[8];

  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = (j < P);
  const RingElemT* col_ptr = ring_A + j;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < R_act; m0 += kBlockThreads) {
    const std::size_t chunk = ((R_act - m0) < kBlockThreads) ? (R_act - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_w[threadIdx.x] = w1_weighted[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_w[k], from_ring_elem<T, RingElemT>(col_ptr[(m0 + k) * ring_ld]), cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_w[k], from_ring_elem<T, RingElemT>(col_ptr[(m0 + k) * ring_ld]), acc);
        }
      }
    }
    __syncthreads();
  }

  double u_sq_i = 0.0;
  if (active) {
    const double uk = mu_t * static_cast<double>(u_prev[j]) +
                      s_g * static_cast<double>(g_tilde[j]) - acc;
    u_sq_i = uk * uk;
    const T u_unw = static_cast<T>(static_cast<double>(m_inv_sqrt[j]) * uk);
    if (packed_layout) {
      if (j < total_kron) {
        u_unw_out[j] = u_unw;
      } else {
        v_raw_global_out[nonkron_indices[j - total_kron]] = u_unw;
      }
    } else {
      u_unw_out[j] = u_unw;
    }
  }
  const double bsum = block_sum_f64(u_sq_i, smem);
  if (threadIdx.x == 0) u_norm_partials[blockIdx.x] = bsum;
}

template <typename T, typename RingElemT>
__global__ void ekspring_ring_backproj_u2_kernel(const RingElemT* ring_A,
                                                 std::size_t R_act,
                                                 std::size_t P,
                                                 std::size_t ring_ld,
                                                 const T* c2_weighted,
                                                 const T* m_inv_sqrt,
                                                 T* u2_unw_out,
                                                 double* u2_norm_partials) {
  __shared__ T s_c[kBlockThreads];
  __shared__ double smem[8];

  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = (j < P);
  const RingElemT* col_ptr = ring_A + j;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < R_act; m0 += kBlockThreads) {
    const std::size_t chunk = ((R_act - m0) < kBlockThreads) ? (R_act - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_c[threadIdx.x] = c2_weighted[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_c[k], from_ring_elem<T, RingElemT>(col_ptr[(m0 + k) * ring_ld]), cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_c[k], from_ring_elem<T, RingElemT>(col_ptr[(m0 + k) * ring_ld]), acc);
        }
      }
    }
    __syncthreads();
  }

  double u2_sq_i = 0.0;
  if (active) {
    const double u2 = -acc;
    u2_sq_i = u2 * u2;
    u2_unw_out[j] = static_cast<T>(static_cast<double>(m_inv_sqrt[j]) * u2);
  }
  const double bsum = block_sum_f64(u2_sq_i, smem);
  if (threadIdx.x == 0) u2_norm_partials[blockIdx.x] = bsum;
}

/// Full-batch VJP geodesic ring back-projection:
/// `u2 = -(1 / (1 - alpha)) * (g_geo_tilde - A_ring^T * c2_weighted)`, `u2_unw = m_inv_sqrt * u2`,
/// and exact `F_eff`-norm partials `-u2^T * g_geo_tilde`.
template <typename T, typename RingElemT>
__global__ void ekspring_ring_backproj_vjp_u2_kernel(const RingElemT* ring_A,
                                                     std::size_t R_act,
                                                     std::size_t P,
                                                     std::size_t ring_ld,
                                                     const T* c2_weighted,
                                                     const T* g_geo_tilde,
                                                     double inv_one_m_alpha,
                                                     const T* m_inv_sqrt,
                                                     T* u2_unw_out,
                                                     double* v2_feff_partials) {
  __shared__ T s_c[kBlockThreads];
  __shared__ double smem[8];

  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = (j < P);
  const RingElemT* col_ptr = ring_A + j;

  double acc = 0.0;
  for (std::size_t m0 = 0; m0 < R_act; m0 += kBlockThreads) {
    const std::size_t chunk = ((R_act - m0) < kBlockThreads) ? (R_act - m0) : kBlockThreads;
    if (threadIdx.x < chunk) s_c[threadIdx.x] = c2_weighted[m0 + threadIdx.x];
    __syncthreads();
    if (active) {
      if constexpr (std::is_same_v<T, float>) {
        for (std::size_t k0 = 0; k0 < chunk; k0 += 64) {
          const std::size_t k_end = (k0 + 64 < chunk) ? (k0 + 64) : chunk;
          float cf = 0.0f;
          for (std::size_t k = k0; k < k_end; ++k) {
            cf = fmaf(s_c[k], from_ring_elem<T, RingElemT>(col_ptr[(m0 + k) * ring_ld]), cf);
          }
          acc += static_cast<double>(cf);
        }
      } else {
        for (std::size_t k = 0; k < chunk; ++k) {
          acc = fma(s_c[k], from_ring_elem<T, RingElemT>(col_ptr[(m0 + k) * ring_ld]), acc);
        }
      }
    }
    __syncthreads();
  }

  double v2_sq_i = 0.0;
  if (active) {
    const double ggt = static_cast<double>(g_geo_tilde[j]);
    const double u2 = -inv_one_m_alpha * (ggt - acc);
    v2_sq_i = -u2 * ggt;
    u2_unw_out[j] = static_cast<T>(static_cast<double>(m_inv_sqrt[j]) * u2);
  }
  const double bsum = block_sum_f64(v2_sq_i, smem);
  if (threadIdx.x == 0) v2_feff_partials[blockIdx.x] = bsum;
}

}  // namespace

template <typename T>
void GpuKfacOptimizer<T>::update_ema_from_centered_scores(CudaContext& ctx,
                                                          ConstDeviceMatrixView<T> d_O_sub_r_x_p,
                                                          double cov_ema_decay) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }
  const std::size_t r = d_O_sub_r_x_p.rows();
  if (r == 0 || d_O_sub_r_x_p.cols() != num_params_) return;

  const double inv_r = 1.0 / static_cast<double>(r);
  const double inv_sqrt_rm1 =
      1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)));
  const T inv_sqrt_t = static_cast<T>(inv_sqrt_rm1);

  std::size_t max_blk_elems = 0;
  std::size_t total_a_elems = 0;
  std::size_t total_g_elems = 0;
  std::size_t total_diag_elems = 0;

  struct CkParent {
    std::size_t block_idx = 0;
    std::size_t sub0 = 0;
    std::size_t n_sub = 0;
    std::size_t d_a = 0;
    std::size_t d_g = 0;
    std::size_t a_off = 0;
    std::size_t g_off = 0;
  };
  std::vector<CkParent> parents;
  {
    std::size_t si = 0;
    while (si < host_kron_descs_.size()) {
      std::size_t sj = si + 1;
      while (sj < host_kron_descs_.size() &&
             host_kron_descs_[sj].block_idx == host_kron_descs_[si].block_idx &&
             host_kron_descs_[sj].d_a == host_kron_descs_[si].d_a &&
             host_kron_descs_[sj].d_g == host_kron_descs_[si].d_g) {
        ++sj;
      }
      const std::size_t n_sub = sj - si;
      const std::size_t d_a = host_kron_descs_[si].d_a;
      const std::size_t d_g = host_kron_descs_[si].d_g;
      parents.push_back(CkParent{host_kron_descs_[si].block_idx, si, n_sub, d_a, d_g,
                                 total_a_elems, total_g_elems});
      max_blk_elems = std::max(max_blk_elems, n_sub * d_a * d_g);
      total_a_elems += n_sub * d_a * d_a;
      total_g_elems += n_sub * d_g * d_g;
      si = sj;
    }
  }
  std::vector<std::size_t> diag_offs(host_diag_descs_.size(), 0);
  for (std::size_t di = 0; di < host_diag_descs_.size(); ++di) {
    diag_offs[di] = total_diag_elems;
    total_diag_elems += host_diag_descs_[di].len;
  }

  DeviceArenaScope scope(ctx.arena());
  T* d_V_buf = (max_blk_elems > 0) ? ctx.arena().alloc<T>(r * max_blk_elems) : nullptr;
  T* d_ca_all = (total_a_elems > 0) ? ctx.arena().alloc<T>(total_a_elems) : nullptr;
  T* d_cg_all = (total_g_elems > 0) ? ctx.arena().alloc<T>(total_g_elems) : nullptr;
  T* d_diag_all = (total_diag_elems > 0) ? ctx.arena().alloc<T>(total_diag_elems) : nullptr;

  std::vector<GpuKfacBlockInput<T>> ck_inputs(states_.size());
  for (const auto& p : parents) {
    const std::size_t tot_blk = p.n_sub * p.d_a * p.d_g;
    const unsigned int blk_ctas =
        static_cast<unsigned int>((tot_blk + kBlockThreads - 1) / kBlockThreads);
    center_scale_pack_kron_amg_kernel<T, KronSubDesc><<<blk_ctas, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_kron_descs_.data(), p.sub0, p.n_sub, p.d_a, p.d_g, inv_r, inv_sqrt_t,
        d_V_buf);
    for (std::size_t s = 0; s < p.n_sub; ++s) {
      const T* d_Vs = d_V_buf + s * (r * p.d_a * p.d_g);
      T* d_ca = d_ca_all + p.a_off + s * (p.d_a * p.d_a);
      T* d_cg = d_cg_all + p.g_off + s * (p.d_g * p.d_g);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, p.d_a, p.d_a,
                    r * p.d_g, T(1), d_Vs, r * p.d_g, d_Vs, r * p.d_g, T(0), d_ca, p.d_a);
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, p.d_g, p.d_g,
                    p.d_a * r, T(1), d_Vs, p.d_g, d_Vs, p.d_g, T(0), d_cg, p.d_g);
    }
    ck_inputs[p.block_idx].d_A = d_ca_all + p.a_off;
    ck_inputs[p.block_idx].d_G = d_cg_all + p.g_off;
    ck_inputs[p.block_idx].batch_scale = 1.0;
  }
  for (std::size_t di = 0; di < host_diag_descs_.size(); ++di) {
    const auto& dd = host_diag_descs_[di];
    T* d_out = d_diag_all + diag_offs[di];
    const unsigned int d_blk =
        static_cast<unsigned int>((dd.len + kBlockThreads - 1) / kBlockThreads);
    centered_diag_sq_from_osub_kernel<T, DiagBlockDesc><<<d_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_diag_descs_.data(), di, inv_r, inv_sqrt_rm1, d_out);
    ck_inputs[dd.block_idx].d_diag = d_out;
    ck_inputs[dd.block_idx].batch_scale = 1.0;
  }

  update_ema(ctx, ck_inputs, cov_ema_decay);
}

// =============================================================================
// 6. GpuEkSpringOptimizer<T> (Full VRAM-Resident Whitened Predictive-Residual EK-SPRING v2)
// =============================================================================

template <typename T>
GpuEkSpringOptimizer<T>::GpuEkSpringOptimizer(ferminet::opt::EkSpringConfig cfg,
                                              const std::vector<ParamBlockMeta>& blocks,
                                              std::size_t num_params,
                                              CudaContext* init_ctx,
                                              const T* d_init_params)
    : cfg_(cfg),
      blocks_(blocks),
      num_params_(num_params),
      curv_([&]() {
        ferminet::opt::KfacConfig kc;
        kc.damping = cfg.damping.damping;
        kc.l2_reg = cfg.l2_reg;
        kc.cov_ema_decay = cfg.cov_ema_decay;
        kc.cov_update_every = cfg.cov_update_every;
        kc.invert_every = cfg.eig_update_every;
        kc.center_diag = cfg.center_diag;
        return kc;
      }(), blocks, num_params, init_ctx) {
  if (init_ctx != nullptr) {
    init(*init_ctx, num_params, d_init_params);
  }
}

template <typename T>
GpuEkSpringOptimizer<T>::GpuEkSpringOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                                              const std::vector<ParamBlockMeta>& blocks,
                                              std::size_t num_params,
                                              CudaContext* init_ctx,
                                              const T* d_init_params)
    : GpuEkSpringOptimizer([&]() {
        ferminet::opt::FermiNetConfig synced = full_cfg;
        synced.sync_subconfigs();
        return synced.optim.resolved_ekspring_config();
      }(), blocks, num_params, init_ctx, d_init_params) {}

template <typename T>
void GpuEkSpringOptimizer<T>::init(CudaContext& ctx, std::size_t num_params, const T* d_init_params) {
  ctx.bind_device();
  num_params_ = num_params;
  step_ = 0;
  ekfac_step_ = 0;
  adaptive_var_ = ferminet::opt::AdaptiveVarState{};
  r2_state_ = ferminet::opt::Round2AdaptiveState{};
  flush_history();
  hist_cap_slots_ = 0;
  hist_slot_r_ = 0;
  flush_ring();
  d_ring_m_diag_ref_.resize(0);
  ring_r_ = 0;
  ring_P_ = 0;
  ring_ld_ = 0;
  ring_packed_ = false;
  eff_ring_slots_ = std::max<std::size_t>(cfg_.ring_slots, 1);
  curv_.init(ctx, blocks_, num_params_);
  curv_.set_centered_marginal_mode(ctx, cfg_.centered_marginal_kfac);
  d_velocity_.resize(num_params_, true, ctx.stream());
  d_kfac_diag_.resize(num_params_, true, ctx.stream());
  d_ekfac_diag_ema_.resize(num_params_, true, ctx.stream());
  d_ekfac_ema_backup_.resize(num_params_, true, ctx.stream());
  const std::vector<double> h_wd = ferminet::opt::build_weight_decay_mask(blocks_, num_params_);
  std::vector<T> h_wd_t(num_params_);
  for (std::size_t j = 0; j < num_params_; ++j) h_wd_t[j] = static_cast<T>(h_wd[j]);
  d_wd_mask_.upload(h_wd_t.data(), num_params_, ctx.stream());
  const bool need_diag_mask = cfg_.diag_raw_ekfac;
  const bool need_damp_mult =
      (cfg_.envelope_pi_damping_mult != 1.0 || cfg_.envelope_sigma_damping_mult != 1.0 ||
       cfg_.det_weights_damping_mult != 1.0 || cfg_.lowrank_v_damping_mult != 1.0);
  const bool need_det_wd = (cfg_.det_weights_wd > 0.0);
  det_weight_spans_.clear();
  if ((need_diag_mask || need_damp_mult || need_det_wd) && num_params_ > 0) {
    std::vector<std::uint8_t> h_diag_mask;
    std::vector<double> h_damp_mult;
    ferminet::opt::build_ekspring_diag_masks(
        blocks_, num_params_, cfg_.envelope_pi_damping_mult, cfg_.envelope_sigma_damping_mult,
        h_diag_mask, h_damp_mult, cfg_.det_weights_damping_mult,
        need_det_wd ? &det_weight_spans_ : nullptr, cfg_.lowrank_v_damping_mult);
    if (need_diag_mask) {
      d_diag_mask_.upload(h_diag_mask.data(), num_params_, ctx.stream());
    } else {
      d_diag_mask_.resize(0);
    }
    if (need_damp_mult) {
      d_damp_mult_.upload(h_damp_mult.data(), num_params_, ctx.stream());
    } else {
      d_damp_mult_.resize(0);
    }
  } else {
    d_diag_mask_.resize(0);
    d_damp_mult_.resize(0);
  }
  if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor &&
      d_init_params != nullptr && num_params_ > 0) {
    d_anchor_params_.resize(num_params_, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_anchor_params_.data(), d_init_params,
                                        num_params_ * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  } else {
    d_anchor_params_.resize(0);
  }
  d_scalars_.resize(16, false, ctx.stream());
  d_info_.resize(4, false, ctx.stream());
  prog_adam_step_ = 0;
  nat_fs_ratio_ema_ = -1.0;
  last_prog_w_ = 0.0;
  prime_mu_ = -1.0;
  last_ms_lambda_ = 0.0;
  if (d_prog_adam_mu_.size() > 0) d_prog_adam_mu_.resize(0);
  if (d_prog_adam_nu_.size() > 0) d_prog_adam_nu_.resize(0);
  initialized_ = true;
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuEkSpringOptimizer<T>::step_from_subsample(
    CudaContext& ctx,
    T* d_params_inout,
    const T* d_grad_all,
    ConstDeviceMatrixView<T> d_O_sub_r_x_p,
    const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
    std::size_t full_batch_walkers,
    double loss_re,
    double clipped_variance,
    bool skip_eigen_refresh,
    ConstDeviceMatrixView<T> d_O_oos_r_x_p,
    std::size_t oos_eval_walkers,
    const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn,
    const GpuLogPsiAtParamsFn<T>& sub_log_psi_fn) {
  return step_from_subsample(ctx, d_params_inout, d_grad_all, d_O_sub_r_x_p, kfac_inputs,
                             full_batch_walkers, loss_re, clipped_variance, skip_eigen_refresh,
                             d_O_oos_r_x_p, oos_eval_walkers, oos_log_psi_fn, sub_log_psi_fn,
                             EkSpringStepHooks<T>{});
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuEkSpringOptimizer<T>::step_from_subsample(
    CudaContext& ctx,
    T* d_params_inout,
    const T* d_grad_all,
    ConstDeviceMatrixView<T> d_O_sub_r_x_p,
    const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
    std::size_t full_batch_walkers,
    double loss_re,
    double clipped_variance,
    bool skip_eigen_refresh,
    ConstDeviceMatrixView<T> d_O_oos_r_x_p,
    std::size_t oos_eval_walkers,
    const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn,
    const GpuLogPsiAtParamsFn<T>& sub_log_psi_fn,
    DeviceMatrixView<T> reusable_subsample_scores) {
  EkSpringStepHooks<T> hooks;
  hooks.reusable_subsample_scores = reusable_subsample_scores;
  return step_from_subsample(ctx, d_params_inout, d_grad_all, d_O_sub_r_x_p, kfac_inputs,
                             full_batch_walkers, loss_re, clipped_variance, skip_eigen_refresh,
                             d_O_oos_r_x_p, oos_eval_walkers, oos_log_psi_fn, sub_log_psi_fn,
                             hooks);
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuEkSpringOptimizer<T>::step_from_subsample(
    CudaContext& ctx,
    T* d_params_inout,
    const T* d_grad_all,
    ConstDeviceMatrixView<T> d_O_sub_r_x_p,
    const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
    std::size_t full_batch_walkers,
    double loss_re,
    double clipped_variance,
    bool skip_eigen_refresh,
    ConstDeviceMatrixView<T> d_O_oos_r_x_p,
    std::size_t oos_eval_walkers,
    const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn,
    const GpuLogPsiAtParamsFn<T>& sub_log_psi_fn,
    const EkSpringStepHooks<T>& hooks) {
  ctx.bind_device();
  const std::size_t P = d_O_sub_r_x_p.cols();
  const std::size_t r = d_O_sub_r_x_p.rows();
  if (!initialized_ || d_velocity_.size() != P) {
    init(ctx, P, d_params_inout);
  }
  if (d_scalars_.size() < 16) d_scalars_.resize(16, false, ctx.stream());
  if (d_info_.size() < 4) d_info_.resize(4, false, ctx.stream());
  if (d_ekfac_ema_backup_.size() != P) d_ekfac_ema_backup_.resize(P, false, ctx.stream());

  // Zero-copy ping-pong EMA rollback: `d_ekfac_diag_ema_` stays untouched until final commit,
  // while the new EMA is written directly into `d_ekfac_ema_backup_` and swapped on success!
  const std::int64_t ekfac_step_backup = ekfac_step_;
  const ferminet::opt::AdaptiveVarState adaptive_var_backup = adaptive_var_;
  const ferminet::opt::Round2AdaptiveState r2_state_backup = r2_state_;
  const double prime_mu_backup = prime_mu_;
  const double last_ms_lambda_backup = last_ms_lambda_;

  const std::int64_t t = step_;
  ferminet::opt::Round2OptConfig r2_eff = cfg_.round2;
  ferminet::opt::RobustOptConfig rob_eff = cfg_.robust;
  if (lc_ov_.active) {
    r2_eff.history_len = lc_ov_.use_history ? lc_ov_.history_len : 0;
    r2_eff.history_gamma = lc_ov_.history_gamma;
    r2_eff.history_sigma_fs = lc_ov_.history_sigma_fs;
    r2_eff.gauge_weight = lc_ov_.use_history ? lc_ov_.gauge_weight : 0.0;
    r2_eff.two_way_damping = lc_ov_.use_two_way_damping;
    r2_eff.damping_min = lc_ov_.damping_min;
    r2_eff.damping_max = lc_ov_.damping_max;
    r2_eff.snr_trust_region = lc_ov_.use_snr_tr;
    r2_eff.nc_min = lc_ov_.nc_min;
    r2_eff.nc_max = lc_ov_.nc_max;
    r2_eff.snr_polish_frac = 0.0;
    rob_eff.ps_clip = lc_ov_.use_ps_clip;
    rob_eff.ps_clip_c_o = lc_ov_.ps_clip_c_o;
    rob_eff.ps_clip_c_e = lc_ov_.ps_clip_c_e;
  }

  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, rob_eff.total_iterations, rob_eff);
  const double alpha_raw = lc_ov_.active ? lc_ov_.alpha_eff : cfg_.alpha.eval(t);
  const double alpha_t = std::clamp(alpha_raw, 1.0e-7, 1.0 - 1.0e-6);
  const double one_m_alpha = 1.0 - alpha_t;
  const double rho_t = one_m_alpha / alpha_t;
  double mu_t = (t == 0) ? 0.0 : cfg_.momentum.eval(t);
  const bool bypass_ratchet =
      r2_eff.two_way_damping &&
      (cfg_.damping.mode == ferminet::opt::DampingMode::Adaptive);
  double lam_sched = 0.0;
  double lr_coscale = 1.0;
  const std::size_t B_eff = (full_batch_walkers > 0) ? full_batch_walkers : r;
  if (!bypass_ratchet && cfg_.damping.mode == ferminet::opt::DampingMode::Adaptive) {
    const auto dres = ferminet::opt::compute_coscaled_adaptive_damping(
        cfg_.damping, t, clipped_variance, B_eff, cfg_.damping_noise_floor_scale,
        cfg_.lr_damping_coscale, &adaptive_var_);
    lam_sched = dres.lam;
    lr_coscale = dres.lr_coscale;
  } else {
    lam_sched = ferminet::opt::compute_damping(
        cfg_.damping, t, 0.0, clipped_variance, bypass_ratchet ? nullptr : &adaptive_var_);
    lr_coscale =
        ferminet::opt::compute_lr_damping_coscale(cfg_.damping, t, cfg_.lr_damping_coscale);
  }
  double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult * lr_coscale;
  if (lc_ov_.active) {
    eff_lr *= lc_ov_.lr_mult;
  }
  const double lam_t =
      (damping_override_ > 0.0)
          ? damping_override_
          : (r2_eff.two_way_damping
                 ? round2_detail::eval_two_way_damping_host(
                       lam_sched, clipped_variance, r2_eff, r2_state_,
                       lc_ov_.active && lc_ov_.hold_rprog_unity)
                 : lam_sched);
  const double id_w = std::max(lam_t + cfg_.l2_reg, 1.0e-30);

  // Trap A: Lazy Kronecker covariance & eigenbasis refresh (+ cold-start warmup & `CK-EKFAC`).
  const bool use_ck = cfg_.centered_marginal_kfac;
  const bool eig_missing = !curv_.eigenbases_ready();
  if (use_ck) {
    if (r > 0 && P > 0 && (eig_missing || cfg_.should_update_cov(t))) {
      curv_.update_ema_from_centered_scores(ctx, d_O_sub_r_x_p, cfg_.cov_ema_decay);
    }
  } else if (!kfac_inputs.empty() && full_batch_walkers > 0 && (eig_missing || cfg_.should_update_cov(t))) {
    curv_.update_ema(ctx, kfac_inputs, cfg_.cov_ema_decay);
  }
  bool eig_refreshed = false;
  if ((!skip_eigen_refresh || eig_missing) && (eig_missing || cfg_.should_update_eig(t))) {
    curv_.update_eigenbases(ctx);
    curv_.extract_kfac_diag(ctx, d_kfac_diag_.data());
    eig_refreshed = true;
  }
  if (eig_refreshed) {
    flush_history();
  }

  DeviceArenaScope scope(ctx.arena());
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int r_blk = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);

  // Round-2 #R1 History-QGT + Rank-1 Mean-Score Gauge Lock setup:
  const bool use_r2_hist = (r2_eff.history_len > 0) && (r > 0) && (P > 0);
  const bool use_r2_gauge = (r2_eff.gauge_weight > 0.0) && (r > 0) && (P > 0);
  const bool use_r2_aug = use_r2_hist || use_r2_gauge;
  const std::size_t hist_keep_prev =
      (r2_eff.history_len > 1) ? static_cast<std::size_t>(r2_eff.history_len - 1) : 0;
  const std::size_t hist_ring_cap = (hist_keep_prev > 0) ? (hist_keep_prev + 1) : 0;
  if (use_r2_hist && hist_ring_cap > 0) {
    if (hist_cap_slots_ != hist_ring_cap || hist_slot_r_ != r ||
        d_hist_U_.size() != hist_ring_cap * r * P || hist_slot_fs_.size() != hist_ring_cap) {
      flush_history();
      d_hist_U_.resize(hist_ring_cap * r * P, false, ctx.stream());
      hist_cap_slots_ = hist_ring_cap;
      hist_slot_r_ = r;
      hist_slot_fs_.assign(hist_ring_cap, 0.0);
    }
  } else if (!d_hist_U_.empty()) {
    // Release multi-GiB history ring buffer immediately when #R1 history is disabled or downshifted.
    d_hist_U_ = DeviceBuffer<T>{};
    hist_cap_slots_ = 0;
    hist_slot_r_ = 0;
    hist_head_ = 0;
    hist_count_ = 0;
    hist_slot_fs_.clear();
  }
  const std::size_t n_prev_hist =
      (use_r2_hist && hist_ring_cap > 0) ? std::min(hist_count_, hist_keep_prev) : 0;
  const std::size_t H_cur = use_r2_aug ? (1 + n_prev_hist) : 1;
  const std::size_t R_eff = H_cur * r;
  const std::size_t R_tot = R_eff + (use_r2_gauge ? 1 : 0);
  const unsigned int rtot_blk =
      static_cast<unsigned int>((R_tot + kBlockThreads - 1) / kBlockThreads);

  const DeviceMatrixView<T> reusable_subsample_scores = hooks.reusable_subsample_scores;
  const bool reuse_scores = !use_r2_aug && !reusable_subsample_scores.empty() &&
      d_O_oos_r_x_p.empty() &&
      reusable_subsample_scores.data() == d_O_sub_r_x_p.data() &&
      reusable_subsample_scores.rows() == r && reusable_subsample_scores.cols() == P &&
      reusable_subsample_scores.ld() == P && d_O_sub_r_x_p.ld() == P;

  const bool use_packed_slab_path =
      (!use_r2_aug && !reuse_scores && curv_.blocks_disjoint_ && P > 0 && r > 0);
  const bool has_sub_cb = static_cast<bool>(sub_log_psi_fn) || static_cast<bool>(hooks.sub_multi_fn);
  const bool has_vjp_geo_cb =
      cfg_.geodesic_full_batch_vjp && (hooks.geo_vjp_walkers > 0) &&
      static_cast<bool>(hooks.geo_vjp_multi_fn) && static_cast<bool>(hooks.geo_vjp_grad_fn);
  const bool has_oos_cb = static_cast<bool>(oos_log_psi_fn) || static_cast<bool>(hooks.oos_multi_fn);
  const bool need_snr_cos = (t > 0 && r2_eff.snr_trust_region);
  const bool use_ms_sr = cfg_.robust.ms_sr && R_tot > 0;
  const bool use_prime = cfg_.robust.prime_momentum && R_tot > 0;
  const bool ring_compatible =
      (!use_r2_aug && !rob_eff.ps_clip && !use_ms_sr && !use_prime && !need_snr_cos &&
       !cfg_.robust.fs_sgld && r > 0 && P > 0);
  const std::size_t prev_eff_ring_slots = eff_ring_slots_;
  if (cfg_.ring_slots > 1 && ring_compatible &&
      (ring_r_ != r || ring_P_ != P || eff_ring_slots_ > cfg_.ring_slots ||
       eff_ring_slots_ <= 1)) {
    const std::size_t free_vram =
        (cfg_.ring_vram_budget_gib > 0.0) ? ctx.free_and_total_vram().first : 0;
    eff_ring_slots_ = ferminet::opt::compute_capped_ring_slots(
        cfg_.ring_slots, r, P, sizeof(RingElemT), cfg_.ring_vram_budget_gib, free_vram);
    if (eff_ring_slots_ != prev_eff_ring_slots) {
      flush_ring();
    }
  } else if (cfg_.ring_slots <= 1 || !ring_compatible) {
    if (eff_ring_slots_ > 1 || ring_len_ > 0 || ring_m_diag_ref_valid_) {
      flush_ring();
    }
    eff_ring_slots_ = 1;
  }
  const bool use_ring = (eff_ring_slots_ > 1 && ring_compatible);
  const std::size_t ring_ld_req = std::is_same_v<T, float> ? (((P + 7u) / 8u) * 8u) : P;
  if (use_ring) {
    const bool use_geo_ring = (cfg_.ring_geodesic_sigma_fs > 0.0);
    const double id_log_thresh = use_geo_ring ? 0.50 : 0.25;
    const bool flush_now =
        eig_refreshed ||
        (t < std::max(cfg_.cov_warmup_steps, 0)) ||
        (ring_r_ != r) || (ring_P_ != P) || (ring_ld_ != ring_ld_req) ||
        (ring_packed_ != use_packed_slab_path) ||
        (ring_len_ > 0 && ring_last_id_w_ > 0.0 &&
         std::abs(std::log(id_w / ring_last_id_w_)) > id_log_thresh) ||
        (!use_geo_ring && ring_len_ > 0 && cfg_.ring_reset_fs_norm > 0.0 &&
         last_step_fs_norm_ > cfg_.ring_reset_fs_norm);
    if (flush_now) flush_ring();
  }
  const bool need_uprev =
      (t > 0 && (mu_t != 0.0 || cfg_.use_geodesic || rob_eff.prime_momentum ||
                 r2_eff.snr_trust_region));
  const std::int64_t min_geo_step =
      cfg_.geodesic_self_curvature ? std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 0)
                                   : std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 1);
  const bool need_geo_norms =
      cfg_.use_geodesic && (has_sub_cb || has_vjp_geo_cb) && (t >= min_geo_step);
  const bool want_oos_guard_eval =
      cfg_.geodesic_oos_guard && has_oos_cb &&
      (need_geo_norms || cfg_.adaptive_fs_tr) &&
      (oos_eval_walkers > 0 || d_O_oos_r_x_p.rows() > 0);
  const bool want_oos_eval = cfg_.use_oos_trust_region || want_oos_guard_eval;
  const bool use_explicit_oos =
      want_oos_eval && (d_O_oos_r_x_p.rows() > 0) && (d_O_oos_r_x_p.cols() == P);

  const double beta_ek = cfg_.ekfac_ema_decay;
  const double bias_ek =
      (beta_ek > 0.0)
          ? std::max(1.0 - std::pow(beta_ek, static_cast<double>(ekfac_step_ + 1)), 1.0e-12)
          : 1.0;
  const double inv_bias_ek = 1.0 / bias_ek;
  ++ekfac_step_;

  const int ekfac_mode_int =
      (cfg_.ekfac_mode == ferminet::opt::EkfacMode::Raw)
          ? 0
          : ((cfg_.ekfac_mode == ferminet::opt::EkfacMode::FloorKfac)
                 ? 1
                 : ((cfg_.ekfac_mode == ferminet::opt::EkfacMode::CenteredShrink) ? 3 : 2));
  const double shrink_tau = std::clamp(cfg_.centered_shrink_tau, 0.0, 1.0);
  const bool use_centered_pi =
      !use_ck && cfg_.use_ekfac && (cfg_.ekfac_mode == ferminet::opt::EkfacMode::CenteredShrink);

  T* d_A_r = reuse_scores ? reusable_subsample_scores.data()
                          : ctx.arena().alloc<T>(std::max<std::size_t>(R_tot * P, 1));
  T* d_G_w = use_ring ? nullptr : ctx.arena().alloc<T>(std::max<std::size_t>(R_tot * R_tot, 1));
  double* d_ar_g_f64 =
      ctx.arena().alloc_zero<double>(std::max<std::size_t>(R_tot, 1), ctx.stream());
  double* d_ar_uprev_f64 =
      ctx.arena().alloc_zero<double>(std::max<std::size_t>(R_tot, 1), ctx.stream());

  T* d_m_inv_sqrt = ctx.arena().alloc<T>(P);
  double* d_m_diag_cur = use_ring ? ctx.arena().alloc<double>(P) : nullptr;
  T* d_g_tilde = ctx.arena().alloc<T>(P);
  T* d_u_prev = ctx.arena().alloc<T>(P);

  double r2_sqrt_beta0 = 1.0;
  double ps_clip_ess_ratio = 1.0;
  bool ps_clip_reweighted = false;
  bool r2_cur_ps_clipped = false;
  double* d_ps_q = nullptr;
  double* d_ps_u = nullptr;
  std::vector<double> h_ps_p_tilde;
  std::vector<double> h_ps_u;

  std::vector<EkSlabDesc> host_slabs;
  EkSlabDesc* d_slabs = nullptr;
  std::uint32_t total_slab_tiles = 0;

  if (use_packed_slab_path) {
    // -------------------------------------------------------------------------
    // PATH 2A: L2-Resident Block-Packed AMG Slab Pipeline
    //   - Eliminates `col_mean` DRAM pass, `center_scale` DRAM pass, `unpack_dense` pass,
    //     global `d_ekfac_hat`/`d_diag_eig`/`d_m_cross` passes, and BOTH `[r, P]` GEMVs!
    //   - Computes `Q_A^T * V * Q_G` as 2 single dense GEMMs (or batched GEMMs for QMC atoms),
    //     whitens directly into L2-resident `[r, K_s]` slabs, and accumulates `G_w` upper triangle!
    // -------------------------------------------------------------------------
    using KronDesc = typename GpuKfacOptimizer<T>::KronSubDesc;
    using DiagDesc = typename GpuKfacOptimizer<T>::DiagBlockDesc;

    if (cfg_.use_pi_damping) {
      curv_.update_kron_pi_coeffs(ctx, id_w);
    }

    T* d_g_eig_packed = ctx.arena().alloc<T>(P);
    T* d_v_eig_packed = (t > 0) ? ctx.arena().alloc<T>(P) : nullptr;
    curv_.project_2vecs_to_packed_eigenbasis(ctx, d_grad_all, (t > 0) ? d_velocity_.data() : nullptr,
                                             d_g_eig_packed, d_v_eig_packed);

    struct KronParentBlk {
      std::size_t sub0 = 0;
      std::size_t n_sub = 0;
      std::size_t d_a = 0;
      std::size_t d_g = 0;
      std::size_t packed_off = 0;
      std::size_t tot_blk = 0;
    };
    std::vector<KronParentBlk> parent_blks;
    std::size_t max_blk_elems = 0;
    {
      const auto& hkd = curv_.host_kron_descs_;
      std::size_t si = 0;
      while (si < hkd.size()) {
        std::size_t sj = si + 1;
        while (sj < hkd.size() && hkd[sj].block_idx == hkd[si].block_idx &&
               hkd[sj].d_a == hkd[si].d_a && hkd[sj].d_g == hkd[si].d_g) {
          ++sj;
        }
        const std::size_t n_sub = sj - si;
        const std::size_t tot = n_sub * hkd[si].d_a * hkd[si].d_g;
        parent_blks.push_back(
            KronParentBlk{si, n_sub, hkd[si].d_a, hkd[si].d_g, hkd[si].packed_off, tot});
        max_blk_elems = std::max(max_blk_elems, tot);
        si = sj;
      }
    }

    // Group consecutive parent blocks into large high-occupancy slabs (~128 MiB) so `fast_gram_aat`
    // runs in only a few large Split-K / 2x-FP16 / Ozaki-II calls instead of 20+ fragmented calls!
    struct SlabRange {
      std::size_t blk_begin = 0;
      std::size_t blk_end = 0;
      std::size_t col0 = 0;
      std::size_t K = 0;
    };
    std::vector<SlabRange> kron_slabs;
    const std::size_t target_slab_cols =
        std::max<std::size_t>(65536, (128ULL << 20) / std::max<std::size_t>(r * sizeof(T), 1));
    {
      std::size_t bi = 0;
      while (bi < parent_blks.size()) {
        const std::size_t col0 = parent_blks[bi].packed_off;
        std::size_t K = parent_blks[bi].tot_blk;
        std::size_t bj = bi + 1;
        while (bj < parent_blks.size() && K < target_slab_cols &&
               K + parent_blks[bj].tot_blk <= 2 * target_slab_cols) {
          K += parent_blks[bj].tot_blk;
          ++bj;
        }
        kron_slabs.push_back(SlabRange{bi, bj, col0, K});
        bi = bj;
      }
    }

    const double inv_r = 1.0 / static_cast<double>(r);
    const double denom_r =
        static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                   : std::max<std::size_t>(r, 1));
    const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
    const bool need_tm = cfg_.use_ekfac && (ekfac_mode_int == 2);
    const bool need_kron_trace = cfg_.use_ekfac && (ekfac_mode_int == 2 || ekfac_mode_int == 3);
    bool first_slab = true;

    if (!kron_slabs.empty()) {
      DeviceArenaScope kron_scope(ctx.arena());
      T* d_V_buf = ctx.arena().alloc<T>(r * max_blk_elems);
      T* d_tmp_buf = ctx.arena().alloc<T>(r * max_blk_elems);
      double* d_ekhat_blk = ctx.arena().alloc<double>(max_blk_elems);
      const std::size_t max_blk_ctas = (max_blk_elems + kBlockThreads - 1) / kBlockThreads;
      double* d_trace_part = need_kron_trace ? ctx.arena().alloc<double>(2 * max_blk_ctas) : nullptr;
      double* d_ratio_scalar = need_kron_trace ? ctx.arena().alloc<double>(1) : nullptr;
      std::size_t max_dot_tiles = (max_blk_elems + 4 * kBlockThreads - 1) / (4 * kBlockThreads);
      for (const auto& pb : parent_blks) {
        if (pb.n_sub == 1 && pb.d_g >= 64) {
          max_dot_tiles = std::max(max_dot_tiles, pb.d_a);
        }
      }
      double* d_dot_part = ctx.arena().alloc<double>(r * max_dot_tiles * 2);

      for (const auto& sr : kron_slabs) {
        T* d_A_slab = d_A_r + r * sr.col0;
        for (std::size_t bi = sr.blk_begin; bi < sr.blk_end; ++bi) {
          const auto& pb = parent_blks[bi];
          const unsigned int blk_ctas =
              static_cast<unsigned int>((pb.tot_blk + kBlockThreads - 1) / kBlockThreads);

          // 1. Fused mean + center + scale + pack AMG `[n_sub, d_a, r, d_g]`:
          center_scale_pack_kron_amg_kernel<T, KronDesc><<<blk_ctas, kBlockThreads, 0, ctx.stream()>>>(
              d_O_sub_r_x_p, curv_.d_kron_descs_.data(), pb.sub0, pb.n_sub, pb.d_a, pb.d_g, inv_r,
              inv_sqrt_r_t, d_V_buf);

          // 2. Two huge dense GEMMs (accelerated via Ozaki-II / DMMA / 3x-FP16 TC) or batched QMC pair:
          if (pb.n_sub == 1) {
            const KronDesc& sd = curv_.host_kron_descs_[pb.sub0];
            kron_amg_gemm_pair<T>(ctx, pb.d_a, pb.d_g, r, sd.d_eig_q_a, sd.d_eig_q_g, d_V_buf,
                                  d_tmp_buf);
          } else {
            DeviceArenaScope ptr_scope(ctx.arena());
            const std::size_t ptr_bytes = ((pb.n_sub * sizeof(T*) + 15) / 16) * 16;
            std::vector<std::uint8_t> h_p_vec(4 * ptr_bytes);
            auto* h_p = h_p_vec.data();
            auto* d_p = ctx.arena().alloc<std::uint8_t>(4 * ptr_bytes);
            auto** h_qa = reinterpret_cast<T**>(h_p);
            auto** h_qg = reinterpret_cast<T**>(h_p + ptr_bytes);
            auto** h_v = reinterpret_cast<T**>(h_p + 2 * ptr_bytes);
            auto** h_t = reinterpret_cast<T**>(h_p + 3 * ptr_bytes);
            const std::size_t sub_stride = r * pb.d_a * pb.d_g;
            for (std::size_t s = 0; s < pb.n_sub; ++s) {
              const KronDesc& sd = curv_.host_kron_descs_[pb.sub0 + s];
              h_qa[s] = const_cast<T*>(sd.d_eig_q_a);
              h_qg[s] = const_cast<T*>(sd.d_eig_q_g);
              h_v[s] = d_V_buf + s * sub_stride;
              h_t[s] = d_tmp_buf + s * sub_stride;
            }
            FERMINET_CUDA_CHECK(
                cudaMemcpyAsync(d_p, h_p, 4 * ptr_bytes, cudaMemcpyHostToDevice, ctx.stream()));
            auto* const* d_qa = reinterpret_cast<const T* const*>(d_p);
            auto* const* d_qg = reinterpret_cast<const T* const*>(d_p + ptr_bytes);
            auto* const* d_v = reinterpret_cast<T* const*>(d_p + 2 * ptr_bytes);
            auto* const* d_t = reinterpret_cast<T* const*>(d_p + 3 * ptr_bytes);
            cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                                            pb.d_a, r * pb.d_g, pb.d_a, T(1), d_qa, pb.d_a, d_v,
                                            r * pb.d_g, T(0), d_t, r * pb.d_g, pb.n_sub);
            if constexpr (std::is_same_v<T, double>) {
              if (use_ozaki_fp64_imma(ctx) && pb.d_g >= 64 && pb.d_a * r * pb.d_g >= (1ULL << 15)) {
                for (std::size_t s = 0; s < pb.n_sub; ++s) {
                  const KronDesc& sd = curv_.host_kron_descs_[pb.sub0 + s];
                  ozaki_fp64_right_mul_q(ctx, pb.d_a * r, pb.d_g, d_tmp_buf + s * sub_stride,
                                         sd.d_eig_q_g, d_V_buf + s * sub_stride);
                }
              } else {
                cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                                pb.d_a * r, pb.d_g, pb.d_g, T(1), d_t, pb.d_g, d_qg,
                                                pb.d_g, T(0), d_v, pb.d_g, pb.n_sub);
              }
            } else {
              cublas_gemm_batched_rowmajor<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                              pb.d_a * r, pb.d_g, pb.d_g, T(1), d_t, pb.d_g, d_qg,
                                              pb.d_g, T(0), d_v, pb.d_g, pb.n_sub);
            }
          }

          // 3. Fused `s_batch` + ping-pong EMA + block trace (reads `d_V_buf` from L2!):
          slab_amg_sbatch_ema_trace_kernel<T, KronDesc><<<blk_ctas, kBlockThreads, 0, ctx.stream()>>>(
              d_V_buf, r, curv_.d_kron_descs_.data(), pb.sub0, pb.n_sub, pb.d_a, pb.d_g,
              d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), d_kfac_diag_.data(), beta_ek,
              inv_bias_ek, need_kron_trace, d_ekhat_blk, d_trace_part);
          if (need_kron_trace) {
            finalize_1block_trace_ratio_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_trace_part, blk_ctas, pb.tot_blk, (ekfac_mode_int == 3), d_ratio_scalar);
          }

          // 4. Fused calibration + 1D pi-damping + `(m_inv_sqrt, g_tilde, u_prev)` in packed layout:
          slab_amg_finalize_m_kernel<T, KronDesc><<<blk_ctas, kBlockThreads, 0, ctx.stream()>>>(
              curv_.d_kron_descs_.data(),
              cfg_.use_pi_damping ? curv_.d_kron_pi_coeffs_.data() : nullptr, pb.sub0, pb.n_sub,
              pb.d_a, pb.d_g, pb.packed_off, d_ekhat_blk, d_kfac_diag_.data(), d_ratio_scalar,
              ekfac_mode_int, shrink_tau, cfg_.use_ekfac, cfg_.use_pi_damping, use_centered_pi,
              id_w, (t > 0), d_g_eig_packed, d_v_eig_packed, d_m_inv_sqrt, d_g_tilde, d_u_prev,
              d_m_diag_cur);

          // 5. Fused whiten + transpose into `d_A_slab` (`[r, sr.K]`) + deterministic `(ar_g, ar_uprev)`:
          unsigned int n_tiles_x = 0;
          if (pb.n_sub == 1 && pb.d_g >= 64) {
            n_tiles_x = static_cast<unsigned int>(pb.d_a);
            const dim3 wgrid(static_cast<unsigned int>(r), n_tiles_x);
            slab_amg_whiten_row_2dot_kernel<T><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
                d_V_buf, r, pb.d_a, pb.d_g, d_m_inv_sqrt + pb.packed_off,
                d_g_tilde + pb.packed_off, d_u_prev + pb.packed_off, need_uprev, d_A_slab, sr.K,
                pb.packed_off - sr.col0, d_dot_part);
          } else {
            n_tiles_x =
                static_cast<unsigned int>((pb.tot_blk + 4 * kBlockThreads - 1) / (4 * kBlockThreads));
            const dim3 wgrid(n_tiles_x, static_cast<unsigned int>(r));
            slab_amg_whiten_transpose_2dot_kernel<T><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
                d_V_buf, r, pb.d_a, pb.d_g, pb.n_sub, d_m_inv_sqrt + pb.packed_off,
                d_g_tilde + pb.packed_off, d_u_prev + pb.packed_off, need_uprev, d_A_slab, sr.K,
                pb.packed_off - sr.col0, d_dot_part);
          }
          accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_dot_part, r, n_tiles_x, need_uprev, /*overwrite=*/false, d_ar_g_f64, d_ar_uprev_f64);
        }

        // 6. Upper-triangular blocked-GEMM Gram accumulation while `d_A_slab` is hot in L2!
        if (!use_ring) {
          fast_gram_aat<T>(ctx, d_A_slab, r, sr.K, sr.K, first_slab ? T(0) : T(1), d_G_w, r,
                           /*mirror_lower=*/false);
          first_slab = false;
        }

        const std::uint32_t nt = static_cast<std::uint32_t>((sr.K + kBlockThreads - 1) / kBlockThreads);
        host_slabs.push_back(EkSlabDesc{sr.col0, sr.K, total_slab_tiles, nt});
        total_slab_tiles += nt;
      }
    }

    // Non-Kronecker slab (Diagonal / ScaleShift / uncovered parameters):
    const std::size_t nnk = curv_.host_nonkron_indices_.size();
    if (nnk > 0) {
      DeviceArenaScope nk_scope(ctx.arena());
      T* d_A_nk = d_A_r + r * curv_.total_kron_elems_;
      double* d_ekhat_g = ctx.arena().alloc<double>(P);
      double* d_deig_g = ctx.arena().alloc<double>(P);
      double* d_mcross_g = ctx.arena().alloc<double>(P);
      const unsigned int nk_blk = static_cast<unsigned int>((nnk + kBlockThreads - 1) / kBlockThreads);

      const std::uint8_t* d_dmask = (d_diag_mask_.size() == P) ? d_diag_mask_.data() : nullptr;
      const double* d_dmult = (d_damp_mult_.size() == P) ? d_damp_mult_.data() : nullptr;
      nonkron_center_sbatch_ema_kernel<T><<<nk_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_O_sub_r_x_p, curv_.d_nonkron_indices_.data(), nnk, inv_r, inv_sqrt_r_t,
          d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), beta_ek, inv_bias_ek, d_A_nk,
          d_ekhat_g, d_deig_g, d_mcross_g, id_w, d_kfac_diag_.data(), ekfac_mode_int,
          curv_.has_centered_diag(), cfg_.use_ekfac, d_dmask, cfg_.diag_raw_ekfac);
      const bool use_diag_pi = !cfg_.diag_raw_ekfac && cfg_.use_pi_damping && !use_ck;
      if (!cfg_.diag_raw_ekfac && (need_tm || use_diag_pi) &&
          !curv_.host_diag_descs_.empty()) {
        nonkron_diag_tracematch_kernel<DiagDesc>
            <<<static_cast<unsigned int>(curv_.host_diag_descs_.size()), kBlockThreads, 0,
               ctx.stream()>>>(curv_.d_diag_descs_.data(), curv_.host_diag_descs_.size(), d_ekhat_g,
                               d_kfac_diag_.data(), need_tm, use_diag_pi, id_w, d_deig_g,
                               d_mcross_g);
      }
      nonkron_finalize_m_kernel<T><<<nk_blk, kBlockThreads, 0, ctx.stream()>>>(
          curv_.d_nonkron_indices_.data(), nnk, curv_.total_kron_elems_, d_deig_g, d_mcross_g,
          d_dmult, id_w, (t > 0), d_g_eig_packed, d_v_eig_packed, d_m_inv_sqrt, d_g_tilde, d_u_prev,
          d_m_diag_cur);

      constexpr unsigned int kSplitNk = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitNk * 2);
      const dim3 wgrid(kSplitNk, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitNk><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          DeviceMatrixView<T>(d_A_nk, r, nnk, nnk), d_m_inv_sqrt + curv_.total_kron_elems_,
          d_g_tilde + curv_.total_kron_elems_, d_u_prev + curv_.total_kron_elems_, need_uprev,
          d_dot_part);
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitNk, need_uprev, /*overwrite=*/false, d_ar_g_f64, d_ar_uprev_f64);

      if (!use_ring) {
        fast_gram_aat<T>(ctx, d_A_nk, r, nnk, nnk, first_slab ? T(0) : T(1), d_G_w, r,
                         /*mirror_lower=*/false);
        first_slab = false;
      }

      const std::uint32_t nt = static_cast<std::uint32_t>((nnk + kBlockThreads - 1) / kBlockThreads);
      host_slabs.push_back(EkSlabDesc{curv_.total_kron_elems_, nnk, total_slab_tiles, nt});
      total_slab_tiles += nt;
    }

    if (!host_slabs.empty()) {
      const std::size_t sb_bytes = host_slabs.size() * sizeof(EkSlabDesc);
      d_slabs = ctx.arena().alloc<EkSlabDesc>(host_slabs.size());
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_slabs, host_slabs.data(), sb_bytes, cudaMemcpyHostToDevice, ctx.stream()));
    }
  } else if (use_r2_aug) {
    // -------------------------------------------------------------------------
    // PATH 2B-R2: Sliding-Window History-QGT + Optional Rank-1 Mean-Score Gauge Lock
    //   Stores unwhitened centered Kronecker-eigenbasis `U^(t) = O_bar_r^(t) P_eig` in
    //   persistent VRAM ring buffer `d_hist_U_` (zero reprojection on 24/25 steps, 100%
    //   invariant to `syevd` eigenvector sign flips via flush on `eig_refreshed`).
    // -------------------------------------------------------------------------
    T* d_U_cur = (use_r2_hist && hist_ring_cap > 0) ? (d_hist_U_.data() + hist_head_ * r * P) : d_A_r;
    DeviceMatrixView<T> U_cur_v(d_U_cur, r, P, P);
    T* d_mu_eig = use_r2_gauge ? ctx.arena().alloc<T>(P) : nullptr;
    {
      DeviceArenaScope prep_scope(ctx.arena());
      T* d_mu = ctx.arena().alloc<T>(P);
      subsample_col_mean_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_O_sub_r_x_p, d_mu);
      const double denom_r =
          static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                     : std::max<std::size_t>(r, 1));
      const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
      const dim3 grid(p_blk, static_cast<unsigned int>(r));
      subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, U_cur_v);
      if (use_r2_gauge) {
        curv_.project_to_eigenbasis(ctx, d_mu, d_mu_eig);
      }
    }

    curv_.project_batch_to_eigenbasis(ctx, U_cur_v, U_cur_v);

    {
      DeviceArenaScope cal_scope(ctx.arena());
      double* d_ekfac_hat = ctx.arena().alloc<double>(P);
      double* d_diag_eig = ctx.arena().alloc<double>(P);
      double* d_m_cross = cfg_.use_pi_damping ? ctx.arena().alloc<double>(P) : nullptr;
      T* d_g_eig = ctx.arena().alloc<T>(P);
      T* d_v_eig = (t > 0) ? ctx.arena().alloc<T>(P) : nullptr;

      ekfac_sbatch_and_ema_pingpong_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          U_cur_v, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), d_ekfac_hat, beta_ek,
          inv_bias_ek);

      if (cfg_.use_ekfac) {
        curv_.calibrate_ekfac_diag(ctx, d_ekfac_hat, d_kfac_diag_.data(), cfg_.ekfac_mode,
                                   d_diag_eig, shrink_tau);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_eig, d_kfac_diag_.data(), P * sizeof(double),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      if (cfg_.use_pi_damping) {
        curv_.compute_pi_damping_cross(ctx, d_kfac_diag_.data(), id_w, d_m_cross, use_centered_pi);
      }
      curv_.project_2vecs_to_eigenbasis(ctx, d_grad_all, (t > 0) ? d_velocity_.data() : nullptr,
                                        d_g_eig, d_v_eig);
      const std::uint8_t* d_dmask = (d_diag_mask_.size() == P) ? d_diag_mask_.data() : nullptr;
      const double* d_dmult = (d_damp_mult_.size() == P) ? d_damp_mult_.data() : nullptr;
      ekspring_compute_m_and_proj_vecs_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_diag_eig, d_ekfac_hat, d_m_cross, d_dmask, d_dmult, d_g_eig, d_v_eig, id_w,
          cfg_.use_pi_damping, cfg_.diag_raw_ekfac, cfg_.use_ekfac, (t > 0), P, d_m_inv_sqrt,
          d_g_tilde, d_u_prev);
    }

    // Optional PS-Clip Huber-IRLS weighting applied directly to `U_cur` & `d_mu_eig` BEFORE
    // committing into the history ring buffer and assembling `A_tot` (prevents outlier pollution!):
    if (rob_eff.ps_clip) {
      std::vector<double> h_gdiag(r, 0.0);
      std::vector<T> h_sub_el_t;
      {
        DeviceArenaScope ps_norm_scope(ctx.arena());
        double* d_row_nsq = ctx.arena().alloc<double>(r);
        round2_detail::r2_row_whitened_norms_f64_kernel<T>
            <<<static_cast<unsigned int>(r), kBlockThreads, 0, ctx.stream()>>>(
                d_U_cur, d_m_inv_sqrt, r, P, d_row_nsq);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_row_nsq, r * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        if (hooks.d_sub_local_energy != nullptr) {
          h_sub_el_t.resize(r);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sub_el_t.data(), hooks.d_sub_local_energy,
                                              r * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
        }
        ctx.synchronize();
      }
      std::vector<double> h_s(r, 0.0), h_sub_el;
      for (std::size_t m = 0; m < r; ++m) {
        h_s[m] = (h_gdiag[m] > 0.0) ? std::sqrt(static_cast<double>(r) * h_gdiag[m]) : 0.0;
      }
      if (!h_sub_el_t.empty()) {
        h_sub_el.resize(r);
        for (std::size_t m = 0; m < r; ++m) h_sub_el[m] = static_cast<double>(h_sub_el_t[m]);
      }
      const auto ps = robust_detail::compute_ps_clip_weights_host(
          nullptr, h_s.data(), h_sub_el.empty() ? nullptr : h_sub_el.data(), r,
          rob_eff.ps_clip_c_o, rob_eff.ps_clip_c_e, rob_eff.ps_clip_ess_min);
      ps_clip_ess_ratio = ps.ess_ratio;
      if (ps.any_downweighted) {
        r2_cur_ps_clipped = true;
        h_ps_p_tilde = ps.p_tilde;
        h_ps_u = ps.u;
        d_ps_q = ctx.arena().alloc<double>(r);
        d_ps_u = ctx.arena().alloc<double>(r);
        double* d_ps_wshift = ctx.arena().alloc<double>(r);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), r * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), r * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), r * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        round2_detail::r2_apply_ps_clip_to_U_and_mu_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_U_cur, d_mu_eig, d_ps_q, d_ps_u,
                                                        d_ps_wshift, r, P);
        // Recompute `d_ekfac_ema_backup_` cleanly from outlier-weighted `U_cur`:
        DeviceArenaScope ema_scope(ctx.arena());
        double* d_ek_tmp = ctx.arena().alloc<double>(P);
        ekfac_sbatch_and_ema_pingpong_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            U_cur_v, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), d_ek_tmp, beta_ek,
            inv_bias_ek);
      }
    }

    // Geodesic-decayed normalized history weights (sum == 1.0 -> preserves exact `rho_t` trace!):
    std::vector<double> cum_fs_ages(H_cur, 0.0);
    std::vector<std::size_t> prev_slot_ids(n_prev_hist, 0);
    for (std::size_t m = 0; m < n_prev_hist; ++m) {
      const std::size_t sidx = (hist_head_ + hist_ring_cap - 1 - m) % hist_ring_cap;
      prev_slot_ids[m] = sidx;
      cum_fs_ages[m + 1] = hist_slot_fs_[sidx];
    }
    const std::vector<double> r2_betas = round2_detail::compute_history_geodesic_weights_host(
        H_cur, cum_fs_ages.data(), r2_eff.history_gamma, r2_eff.history_sigma_fs);
    r2_sqrt_beta0 = std::sqrt(std::max(r2_betas[0], 1.0e-12));

    // Assemble whitened `d_A_r [R_tot, P]` from current + history slots + optional gauge lock row:
    const dim3 cgrid(p_blk, static_cast<unsigned int>(r));
    for (std::size_t k = 0; k < H_cur; ++k) {
      const T* d_U_slot = (k == 0) ? d_U_cur : (d_hist_U_.data() + prev_slot_ids[k - 1] * r * P);
      const double sb = std::sqrt(std::max(r2_betas[k], 0.0));
      round2_detail::r2_copy_scale_whiten_rows_kernel<T><<<cgrid, kBlockThreads, 0, ctx.stream()>>>(
          d_U_slot, d_m_inv_sqrt, sb, r, P, d_A_r + k * r * P);
    }
    if (use_r2_gauge) {
      const double gauge_scale = std::sqrt(std::max(r2_eff.gauge_weight / alpha_t, 0.0));
      round2_detail::r2_write_gauge_row_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_mu_eig, d_m_inv_sqrt, gauge_scale, P, d_A_r + R_eff * P);
    }

    // Deterministic 2-stage `(A_tot * g_tilde, A_tot * u_prev)` dot products (`R_tot` rows):
    {
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(R_tot * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(R_tot));
      round2_detail::r2_mat_2dot_partials_kernel<T, kSplitK>
          <<<wgrid, kBlockThreads, 0, ctx.stream()>>>(ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P),
                                                      d_g_tilde, d_u_prev, need_uprev, d_dot_part);
      accumulate_row_dot_partials_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, R_tot, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
    }

    fast_gram_aat<T>(ctx, d_A_r, R_tot, P, P, T(0), d_G_w, R_tot, /*mirror_lower=*/false);
  } else {
    // -------------------------------------------------------------------------
    // PATH 2B: Zero-Extra-`[r, P]`-VRAM In-Place / Overlapping-Block Pipeline
    // -------------------------------------------------------------------------
    DeviceMatrixView<T> A_r_v(d_A_r, r, P, P);
    {
      DeviceArenaScope prep_scope(ctx.arena());
      T* d_mu = ctx.arena().alloc<T>(P);
      subsample_col_mean_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_O_sub_r_x_p, d_mu);
      const double denom_r =
          static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                     : std::max<std::size_t>(r, 1));
      const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
      const dim3 grid(p_blk, static_cast<unsigned int>(r));
      subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, A_r_v);
    }

    curv_.project_batch_to_eigenbasis(ctx, A_r_v, A_r_v);

    {
      DeviceArenaScope cal_scope(ctx.arena());
      double* d_ekfac_hat = ctx.arena().alloc<double>(P);
      double* d_diag_eig = ctx.arena().alloc<double>(P);
      double* d_m_cross = cfg_.use_pi_damping ? ctx.arena().alloc<double>(P) : nullptr;
      T* d_g_eig = ctx.arena().alloc<T>(P);
      T* d_v_eig = (t > 0) ? ctx.arena().alloc<T>(P) : nullptr;

      ekfac_sbatch_and_ema_pingpong_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          A_r_v, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), d_ekfac_hat, beta_ek,
          inv_bias_ek);

      if (cfg_.use_ekfac) {
        curv_.calibrate_ekfac_diag(ctx, d_ekfac_hat, d_kfac_diag_.data(), cfg_.ekfac_mode,
                                   d_diag_eig, shrink_tau);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_eig, d_kfac_diag_.data(), P * sizeof(double),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      if (cfg_.use_pi_damping) {
        curv_.compute_pi_damping_cross(ctx, d_kfac_diag_.data(), id_w, d_m_cross, use_centered_pi);
      }
      curv_.project_2vecs_to_eigenbasis(ctx, d_grad_all, (t > 0) ? d_velocity_.data() : nullptr,
                                        d_g_eig, d_v_eig);
      const std::uint8_t* d_dmask = (d_diag_mask_.size() == P) ? d_diag_mask_.data() : nullptr;
      const double* d_dmult = (d_damp_mult_.size() == P) ? d_damp_mult_.data() : nullptr;
      ekspring_compute_m_and_proj_vecs_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_diag_eig, d_ekfac_hat, d_m_cross, d_dmask, d_dmult, d_g_eig, d_v_eig, id_w,
          cfg_.use_pi_damping, cfg_.diag_raw_ekfac, cfg_.use_ekfac, (t > 0), P, d_m_inv_sqrt,
          d_g_tilde, d_u_prev, d_m_diag_cur);
    }

    // Fused native-`T` in-place whitening + deterministic 2-stage `(ar_g, ar_uprev)` dot products:
    {
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitK><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          A_r_v, d_m_inv_sqrt, d_g_tilde, d_u_prev, need_uprev, d_dot_part);
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
    }

    // Recursive upper-triangular blocked-GEMM Gram (`fast_gram_aat`, 10x-20x faster than Dsyrk!):
    if (!use_ring) {
      fast_gram_aat<T>(ctx, d_A_r, r, P, P, T(0), d_G_w, r, /*mirror_lower=*/false);
    }
  }

  // ---------------------------------------------------------------------------
  // Zero-`cudaMalloc` FP64 `[R_act, R_act]` SPD Solve + Optional Geodesic Ring & #1/#3 Hooks
  // ---------------------------------------------------------------------------
  std::size_t ring_L = 1;
  std::size_t ring_s_cur = 0;
  std::size_t R_act = R_tot;
  double ring_sw_cur = 1.0;
  double* d_ring_sw = nullptr;
  double* d_ring_ar_g = nullptr;
  double* d_ring_ar_uprev = nullptr;

  if (use_ring) {
    // Auto-flush ring if metric diagonal `m_diag` has drifted past `rms_log_drift > 0.35`:
    constexpr double kRingMDiagLogDriftThresh = 0.35;
    if (ring_len_ > 0) {
      if (ring_m_diag_ref_valid_ && d_ring_m_diag_ref_.size() == P) {
        DeviceArenaScope drift_scope(ctx.arena());
        const unsigned int nb_d = calc_reduce_blocks(P);
        double* d_drift_part = ctx.arena().alloc<double>(nb_d);
        ring_m_diag_log_drift_partials_kernel<<<nb_d, kBlockThreads, 0, ctx.stream()>>>(
            d_m_diag_cur, d_ring_m_diag_ref_.data(), P, d_drift_part);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_drift_part, nb_d, 1, d_scalars_.data());
        double h_sum_sq = 0.0;
        d_scalars_.download(&h_sum_sq, 1, ctx.stream());
        ctx.synchronize();
        const double rms_log_drift =
            std::sqrt(std::max(h_sum_sq / static_cast<double>(P), 0.0));
        if (!std::isfinite(h_sum_sq) || !std::isfinite(rms_log_drift) ||
            rms_log_drift > kRingMDiagLogDriftThresh) {
          flush_ring();
        }
      } else {
        if (d_ring_m_diag_ref_.size() != P) {
          d_ring_m_diag_ref_.resize(P, false, ctx.stream());
        }
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ring_m_diag_ref_.data(), d_m_diag_cur,
                                            P * sizeof(double), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        ring_m_diag_ref_valid_ = true;
      }
    }
    if (ring_len_ == 0) {
      if (d_ring_m_diag_ref_.size() != P) {
        d_ring_m_diag_ref_.resize(P, false, ctx.stream());
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ring_m_diag_ref_.data(), d_m_diag_cur,
                                          P * sizeof(double), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
      ring_m_diag_ref_valid_ = true;
    }

    const std::size_t K_cap = eff_ring_slots_;
    const std::size_t R_cap = K_cap * r;
    if (d_ring_A_.size() != R_cap * ring_ld_req) {
      d_ring_A_.resize(R_cap * ring_ld_req, false, ctx.stream());
    }
    if (d_ring_G_raw_.size() != R_cap * R_cap) {
      d_ring_G_raw_.resize(R_cap * R_cap, true, ctx.stream());
    }
    if (ring_step_fs_sq_.size() != K_cap) {
      ring_step_fs_sq_.assign(K_cap, 0.0);
    }
    ring_r_ = r;
    ring_P_ = P;
    ring_ld_ = ring_ld_req;
    ring_packed_ = use_packed_slab_path;

    ring_s_cur = ring_next_slot_;
    ring_L = std::min(ring_len_ + 1, K_cap);
    R_act = ring_L * r;

    RingElemT* d_ring_slot = d_ring_A_.data() + ring_s_cur * r * ring_ld_;
    if (use_packed_slab_path) {
      if (total_slab_tiles > 0) {
        const dim3 pgrid(total_slab_tiles, static_cast<unsigned int>(r));
        pack_slabs_to_ring_slot_kernel<T, RingElemT><<<pgrid, kBlockThreads, 0, ctx.stream()>>>(
            d_A_r, r, d_slabs, host_slabs.size(), ring_ld_, d_ring_slot);
      }
      if (ring_ld_ > P) {
        zero_ring_slot_pad_kernel<RingElemT>
            <<<static_cast<unsigned int>(r), static_cast<unsigned int>(ring_ld_ - P), 0,
               ctx.stream()>>>(r, P, ring_ld_, d_ring_slot);
      }
    } else {
      const unsigned int ld_blk =
          static_cast<unsigned int>((ring_ld_ + kBlockThreads - 1) / kBlockThreads);
      const dim3 cgrid(ld_blk, static_cast<unsigned int>(r));
      copy_mat_to_ring_slot_kernel<T, RingElemT><<<cgrid, kBlockThreads, 0, ctx.stream()>>>(
          d_A_r, r, P, ring_ld_, d_ring_slot);
    }

    // Incremental Gram update: `C = A_{s_cur} * A_{0..L-1}^T` (`[r, R_act]`) -> `d_ring_G_raw_`:
    {
      DeviceArenaScope gram_scope(ctx.arena());
      const unsigned int sc_blk =
          static_cast<unsigned int>((r * R_act + kBlockThreads - 1) / kBlockThreads);
      if constexpr (std::is_same_v<T, float>) {
        float* d_C_f32 = ctx.arena().alloc<float>(r * R_act);
        const float one_f = 1.0f, zero_f = 0.0f;
        const auto* d_A_act = reinterpret_cast<const __nv_bfloat16*>(d_ring_A_.data());
        const auto* d_A_cur = d_A_act + ring_s_cur * r * ring_ld_;
        FERMINET_CUBLAS_CHECK(cublasGemmEx(
            ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(R_act), static_cast<int>(r),
            static_cast<int>(ring_ld_), &one_f, d_A_act, CUDA_R_16BF, static_cast<int>(ring_ld_),
            d_A_cur, CUDA_R_16BF, static_cast<int>(ring_ld_), &zero_f, d_C_f32, CUDA_R_32F,
            static_cast<int>(R_act), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        ring_scatter_gram_block_kernel<float><<<sc_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_C_f32, r, ring_s_cur, R_act, R_cap, d_ring_G_raw_.data());
      } else {
        double* d_C_f64 = ctx.arena().alloc<double>(r * R_act);
        const double one_d = 1.0, zero_d = 0.0;
        const double* d_A_act = d_ring_A_.data();
        const double* d_A_cur = d_A_act + ring_s_cur * r * ring_ld_;
        FERMINET_CUBLAS_CHECK(cublasDgemm(
            ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(R_act), static_cast<int>(r),
            static_cast<int>(ring_ld_), &one_d, d_A_act, static_cast<int>(ring_ld_), d_A_cur,
            static_cast<int>(ring_ld_), &zero_d, d_C_f64, static_cast<int>(R_act)));
        ring_scatter_gram_block_kernel<double><<<sc_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_C_f64, r, ring_s_cur, R_act, R_cap, d_ring_G_raw_.data());
      }
    }

    // Normalized exponential (+ optional smooth geodesic FS-decay) slot weights:
    std::vector<double> h_sw;
    ferminet::opt::compute_ring_slot_weights(ring_L, ring_s_cur, K_cap, cfg_.ring_decay,
                                             cfg_.ring_geodesic_sigma_fs, ring_step_fs_sq_, h_sw);
    ring_sw_cur = h_sw[ring_s_cur];
    d_ring_sw = ctx.arena().alloc<double>(ring_L);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_ring_sw, h_sw.data(), ring_L * sizeof(double), cudaMemcpyHostToDevice,
                        ctx.stream()));

    d_gw_sym_.resize(R_act * R_act, false, ctx.stream());
    d_gw_factor_.resize(R_act * R_act, false, ctx.stream());
    d_gw_eigs_.resize(R_act, false, ctx.stream());

    const unsigned int g_blk =
        static_cast<unsigned int>((R_act * R_act + kBlockThreads - 1) / kBlockThreads);
    ring_weight_gram_f64_kernel<<<g_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ring_G_raw_.data(), R_cap, R_act, r, d_ring_sw, d_gw_sym_.data());

    // Forward projection `A_act @ [g_tilde, u_prev]` across all `R_act` active rows:
    d_ring_ar_g = ctx.arena().alloc_zero<double>(R_act, ctx.stream());
    d_ring_ar_uprev = ctx.arena().alloc_zero<double>(R_act, ctx.stream());
    {
      DeviceArenaScope rdot_scope(ctx.arena());
      constexpr unsigned int kSplitR = 16;
      double* d_rdot_part = ctx.arena().alloc<double>(R_act * kSplitR * 2);
      const dim3 rgrid(kSplitR, static_cast<unsigned int>(R_act));
      ring_mat_2vec_partials_kernel<T, RingElemT, kSplitR>
          <<<rgrid, kBlockThreads, 0, ctx.stream()>>>(
              d_ring_A_.data(), R_act, P, ring_ld_, d_g_tilde, d_u_prev, need_uprev, d_rdot_part);
      const unsigned int R_blk_dot =
          static_cast<unsigned int>((R_act + kBlockThreads - 1) / kBlockThreads);
      accumulate_row_dot_partials_f64_kernel<<<R_blk_dot, kBlockThreads, 0, ctx.stream()>>>(
          d_rdot_part, R_act, kSplitR, need_uprev, /*overwrite=*/true, d_ring_ar_g,
          d_ring_ar_uprev);
    }
  } else {
    d_gw_sym_.resize(R_act * R_act, false, ctx.stream());
    d_gw_factor_.resize(R_act * R_act, false, ctx.stream());
    d_gw_eigs_.resize(R_act, false, ctx.stream());
  }

  const unsigned int R_blk =
      static_cast<unsigned int>((R_act + kBlockThreads - 1) / kBlockThreads);
  GpuSpdFactorF64 gw_factor;
  gw_factor.attach(d_gw_sym_.data(), d_gw_factor_.data(), d_gw_eigs_.data());

  const unsigned int rr_blk =
      static_cast<unsigned int>((R_tot * R_tot + kBlockThreads - 1) / kBlockThreads);

  // #1. Optional PS-Clip Huber-IRLS weighting on subsample (`s_m = sqrt(r * G_{w,mm})`):
  //     (When `use_r2_aug`, PS-Clip was already applied directly to `U_cur` & `d_mu_eig` above!)
  if (rob_eff.ps_clip && r > 0 && !use_r2_aug) {
    double* d_gdiag = ctx.arena().alloc<double>(r);
    robust_detail::extract_gram_diag_f64_kernel<T>
        <<<r_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_w, r, d_gdiag);
    std::vector<double> h_gdiag(r, 0.0);
    std::vector<T> h_sub_el_t;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, r * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    if (hooks.d_sub_local_energy != nullptr) {
      h_sub_el_t.resize(r);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sub_el_t.data(), hooks.d_sub_local_energy,
                                          r * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    }
    ctx.synchronize();

    std::vector<double> h_s(r, 0.0), h_sub_el;
    for (std::size_t m = 0; m < r; ++m) {
      h_s[m] = (h_gdiag[m] > 0.0) ? std::sqrt(static_cast<double>(r) * h_gdiag[m]) : 0.0;
    }
    if (!h_sub_el_t.empty()) {
      h_sub_el.resize(r);
      for (std::size_t m = 0; m < r; ++m) h_sub_el[m] = static_cast<double>(h_sub_el_t[m]);
    }
    const auto ps = robust_detail::compute_ps_clip_weights_host(
        nullptr, h_s.data(), h_sub_el.empty() ? nullptr : h_sub_el.data(), r,
        rob_eff.ps_clip_c_o, rob_eff.ps_clip_c_e, rob_eff.ps_clip_ess_min);
    ps_clip_ess_ratio = ps.ess_ratio;

    if (ps.any_downweighted) {
      ps_clip_reweighted = true;
      h_ps_p_tilde = ps.p_tilde;
      h_ps_u = ps.u;
      d_ps_q = ctx.arena().alloc<double>(r);
      d_ps_u = ctx.arena().alloc<double>(r);
      double* d_ps_wshift = ctx.arena().alloc<double>(r);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), r * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), r * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), r * sizeof(double),
                                          cudaMemcpyHostToDevice, ctx.stream()));

      // Symmetrize & promote upper triangle of `d_G_w` -> `d_gw_sym_`, then re-center in O(r^2):
      symmetrize_promote_upper_gram_f64_kernel<T><<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_w, d_gw_sym_.data(), d_gw_factor_.data(), r, 0.0);
      robust_detail::ps_clip_scale_gram_f64_kernel<<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_gw_sym_.data(), d_ps_q, r);
      double* d_gqu = ctx.arena().alloc<double>(r);
      double* d_utgqu = ctx.arena().alloc<double>(1);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, r, r, 1.0, d_gw_sym_.data(), r, d_ps_u,
                         0.0, d_gqu);
      {
        const unsigned int nb_r = calc_reduce_blocks(r);
        double* d_part_r = ctx.arena().alloc<double>(nb_r);
        dot_partials_f64_kernel<double>
            <<<nb_r, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, d_gqu, r, d_part_r);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_r, nb_r, 1,
                                                                          d_utgqu);
      }
      robust_detail::ps_clip_recenter_gram_f64_kernel<<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_gw_sym_.data(), nullptr, d_ps_u, d_gqu, d_utgqu, r, 0.0);

      // Transform `d_ar_g_f64` and `d_ar_uprev_f64` consistently by `(I - u u^T) Q`:
      robust_detail::ps_clip_apply_proj_q_vec_kernel<double><<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_ar_g_f64, d_ps_q, d_ps_u, r, d_ar_g_f64);
      if (need_uprev) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ps_q, d_ps_u, r,
                                                    d_ar_uprev_f64);
      }

      // Protect `d_ekfac_ema_backup_` from subsample score outliers:
      if (P > 0) {
        if (use_packed_slab_path && total_slab_tiles > 0) {
          using KronDesc = typename GpuKfacOptimizer<T>::KronSubDesc;
          robust_detail::ps_clip_recompute_ekfac_ema_slabs_kernel<T, KronDesc, EkSlabDesc>
              <<<total_slab_tiles, kBlockThreads, 0, ctx.stream()>>>(
                  d_A_r, r, d_slabs, host_slabs.size(), d_m_inv_sqrt, curv_.total_kron_elems_,
                  curv_.d_kron_descs_.data(), curv_.host_kron_descs_.size(),
                  curv_.d_nonkron_indices_.data(), d_ps_q, d_ps_wshift, beta_ek,
                  d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data());
        } else if (!use_packed_slab_path) {
          robust_detail::ps_clip_recompute_ekfac_ema_mat_kernel<T>
              <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_r, r, P, P), d_m_inv_sqrt, d_ps_q, d_ps_wshift,
                  beta_ek, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data());
        }
      }
    }
  }

  // #3. Optional PRIME-SR Adaptive Momentum & MS-SR Multi-Shift Spectral Filtering:
  const bool force_eigh = use_ms_sr || use_prime;

  double prime_rho_range = 0.0;
  double prime_cos_theta = 0.0;
  double prime_d_eff = 0.0;
  double ms_sr_lambda_bar = 0.0;
  std::vector<double> h_sigma_gw;

  if (force_eigh) {
    if (!ps_clip_reweighted) {
      symmetrize_promote_upper_gram_f64_kernel<T><<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_w, d_gw_sym_.data(), d_gw_factor_.data(), R_tot, rho_t);
    }
    gw_factor.r = R_tot;
    gw_factor.diag_reg = std::max(rho_t, 1.0e-30);
    gw_factor.finish_eigh_fallback(ctx);

    h_sigma_gw.assign(R_tot, 0.0);
    d_gw_eigs_.download(h_sigma_gw.data(), R_tot, ctx.stream());
    ctx.synchronize();
    for (double& sv : h_sigma_gw) sv = (std::isfinite(sv) && sv > 0.0) ? sv : 0.0;

    if (use_prime) {
      if (prime_mu_ < 0.0) {
        prime_mu_ = std::clamp(cfg_.momentum.eval(t), 0.0, cfg_.robust.prime_mu_max);
      }
      double prev_u_sq = 0.0;
      double h_dots[3]{0.0, 0.0, 0.0};
      std::vector<double> h_vt_aprev(R_tot, 0.0);
      if (t > 0 && P > 0) {
        DeviceArenaScope pr_scope(ctx.arena());
        const unsigned int nb_p = calc_reduce_blocks(P);
        double* d_part_p = ctx.arena().alloc<double>(nb_p);
        dot_partials_f64_kernel<T>
            <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_u_prev, nullptr, P, d_part_p);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_p, nb_p, 1,
                                                                          d_scalars_.data());
        robust_detail::vec_pair_dots_f64_kernel<double, double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ar_g_f64, R_tot,
                                                    d_scalars_.data() + 1);
        double* d_vt_aprev = ctx.arena().alloc<double>(R_tot);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, R_tot, R_tot, 1.0, d_gw_factor_.data(),
                           R_tot, d_ar_uprev_f64, 0.0, d_vt_aprev);
        double h_pr[4]{0.0, 0.0, 0.0, 0.0};
        d_scalars_.download(h_pr, 4, ctx.stream());
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_vt_aprev.data(), d_vt_aprev, R_tot * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        prev_u_sq = h_pr[0];
        h_dots[0] = h_pr[1];
        h_dots[1] = h_pr[2];
        h_dots[2] = h_pr[3];
      }
      double rho_ref = rho_t;
      if (use_ms_sr) {
        if (last_ms_lambda_ > 0.0) {
          rho_ref = last_ms_lambda_;
        } else {
          const auto sh0 = robust_detail::build_ms_sr_shifts_host(
              h_sigma_gw, cfg_.robust.ms_sr_k, cfg_.robust.ms_sr_lambda_min, rho_t);
          rho_ref = sh0[sh0.size() / 2];
        }
      }
      const auto pr = robust_detail::compute_prime_sr_momentum_host(
          h_sigma_gw, h_vt_aprev, prev_u_sq, h_dots[0], h_dots[1], h_dots[2], rho_ref, prime_mu_,
          cfg_.robust);
      prime_mu_ = pr.mu_new;
      mu_t = (t == 0) ? 0.0 : pr.mu_new;
      prime_rho_range = pr.rho_range;
      prime_cos_theta = pr.cos_theta;
      prime_d_eff = pr.d_eff;
    }
  }

  const bool speculative_chol = (!force_eigh && cfg_.solver == ferminet::opt::SolverType::Cholesky);
  if (!force_eigh) {
    if (use_ring) {
      if (speculative_chol) {
        gw_factor.factor_from_sym_f64_async(ctx, R_act, rho_t, d_info_);
      } else {
        gw_factor.factor_from_sym_f64(ctx, R_act, rho_t, cfg_.solver, d_info_);
      }
    } else if (ps_clip_reweighted) {
      if (speculative_chol) {
        gw_factor.factor_from_sym_f64_async(ctx, R_tot, rho_t, d_info_);
      } else {
        gw_factor.factor_from_sym_f64(ctx, R_tot, rho_t, cfg_.solver, d_info_);
      }
    } else if (speculative_chol) {
      gw_factor.factor_cholesky_async(ctx, d_G_w, R_tot, rho_t, d_info_, /*upper_only=*/true);
    } else {
      gw_factor.factor(ctx, d_G_w, R_tot, rho_t, cfg_.solver, d_info_, /*upper_only=*/true);
    }
  }

  const double c_gain = (cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::UnitEma)
                            ? (rho_t * (1.0 - mu_t))
                            : ((cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::Calibrated)
                                   ? (1.0 + rho_t * (1.0 - mu_t))
                                   : (1.0 - mu_t));
  const double s_g = c_gain / rho_t;

  double* d_rhs1_f64 = ctx.arena().alloc<double>(std::max<std::size_t>(R_act, 1));
  T* d_w1 = ctx.arena().alloc<T>(std::max<std::size_t>(R_act, 1));
  double* d_w1_tilde_f64 = use_ring ? ctx.arena().alloc<double>(std::max<std::size_t>(R_act, 1)) : nullptr;
  T* d_v_raw = ctx.arena().alloc<T>(P);
  if (use_ring) {
    ring_build_rhs1_f64_kernel<<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ring_ar_g, s_g, d_ring_ar_uprev, mu_t, d_ring_sw, r, R_act, d_rhs1_f64);
  } else {
    build_rhs1_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ar_g_f64, s_g, d_ar_uprev_f64, mu_t, R_tot, d_rhs1_f64);
  }

  double* d_w1_ms_f64 = nullptr;
  double* d_ar_uk_saved = use_ms_sr ? ctx.arena().alloc<double>(R_tot) : nullptr;
  if (use_ms_sr) {
    d_w1_ms_f64 = ctx.arena().alloc<double>(R_tot);
    const auto ms = robust_detail::run_ms_sr_eigenspace_f64(
        ctx, d_gw_factor_.data(), d_gw_eigs_.data(), h_sigma_gw, d_rhs1_f64, R_tot, rho_t,
        cfg_.robust, d_w1_ms_f64, 1);
    cast_vec_kernel<double, T><<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(d_w1_ms_f64, d_w1, R_tot);
    gw_factor.diag_reg = ms.lambda_bar;
    last_ms_lambda_ = ms.lambda_bar;
    ms_sr_lambda_bar = ms.lambda_bar;
  }

  auto run_solve_backproj_lift_and_scalars = [&](double h_sc_out[11]) {
    DeviceArenaScope bp_scope(ctx.arena());
    if (use_ring) {
      gw_factor.solve_vec_f64(ctx, d_rhs1_f64, d_w1, d_info_, d_w1_tilde_f64);
      T* d_w1_weighted = ctx.arena().alloc<T>(R_act);
      ring_scale_by_sw_kernel<T><<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_w1_tilde_f64, d_ring_sw, r, R_act, d_w1_weighted);

      T* d_u_unw = use_packed_slab_path
                       ? ((curv_.total_kron_elems_ > 0)
                              ? ctx.arena().alloc<T>(curv_.total_kron_elems_)
                              : nullptr)
                       : ctx.arena().alloc<T>(P);
      double* d_u_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
      ekspring_ring_backproj_combine_uk_kernel<T, RingElemT>
          <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_ring_A_.data(), R_act, P, ring_ld_, d_w1_weighted, d_u_prev, mu_t, d_g_tilde,
              s_g, d_m_inv_sqrt, use_packed_slab_path, curv_.total_kron_elems_,
              curv_.d_nonkron_indices_.data(), d_u_unw, d_v_raw, d_u_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_u_part, p_blk, 1, d_scalars_.data());
      if (use_packed_slab_path) {
        if (curv_.total_kron_elems_ > 0) {
          curv_.lift_from_packed_eigenbasis(ctx, d_u_unw, d_v_raw);
        }
      } else {
        curv_.lift_from_eigenbasis(ctx, d_u_unw, d_v_raw);
      }
      small_vec_norm_f64_kernel<double>
          <<<1, kBlockThreads, 0, ctx.stream()>>>(d_w1_tilde_f64, R_act, d_scalars_.data() + 1);
    } else {
      if (!use_ms_sr) {
        gw_factor.solve_vec_f64(ctx, d_rhs1_f64, d_w1, d_info_);
      }

      const T* d_w1_bp = d_w1;
      if (ps_clip_reweighted && R_tot > 0) {
        T* d_w1_mapped = ctx.arena().alloc<T>(R_tot);
        robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
            ConstDeviceMatrixView<T>(d_w1, 1, R_tot, R_tot), d_ps_q, d_ps_u,
            DeviceMatrixView<T>(d_w1_mapped, 1, R_tot, R_tot));
        d_w1_bp = d_w1_mapped;
      }

      // Fused back-projection `A_r^T * w1_bp` + `u_k` + `u_unw` + `||u_k||^2` (+ optional SNR `cos_t`) + lift:
      if (use_packed_slab_path) {
        T* d_u_unw_kron =
            (curv_.total_kron_elems_ > 0) ? ctx.arena().alloc<T>(curv_.total_kron_elems_) : nullptr;
        const std::size_t n_tiles_u = std::max<std::uint32_t>(total_slab_tiles, 1u);
        double* d_u_part = ctx.arena().alloc<double>(n_tiles_u);
        double* d_cos_part = need_snr_cos ? ctx.arena().alloc<double>(n_tiles_u) : nullptr;
        double* d_up_part = need_snr_cos ? ctx.arena().alloc<double>(n_tiles_u) : nullptr;
        if (total_slab_tiles > 0) {
          ekspring_slabs_backproj_combine_uk_kernel<T>
              <<<total_slab_tiles, kBlockThreads, 0, ctx.stream()>>>(
                  d_A_r, R_tot, d_slabs, host_slabs.size(), d_w1_bp, d_u_prev, mu_t, d_g_tilde, s_g,
                  d_m_inv_sqrt, curv_.total_kron_elems_, curv_.d_nonkron_indices_.data(), d_u_unw_kron,
                  d_v_raw, d_u_part, d_cos_part, d_up_part);
          reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
              d_u_part, total_slab_tiles, 1, d_scalars_.data());
          if (need_snr_cos) {
            reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_cos_part, total_slab_tiles, 1, d_scalars_.data() + 9);
            reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_up_part, total_slab_tiles, 1, d_scalars_.data() + 10);
          }
        } else {
          FERMINET_CUDA_CHECK(cudaMemsetAsync(d_scalars_.data(), 0, sizeof(double), ctx.stream()));
          if (need_snr_cos) {
            FERMINET_CUDA_CHECK(
                cudaMemsetAsync(d_scalars_.data() + 9, 0, 2 * sizeof(double), ctx.stream()));
          }
        }
        if (curv_.total_kron_elems_ > 0) {
          curv_.lift_from_packed_eigenbasis(ctx, d_u_unw_kron, d_v_raw);
        }
      } else {
        T* d_u_unw = ctx.arena().alloc<T>(P);
        const std::size_t n_tiles_u = std::max<unsigned int>(p_blk, 1u);
        double* d_u_part = ctx.arena().alloc<double>(n_tiles_u);
        double* d_cos_part = need_snr_cos ? ctx.arena().alloc<double>(n_tiles_u) : nullptr;
        double* d_up_part = need_snr_cos ? ctx.arena().alloc<double>(n_tiles_u) : nullptr;
        if (P > 0) {
          ekspring_mat_backproj_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_w1_bp, d_u_prev, mu_t, d_g_tilde, s_g,
              d_m_inv_sqrt, d_u_unw, d_u_part, d_cos_part, d_up_part);
          reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
              d_u_part, p_blk, 1, d_scalars_.data());
          if (need_snr_cos) {
            reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_cos_part, p_blk, 1, d_scalars_.data() + 9);
            reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_up_part, p_blk, 1, d_scalars_.data() + 10);
          }
          curv_.lift_from_eigenbasis(ctx, d_u_unw, d_v_raw);
        } else {
          FERMINET_CUDA_CHECK(cudaMemsetAsync(d_scalars_.data(), 0, sizeof(double), ctx.stream()));
          if (need_snr_cos) {
            FERMINET_CUDA_CHECK(
                cudaMemsetAsync(d_scalars_.data() + 9, 0, 2 * sizeof(double), ctx.stream()));
          }
        }
      }

      // Collect ALL scalars & finiteness flags into `d_scalars_[0..10]` for ONE single sync!
      if (use_ms_sr) {
        // Exact `A_r u_k = rhs1 - G_w w1*` (exact under multi-shift stacking; saved for geodesic guard!):
        double* d_gw_w1 = ctx.arena().alloc<double>(R_tot);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, R_tot, R_tot, 1.0, d_gw_sym_.data(), R_tot,
                           d_w1_ms_f64, 0.0, d_gw_w1);
        robust_detail::sub_vec_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_rhs1_f64, d_gw_w1, R_tot, d_ar_uk_saved);
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uk_saved, R_tot, d_scalars_.data() + 1);
      } else {
        small_vec_norm_f64_kernel<T>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_w1, R_tot, d_scalars_.data() + 1);
      }
    }
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data() + 2, 0, sizeof(int), ctx.stream()));
    if (P > 0) {
      const unsigned int nb = calc_reduce_blocks(P);
      double* d_npart = ctx.arena().alloc<double>(3 * nb);
      ekspring_norms_and_finite_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_v_raw, d_u_prev, d_velocity_.data(), need_geo_norms, P, d_npart, d_info_.data() + 2);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_npart, nb, need_geo_norms ? 3 : 1, d_scalars_.data() + 2);
    } else {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_scalars_.data() + 2, 0, 3 * sizeof(double), ctx.stream()));
    }
    if (need_geo_norms) {
      if (use_ring) {
        ring_weighted_vec_norm_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_ring_ar_uprev, d_ring_sw, r, R_act, d_scalars_.data() + 5);
      } else {
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, R_tot, d_scalars_.data() + 5);
      }
    }
    pack_flags_to_scalars_kernel<<<1, 1, 0, ctx.stream()>>>(
        d_info_.data() + 1, d_info_.data() + 2, d_scalars_.data() + 7, d_scalars_.data() + 8);

    d_scalars_.download(h_sc_out, need_snr_cos ? 11 : 9, ctx.stream());
    ctx.synchronize();
  };

  // [0]=u_norm_sq, [1]=w1_norm_sq (or ar_uk_sq if use_ms_sr), [2]=v_raw_norm_sq,
  // [3]=prev_u_sq, [4]=vel_euc_sq, [5]=prev_ar_sq, [6]=q_fs_oos, [7]=chol_ok, [8]=v_raw_bad,
  // [9]=uk_dot_uprev, [10]=uprev_norm_sq
  double h_sc[11]{};
  run_solve_backproj_lift_and_scalars(h_sc);

  // Rare Cholesky fallback (0.001% path): exact FP64 `syevd_device<double>` & re-solve!
  if (speculative_chol && R_act > 0 && h_sc[7] < 0.5) {
    gw_factor.finish_eigh_fallback(ctx);
    run_solve_backproj_lift_and_scalars(h_sc);
  }

  // Trap C: Cosine-annealed (co-scaled by `lr_coscale^2`) / Round-2 #R3 Directional-SNR `nc_t` + OOS FS TR:
  const double nc_base = cfg_.norm_anneal.eval(t) * (lr_coscale * lr_coscale);
  double nc_t = nc_base;
  if (nc_override_ > 0.0) {
    nc_t = nc_override_;
  } else if (lc_ov_.active && lc_ov_.hold_rprog_unity && !r2_eff.snr_trust_region) {
    nc_t = std::min(nc_base, lc_ov_.nc_max);
  } else if (r2_eff.snr_trust_region) {
    nc_t = round2_detail::eval_snr_trust_region_nc_host(t, nc_base, r2_eff, r2_state_);
    if (lc_ov_.active && lc_ov_.in_polish) {
      constexpr double kPi = 3.141592653589793238462643383279502884;
      const double nc_lo = std::max(r2_eff.nc_min, 1.0e-12);
      const double nc_hi = std::max(r2_eff.nc_max, nc_lo);
      const double tau = std::clamp(lc_ov_.polish_progress, 0.0, 1.0);
      const double nc_cap = nc_lo + (nc_hi - nc_lo) * 0.5 * (1.0 + std::cos(kPi * tau));
      nc_t = std::min(nc_t, nc_cap);
    }
  } else if (cfg_.adaptive_fs_tr) {
    if (adaptive_nc_ <= 0.0 || !std::isfinite(adaptive_nc_)) {
      adaptive_nc_ = std::clamp(nc_base, cfg_.adaptive_fs_nc_min, cfg_.adaptive_fs_nc_max);
    }
    nc_t = adaptive_nc_;
  }
  const double u_norm_sq = h_sc[0];
  const double w1_norm_sq = h_sc[1];
  const double v_raw_norm_sq = h_sc[2];
  const double ar_uk_sq = use_ms_sr ? w1_norm_sq : ((rho_t * rho_t) * w1_norm_sq);
  const double q_feff = one_m_alpha * u_norm_sq + alpha_t * ar_uk_sq;

  double q_metric = 0.0;
  switch (cfg_.trust_region_mode) {
    case ferminet::opt::TrustRegionMetric::HybridKl:
    case ferminet::opt::TrustRegionMetric::Feff:
      q_metric = q_feff;
      break;
    case ferminet::opt::TrustRegionMetric::SubspaceKl:
    case ferminet::opt::TrustRegionMetric::FubiniStudy:
    case ferminet::opt::TrustRegionMetric::FubiniStudyPure:
      q_metric = ar_uk_sq;
      break;
    case ferminet::opt::TrustRegionMetric::EkfacKl:
    case ferminet::opt::TrustRegionMetric::Precond:
      q_metric = u_norm_sq;
      break;
    default:
      q_metric = 0.0;
      break;
  }

  // Out-of-sample empirical Fubini-Study variance `q_fs_oos` (unified 10-MAD winsorized variance
  // across BOTH explicit `d_O_oos_r_x_p` and 2-pt centered FD callback paths):
  double q_fs_oos = 0.0;
  bool oos_invalid = false;
  std::vector<double> h_j_oos_saved;
  if (want_oos_eval) {
    if (use_explicit_oos) {
      const std::size_t r_oos = d_O_oos_r_x_p.rows();
      DeviceArenaScope oos_scope(ctx.arena());
      T* d_j_oos = ctx.arena().alloc<T>(r_oos);
      launch_row_dots_2vec<T>(ctx, d_O_oos_r_x_p, d_v_raw, nullptr, T(0), d_j_oos, nullptr);
      std::vector<T> h_j_t(r_oos);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_j_t.data(), d_j_oos, r_oos * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      std::vector<double> h_j(r_oos);
      bool all_fin = true;
      for (std::size_t i = 0; i < r_oos; ++i) {
        h_j[i] = static_cast<double>(h_j_t[i]);
        if (!std::isfinite(h_j[i])) all_fin = false;
      }
      if (!all_fin) {
        oos_invalid = true;
      } else {
        if (cfg_.geodesic_oos_guard) h_j_oos_saved = h_j;
        q_fs_oos = robust_winsorized_var_host(h_j, 10.0);
        if (!std::isfinite(q_fs_oos) || q_fs_oos < 0.0) {
          oos_invalid = true;
        }
      }
    } else if (has_oos_cb && oos_eval_walkers > 0) {
      if (!std::isfinite(v_raw_norm_sq) || v_raw_norm_sq < 0.0) {
        oos_invalid = true;
      } else {
        const double v_norm = std::sqrt(std::max(v_raw_norm_sq, 0.0));
        if (v_norm > 1.0e-30 && std::isfinite(v_norm)) {
          double s_pre = 1.0;
          if (cfg_.trust_region_mode != ferminet::opt::TrustRegionMetric::None && nc_t > 0.0 &&
              q_metric > 0.0) {
            s_pre = std::min(1.0, std::sqrt(nc_t) / std::max(eff_lr * std::sqrt(q_metric), 1.0e-30));
          }
          const double step_cand = std::max(eff_lr * s_pre, 1.0e-12);
          const double rms_v = v_norm / std::sqrt(static_cast<double>(std::max<std::size_t>(P, 1)));
          const double step_floor =
              (std::is_same_v<T, float> ? 1.0e-4 : 1.0e-7) / std::max(rms_v, 1.0e-30);
          const double step_cap =
              (std::is_same_v<T, float> ? 5.0e-2 : 1.0e-3) / std::max(rms_v, 1.0e-30);
          const double step_dir =
              std::min(std::max(0.25 * step_cand, step_floor), std::max(step_cap, step_floor));

          DeviceArenaScope oos_scope(ctx.arena());
          T* d_lp_p = ctx.arena().alloc<T>(oos_eval_walkers);
          T* d_lp_m = ctx.arena().alloc<T>(oos_eval_walkers);
          T* d_j_oos = ctx.arena().alloc<T>(oos_eval_walkers);

          if (hooks.oos_multi_fn) {
            T* d_p_plus = ctx.arena().alloc<T>(P);
            T* d_p_minus = ctx.arena().alloc<T>(P);
            build_2_perturbed_params_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, d_v_raw, step_dir, P, d_p_plus, d_p_minus);
            const T* p_list[2] = {d_p_plus, d_p_minus};
            T* lp_list[2] = {d_lp_p, d_lp_m};
            hooks.oos_multi_fn(ctx, 2, p_list, lp_list);
          } else {
            T* d_p_tmp = ctx.arena().alloc<T>(P);
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_v_raw, +step_dir, d_p_tmp, P);
            oos_log_psi_fn(ctx, d_p_tmp, d_lp_p);
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_v_raw, -step_dir, d_p_tmp, P);
            oos_log_psi_fn(ctx, d_p_tmp, d_lp_m);
          }

          const unsigned int o_blk =
              static_cast<unsigned int>((oos_eval_walkers + kBlockThreads - 1) / kBlockThreads);
          fd_centered_j_kernel<T><<<o_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_lp_p, d_lp_m, 1.0 / (2.0 * step_dir), oos_eval_walkers, d_j_oos);
          std::vector<T> h_j_t(oos_eval_walkers);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_j_t.data(), d_j_oos, oos_eval_walkers * sizeof(T),
                                              cudaMemcpyDeviceToHost, ctx.stream()));
          ctx.synchronize();
          std::vector<double> h_j(oos_eval_walkers);
          bool all_fin = true;
          for (std::size_t i = 0; i < oos_eval_walkers; ++i) {
            h_j[i] = static_cast<double>(h_j_t[i]);
            if (!std::isfinite(h_j[i])) all_fin = false;
          }
          if (!all_fin) {
            oos_invalid = true;
          } else {
            if (cfg_.geodesic_oos_guard) h_j_oos_saved = h_j;
            q_fs_oos = robust_winsorized_var_host(h_j, 10.0);
            if (!std::isfinite(q_fs_oos) || q_fs_oos < 0.0) {
              oos_invalid = true;
            }
          }
        }
      }
    }
    if (oos_invalid) {
      q_fs_oos = 0.0;
      h_j_oos_saved.clear();
    } else if (!cfg_.use_oos_trust_region) {
      q_fs_oos = 0.0;
    } else if (cfg_.trust_region_mode != ferminet::opt::TrustRegionMetric::None && nc_t > 0.0 &&
               cfg_.oos_fs_scale > 0.0) {
      q_metric = std::max(q_metric, q_fs_oos / (cfg_.oos_fs_scale * cfg_.oos_fs_scale));
    }
  }

  double s_k = 1.0;
  if (oos_invalid) {
    s_k = 0.0;
  } else if (cfg_.trust_region_mode != ferminet::opt::TrustRegionMetric::None && nc_t > 0.0 &&
             q_metric > 0.0) {
    s_k = std::min(1.0, std::sqrt(nc_t) / std::max(eff_lr * std::sqrt(q_metric), 1.0e-30));
  }
  const double step_norm = oos_invalid ? 0.0 : (eff_lr * s_k * std::sqrt(std::max(q_metric, 0.0)));
  const double delta1_feff_norm =
      oos_invalid ? 0.0 : (eff_lr * s_k * std::sqrt(std::max(q_feff, 0.0)));
  const double oos_fs_norm =
      oos_invalid ? 0.0 : (eff_lr * s_k * std::sqrt(std::max(q_fs_oos, 0.0)));
  const double scale_1 = -eff_lr * s_k;
  const double s_buf =
      oos_invalid
          ? 0.0
          : (cfg_.constrain_momentum
                 ? ((cfg_.anti_windup_factor > 0.0)
                        ? std::min(1.0, cfg_.anti_windup_factor * s_k)
                        : 1.0)
                 : 1.0);

  const bool has_weight_decay =
      !oos_invalid &&
      (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None);
  const bool has_det_wd = !oos_invalid && (cfg_.det_weights_wd > 0.0 && !det_weight_spans_.empty());
  const double cur_fs_ref = std::max(delta1_feff_norm, oos_fs_norm);
  const bool geo_fs_ok =
      (cfg_.geodesic_min_fs_norm <= 0.0) || (cur_fs_ref >= cfg_.geodesic_min_fs_norm);
  const std::size_t oos_guard_walkers =
      (oos_eval_walkers > 0) ? oos_eval_walkers
                             : (use_explicit_oos ? d_O_oos_r_x_p.rows() : 0);
  const bool use_oos_guard =
      !oos_invalid && cfg_.geodesic_oos_guard && has_oos_cb && (oos_guard_walkers > 0) &&
      (h_j_oos_saved.size() == oos_guard_walkers);
  const bool has_guard_cb = use_oos_guard || has_sub_cb;
  const bool run_geodesic =
      (!oos_invalid && need_geo_norms && geo_fs_ok && delta1_feff_norm > 1.0e-30);
  const bool run_adaptive_fs =
      (!oos_invalid && cfg_.adaptive_fs_tr && has_guard_cb && delta1_feff_norm > 1.0e-30);

  ferminet::opt::RncDiagnostics geo_diag{};
  T* d_delta_theta = nullptr;
  bool delta_theta_modified = false;
  double next_adaptive_nc = adaptive_nc_;

  if (run_geodesic || run_adaptive_fs || has_weight_decay || has_det_wd) {
    T* d_delta1 = ctx.arena().alloc<T>(P);
    d_delta_theta = ctx.arena().alloc<T>(P);
    scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_raw, scale_1, d_delta1, P);

    const double inv_sqrt_r =
        1.0 / std::sqrt(static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                                   : std::max<std::size_t>(r, 1)));
    const bool use_ps_act = (ps_clip_reweighted || r2_cur_ps_clipped);

    // Lazy shared host copies of linearized predictions for guard & adaptive FS TR:
    bool lin_downloaded = false;
    std::vector<T> h_w1;
    std::vector<double> h_ar_uk, h_w1_ring;
    auto ensure_lin_downloaded = [&]() {
      if (lin_downloaded) return;
      if (use_ring) {
        h_w1_ring.assign(r, 0.0);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_w1_ring.data(), d_w1_tilde_f64 + ring_s_cur * r,
                                            r * sizeof(double), cudaMemcpyDeviceToHost,
                                            ctx.stream()));
      } else if (use_ms_sr) {
        h_ar_uk.assign(r, 0.0);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ar_uk.data(), d_ar_uk_saved, r * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
      } else {
        h_w1.assign(r, T(0));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_w1.data(), d_w1, r * sizeof(T),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
      }
      lin_downloaded = true;
    };

    const std::size_t n_guard = use_oos_guard ? oos_guard_walkers : r;
    const auto& guard_multi_fn = use_oos_guard ? hooks.oos_multi_fn : hooks.sub_multi_fn;
    const auto& guard_single_fn = use_oos_guard ? oos_log_psi_fn : sub_log_psi_fn;
    const T* guard_lp0_cached = use_oos_guard ? hooks.d_log_abs_oos0 : hooks.d_log_abs_sub0;

    auto eval_sub_metrics = [&](const std::vector<T>& h_lp0, const std::vector<T>& h_lp_try,
                                double& ess_out, double& defect_out) -> bool {
      double mean_dl = 0.0;
      double mean_dl_w = 0.0;
      bool ok_fin = true;
      std::vector<double> dl(n_guard, 0.0);
      for (std::size_t i = 0; i < n_guard; ++i) {
        dl[i] = static_cast<double>(h_lp_try[i]) - static_cast<double>(h_lp0[i]);
        if (!std::isfinite(dl[i])) ok_fin = false;
        mean_dl += dl[i];
        if (!use_oos_guard && use_ps_act) mean_dl_w += h_ps_p_tilde[i] * dl[i];
      }
      mean_dl /= static_cast<double>(std::max<std::size_t>(n_guard, 1));
      if (use_oos_guard || !use_ps_act) mean_dl_w = mean_dl;
      ess_out = 0.0;
      defect_out = 1.0e30;
      if (!ok_fin) return false;
      double max_2dl = -1.0e300;
      for (std::size_t i = 0; i < n_guard; ++i) {
        max_2dl = std::max(max_2dl, 2.0 * (dl[i] - mean_dl));
      }
      double s1 = 0.0, s2 = 0.0, lin_sq = 0.0, def_sq = 0.0;
      const double sqrt_n = std::sqrt(static_cast<double>(n_guard));
      if (use_oos_guard) {
        double mean_j = 0.0;
        for (std::size_t i = 0; i < n_guard; ++i) mean_j += h_j_oos_saved[i];
        mean_j /= static_cast<double>(std::max<std::size_t>(n_guard, 1));
        for (std::size_t i = 0; i < n_guard; ++i) {
          const double d_act = dl[i] - mean_dl;
          const double u = std::exp(2.0 * d_act - max_2dl);
          s1 += u;
          s2 += u * u;
          const double d_lin = scale_1 * (h_j_oos_saved[i] - mean_j);
          lin_sq += d_lin * d_lin;
          def_sq += (d_act - d_lin) * (d_act - d_lin);
        }
      } else {
        const double sqrt_lin_r = use_ps_act ? sqrt_n : (1.0 / inv_sqrt_r);
        const double inv_sqrt_b0 = use_r2_aug ? (1.0 / r2_sqrt_beta0) : 1.0;
        const double rho_over_sw = rho_t / std::max(ring_sw_cur, 1.0e-30);
        for (std::size_t i = 0; i < n_guard; ++i) {
          const double d_act_ess = dl[i] - mean_dl;
          const double u = std::exp(2.0 * d_act_ess - max_2dl);
          s1 += u;
          s2 += u * u;
          const double ar_uk_i =
              use_ring ? (rho_over_sw * h_w1_ring[i])
                       : ((use_ms_sr ? h_ar_uk[i] : (rho_t * static_cast<double>(h_w1[i]))) *
                          inv_sqrt_b0);
          const double d_act =
              use_ps_act ? (sqrt_n * h_ps_u[i] * (dl[i] - mean_dl_w)) : d_act_ess;
          const double d_lin = scale_1 * ar_uk_i * sqrt_lin_r;
          lin_sq += d_lin * d_lin;
          def_sq += (d_act - d_lin) * (d_act - d_lin);
        }
      }
      if (!std::isfinite(s1) || !std::isfinite(s2) || !std::isfinite(lin_sq) ||
          !std::isfinite(def_sq)) {
        return false;
      }
      ess_out = (s2 > 0.0) ? ((s1 * s1) / (static_cast<double>(n_guard) * s2)) : 0.0;
      const double denom = std::max(
          {std::sqrt(lin_sq), sqrt_n * oos_fs_norm, 0.25 * sqrt_n * delta1_feff_norm, 1.0e-12});
      defect_out = std::sqrt(def_sq) / denom;
      return std::isfinite(ess_out) && std::isfinite(defect_out);
    };

    bool has_exec_metrics = false;
    bool exec_ok = true;
    double exec_ess = 1.0;
    double exec_def = 0.0;

    // Challenge 2: RNC Geodesic (Full-Batch VJP Woodbury or legacy single-slot; Self or Polarized):
    if (run_geodesic) {
      const double d1_euc = std::abs(scale_1) * std::sqrt(std::max(v_raw_norm_sq, 0.0));
      bool dir_ready = false;
      double match_scale = 0.0, v_bar_euc = 0.0;
      if (cfg_.geodesic_self_curvature) {
        dir_ready = std::isfinite(d1_euc) && (d1_euc > 1.0e-30);
      } else {
        const double prev_u_sq = h_sc[3];
        const double prev_ar_sq = h_sc[5];
        const double v_prev_feff =
            std::sqrt(std::max(one_m_alpha * prev_u_sq + alpha_t * prev_ar_sq, 0.0));
        if (v_prev_feff > 1.0e-12) {
          match_scale = -delta1_feff_norm / v_prev_feff;
          v_bar_euc = std::abs(match_scale) * std::sqrt(std::max(h_sc[4], 0.0));
          dir_ready = std::isfinite(v_bar_euc) && std::isfinite(d1_euc) &&
                      (v_bar_euc > 1.0e-30) && (d1_euc > 1.0e-30);
        }
      }

      if (dir_ready) {
        DeviceArenaScope geo_scope(ctx.arena());
        const std::size_t n_f2 = has_vjp_geo_cb ? hooks.geo_vjp_walkers : r;
        const unsigned int f2_blk =
            static_cast<unsigned int>((n_f2 + kBlockThreads - 1) / kBlockThreads);
        T* d_f2 = ctx.arena().alloc<T>(n_f2);

        const auto& active_multi_fn = has_vjp_geo_cb ? hooks.geo_vjp_multi_fn : hooks.sub_multi_fn;
        const T* active_lp0_cached = has_vjp_geo_cb ? hooks.d_log_abs_geo0 : hooks.d_log_abs_sub0;

        if (cfg_.geodesic_self_curvature) {
          // Exact Riemannian 2-point self-curvature `D^2 log|psi|[Delta_1, Delta_1]` (reuses lp0!):
          double alpha_fd = 0.0;
          if constexpr (std::is_same_v<T, float>) {
            const double ref_fs = std::max({delta1_feff_norm, oos_fs_norm, 1.0e-6});
            alpha_fd = std::clamp(0.08 / ref_fs, 0.25, 4.0);
            const double sqrt_p = std::sqrt(static_cast<double>(std::max<std::size_t>(P, 1)));
            const double d1_rms = d1_euc / sqrt_p;
            if (d1_rms > 1.0e-30 && alpha_fd * d1_rms < 5.0e-4) {
              alpha_fd = std::min(5.0e-4 / d1_rms, std::max(alpha_fd, 0.20 / ref_fs));
            }
            alpha_fd = std::min(alpha_fd, 0.1 / std::max(d1_rms, 1.0e-30));
          } else {
            const double h = 1.0e-4;
            alpha_fd = h / std::max(d1_euc, 1.0e-30);
          }
          const double inv_a2 = 1.0 / (alpha_fd * alpha_fd);

          T* d_lp_p = ctx.arena().alloc<T>(n_f2);
          T* d_lp_m = ctx.arena().alloc<T>(n_f2);
          const T* d_lp0_ptr = active_lp0_cached;
          T* d_lp0_tmp = (d_lp0_ptr == nullptr) ? ctx.arena().alloc<T>(n_f2) : nullptr;
          if (active_multi_fn) {
            T* d_p_p = ctx.arena().alloc<T>(P);
            T* d_p_m = ctx.arena().alloc<T>(P);
            build_2_perturbed_params_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, d_delta1, alpha_fd, P, d_p_p, d_p_m);
            if (d_lp0_ptr != nullptr) {
              const T* p2[2] = {d_p_p, d_p_m};
              T* lp2[2] = {d_lp_p, d_lp_m};
              active_multi_fn(ctx, 2, p2, lp2);
            } else {
              const T* p3[3] = {d_params_inout, d_p_p, d_p_m};
              T* lp3[3] = {d_lp0_tmp, d_lp_p, d_lp_m};
              active_multi_fn(ctx, 3, p3, lp3);
              d_lp0_ptr = d_lp0_tmp;
            }
          } else {
            T* d_p_tmp = ctx.arena().alloc<T>(P);
            if (d_lp0_ptr == nullptr) {
              sub_log_psi_fn(ctx, d_params_inout, d_lp0_tmp);
              d_lp0_ptr = d_lp0_tmp;
            }
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_delta1, +alpha_fd, d_p_tmp, P);
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_p);
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_delta1, -alpha_fd, d_p_tmp, P);
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_m);
          }
          fd_2pt_self_d2_kernel<T><<<f2_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_lp_p, d_lp_m, d_lp0_ptr, inv_a2, n_f2, d_f2);
        } else {
          // Cross-step polarized 4-point bilinear `D^2 log|psi|[v_bar_{k-1}, Delta_1]`:
          double ca = 0.0, cb = 0.0, fd_scale = 0.0;
          if constexpr (std::is_same_v<T, float>) {
            const double ref_fs = std::max({delta1_feff_norm, oos_fs_norm, 1.0e-6});
            double alpha_fd = std::clamp(0.05 / ref_fs, 0.5, 4.0);
            const double sqrt_p = std::sqrt(static_cast<double>(std::max<std::size_t>(P, 1)));
            const double min_rms = std::min(v_bar_euc, d1_euc) / sqrt_p;
            if (min_rms > 1.0e-30 && alpha_fd * min_rms < 5.0e-4) {
              const double alpha_max_fs = 0.15 / ref_fs;
              alpha_fd = std::min(5.0e-4 / min_rms, std::max(alpha_fd, alpha_max_fs));
            }
            const double max_rms = std::max(v_bar_euc, d1_euc) / sqrt_p;
            alpha_fd = std::min(alpha_fd, 0.1 / std::max(max_rms, 1.0e-30));
            ca = alpha_fd * match_scale;
            cb = alpha_fd;
            fd_scale = 1.0 / (4.0 * alpha_fd * alpha_fd);
          } else {
            const double h = 1.0e-4;
            ca = (match_scale >= 0.0 ? +1.0 : -1.0) *
                 (h / std::max(v_bar_euc / std::abs(match_scale), 1.0e-30));
            cb = h / d1_euc;
            fd_scale = (v_bar_euc * d1_euc) / (4.0 * h * h);
          }

          T* d_lp_pp = ctx.arena().alloc<T>(n_f2);
          T* d_lp_pm = ctx.arena().alloc<T>(n_f2);
          T* d_lp_mp = ctx.arena().alloc<T>(n_f2);
          T* d_lp_mm = ctx.arena().alloc<T>(n_f2);
          if (active_multi_fn) {
            T* d_p_pp = ctx.arena().alloc<T>(P);
            T* d_p_pm = ctx.arena().alloc<T>(P);
            T* d_p_mp = ctx.arena().alloc<T>(P);
            T* d_p_mm = ctx.arena().alloc<T>(P);
            build_4_perturbed_params_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, d_velocity_.data(), ca, d_delta1, cb, P, d_p_pp, d_p_pm, d_p_mp,
                d_p_mm);
            const T* p4[4] = {d_p_pp, d_p_pm, d_p_mp, d_p_mm};
            T* lp4[4] = {d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm};
            active_multi_fn(ctx, 4, p4, lp4);
          } else {
            T* d_p_tmp = ctx.arena().alloc<T>(P);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), +ca, d_delta1, +cb, d_p_tmp, P);
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_pp);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), +ca, d_delta1, -cb, d_p_tmp, P);
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_pm);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), -ca, d_delta1, +cb, d_p_tmp, P);
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_mp);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), -ca, d_delta1, -cb, d_p_tmp, P);
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_mm);
          }
          fd_4pt_bilinear_kernel<T><<<f2_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm, fd_scale, n_f2, d_f2);
        }

        T* d_u2_unw = ctx.arena().alloc<T>(P);
        T* d_c2 = ctx.arena().alloc<T>(std::max<std::size_t>(R_act, 1));
        double* d_c2_f64 = ctx.arena().alloc<double>(std::max<std::size_t>(R_act, 1));
        double v2_feff = 0.0;
        bool geo_valid = true;

        if (has_vjp_geo_cb) {
          // Full-batch VJP curvature force `g_geo = Cov_{B_geo}[nabla log|psi|, f2_clip]` + exact
          // full-space Ring Woodbury solve `F_eff delta_2 = -g_geo`:
          std::vector<T> h_f2(n_f2), h_w_geo(n_f2);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_f2.data(), d_f2, n_f2 * sizeof(T),
                                              cudaMemcpyDeviceToHost, ctx.stream()));
          ctx.synchronize();
          geo_valid = robust_clip_center_scale_f2_host<T>(h_f2, cfg_.geodesic_clip_mad, h_w_geo);

          if (geo_valid) {
            T* d_w_geo = ctx.arena().alloc<T>(n_f2);
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_w_geo, h_w_geo.data(), n_f2 * sizeof(T),
                                                cudaMemcpyHostToDevice, ctx.stream()));
            T* d_g_geo = ctx.arena().alloc<T>(P);
            hooks.geo_vjp_grad_fn(ctx, d_w_geo, d_g_geo);

            T* d_g_geo_eig = ctx.arena().alloc<T>(P);
            T* d_g_geo_tilde = ctx.arena().alloc<T>(P);
            if (use_packed_slab_path) {
              curv_.project_2vecs_to_packed_eigenbasis(ctx, d_g_geo, nullptr, d_g_geo_eig, nullptr);
            } else {
              curv_.project_2vecs_to_eigenbasis(ctx, d_g_geo, nullptr, d_g_geo_eig, nullptr);
            }
            whiten_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_g_geo_eig, d_m_inv_sqrt, std::max(cfg_.geodesic_damping, 0.0), P, d_g_geo_tilde);

            const double inv_one_m_alpha = 1.0 / one_m_alpha;
            if (use_ring) {
              double* d_ar_g2 = ctx.arena().alloc_zero<double>(R_act, ctx.stream());
              double* d_rhs2_f64 = ctx.arena().alloc<double>(R_act);
              {
                DeviceArenaScope rdot_scope(ctx.arena());
                constexpr unsigned int kSplitR = 16;
                double* d_rdot_part = ctx.arena().alloc<double>(R_act * kSplitR * 2);
                const dim3 rgrid(kSplitR, static_cast<unsigned int>(R_act));
                ring_mat_2vec_partials_kernel<T, RingElemT, kSplitR>
                    <<<rgrid, kBlockThreads, 0, ctx.stream()>>>(
                        d_ring_A_.data(), R_act, P, ring_ld_, d_g_geo_tilde, nullptr,
                        /*need_uprev=*/false, d_rdot_part);
                accumulate_row_dot_partials_f64_kernel<<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                    d_rdot_part, R_act, kSplitR, /*need_uprev=*/false, /*overwrite=*/false,
                    d_ar_g2, nullptr);
              }
              ring_scale_f64_by_sw_kernel<<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_ar_g2, d_ring_sw, r, R_act, d_rhs2_f64);
              gw_factor.solve_vec_f64(ctx, d_rhs2_f64, d_c2, d_info_, d_c2_f64);
              T* d_c2_weighted = ctx.arena().alloc<T>(R_act);
              ring_scale_by_sw_kernel<T><<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_c2_f64, d_ring_sw, r, R_act, d_c2_weighted);
              double* d_v2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
              ekspring_ring_backproj_vjp_u2_kernel<T, RingElemT>
                  <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                      d_ring_A_.data(), R_act, P, ring_ld_, d_c2_weighted, d_g_geo_tilde,
                      inv_one_m_alpha, d_m_inv_sqrt, d_u2_unw, d_v2_part);
              reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                  d_v2_part, p_blk, 1, d_scalars_.data());
            } else {
              const T* d_c2_bp = d_c2;
              if (R_tot > 0) {
                double* d_rhs2_f64 = ctx.arena().alloc_zero<double>(R_tot, ctx.stream());
                if (use_packed_slab_path) {
                  T* d_rhs2_t = ctx.arena().alloc<T>(R_tot);
                  bool first_s = true;
                  for (const EkSlabDesc& sb : host_slabs) {
                    blas::gemv<T>(ctx, blas::Transpose::kNoTrans, R_tot, sb.K, T(1),
                                  d_A_r + R_tot * sb.col0, sb.K, d_g_geo_tilde + sb.col0,
                                  first_s ? T(0) : T(1), d_rhs2_t);
                    first_s = false;
                  }
                  if (!first_s) {
                    cast_vec_kernel<T, double><<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
                        d_rhs2_t, d_rhs2_f64, R_tot);
                  }
                } else {
                  DeviceArenaScope rdot_scope(ctx.arena());
                  constexpr unsigned int kSplitR = 16;
                  double* d_rdot_part = ctx.arena().alloc<double>(R_tot * kSplitR * 2);
                  const dim3 rgrid(kSplitR, static_cast<unsigned int>(R_tot));
                  ring_mat_2vec_partials_kernel<T, T, kSplitR>
                      <<<rgrid, kBlockThreads, 0, ctx.stream()>>>(
                          d_A_r, R_tot, P, P, d_g_geo_tilde, nullptr, /*need_uprev=*/false,
                          d_rdot_part);
                  accumulate_row_dot_partials_f64_kernel
                      <<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
                          d_rdot_part, R_tot, kSplitR, /*need_uprev=*/false, /*overwrite=*/false,
                          d_rhs2_f64, nullptr);
                }
                if (ps_clip_reweighted) {
                  robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
                      <<<1, kBlockThreads, 0, ctx.stream()>>>(d_rhs2_f64, d_ps_q, d_ps_u, r,
                                                              d_rhs2_f64);
                }
                gw_factor.solve_vec_f64(ctx, d_rhs2_f64, d_c2, d_info_, d_c2_f64);
                if (ps_clip_reweighted) {
                  T* d_c2_mapped = ctx.arena().alloc<T>(R_tot);
                  robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T>
                      <<<1, kBlockThreads, 0, ctx.stream()>>>(
                          ConstDeviceMatrixView<T>(d_c2, 1, R_tot, R_tot), d_ps_q, d_ps_u,
                          DeviceMatrixView<T>(d_c2_mapped, 1, R_tot, R_tot));
                  d_c2_bp = d_c2_mapped;
                }
              }
              if (use_packed_slab_path) {
                double* d_v2_part =
                    ctx.arena().alloc<double>(std::max<std::uint32_t>(total_slab_tiles, 1u));
                ekspring_slabs_backproj_vjp_u2_kernel<T>
                    <<<total_slab_tiles, kBlockThreads, 0, ctx.stream()>>>(
                        d_A_r, R_tot, d_slabs, host_slabs.size(), d_c2_bp, d_g_geo_tilde,
                        inv_one_m_alpha, d_m_inv_sqrt, d_u2_unw, d_v2_part);
                reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                    d_v2_part, total_slab_tiles, 1, d_scalars_.data());
              } else {
                double* d_v2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
                ekspring_mat_backproj_vjp_u2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                    ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_c2_bp, d_g_geo_tilde,
                    inv_one_m_alpha, d_m_inv_sqrt, d_u2_unw, d_v2_part);
                reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                    d_v2_part, p_blk, 1, d_scalars_.data());
              }
            }
            double h_v2_sq = 0.0;
            d_scalars_.download(&h_v2_sq, 1, ctx.stream());
            ctx.synchronize();
            v2_feff = std::sqrt(std::max(h_v2_sq, 0.0));
          }
        } else {
          // Legacy PR #50 single-slot `F2_bar` path (100% preserved when `geodesic_full_batch_vjp=false`):
          T* d_F2_bar = ctx.arena().alloc<T>(r);
          center_scale_1d_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(d_f2, r, inv_sqrt_r, d_F2_bar);
          if (ps_clip_reweighted || r2_cur_ps_clipped) {
            robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_F2_bar, d_ps_q, d_ps_u, r, d_F2_bar);
          }

          double* d_gw_c2_f64 = ctx.arena().alloc<double>(R_act);
          if (use_ring) {
            double* d_rhs2_f64 = ctx.arena().alloc_zero<double>(R_act, ctx.stream());
            ring_place_geo_rhs_f64_kernel<T><<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_F2_bar, ring_sw_cur, r, ring_s_cur * r, d_rhs2_f64);
            gw_factor.solve_vec_f64(ctx, d_rhs2_f64, d_c2, d_info_, d_c2_f64);
            T* d_c2_weighted = ctx.arena().alloc<T>(R_act);
            ring_scale_by_sw_kernel<T><<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_c2_f64, d_ring_sw, r, R_act, d_c2_weighted);
            double* d_u2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
            ekspring_ring_backproj_u2_kernel<T, RingElemT>
                <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                    d_ring_A_.data(), R_act, P, ring_ld_, d_c2_weighted, d_m_inv_sqrt, d_u2_unw,
                    d_u2_part);
            reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_u2_part, p_blk, 1, d_scalars_.data());
          } else {
            const T* d_f2_solve_rhs = d_F2_bar;
            if (use_r2_aug) {
              T* d_F2_bar_tot = ctx.arena().alloc<T>(R_tot);
              round2_detail::r2_pad_scale_f2_kernel<T><<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_F2_bar, r, R_tot, 1.0 / r2_sqrt_beta0, d_F2_bar_tot);
              d_f2_solve_rhs = d_F2_bar_tot;
            }

            gw_factor.solve_vec(ctx, d_f2_solve_rhs, d_c2, d_info_, d_c2_f64);
            const T* d_c2_bp = d_c2;
            if (ps_clip_reweighted) {
              T* d_c2_mapped = ctx.arena().alloc<T>(R_tot);
              robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T>
                  <<<1, kBlockThreads, 0, ctx.stream()>>>(
                      ConstDeviceMatrixView<T>(d_c2, 1, R_tot, R_tot), d_ps_q, d_ps_u,
                      DeviceMatrixView<T>(d_c2_mapped, 1, R_tot, R_tot));
              d_c2_bp = d_c2_mapped;
            }

            if (use_packed_slab_path) {
              double* d_u2_part =
                  ctx.arena().alloc<double>(std::max<std::uint32_t>(total_slab_tiles, 1u));
              ekspring_slabs_backproj_u2_kernel<T>
                  <<<total_slab_tiles, kBlockThreads, 0, ctx.stream()>>>(
                      d_A_r, R_tot, d_slabs, host_slabs.size(), d_c2_bp, d_m_inv_sqrt, d_u2_unw,
                      d_u2_part);
              reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                  d_u2_part, total_slab_tiles, 1, d_scalars_.data());
            } else {
              double* d_u2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
              ekspring_mat_backproj_u2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_c2_bp, d_m_inv_sqrt, d_u2_unw,
                  d_u2_part);
              reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                  d_u2_part, p_blk, 1, d_scalars_.data());
            }
          }
          blas::gemv<double>(ctx, blas::Transpose::kNoTrans, R_act, R_act, 1.0, d_gw_sym_.data(),
                             R_act, d_c2_f64, 0.0, d_gw_c2_f64);
          small_vec_norm_f64_kernel<double>
              <<<1, kBlockThreads, 0, ctx.stream()>>>(d_gw_c2_f64, R_act, d_scalars_.data() + 1);
          double h_g2[2]{0.0, 0.0};
          d_scalars_.download(h_g2, 2, ctx.stream());
          ctx.synchronize();

          v2_feff = std::sqrt(std::max(one_m_alpha * h_g2[0] + alpha_t * h_g2[1], 0.0));
        }

        if (geo_valid) {
          const double geo_scale = std::min(1.0, (cfg_.geodesic_max_ratio * delta1_feff_norm) /
                                                     std::max(0.5 * v2_feff, 1.0e-30));

          T* d_delta2 = ctx.arena().alloc<T>(P);
          if (use_packed_slab_path) {
            if (curv_.total_kron_elems_ > 0) {
              blas::scal<T>(ctx, curv_.total_kron_elems_, static_cast<T>(geo_scale), d_u2_unw);
              curv_.lift_from_packed_eigenbasis(ctx, d_u2_unw, d_delta2);
            }
            const std::size_t nnk = curv_.host_nonkron_indices_.size();
            if (nnk > 0) {
              const unsigned int nk_blk =
                  static_cast<unsigned int>((nnk + kBlockThreads - 1) / kBlockThreads);
              scatter_scaled_nonkron_kernel<T><<<nk_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_u2_unw + curv_.total_kron_elems_, geo_scale, curv_.d_nonkron_indices_.data(),
                  nnk, d_delta2);
            }
          } else {
            blas::scal<T>(ctx, P, static_cast<T>(geo_scale), d_u2_unw);
            curv_.lift_from_eigenbasis(ctx, d_u2_unw, d_delta2);
          }

          geo_diag.accel_scale = geo_scale;
          geo_diag.d2_norm_sq = (geo_scale * v2_feff) * (geo_scale * v2_feff);

          const bool geo_guard_enabled =
              has_guard_cb && (cfg_.geodesic_compare_tangent || cfg_.adaptive_fs_tr ||
                               cfg_.geodesic_guard.min_ess > 0.0 ||
                               cfg_.geodesic_guard.max_defect > 0.0);
          if (!geo_guard_enabled) {
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_delta1, 1.0, d_delta2, 0.5, d_delta_theta, P);
            delta_theta_modified = true;
            geo_diag.step_fraction = 1.0;
            geo_diag.ess = 1.0;
            geo_diag.defect = 0.0;
            geo_diag.backtracks = 0;
          } else {
            T* d_p2_try = ctx.arena().alloc<T>(P);
            T* d_lp2_try = ctx.arena().alloc<T>(n_guard);
            const T* d_lp0_src = guard_lp0_cached;
            T* d_lp0_alloc = (d_lp0_src == nullptr) ? ctx.arena().alloc<T>(n_guard) : nullptr;
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_delta1, 1.0, d_delta2, 0.5, d_p2_try, P);

            T* d_p1_try = cfg_.geodesic_compare_tangent ? ctx.arena().alloc<T>(P) : nullptr;
            T* d_lp1_try = cfg_.geodesic_compare_tangent ? ctx.arena().alloc<T>(n_guard) : nullptr;
            if (cfg_.geodesic_compare_tangent) {
              linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_params_inout, 1.0, d_delta1, 1.0, d_p1_try, P);
            }

            if (guard_multi_fn) {
              const T* pts[3];
              T* lps[3];
              std::size_t npts = 0;
              if (d_lp0_src == nullptr) {
                pts[npts] = d_params_inout;
                lps[npts] = d_lp0_alloc;
                ++npts;
                d_lp0_src = d_lp0_alloc;
              }
              pts[npts] = d_p2_try;
              lps[npts] = d_lp2_try;
              ++npts;
              if (cfg_.geodesic_compare_tangent) {
                pts[npts] = d_p1_try;
                lps[npts] = d_lp1_try;
                ++npts;
              }
              guard_multi_fn(ctx, npts, pts, lps);
            } else {
              if (d_lp0_src == nullptr) {
                guard_single_fn(ctx, d_params_inout, d_lp0_alloc);
                d_lp0_src = d_lp0_alloc;
              }
              guard_single_fn(ctx, d_p2_try, d_lp2_try);
              if (cfg_.geodesic_compare_tangent) {
                guard_single_fn(ctx, d_p1_try, d_lp1_try);
              }
            }

            std::vector<T> h_lp0(n_guard), h_lp2(n_guard), h_lp1;
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp0.data(), d_lp0_src, n_guard * sizeof(T),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp2.data(), d_lp2_try, n_guard * sizeof(T),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            if (cfg_.geodesic_compare_tangent) {
              h_lp1.resize(n_guard);
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp1.data(), d_lp1_try, n_guard * sizeof(T),
                                                  cudaMemcpyDeviceToHost, ctx.stream()));
            }
            if (!use_oos_guard) ensure_lin_downloaded();
            ctx.synchronize();

            double ess2 = 0.0, def2 = 1.0e30;
            const bool ok2 = eval_sub_metrics(h_lp0, h_lp2, ess2, def2);
            const bool ess_ok =
                (cfg_.geodesic_guard.min_ess <= 0.0) || (ess2 >= cfg_.geodesic_guard.min_ess);
            const bool def_ok =
                (cfg_.geodesic_guard.max_defect <= 0.0) || (def2 <= cfg_.geodesic_guard.max_defect);
            bool accept_geo = ok2 && ess_ok && def_ok;

            bool ok1 = false;
            double ess1 = 0.0, def1 = 1.0e30;
            if (cfg_.geodesic_compare_tangent) {
              ok1 = eval_sub_metrics(h_lp0, h_lp1, ess1, def1);
              const bool abs_ok = ok2 && ess_ok && def_ok;
              accept_geo =
                  ok2 && (ess2 >= 0.5) &&
                  (!ok1 || ((def2 <= def1 * 1.05 + 1.0e-3) && (ess2 >= 0.95 * ess1) &&
                            (abs_ok || (def2 < def1 && ess2 >= 0.98 * ess1))));
            }

            geo_diag.step_fraction = 1.0;
            if (accept_geo) {
              linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_delta1, 1.0, d_delta2, 0.5, d_delta_theta, P);
              delta_theta_modified = true;
              geo_diag.ess = ess2;
              geo_diag.defect = def2;
              geo_diag.backtracks = 0;
              has_exec_metrics = true;
              exec_ok = ok2;
              exec_ess = ess2;
              exec_def = def2;
            } else {
              geo_diag.accel_scale = 0.0;
              geo_diag.backtracks = 1;
              if (cfg_.geodesic_compare_tangent) {
                geo_diag.ess = ess1;
                geo_diag.defect = def1;
                has_exec_metrics = true;
                exec_ok = ok1;
                exec_ess = ess1;
                exec_def = def1;
              } else {
                geo_diag.ess = ess2;
                geo_diag.defect = def2;
                has_exec_metrics = true;
                exec_ok = ok2;
                exec_ess = ess2;
                exec_def = def2;
              }
            }
          }
        }
      }
    }

    // Unified Manifold-Defect Adaptive FS Trust-Region probe for K=1 (or skipped K=2):
    if (run_adaptive_fs && !has_exec_metrics) {
      DeviceArenaScope afs_scope(ctx.arena());
      T* d_p1_try = ctx.arena().alloc<T>(P);
      T* d_lp1_try = ctx.arena().alloc<T>(n_guard);
      const T* d_lp0_src = guard_lp0_cached;
      T* d_lp0_alloc = (d_lp0_src == nullptr) ? ctx.arena().alloc<T>(n_guard) : nullptr;
      linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, 1.0, d_delta1, 1.0, d_p1_try, P);
      if (guard_multi_fn) {
        if (d_lp0_src != nullptr) {
          const T* p1[1] = {d_p1_try};
          T* lp1[1] = {d_lp1_try};
          guard_multi_fn(ctx, 1, p1, lp1);
        } else {
          const T* p2[2] = {d_params_inout, d_p1_try};
          T* lp2[2] = {d_lp0_alloc, d_lp1_try};
          guard_multi_fn(ctx, 2, p2, lp2);
          d_lp0_src = d_lp0_alloc;
        }
      } else {
        if (d_lp0_src == nullptr) {
          guard_single_fn(ctx, d_params_inout, d_lp0_alloc);
          d_lp0_src = d_lp0_alloc;
        }
        guard_single_fn(ctx, d_p1_try, d_lp1_try);
      }
      std::vector<T> h_lp0(n_guard), h_lp1(n_guard);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp0.data(), d_lp0_src, n_guard * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp1.data(), d_lp1_try, n_guard * sizeof(T),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      if (!use_oos_guard) ensure_lin_downloaded();
      ctx.synchronize();
      exec_ok = eval_sub_metrics(h_lp0, h_lp1, exec_ess, exec_def);
      has_exec_metrics = true;
      geo_diag.ess = exec_ess;
      geo_diag.defect = exec_def;
    }

    if (cfg_.adaptive_fs_tr && has_exec_metrics) {
      const double target_def = cfg_.adaptive_fs_target_defect;
      const double min_ess_tr = cfg_.adaptive_fs_min_ess;
      if (!exec_ok || exec_def > 2.0 * target_def || exec_ess < min_ess_tr) {
        next_adaptive_nc =
            std::max(cfg_.adaptive_fs_nc_min, adaptive_nc_ * cfg_.adaptive_fs_shrink);
        if (!exec_ok || exec_ess < 0.5 || exec_def > 4.0 * target_def) {
          if (!delta_theta_modified) {
            scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_delta1, 0.5, d_delta_theta, P);
            delta_theta_modified = true;
          } else {
            blas::scal<T>(ctx, P, static_cast<T>(0.5), d_delta_theta);
          }
          geo_diag.step_fraction *= 0.5;
        }
      } else if (exec_def < 0.75 * target_def &&
                 exec_ess >= std::min(0.99, min_ess_tr + 0.04) && s_k < 0.99) {
        next_adaptive_nc =
            std::min(cfg_.adaptive_fs_nc_max, adaptive_nc_ * cfg_.adaptive_fs_grow);
      }
    }

    if (has_weight_decay) {
      if (!delta_theta_modified) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_delta_theta, d_delta1, P * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      DeviceArenaScope wd_scope(ctx.arena());
      T* d_w_wd = ctx.arena().alloc<T>(P);
      if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
        build_spherical_isotropy_target_gpu<T>(ctx, d_params_inout, blocks_, P, d_w_wd);
      } else {
        const bool use_anchor =
            (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor) &&
            (d_anchor_params_.size() == P);
        build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_params_inout, d_wd_mask_.data(), use_anchor ? d_anchor_params_.data() : nullptr,
            use_anchor, P, d_w_wd);
      }
      const double wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
      blas::axpy<T>(ctx, P, static_cast<T>(-wd_coeff), d_w_wd, d_delta_theta);
      delta_theta_modified = true;
    }

    if (has_det_wd) {
      if (!delta_theta_modified) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_delta_theta, d_delta1, P * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      const double dw_coeff = std::min(eff_lr * cfg_.det_weights_wd, 0.5);
      for (const auto& sp : det_weight_spans_) {
        if (sp.second > 0 && sp.first + sp.second <= P) {
          blas::axpy<T>(ctx, sp.second, static_cast<T>(-dw_coeff), d_params_inout + sp.first,
                        d_delta_theta + sp.first);
        }
      }
      delta_theta_modified = true;
    }
  }

  // ---------------------------------------------------------------------------
  // #4. Optional FS-SGLD Noise in EKFAC Eigenbasis (normalized to exact FS/hybrid-KL
  //     radius; strictly injected into `d_delta_theta` ONLY, NEVER into `d_velocity_`!)
  // ---------------------------------------------------------------------------
  double actual_fs_sgld_radius = 0.0;
  if (!oos_invalid && cfg_.robust.fs_sgld && sgdr.sigma_fs > 0.0 && nc_t > 0.0 && P > 0) {
    double fs_noise_radius = sgdr.sigma_fs * std::sqrt(nc_t);
    if (cfg_.robust.fs_sgld_max_radius > 0.0) {
      fs_noise_radius = std::min(fs_noise_radius, cfg_.robust.fs_sgld_max_radius);
    }
    if (fs_noise_radius > 1.0e-15) {
      // Allocate `d_delta_theta` in outer `scope` BEFORE opening `ns_scope` so it remains live
      // for `check_vec_all_finite_gpu` and `ekspring_commit_delta_vel_kernel` after `ns_scope` exits!
      if (!delta_theta_modified && d_delta_theta == nullptr) {
        d_delta_theta = ctx.arena().alloc<T>(P);
      }
      DeviceArenaScope ns_scope(ctx.arena());
      T* d_z_noise = ctx.arena().alloc<T>(P);
      T* d_u_noise_unw = ctx.arena().alloc<T>(P);
      T* d_xi_noise = ctx.arena().alloc<T>(P);
      const unsigned int nb_z = calc_reduce_blocks((P + 1) / 2);
      double* d_z_part = ctx.arena().alloc<double>(nb_z);
      const std::uint64_t seed_mix =
          cfg_.robust.fs_sgld_seed ^ (rng_seed_ * 0x9E3779B97F4A7C15ULL);
      robust_detail::ekspring_draw_eigenbasis_noise_kernel<T>
          <<<nb_z, kBlockThreads, 0, ctx.stream()>>>(
              P, seed_mix, static_cast<std::uint64_t>(t), d_m_inv_sqrt, d_z_noise, d_u_noise_unw,
              d_z_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_z_part, nb_z, 1,
                                                                        d_scalars_.data());

      // Exact `||A_r z||_2^2` for exact hybrid-KL / FS radius matching:
      if (R_tot > 0) {
        double* d_ar_z = ctx.arena().alloc<double>(R_tot);
        if (use_packed_slab_path) {
          robust_detail::ekspring_slabs_row_dot_1vec_kernel<T, EkSlabDesc>
              <<<static_cast<unsigned int>(R_tot), kBlockThreads, 0, ctx.stream()>>>(
                  d_A_r, R_tot, d_slabs, host_slabs.size(), d_z_noise, d_ar_z);
        } else {
          robust_detail::ekspring_mat_row_dot_1vec_kernel<T>
              <<<static_cast<unsigned int>(R_tot), kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_z_noise, d_ar_z);
        }
        if (ps_clip_reweighted) {
          robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
              <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_z, d_ps_q, d_ps_u, R_tot, d_ar_z);
        }
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_z, R_tot, d_scalars_.data() + 1);
      } else {
        FERMINET_CUDA_CHECK(
            cudaMemsetAsync(d_scalars_.data() + 1, 0, sizeof(double), ctx.stream()));
      }

      double h_nq[2]{0.0, 0.0};
      d_scalars_.download(h_nq, 2, ctx.stream());
      ctx.synchronize();
      const double z_sq = std::max(h_nq[0], 0.0);
      const double ar_z_sq = std::max(h_nq[1], 0.0);
      double q_noise = one_m_alpha * z_sq + alpha_t * ar_z_sq;
      if (cfg_.trust_region_mode == ferminet::opt::TrustRegionMetric::SubspaceKl ||
          cfg_.trust_region_mode == ferminet::opt::TrustRegionMetric::FubiniStudy ||
          cfg_.trust_region_mode == ferminet::opt::TrustRegionMetric::FubiniStudyPure) {
        if (ar_z_sq > 1.0e-30) q_noise = ar_z_sq;
      } else if (cfg_.trust_region_mode == ferminet::opt::TrustRegionMetric::EkfacKl ||
                 cfg_.trust_region_mode == ferminet::opt::TrustRegionMetric::Precond) {
        q_noise = z_sq;
      }

      if (std::isfinite(q_noise) && q_noise > 1.0e-30) {
        const double noise_scale = fs_noise_radius / std::sqrt(q_noise);
        if (use_packed_slab_path) {
          if (curv_.total_kron_elems_ > 0) {
            curv_.lift_from_packed_eigenbasis(ctx, d_u_noise_unw, d_xi_noise);
          }
          const std::size_t nnk = curv_.host_nonkron_indices_.size();
          if (nnk > 0) {
            const unsigned int nk_blk =
                static_cast<unsigned int>((nnk + kBlockThreads - 1) / kBlockThreads);
            scatter_scaled_nonkron_kernel<T><<<nk_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_u_noise_unw + curv_.total_kron_elems_, 1.0, curv_.d_nonkron_indices_.data(), nnk,
                d_xi_noise);
          }
        } else {
          curv_.lift_from_eigenbasis(ctx, d_u_noise_unw, d_xi_noise);
        }

        if (!delta_theta_modified) {
          scale_copy_vec_kernel<T>
              <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_raw, scale_1, d_delta_theta, P);
        }
        blas::axpy<T>(ctx, P, static_cast<T>(noise_scale), d_xi_noise, d_delta_theta);
        delta_theta_modified = true;
        actual_fs_sgld_radius = fs_noise_radius;
      }
    }
  }

  const double max_t_val = std::is_same_v<T, float> ? 3.0e38 : 1.0e308;
  const double v_raw_norm = std::sqrt(std::max(v_raw_norm_sq, 0.0));
  bool finite_ok = !oos_invalid && std::isfinite(loss_re) && std::isfinite(scale_1) &&
                   std::isfinite(s_buf) && (h_sc[8] < 0.5) && std::isfinite(v_raw_norm_sq) &&
                   (std::abs(s_buf) * v_raw_norm < max_t_val);
  if (finite_ok) {
    if (delta_theta_modified) {
      finite_ok = check_vec_all_finite_gpu<T>(ctx, d_delta_theta, P, d_info_);
    } else {
      finite_ok = (std::abs(scale_1) * v_raw_norm < max_t_val);
    }
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = clipped_variance;
  st.learning_rate = eff_lr;
  st.damping = lam_t;
  st.momentum = mu_t;
  st.alpha = alpha_t;
  st.trust_scale = s_k;
  st.buffer_scale = s_buf;
  st.norm_constraint = nc_t;
  st.step_norm = step_norm;
  st.fs_norm_sq = ar_uk_sq;
  st.precond_norm_sq = q_metric;
  st.oos_fs_norm = oos_fs_norm;
  st.ps_clip_ess_ratio = ps_clip_ess_ratio;
  st.prime_rho_range = prime_rho_range;
  st.prime_cos_theta = prime_cos_theta;
  st.prime_d_eff = prime_d_eff;
  st.ms_sr_lambda_bar = ms_sr_lambda_bar;
  st.fs_sgld_radius = actual_fs_sgld_radius;
  st.rnc = geo_diag;

  if (finite_ok) {
    if (cfg_.adaptive_fs_tr) {
      adaptive_nc_ = next_adaptive_nc;
    }
    if (P > 0) {
      if (delta_theta_modified) {
        ekspring_commit_delta_vel_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_params_inout, d_velocity_.data(), d_delta_theta, d_v_raw, s_buf, P);
      } else {
        ekspring_commit_params_vel_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_params_inout, d_velocity_.data(), d_v_raw, scale_1, s_buf, P);
      }
      // O(1) ping-pong swap commits the newly updated EKFAC EMA with zero D2D copies!
      std::swap(d_ekfac_diag_ema_, d_ekfac_ema_backup_);
      if (use_ring) {
        ring_len_ = ring_L;
        ring_next_slot_ = (ring_s_cur + 1) % eff_ring_slots_;
        ring_last_id_w_ = id_w;
        const double eta_eff_step = eff_lr * s_k;
        const double fs_live =
            (oos_fs_norm > 0.0) ? oos_fs_norm : (eta_eff_step * std::sqrt(std::max(ar_uk_sq, 0.0)));
        last_step_fs_norm_ = fs_live;
        if (ring_s_cur < ring_step_fs_sq_.size()) {
          ring_step_fs_sq_[ring_s_cur] = fs_live * fs_live;
        }
      }
    }
    // Round-2 #R3: update Directional-SNR trust-region EMA state on committed step:
    if (r2_eff.snr_trust_region) {
      double cos_t = std::numeric_limits<double>::quiet_NaN();
      if (need_snr_cos && h_sc[0] > 1.0e-30 && h_sc[10] > 1.0e-30) {
        cos_t = h_sc[9] / std::sqrt(h_sc[0] * h_sc[10]);
      }
      const double kappa_oos =
          (q_fs_oos > 0.0 && q_feff > 0.0)
              ? (std::sqrt(q_fs_oos) / std::max(std::sqrt(q_feff), 1.0e-12))
              : 0.0;
      const double r_spike_cur = r2_eff.two_way_damping ? r2_state_.last_r_spike : 1.0;
      round2_detail::update_snr_trust_region_host(cos_t, kappa_oos, r_spike_cur, r2_eff,
                                                  r2_state_);
    }
    // Round-2 #R1: commit current unwhitened eigenbasis slot & accumulate geodesic FS travel:
    if (use_r2_hist && hist_ring_cap > 0) {
      const double step_fs =
          (oos_fs_norm > 0.0 && std::isfinite(oos_fs_norm)) ? oos_fs_norm : delta1_feff_norm;
      const double fs_inc = std::isfinite(step_fs) ? std::max(step_fs, 0.0) : 0.0;
      hist_slot_fs_[hist_head_] = fs_inc;
      for (std::size_t m = 0; m < n_prev_hist; ++m) {
        const std::size_t sidx = (hist_head_ + hist_ring_cap - 1 - m) % hist_ring_cap;
        hist_slot_fs_[sidx] += fs_inc;
      }
      hist_head_ = (hist_head_ + 1) % hist_ring_cap;
      hist_count_ = std::min(hist_count_ + 1, hist_keep_prev);
    }
    st.r2_history_slots = use_r2_hist ? static_cast<int>(H_cur) : 0;
    st.r2_cos_ema = r2_state_.cos_initialized ? r2_state_.cos_ema : 0.0;
    st.r2_r_spike = r2_state_.initialized ? r2_state_.last_r_spike : 1.0;
    st.r2_r_prog = r2_state_.initialized ? r2_state_.last_r_prog : 1.0;
    ++step_;
  } else {
    if (cfg_.adaptive_fs_tr && adaptive_nc_ > 0.0) {
      adaptive_nc_ = std::max(cfg_.adaptive_fs_nc_min, adaptive_nc_ * cfg_.adaptive_fs_shrink);
    }
    // `d_ekfac_diag_ema_` was never overwritten: zero rollback copy needed!
    ekfac_step_ = ekfac_step_backup;
    adaptive_var_ = adaptive_var_backup;
    r2_state_ = r2_state_backup;
    prime_mu_ = prime_mu_backup;
    last_ms_lambda_ = last_ms_lambda_backup;
    flush_history();
    if (use_ring) flush_ring();
    st.nan_rolled_back = true;
  }

  return st;
}

template <typename T>
void GpuEkSpringOptimizer<T>::warmup_curvature(CudaContext& ctx,
                                               const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
                                               bool refresh_eigenbases) {
  ctx.bind_device();
  if (!initialized_ || d_kfac_diag_.size() != num_params_) {
    init(ctx, num_params_, nullptr);
  }
  if (!kfac_inputs.empty()) {
    curv_.update_ema(ctx, kfac_inputs, cfg_.cov_ema_decay);
  }
  if (refresh_eigenbases) {
    curv_.update_eigenbases(ctx);
    curv_.extract_kfac_diag(ctx, d_kfac_diag_.data());
    flush_history();
    flush_ring();
  }
}

template <typename T>
void GpuEkSpringOptimizer<T>::warmup_curvature_from_scores(CudaContext& ctx,
                                                           ConstDeviceMatrixView<T> d_O_sub_r_x_p,
                                                           bool refresh_eigenbases) {
  ctx.bind_device();
  if (!initialized_ || d_kfac_diag_.size() != num_params_) {
    init(ctx, num_params_, nullptr);
  }
  if (d_O_sub_r_x_p.rows() > 0 && d_O_sub_r_x_p.cols() == num_params_) {
    curv_.update_ema_from_centered_scores(ctx, d_O_sub_r_x_p, cfg_.cov_ema_decay);
  }
  if (refresh_eigenbases) {
    curv_.update_eigenbases(ctx);
    curv_.extract_kfac_diag(ctx, d_kfac_diag_.data());
    flush_history();
    flush_ring();
  }
}

template <typename T>
void GpuEkSpringOptimizer<T>::flush_ring() noexcept {
  ring_len_ = 0;
  ring_next_slot_ = 0;
  ring_last_id_w_ = -1.0;
  last_step_fs_norm_ = 0.0;
  ring_step_fs_sq_.clear();
  ring_m_diag_ref_valid_ = false;
}

template <typename T>
void GpuEkSpringOptimizer<T>::reset_velocity(CudaContext& ctx) {
  if (num_params_ > 0 && d_velocity_.size() == num_params_) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_velocity_.data(), 0, num_params_ * sizeof(T), ctx.stream()));
  }
  flush_history();
  flush_ring();
  r2_state_.cos_initialized = false;
  r2_state_.cos_ema = 0.0;
  prime_mu_ = -1.0;
  pending_prime_mu_ = -1.0;
  has_pending_prime_mu_ = false;
}

template <typename T>
std::vector<SecondOrderCandidateOut> GpuEkSpringOptimizer<T>::prepare_and_generate_candidates(
    CudaContext& ctx,
    const T* d_params,
    const T* d_grad_all,
    ConstDeviceMatrixView<T> d_O_sub_r_x_p,
    const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
    std::size_t full_batch_walkers,
    double loss_re,
    double clipped_variance,
    const std::vector<SecondOrderCandidateSpec>& specs,
    T* const* d_deltas_out,
    T* const* d_vels_out,
    T* d_precond_grad_out,
    const T* d_sub_local_energy) {
  ctx.bind_device();
  const std::size_t P = d_O_sub_r_x_p.cols();
  const std::size_t r = d_O_sub_r_x_p.rows();
  const std::size_t M = specs.size();
  std::vector<SecondOrderCandidateOut> results(M);
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (!initialized_ || d_velocity_.size() != P) {
    init(ctx, P, d_params);
  }
  if (P == 0 || r == 0) return results;

  if (d_scalars_.size() < 16) d_scalars_.resize(16, false, ctx.stream());
  if (d_info_.size() < 4) d_info_.resize(4, false, ctx.stream());
  if (d_ekfac_ema_backup_.size() != P) d_ekfac_ema_backup_.resize(P, false, ctx.stream());

  const std::int64_t t = step_;
  const auto sgdr =
      ferminet::opt::eval_sgdr_schedule(t, cfg_.robust.total_iterations, cfg_.robust);
  const double eff_lr =
      cfg_.lr.eval(t) * cfg_.step_scale * sgdr.lr_mult * (lc_ov_.active ? lc_ov_.lr_mult : 1.0);
  const double alpha_raw = lc_ov_.active ? lc_ov_.alpha_eff : cfg_.alpha.eval(t);
  const double alpha_t = std::clamp(alpha_raw, 1.0e-7, 1.0 - 1.0e-6);
  const double one_m_alpha = 1.0 - alpha_t;
  const double rho_t = one_m_alpha / alpha_t;
  double mu_t = (t == 0) ? 0.0 : cfg_.momentum.eval(t);
  const bool use_prime = cfg_.robust.prime_momentum && r > 0;
  const bool use_ps_clip = (lc_ov_.active ? lc_ov_.use_ps_clip : cfg_.robust.ps_clip) && r > 0;
  const double ps_c_o = lc_ov_.active ? lc_ov_.ps_clip_c_o : cfg_.robust.ps_clip_c_o;
  const double ps_c_e = lc_ov_.active ? lc_ov_.ps_clip_c_e : cfg_.robust.ps_clip_c_e;

  // Lazy Kronecker covariance & eigenbasis refresh (+ `CK-EKFAC`):
  const bool use_ck = cfg_.centered_marginal_kfac;
  const bool eig_missing = !curv_.eigenbases_ready();
  if (use_ck) {
    if (r > 0 && P > 0 && (eig_missing || cfg_.should_update_cov(t))) {
      curv_.update_ema_from_centered_scores(ctx, d_O_sub_r_x_p, cfg_.cov_ema_decay);
    }
  } else if (!kfac_inputs.empty() && full_batch_walkers > 0 && (eig_missing || cfg_.should_update_cov(t))) {
    curv_.update_ema(ctx, kfac_inputs, cfg_.cov_ema_decay);
  }
  if (eig_missing || cfg_.should_update_eig(t)) {
    curv_.update_eigenbases(ctx);
    curv_.extract_kfac_diag(ctx, d_kfac_diag_.data());
    flush_history();
    flush_ring();
  }

  DeviceArenaScope scope(ctx.arena());
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int r_blk = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);

  // 1. Center & scale `O_sub [r, P]` and project into Kronecker eigenbasis ONCE (`U_r = O_bar_r P_k`):
  T* d_U_r = ctx.arena().alloc<T>(r * P);
  DeviceMatrixView<T> U_r_v(d_U_r, r, P, P);
  {
    DeviceArenaScope prep_scope(ctx.arena());
    T* d_mu = ctx.arena().alloc<T>(P);
    subsample_col_mean_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_O_sub_r_x_p, d_mu);
    const double denom_r =
        static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                   : std::max<std::size_t>(r, 1));
    const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, U_r_v);
  }
  curv_.project_batch_to_eigenbasis(ctx, U_r_v, U_r_v);

  // 2. Compute `ekfac_hat` -> ping-pong EMA backup (`d_ekfac_diag_ema_` stays untouched until commit!):
  const double beta_ek = cfg_.ekfac_ema_decay;
  const double bias_ek =
      (beta_ek > 0.0)
          ? std::max(1.0 - std::pow(beta_ek, static_cast<double>(ekfac_step_ + 1)), 1.0e-12)
          : 1.0;
  const double inv_bias_ek = 1.0 / bias_ek;

  double* d_ekfac_hat = ctx.arena().alloc<double>(P);
  double* d_diag_eig = ctx.arena().alloc<double>(P);
  double* d_m_cross = cfg_.use_pi_damping ? ctx.arena().alloc<double>(P) : nullptr;
  T* d_g_eig = ctx.arena().alloc<T>(P);
  T* d_v_eig = (t > 0) ? ctx.arena().alloc<T>(P) : nullptr;

  ekfac_sbatch_and_ema_pingpong_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      U_r_v, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), d_ekfac_hat, beta_ek,
      inv_bias_ek);
  const bool use_centered_pi =
      !use_ck && cfg_.use_ekfac && (cfg_.ekfac_mode == ferminet::opt::EkfacMode::CenteredShrink);
  if (cfg_.use_ekfac) {
    curv_.calibrate_ekfac_diag(ctx, d_ekfac_hat, d_kfac_diag_.data(), cfg_.ekfac_mode, d_diag_eig,
                               cfg_.centered_shrink_tau);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_eig, d_kfac_diag_.data(), P * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  curv_.project_2vecs_to_eigenbasis(ctx, d_grad_all, (t > 0) ? d_velocity_.data() : nullptr,
                                    d_g_eig, d_v_eig);

  // Optional EKFAC-preconditioned gradient `P_k M^{-1} P_k^T g` (for SLM basis):
  if (d_precond_grad_out != nullptr) {
    const double lam_ref =
        (M > 0) ? specs[M / 2].damping : current_base_damping(clipped_variance);
    const double id_w_ref = std::max(lam_ref + cfg_.l2_reg, 1.0e-30);
    if (cfg_.use_pi_damping) {
      curv_.compute_pi_damping_cross(ctx, d_kfac_diag_.data(), id_w_ref, d_m_cross, use_centered_pi);
    }
    DeviceArenaScope pg_scope(ctx.arena());
    T* d_pg_eig = ctx.arena().alloc<T>(P);
    ekspring_apply_m_inv_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_diag_eig, d_m_cross, d_g_eig, id_w_ref, cfg_.use_pi_damping, P, d_pg_eig);
    curv_.lift_from_eigenbasis(ctx, d_pg_eig, d_precond_grad_out);
  }

  if (M == 0) return results;

  // Optional shared WD target vector:
  const bool need_any_wd =
      (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None &&
       std::any_of(specs.begin(), specs.end(), [](const SecondOrderCandidateSpec& s) { return s.apply_wd; }));
  T* d_w_wd = nullptr;
  const double wd_coeff_base = need_any_wd ? std::min(eff_lr * cfg_.weight_decay, 0.5) : 0.0;
  if (need_any_wd) {
    d_w_wd = ctx.arena().alloc<T>(P);
    if (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceSpherical) {
      build_spherical_isotropy_target_gpu<T>(ctx, d_params, blocks_, P, d_w_wd);
    } else {
      const bool use_anchor =
          (cfg_.weight_decay_mode == ferminet::opt::WeightDecayMode::NullspaceAnchor) &&
          (d_anchor_params_.size() == P);
      build_wd_target_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params, d_wd_mask_.data(), use_anchor ? d_anchor_params_.data() : nullptr,
          use_anchor, P, d_w_wd);
    }
  }

  // Reusable per-candidate arena buffers:
  T* d_A_work = ctx.arena().alloc<T>(r * P);
  DeviceMatrixView<T> A_work_v(d_A_work, r, P, P);
  T* d_G_w = ctx.arena().alloc<T>(r * r);
  T* d_m_inv_sqrt = ctx.arena().alloc<T>(P);
  T* d_g_tilde = ctx.arena().alloc<T>(P);
  T* d_u_prev = ctx.arena().alloc<T>(P);
  double* d_ar_g_f64 = ctx.arena().alloc<double>(r);
  double* d_ar_uprev_f64 = ctx.arena().alloc<double>(r);
  double* d_rhs1_f64 = ctx.arena().alloc<double>(r);
  T* d_w1 = ctx.arena().alloc<T>(r);
  T* d_u_unw = ctx.arena().alloc<T>(P);
  T* d_v_raw = ctx.arena().alloc<T>(P);

  d_gw_sym_.resize(r * r, false, ctx.stream());
  d_gw_factor_.resize(r * r, false, ctx.stream());
  d_gw_eigs_.resize(r, false, ctx.stream());
  GpuSpdFactorF64 gw_factor;
  gw_factor.attach(d_gw_sym_.data(), d_gw_factor_.data(), d_gw_eigs_.data());

  const unsigned int rr_blk = static_cast<unsigned int>((r * r + kBlockThreads - 1) / kBlockThreads);
  std::vector<double> h_sub_el;
  if (use_ps_clip && d_sub_local_energy != nullptr) {
    std::vector<T> h_sub_el_t(r);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sub_el_t.data(), d_sub_local_energy, r * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    h_sub_el.resize(r);
    for (std::size_t i = 0; i < r; ++i) h_sub_el[i] = static_cast<double>(h_sub_el_t[i]);
  }

  // Evaluate the reference candidate FIRST when PRIME-SR or PS-Clip is active so PRIME-SR
  // computes a single consistent adaptive `mu_t` across candidates and EKFAC EMA backup is
  // protected once using the reference damping:
  std::vector<std::size_t> mom_indices;
  for (std::size_t i = 0; i < M; ++i) {
    if (specs[i].include_momentum) mom_indices.push_back(i);
  }
  const std::size_t m_ref =
      !mom_indices.empty() ? mom_indices[mom_indices.size() / 2] : (M / 2);
  std::vector<std::size_t> m_order;
  m_order.reserve(M);
  if ((use_prime || use_ps_clip) && M > 0) {
    m_order.push_back(m_ref);
    for (std::size_t i = 0; i < M; ++i) {
      if (i != m_ref) m_order.push_back(i);
    }
  } else {
    for (std::size_t i = 0; i < M; ++i) m_order.push_back(i);
  }

  double prime_rho_range = 0.0;
  double prime_cos_theta = 0.0;
  double prime_d_eff = 0.0;

  for (std::size_t ord = 0; ord < M; ++ord) {
    const std::size_t m = m_order[ord];
    const SecondOrderCandidateSpec& spec = specs[m];
    const double lam_m = spec.damping;
    const double id_w_m = std::max(lam_m + cfg_.l2_reg, 1.0e-30);
    const bool eval_prime_now = use_prime && (m == m_ref) && spec.include_momentum;
    const bool need_uprev_m = spec.include_momentum && (t > 0) && (mu_t != 0.0 || eval_prime_now);

    if (cfg_.use_pi_damping) {
      curv_.compute_pi_damping_cross(ctx, d_kfac_diag_.data(), id_w_m, d_m_cross, use_centered_pi);
    }
    const std::uint8_t* d_dmask = (d_diag_mask_.size() == P) ? d_diag_mask_.data() : nullptr;
    const double* d_dmult = (d_damp_mult_.size() == P) ? d_damp_mult_.data() : nullptr;
    ekspring_compute_m_and_proj_vecs_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_diag_eig, d_ekfac_hat, d_m_cross, d_dmask, d_dmult, d_g_eig, d_v_eig, id_w_m,
        cfg_.use_pi_damping, cfg_.diag_raw_ekfac, cfg_.use_ekfac, need_uprev_m, P, d_m_inv_sqrt,
        d_g_tilde, d_u_prev);

    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_A_work, d_U_r, r * P * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    {
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitK><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          A_work_v, d_m_inv_sqrt, d_g_tilde, d_u_prev, need_uprev_m, d_dot_part);
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitK, need_uprev_m, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
    }

    fast_gram_aat<T>(ctx, d_A_work, r, P, P, T(0), d_G_w, r, /*mirror_lower=*/false);

    DeviceArenaScope cand_m_scope(ctx.arena());
    double ps_clip_ess_ratio_m = 1.0;
    bool ps_clip_reweighted_m = false;
    double* d_ps_q = nullptr;
    double* d_ps_u = nullptr;
    if (use_ps_clip) {
      double* d_gdiag = ctx.arena().alloc<double>(r);
      robust_detail::extract_gram_diag_f64_kernel<T>
          <<<r_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_w, r, d_gdiag);
      std::vector<double> h_gdiag(r, 0.0);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_gdiag.data(), d_gdiag, r * sizeof(double),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();

      std::vector<double> h_s(r, 0.0);
      for (std::size_t i = 0; i < r; ++i) {
        h_s[i] = (h_gdiag[i] > 0.0) ? std::sqrt(static_cast<double>(r) * h_gdiag[i]) : 0.0;
      }
      const auto ps = robust_detail::compute_ps_clip_weights_host(
          nullptr, h_s.data(), h_sub_el.empty() ? nullptr : h_sub_el.data(), r,
          ps_c_o, ps_c_e, cfg_.robust.ps_clip_ess_min);
      ps_clip_ess_ratio_m = ps.ess_ratio;

      if (ps.any_downweighted) {
        ps_clip_reweighted_m = true;
        d_ps_q = ctx.arena().alloc<double>(r);
        d_ps_u = ctx.arena().alloc<double>(r);
        double* d_ps_wshift = ctx.arena().alloc<double>(r);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_q, ps.q.data(), r * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_u, ps.u.data(), r * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ps_wshift, ps.w_shift.data(), r * sizeof(double),
                                            cudaMemcpyHostToDevice, ctx.stream()));

        symmetrize_promote_upper_gram_f64_kernel<T><<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_w, d_gw_sym_.data(), d_gw_factor_.data(), r, 0.0);
        robust_detail::ps_clip_scale_gram_f64_kernel<<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_gw_sym_.data(), d_ps_q, r);
        {
          DeviceArenaScope rc_scope(ctx.arena());
          double* d_gqu = ctx.arena().alloc<double>(r);
          double* d_utgqu = ctx.arena().alloc<double>(1);
          blas::gemv<double>(ctx, blas::Transpose::kNoTrans, r, r, 1.0, d_gw_sym_.data(), r,
                             d_ps_u, 0.0, d_gqu);
          const unsigned int nb_r = calc_reduce_blocks(r);
          double* d_part_r = ctx.arena().alloc<double>(nb_r);
          dot_partials_f64_kernel<double>
              <<<nb_r, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, d_gqu, r, d_part_r);
          reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_r, nb_r, 1,
                                                                            d_utgqu);
          robust_detail::ps_clip_recenter_gram_f64_kernel<<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_gw_sym_.data(), nullptr, d_ps_u, d_gqu, d_utgqu, r, 0.0);
        }

        robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_g_f64, d_ps_q, d_ps_u, r, d_ar_g_f64);
        if (need_uprev_m) {
          robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
              <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ps_q, d_ps_u, r,
                                                      d_ar_uprev_f64);
        }
        if (m == m_ref && P > 0) {
          robust_detail::ps_clip_recompute_ekfac_ema_mat_kernel<T>
              <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_work, r, P, P), d_m_inv_sqrt, d_ps_q, d_ps_wshift,
                  beta_ek, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data());
        }
      }
    }

    if (eval_prime_now) {
      if (!ps_clip_reweighted_m) {
        symmetrize_promote_upper_gram_f64_kernel<T><<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_w, d_gw_sym_.data(), d_gw_factor_.data(), r, rho_t);
      }
      gw_factor.r = r;
      gw_factor.diag_reg = std::max(rho_t, 1.0e-30);
      gw_factor.finish_eigh_fallback(ctx);

      std::vector<double> h_sigma_gw(r, 0.0);
      d_gw_eigs_.download(h_sigma_gw.data(), r, ctx.stream());
      ctx.synchronize();
      for (double& sv : h_sigma_gw) sv = (std::isfinite(sv) && sv > 0.0) ? sv : 0.0;

      const double base_prime_mu =
          (prime_mu_ < 0.0) ? std::clamp(cfg_.momentum.eval(t), 0.0, cfg_.robust.prime_mu_max)
                            : prime_mu_;
      double prev_u_sq = 0.0;
      double h_dots[3]{0.0, 0.0, 0.0};
      std::vector<double> h_vt_aprev(r, 0.0);
      if (t > 0 && P > 0) {
        DeviceArenaScope pr_scope(ctx.arena());
        const unsigned int nb_p = calc_reduce_blocks(P);
        double* d_part_p = ctx.arena().alloc<double>(nb_p);
        dot_partials_f64_kernel<T>
            <<<nb_p, kBlockThreads, 0, ctx.stream()>>>(d_u_prev, nullptr, P, d_part_p);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part_p, nb_p, 1,
                                                                          d_scalars_.data());
        robust_detail::vec_pair_dots_f64_kernel<double, double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ar_g_f64, r,
                                                    d_scalars_.data() + 1);
        double* d_vt_aprev = ctx.arena().alloc<double>(r);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, r, r, 1.0, d_gw_factor_.data(), r,
                           d_ar_uprev_f64, 0.0, d_vt_aprev);
        double h_pr[4]{0.0, 0.0, 0.0, 0.0};
        d_scalars_.download(h_pr, 4, ctx.stream());
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_vt_aprev.data(), d_vt_aprev, r * sizeof(double),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        prev_u_sq = h_pr[0];
        h_dots[0] = h_pr[1];
        h_dots[1] = h_pr[2];
        h_dots[2] = h_pr[3];
      }
      const double rho_ref =
          (cfg_.robust.ms_sr && last_ms_lambda_ > 0.0) ? last_ms_lambda_ : rho_t;
      const auto pr = robust_detail::compute_prime_sr_momentum_host(
          h_sigma_gw, h_vt_aprev, prev_u_sq, h_dots[0], h_dots[1], h_dots[2], rho_ref,
          base_prime_mu, cfg_.robust);
      pending_prime_mu_ = pr.mu_new;
      has_pending_prime_mu_ = true;
      mu_t = (t == 0) ? 0.0 : pr.mu_new;
      prime_rho_range = pr.rho_range;
      prime_cos_theta = pr.cos_theta;
      prime_d_eff = pr.d_eff;
    } else if (ps_clip_reweighted_m) {
      gw_factor.factor_from_sym_f64(ctx, r, rho_t, cfg_.solver, d_info_);
    } else {
      gw_factor.factor(ctx, d_G_w, r, rho_t, cfg_.solver, d_info_, /*upper_only=*/true);
    }

    const double mu_m = (spec.include_momentum && t > 0) ? mu_t : 0.0;

    const double c_gain = (cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::UnitEma)
                              ? (rho_t * (1.0 - mu_m))
                              : ((cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::Calibrated)
                                     ? (1.0 + rho_t * (1.0 - mu_m))
                                     : (1.0 - mu_m));
    const double s_g = c_gain / rho_t;

    build_rhs1_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ar_g_f64, s_g, d_ar_uprev_f64, mu_m, r, d_rhs1_f64);
    gw_factor.solve_vec_f64(ctx, d_rhs1_f64, d_w1, d_info_);

    const T* d_w1_bp = d_w1;
    if (ps_clip_reweighted_m && r > 0) {
      T* d_w1_mapped = ctx.arena().alloc<T>(r);
      robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
          ConstDeviceMatrixView<T>(d_w1, 1, r, r), d_ps_q, d_ps_u,
          DeviceMatrixView<T>(d_w1_mapped, 1, r, r));
      d_w1_bp = d_w1_mapped;
    }

    double h_sc[4]{0.0, 0.0, 0.0, 0.0};  // [u_norm_sq, w1_norm_sq, v_raw_norm_sq, bad_flag]
    {
      DeviceArenaScope bp_scope(ctx.arena());
      double* d_u_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
      ekspring_mat_backproj_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          ConstDeviceMatrixView<T>(d_A_work, r, P, P), d_w1_bp, d_u_prev, mu_m, d_g_tilde, s_g,
          d_m_inv_sqrt, d_u_unw, d_u_part);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_u_part, p_blk, 1, d_scalars_.data());
      curv_.lift_from_eigenbasis(ctx, d_u_unw, d_v_raw);

      small_vec_norm_f64_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(d_w1, r, d_scalars_.data() + 1);
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data() + 2, 0, sizeof(int), ctx.stream()));
      const unsigned int nb = calc_reduce_blocks(P);
      double* d_npart = ctx.arena().alloc<double>(3 * nb);
      ekspring_norms_and_finite_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_v_raw, d_u_prev, d_velocity_.data(), false, P, d_npart, d_info_.data() + 2);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_npart, nb, 1, d_scalars_.data() + 2);
      pack_flags_to_scalars_kernel<<<1, 1, 0, ctx.stream()>>>(
          d_info_.data() + 2, d_info_.data() + 2, d_scalars_.data() + 3, d_scalars_.data() + 4);
      d_scalars_.download(h_sc, 4, ctx.stream());
      ctx.synchronize();
    }

    const double u_norm_sq = h_sc[0];
    const double w1_norm_sq = h_sc[1];
    const double v_raw_norm_sq = h_sc[2];
    const double ar_uk_sq = (rho_t * rho_t) * w1_norm_sq;
    const double q_feff = one_m_alpha * u_norm_sq + alpha_t * ar_uk_sq;

    double q_metric = q_feff;
    switch (cfg_.trust_region_mode) {
      case ferminet::opt::TrustRegionMetric::HybridKl:
      case ferminet::opt::TrustRegionMetric::Feff:
        q_metric = q_feff;
        break;
      case ferminet::opt::TrustRegionMetric::SubspaceKl:
      case ferminet::opt::TrustRegionMetric::FubiniStudy:
      case ferminet::opt::TrustRegionMetric::FubiniStudyPure:
        q_metric = ar_uk_sq;
        break;
      case ferminet::opt::TrustRegionMetric::EkfacKl:
      case ferminet::opt::TrustRegionMetric::Precond:
        q_metric = u_norm_sq;
        break;
      default:
        q_metric = 0.0;
        break;
    }

    double s_k = 1.0;
    if (cfg_.trust_region_mode != ferminet::opt::TrustRegionMetric::None && spec.nc > 0.0 && q_metric > 0.0) {
      s_k = std::min(1.0, std::sqrt(spec.nc) / std::max(eff_lr * std::sqrt(q_metric), 1.0e-30));
    }
    const double step_norm = eff_lr * s_k * std::sqrt(std::max(q_metric, 0.0));
    const double scale_1 = -eff_lr * s_k;
    const double s_buf = cfg_.constrain_momentum
                             ? ((cfg_.anti_windup_factor > 0.0)
                                    ? std::min(1.0, cfg_.anti_windup_factor * s_k)
                                    : 1.0)
                             : 1.0;

    const bool use_wd_m = need_any_wd && spec.apply_wd && (wd_coeff_base > 0.0);
    const double vel_scale =
        cfg_.constrain_momentum ? std::min(1.0, spec.scale_mult * s_buf) : s_buf;
    T* d_vel_dst = (d_vels_out != nullptr) ? d_vels_out[m] : nullptr;
    spring_write_candidate_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_v_raw, use_wd_m ? d_w_wd : nullptr, P, scale_1,
        use_wd_m ? wd_coeff_base : 0.0, spec.scale_mult, vel_scale, d_deltas_out[m], d_vel_dst);

    const bool fin_ok = std::isfinite(loss_re) && std::isfinite(scale_1) &&
                        std::isfinite(v_raw_norm_sq) && (h_sc[3] < 0.5) &&
                        check_vec_all_finite_gpu<T>(ctx, d_deltas_out[m], P, d_info_);
    const double g_dot_d =
        fin_ok ? dot_fp64_to_host<T>(ctx, P, d_grad_all, d_deltas_out[m], d_scalars_) : 0.0;

    SecondOrderCandidateOut& out = results[m];
    out.valid = fin_ok && std::isfinite(g_dot_d);
    out.grad_dot_delta_1x = g_dot_d;
    out.stats.step = t;
    out.stats.loss_re = loss_re;
    out.stats.variance = clipped_variance;
    out.stats.learning_rate = eff_lr;
    out.stats.damping = lam_m;
    out.stats.momentum = mu_m;
    out.stats.alpha = alpha_t;
    out.stats.trust_scale = s_k * spec.scale_mult;
    out.stats.buffer_scale = s_buf;
    out.stats.norm_constraint = spec.nc;
    out.stats.step_norm = step_norm * std::abs(spec.scale_mult);
    out.stats.fs_norm_sq = ar_uk_sq;
    out.stats.precond_norm_sq = q_metric;
    out.stats.ps_clip_ess_ratio = ps_clip_ess_ratio_m;
    out.stats.prime_rho_range = prime_rho_range;
    out.stats.prime_cos_theta = prime_cos_theta;
    out.stats.prime_d_eff = prime_d_eff;
    out.stats.nan_rolled_back = !out.valid;
  }

  return results;
}

template <typename T>
void GpuEkSpringOptimizer<T>::commit_candidate(CudaContext& ctx,
                                               T* d_params_inout,
                                               const T* d_delta,
                                               const T* d_vel_next,
                                               double velocity_damp_if_null,
                                               bool advance_step) {
  const std::size_t P = num_params_;
  if (P > 0 && d_delta != nullptr) {
    blas::axpy<T>(ctx, P, T(1), d_delta, d_params_inout);
    flush_history();
  }
  if (P > 0) {
    if (d_vel_next != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_velocity_.data(), d_vel_next, P * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      if (has_pending_prime_mu_) prime_mu_ = pending_prime_mu_;
    } else if (velocity_damp_if_null == 0.0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_velocity_.data(), 0, P * sizeof(T), ctx.stream()));
      prime_mu_ = -1.0;
      r2_state_.cos_initialized = false;
      r2_state_.cos_ema = 0.0;
    } else if (velocity_damp_if_null != 1.0) {
      blas::scal<T>(ctx, P, static_cast<T>(velocity_damp_if_null), d_velocity_.data());
      if (has_pending_prime_mu_) prime_mu_ = pending_prime_mu_;
    } else if (has_pending_prime_mu_) {
      prime_mu_ = pending_prime_mu_;
    }
    if (d_ekfac_diag_ema_.size() == P && d_ekfac_ema_backup_.size() == P) {
      std::swap(d_ekfac_diag_ema_, d_ekfac_ema_backup_);
      ++ekfac_step_;
    }
  }
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (advance_step) ++step_;
}

template <typename T>
void GpuEkSpringOptimizer<T>::reject_step(CudaContext& ctx, bool advance_step) {
  (void)ctx;
  has_pending_prime_mu_ = false;
  pending_prime_mu_ = -1.0;
  if (advance_step) ++step_;
}

template <typename T>
void GpuEkSpringOptimizer<T>::upload_state(CudaContext& ctx,
                                           const ferminet::opt::EkSpringState& host_state) {
  const std::size_t P = host_state.velocity.size();
  if (!initialized_ || d_velocity_.size() != P) init(ctx, P, nullptr);
  step_ = host_state.step;
  ekfac_step_ = host_state.ekfac_step;
  adaptive_var_ = host_state.adaptive_var;
  adaptive_nc_ = host_state.adaptive_nc;
  r2_state_ = ferminet::opt::Round2AdaptiveState{};
  flush_history();
  flush_ring();
  prime_mu_ = host_state.prime_mu;
  pending_prime_mu_ = -1.0;
  has_pending_prime_mu_ = false;
  last_ms_lambda_ = host_state.last_ms_lambda;
  if (P > 0) {
    std::vector<T> tmp(P);
    for (std::size_t j = 0; j < P; ++j) tmp[j] = static_cast<T>(host_state.velocity[j]);
    d_velocity_.upload(tmp.data(), P, ctx.stream());
    if (host_state.ekfac_diag_ema.size() == P) {
      d_ekfac_diag_ema_.upload(host_state.ekfac_diag_ema.data(), P, ctx.stream());
    }
    if (host_state.kfac_diag.size() == P) {
      d_kfac_diag_.upload(host_state.kfac_diag.data(), P, ctx.stream());
    }
    if (!host_state.anchor_params.empty()) {
      tmp.resize(host_state.anchor_params.size());
      for (std::size_t j = 0; j < tmp.size(); ++j) tmp[j] = static_cast<T>(host_state.anchor_params[j]);
      d_anchor_params_.upload(tmp.data(), tmp.size(), ctx.stream());
    }
  }
}

template <typename T>
ferminet::opt::EkSpringState GpuEkSpringOptimizer<T>::download_state(CudaContext& ctx) const {
  ferminet::opt::EkSpringState st;
  st.step = step_;
  st.ekfac_step = ekfac_step_;
  st.adaptive_var = adaptive_var_;
  st.adaptive_nc = adaptive_nc_;
  st.prime_mu = prime_mu_;
  st.last_ms_lambda = last_ms_lambda_;
  st.velocity.resize(num_params_, 0.0);
  st.kfac_diag.resize(num_params_, 0.0);
  st.ekfac_diag_ema.resize(num_params_, 0.0);
  if (num_params_ > 0) {
    d_kfac_diag_.download(st.kfac_diag.data(), num_params_, ctx.stream());
    d_ekfac_diag_ema_.download(st.ekfac_diag_ema.data(), num_params_, ctx.stream());
    std::vector<T> tmp(num_params_);
    d_velocity_.download(tmp.data(), num_params_, ctx.stream());
    ctx.synchronize();
    for (std::size_t j = 0; j < num_params_; ++j) st.velocity[j] = static_cast<double>(tmp[j]);
    if (!d_anchor_params_.empty()) {
      tmp.resize(d_anchor_params_.size());
      d_anchor_params_.download(tmp.data(), tmp.size(), ctx.stream());
      ctx.synchronize();
      st.anchor_params.resize(tmp.size());
      for (std::size_t j = 0; j < tmp.size(); ++j) st.anchor_params[j] = static_cast<double>(tmp[j]);
    }
  }
  return st;
}

// -----------------------------------------------------------------------------
// Universal Progressive Fubini-Study-Matched Adam-EK-SPRING (`adam_ekspring`)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void prog_mul_vec_kernel(const T* a, const T* b, std::size_t n, T* out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(static_cast<double>(a[j]) * static_cast<double>(b[j]));
  }
}

template <typename T>
__global__ void prog_div_vec_safe_kernel(const T* num, const T* den, std::size_t n, T* out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    const double d = static_cast<double>(den[j]);
    out[j] = static_cast<T>((fabs(d) > 1.0e-30) ? (static_cast<double>(num[j]) / d) : 0.0);
  }
}

template <typename T>
double eval_oos_fs_var_for_dir_gpu(CudaContext& ctx,
                                   const T* d_params,
                                   const T* d_dir,
                                   std::size_t P,
                                   double dir_norm_sq,
                                   double s_pre,
                                   std::size_t oos_eval_walkers,
                                   const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn,
                                   const GpuLogPsiMultiParamsFn<T>& oos_multi_fn) {
  if (oos_eval_walkers == 0 || P == 0 || (!oos_log_psi_fn && !oos_multi_fn)) return 0.0;
  if (!std::isfinite(dir_norm_sq) || dir_norm_sq < 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double v_norm = std::sqrt(std::max(dir_norm_sq, 0.0));
  if (!(v_norm > 1.0e-30)) return 0.0;

  const double rms_v = v_norm / std::sqrt(static_cast<double>(std::max<std::size_t>(P, 1)));
  const double step_floor =
      (std::is_same_v<T, float> ? 1.0e-4 : 1.0e-7) / std::max(rms_v, 1.0e-30);
  const double step_cap =
      (std::is_same_v<T, float> ? 5.0e-2 : 1.0e-3) / std::max(rms_v, 1.0e-30);
  const double step_cand = std::max(s_pre, 1.0e-12);
  const double step_dir =
      std::min(std::max(0.25 * step_cand, step_floor), std::max(step_cap, step_floor));

  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int o_blk =
      static_cast<unsigned int>((oos_eval_walkers + kBlockThreads - 1) / kBlockThreads);

  DeviceArenaScope oos_scope(ctx.arena());
  T* d_lp_p = ctx.arena().alloc<T>(oos_eval_walkers);
  T* d_lp_m = ctx.arena().alloc<T>(oos_eval_walkers);
  T* d_j_oos = ctx.arena().alloc<T>(oos_eval_walkers);

  if (oos_multi_fn) {
    T* d_p_plus = ctx.arena().alloc<T>(P);
    T* d_p_minus = ctx.arena().alloc<T>(P);
    build_2_perturbed_params_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params, d_dir, step_dir, P, d_p_plus, d_p_minus);
    const T* p_list[2] = {d_p_plus, d_p_minus};
    T* lp_list[2] = {d_lp_p, d_lp_m};
    oos_multi_fn(ctx, 2, p_list, lp_list);
  } else {
    T* d_p_tmp = ctx.arena().alloc<T>(P);
    linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params, 1.0, d_dir, +step_dir, d_p_tmp, P);
    oos_log_psi_fn(ctx, d_p_tmp, d_lp_p);
    linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params, 1.0, d_dir, -step_dir, d_p_tmp, P);
    oos_log_psi_fn(ctx, d_p_tmp, d_lp_m);
  }

  fd_centered_j_kernel<T><<<o_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_lp_p, d_lp_m, 1.0 / (2.0 * step_dir), oos_eval_walkers, d_j_oos);
  std::vector<T> h_j_t(oos_eval_walkers);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_j_t.data(), d_j_oos, oos_eval_walkers * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  std::vector<double> h_j(h_j_t.begin(), h_j_t.end());
  return robust_winsorized_var_host(h_j, 10.0);
}

template <typename T>
__global__ void prog_adam_vbar_kernel(const T* p_raw,
                                      const double* nu_prev,
                                      double b2,
                                      double inv_bc2,
                                      double s_in,
                                      std::size_t n,
                                      double* vsum_partials) {
  __shared__ double smem[8];
  double acc = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < n;
       j += stride) {
    const double p = s_in * static_cast<double>(p_raw[j]);
    const double v = b2 * nu_prev[j] + (1.0 - b2) * p * p;
    acc += fmax(v * inv_bc2, 0.0);
  }
  const double bsum = block_sum_f64(acc, smem);
  if (threadIdx.x == 0) {
    vsum_partials[blockIdx.x] = bsum;
  }
}

template <typename T>
__global__ void prog_adam_direction_kernel(const T* p_raw,
                                           const double* mu_prev,
                                           const double* nu_prev,
                                           double b1,
                                           double b2,
                                           double inv_bc1,
                                           double inv_bc2,
                                           double s_in,
                                           double inv_sqrt_vbar,
                                           double eps_rel,
                                           double two_q,
                                           std::size_t n,
                                           T* u_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    const double p = s_in * static_cast<double>(p_raw[j]);
    const double m_hat = (b1 * mu_prev[j] + (1.0 - b1) * p) * inv_bc1;
    const double v_hat = fmax((b2 * nu_prev[j] + (1.0 - b2) * p * p) * inv_bc2, 0.0);
    const double rel_rms = sqrt(v_hat) * inv_sqrt_vbar + eps_rel;
    const double denom = (fabs(two_q - 1.0) < 1.0e-12) ? rel_rms : pow(rel_rms, two_q);
    u_out[j] = static_cast<T>(m_hat / fmax(denom, 1.0e-30));
  }
}

template <typename T>
__global__ void prog_adam_commit_kernel(T* params_inout,
                                        T* velocity_inout,
                                        double* mu_inout,
                                        double* nu_inout,
                                        const T* p_raw,
                                        const T* v_ek,
                                        const T* delta_vec,
                                        double b1,
                                        double b2,
                                        double s_in,
                                        double s_buf,
                                        double s_oos,
                                        std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    const double p = s_in * static_cast<double>(p_raw[j]);
    mu_inout[j] = b1 * mu_inout[j] + (1.0 - b1) * p;
    nu_inout[j] = b2 * nu_inout[j] + (1.0 - b2) * p * p;
    velocity_inout[j] = static_cast<T>(s_buf * static_cast<double>(v_ek[j]));
    params_inout[j] = static_cast<T>(static_cast<double>(params_inout[j]) +
                                     s_oos * static_cast<double>(delta_vec[j]));
  }
}

template <typename T>
void GpuEkSpringOptimizer<T>::reset_progressive_adam(CudaContext& ctx) {
  ctx.bind_device();
  prog_adam_step_ = 0;
  nat_fs_ratio_ema_ = -1.0;
  last_prog_w_ = 0.0;
  if (d_prog_adam_mu_.size() > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_prog_adam_mu_.data(), 0,
                                        d_prog_adam_mu_.size() * sizeof(double), ctx.stream()));
  }
  if (d_prog_adam_nu_.size() > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_prog_adam_nu_.data(), 0,
                                        d_prog_adam_nu_.size() * sizeof(double), ctx.stream()));
  }
}

template <typename T>
void GpuEkSpringOptimizer<T>::upload_progressive_adam_state(
    CudaContext& ctx,
    const ferminet::opt::AdamEkSpringState& st) {
  ctx.bind_device();
  prog_adam_step_ = st.adam_step;
  nat_fs_ratio_ema_ = st.nat_fs_ratio_ema;
  last_prog_w_ = std::clamp(st.last_prog_w, 0.0, 1.0);
  const std::size_t P = num_params_;
  if (P > 0 && st.mu.size() == P && st.nu.size() == P) {
    d_prog_adam_mu_.upload(st.mu.data(), P, ctx.stream());
    d_prog_adam_nu_.upload(st.nu.data(), P, ctx.stream());
  }
}

template <typename T>
ferminet::opt::AdamEkSpringState GpuEkSpringOptimizer<T>::download_progressive_adam_state(
    CudaContext& ctx) const {
  ferminet::opt::AdamEkSpringState st;
  st.adam_step = prog_adam_step_;
  st.nat_fs_ratio_ema = nat_fs_ratio_ema_;
  st.last_prog_w = last_prog_w_;
  st.mu.resize(num_params_, 0.0);
  st.nu.resize(num_params_, 0.0);
  if (num_params_ > 0 && d_prog_adam_mu_.size() == num_params_ &&
      d_prog_adam_nu_.size() == num_params_) {
    d_prog_adam_mu_.download(st.mu.data(), num_params_, ctx.stream());
    d_prog_adam_nu_.download(st.nu.data(), num_params_, ctx.stream());
    ctx.synchronize();
  }
  return st;
}

template <typename T>
ferminet::opt::OptimizerStepStats GpuEkSpringOptimizer<T>::step_progressive_adam(
    CudaContext& ctx,
    T* d_params_inout,
    const T* d_grad_all,
    ConstDeviceMatrixView<T> d_O_sub_r_x_p,
    const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
    std::size_t full_batch_walkers,
    double loss_re,
    double clipped_variance,
    const ferminet::opt::AdamEkSpringConfig& adam_cfg,
    bool skip_eigen_refresh,
    std::size_t oos_eval_walkers,
    const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn,
    const EkSpringStepHooks<T>& hooks) {
  ctx.bind_device();
  const std::size_t P = d_O_sub_r_x_p.cols();
  const std::size_t r = d_O_sub_r_x_p.rows();
  if (!initialized_ || d_velocity_.size() != P) {
    init(ctx, P, d_params_inout);
  }
  if (d_scalars_.size() < 16) d_scalars_.resize(16, false, ctx.stream());
  if (d_info_.size() < 4) d_info_.resize(4, false, ctx.stream());
  if (d_ekfac_ema_backup_.size() != P) d_ekfac_ema_backup_.resize(P, false, ctx.stream());
  if (d_prog_adam_mu_.size() != P) d_prog_adam_mu_.resize(P, true, ctx.stream());
  if (d_prog_adam_nu_.size() != P) d_prog_adam_nu_.resize(P, true, ctx.stream());

  const std::int64_t t = step_;
  const std::int64_t ekfac_step_backup = ekfac_step_;
  const auto adaptive_var_backup = adaptive_var_;
  const auto r2_state_backup = r2_state_;

  const double alpha_t = std::clamp(cfg_.alpha.eval(t), 1.0e-7, 1.0 - 1.0e-6);
  const double one_m_alpha = 1.0 - alpha_t;
  const double rho_t = one_m_alpha / alpha_t;
  // 1. Progressive damping floor (with optional EK-SPRING v3 co-scaling or Round-2 #R3 two-way damping):
  const double w_prev = std::clamp(last_prog_w_, 0.0, 1.0);
  const double w_prev_sq = w_prev * w_prev;
  const double lam_ek_floor = cfg_.damping.damping_min;
  const double lam_adam_floor =
      (adam_cfg.adam_damping > 0.0) ? adam_cfg.adam_damping : lam_ek_floor;
  const double lam_floor_t = (1.0 - w_prev_sq) * lam_ek_floor + w_prev_sq * lam_adam_floor;
  const bool bypass_ratchet =
      cfg_.round2.two_way_damping &&
      (cfg_.damping.mode == ferminet::opt::DampingMode::Adaptive);
  double lam_base_raw = 0.0;
  double lr_coscale = 1.0;
  const std::size_t B_eff = (full_batch_walkers > 0) ? full_batch_walkers : r;
  if (!bypass_ratchet && cfg_.damping.mode == ferminet::opt::DampingMode::Adaptive) {
    const auto dres = ferminet::opt::compute_coscaled_adaptive_damping(
        cfg_.damping, t, clipped_variance, B_eff, cfg_.damping_noise_floor_scale,
        cfg_.lr_damping_coscale, &adaptive_var_);
    lam_base_raw = dres.lam;
    lr_coscale = dres.lr_coscale;
  } else {
    lam_base_raw = ferminet::opt::compute_damping(
        cfg_.damping, t, 0.0, clipped_variance, bypass_ratchet ? nullptr : &adaptive_var_);
    lr_coscale =
        ferminet::opt::compute_lr_damping_coscale(cfg_.damping, t, cfg_.lr_damping_coscale);
  }
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * lr_coscale;
  const double nc_base = cfg_.norm_anneal.eval(t) * (lr_coscale * lr_coscale);
  const double nc_max =
      (nc_override_ > 0.0)
          ? nc_override_
          : (cfg_.round2.snr_trust_region
                 ? round2_detail::eval_snr_trust_region_nc_host(t, nc_base, cfg_.round2, r2_state_)
                 : nc_base);
  const double r_max = (nc_max > 0.0) ? std::sqrt(nc_max) : 0.0;
  const double lam_base =
      cfg_.round2.two_way_damping
          ? round2_detail::eval_two_way_damping_host(lam_base_raw, clipped_variance, cfg_.round2,
                                                     r2_state_)
          : lam_base_raw;
  const double lam_t =
      (damping_override_ > 0.0)
          ? damping_override_
          : (cfg_.round2.two_way_damping ? lam_base : std::max(lam_base, lam_floor_t));
  const double id_w = std::max(lam_t + cfg_.l2_reg, 1.0e-30);

  // 2. Refresh Kronecker curvature EMA & eigenbases on EK-SPRING's lazy schedule (+ `CK-EKFAC`):
  const bool use_ck = cfg_.centered_marginal_kfac;
  const bool eig_missing = !curv_.eigenbases_ready();
  if (use_ck) {
    if (r > 0 && P > 0 && (eig_missing || (!skip_eigen_refresh && cfg_.should_update_cov(t)))) {
      curv_.update_ema_from_centered_scores(ctx, d_O_sub_r_x_p, cfg_.cov_ema_decay);
    }
  } else if (!kfac_inputs.empty() && full_batch_walkers > 0 &&
             (eig_missing || cfg_.should_update_cov(t))) {
    curv_.update_ema(ctx, kfac_inputs, cfg_.cov_ema_decay);
  }
  if ((!skip_eigen_refresh || eig_missing) && (eig_missing || cfg_.should_update_eig(t))) {
    curv_.update_eigenbases(ctx);
    curv_.extract_kfac_diag(ctx, d_kfac_diag_.data());
    flush_history();
    flush_ring();
  }

  DeviceArenaScope scope(ctx.arena());
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int r_blk = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);

  // Round-2 #R1 History-QGT + Rank-1 Mean-Score Gauge Lock setup:
  const bool use_r2_hist = (cfg_.round2.history_len > 0) && (r > 0) && (P > 0);
  const bool use_r2_gauge = (cfg_.round2.gauge_weight > 0.0) && (r > 0) && (P > 0);
  const bool use_r2_aug = use_r2_hist || use_r2_gauge;
  const std::size_t hist_keep_prev =
      (cfg_.round2.history_len > 1) ? static_cast<std::size_t>(cfg_.round2.history_len - 1) : 0;
  const std::size_t hist_ring_cap = (hist_keep_prev > 0) ? (hist_keep_prev + 1) : 0;
  if (use_r2_hist && hist_ring_cap > 0) {
    if (hist_cap_slots_ != hist_ring_cap || hist_slot_r_ != r ||
        d_hist_U_.size() != hist_ring_cap * r * P || hist_slot_fs_.size() != hist_ring_cap) {
      flush_history();
      d_hist_U_.resize(hist_ring_cap * r * P, false, ctx.stream());
      hist_cap_slots_ = hist_ring_cap;
      hist_slot_r_ = r;
      hist_slot_fs_.assign(hist_ring_cap, 0.0);
    }
  } else if (!d_hist_U_.empty()) {
    d_hist_U_ = DeviceBuffer<T>{};
    hist_cap_slots_ = 0;
    hist_slot_r_ = 0;
    hist_head_ = 0;
    hist_count_ = 0;
    hist_slot_fs_.clear();
  }
  const std::size_t n_prev_hist =
      (use_r2_hist && hist_ring_cap > 0) ? std::min(hist_count_, hist_keep_prev) : 0;
  const std::size_t H_cur = use_r2_aug ? (1 + n_prev_hist) : 1;
  const std::size_t R_eff = H_cur * r;
  const std::size_t R_tot = R_eff + (use_r2_gauge ? 1 : 0);
  const unsigned int rtot_blk =
      static_cast<unsigned int>((R_tot + kBlockThreads - 1) / kBlockThreads);

  // 3. Build centered/projected/whitened `[R_tot, P]` scores `d_A_r` and calibrated EKFAC `M^{-1/2}`:
  const DeviceMatrixView<T> reusable_subsample_scores = hooks.reusable_subsample_scores;
  const bool reuse_scores = !use_r2_aug && !reusable_subsample_scores.empty() &&
      reusable_subsample_scores.data() == d_O_sub_r_x_p.data() &&
      reusable_subsample_scores.rows() == r && reusable_subsample_scores.cols() == P &&
      reusable_subsample_scores.ld() == P && d_O_sub_r_x_p.ld() == P;
  T* d_A_r = reuse_scores ? reusable_subsample_scores.data()
                          : ctx.arena().alloc<T>(std::max<std::size_t>(R_tot * P, 1));
  T* d_m_inv_sqrt = ctx.arena().alloc<T>(std::max<std::size_t>(P, 1));
  T* d_g_tilde = ctx.arena().alloc<T>(std::max<std::size_t>(P, 1));
  T* d_u_prev = ctx.arena().alloc_zero<T>(std::max<std::size_t>(P, 1), ctx.stream());

  T* d_U_cur = (use_r2_hist && hist_ring_cap > 0) ? (d_hist_U_.data() + hist_head_ * r * P) : d_A_r;
  DeviceMatrixView<T> U_cur_v(d_U_cur, r, P, P);
  T* d_mu_eig = use_r2_gauge ? ctx.arena().alloc<T>(P) : nullptr;
  if (r > 0 && P > 0) {
    DeviceArenaScope prep_scope(ctx.arena());
    T* d_mu = ctx.arena().alloc<T>(P);
    subsample_col_mean_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_O_sub_r_x_p, d_mu);
    const double denom_r =
        static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                   : std::max<std::size_t>(r, 1));
    const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, U_cur_v);
    if (use_r2_gauge) {
      curv_.project_to_eigenbasis(ctx, d_mu, d_mu_eig);
    }
    curv_.project_batch_to_eigenbasis(ctx, U_cur_v, U_cur_v);
  }

  const double beta_ek = cfg_.ekfac_ema_decay;
  const double bias_ek =
      (beta_ek > 0.0)
          ? std::max(1.0 - std::pow(beta_ek, static_cast<double>(ekfac_step_ + 1)), 1.0e-12)
          : 1.0;
  const double inv_bias_ek = 1.0 / bias_ek;
  ++ekfac_step_;

  const double mu_t = (t == 0) ? 0.0 : cfg_.momentum.eval(t);
  const bool need_snr_cos = (t > 0 && cfg_.round2.snr_trust_region);
  const bool need_uprev = (t > 0 && (mu_t != 0.0 || cfg_.use_geodesic || cfg_.round2.snr_trust_region));
  const double c_gain = (cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::UnitEma)
                            ? (rho_t * (1.0 - mu_t))
                            : ((cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::Calibrated)
                                   ? (1.0 + rho_t * (1.0 - mu_t))
                                   : (1.0 - mu_t));
  const double s_g = c_gain / rho_t;

  if (P > 0) {
    DeviceArenaScope cal_scope(ctx.arena());
    double* d_ekfac_hat = ctx.arena().alloc<double>(P);
    double* d_diag_eig = ctx.arena().alloc<double>(P);
    double* d_m_cross = cfg_.use_pi_damping ? ctx.arena().alloc<double>(P) : nullptr;
    T* d_g_eig = ctx.arena().alloc<T>(P);
    T* d_v_eig = need_uprev ? ctx.arena().alloc<T>(P) : nullptr;

    ekfac_sbatch_and_ema_pingpong_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        U_cur_v, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), d_ekfac_hat, beta_ek,
        inv_bias_ek);
    const bool use_centered_pi =
        !use_ck && cfg_.use_ekfac && (cfg_.ekfac_mode == ferminet::opt::EkfacMode::CenteredShrink);
    if (cfg_.use_ekfac) {
      curv_.calibrate_ekfac_diag(ctx, d_ekfac_hat, d_kfac_diag_.data(), cfg_.ekfac_mode, d_diag_eig,
                                 cfg_.centered_shrink_tau);
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_eig, d_kfac_diag_.data(), P * sizeof(double),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (cfg_.use_pi_damping) {
      curv_.compute_pi_damping_cross(ctx, d_kfac_diag_.data(), id_w, d_m_cross, use_centered_pi);
    }
    curv_.project_2vecs_to_eigenbasis(ctx, d_grad_all, need_uprev ? d_velocity_.data() : nullptr,
                                      d_g_eig, d_v_eig);
    const std::uint8_t* d_dmask = (d_diag_mask_.size() == P) ? d_diag_mask_.data() : nullptr;
    const double* d_dmult = (d_damp_mult_.size() == P) ? d_damp_mult_.data() : nullptr;
    ekspring_compute_m_and_proj_vecs_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_diag_eig, d_ekfac_hat, d_m_cross, d_dmask, d_dmult, d_g_eig, d_v_eig, id_w,
        cfg_.use_pi_damping, cfg_.diag_raw_ekfac, cfg_.use_ekfac, need_uprev, P, d_m_inv_sqrt,
        d_g_tilde, d_u_prev);
  }

  // Helper: exact `F_eff` quadratic form `v^T ((1-alpha) M_k + alpha A_tot^T A_tot) v`:
  auto compute_feff_quad = [&](const T* d_vec) -> double {
    if (P == 0) return 0.0;
    DeviceArenaScope q_scope(ctx.arena());
    T* d_z_eig = ctx.arena().alloc<T>(P);
    T* d_z_w = ctx.arena().alloc<T>(P);
    curv_.project_to_eigenbasis(ctx, d_vec, d_z_eig);
    prog_div_vec_safe_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_z_eig, d_m_inv_sqrt, P,
                                                                           d_z_w);
    const double z_sq = dot_fp64_to_host<T>(ctx, P, d_z_w, nullptr, d_scalars_);
    double y_sq = 0.0;
    if (R_tot > 0) {
      T* d_y = ctx.arena().alloc<T>(R_tot);
      launch_row_dots_2vec<T>(ctx, ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_z_w, nullptr,
                              T(0), d_y, nullptr);
      y_sq = dot_fp64_to_host<T>(ctx, R_tot, d_y, nullptr, d_scalars_);
    }
    return std::max(one_m_alpha * z_sq + alpha_t * y_sq, 0.0);
  };

  // 4. Shared Woodbury factorization + TWO solves:
  //    (A) Exact EK-SPRING v2 Kaczmarz velocity `v_ek` & exact FS norm `q_ek = v_ek^T F_eff v_ek`
  //    (B) Clean instantaneous natural gradient `p_raw = F_eff(lambda_t)^{-1} g_t` for Adam moments
  T* d_v_ek = ctx.arena().alloc<T>(std::max<std::size_t>(P, 1));
  T* d_p_raw = ctx.arena().alloc<T>(std::max<std::size_t>(P, 1));
  double* d_ar_uprev_f64 =
      (R_tot > 0 && P > 0) ? ctx.arena().alloc_zero<double>(R_tot, ctx.stream()) : nullptr;
  GpuSpdFactorF64 gw_factor;
  double q_ek = 0.0;
  double r2_sqrt_beta0 = 1.0;
  double ek_u_norm_sq = 0.0;
  double ek_cos_dot = 0.0;
  double ek_uprev_sq = 0.0;
  if (r > 0 && P > 0) {
    double* d_ar_g_f64 = ctx.arena().alloc_zero<double>(R_tot, ctx.stream());
    if (use_r2_aug) {
      std::vector<double> cum_fs_ages(H_cur, 0.0);
      std::vector<std::size_t> prev_slot_ids(n_prev_hist, 0);
      for (std::size_t m = 0; m < n_prev_hist; ++m) {
        const std::size_t sidx = (hist_head_ + hist_ring_cap - 1 - m) % hist_ring_cap;
        prev_slot_ids[m] = sidx;
        cum_fs_ages[m + 1] = hist_slot_fs_[sidx];
      }
      const std::vector<double> r2_betas = round2_detail::compute_history_geodesic_weights_host(
          H_cur, cum_fs_ages.data(), cfg_.round2.history_gamma, cfg_.round2.history_sigma_fs);
      r2_sqrt_beta0 = std::sqrt(std::max(r2_betas[0], 1.0e-12));

      const dim3 cgrid(p_blk, static_cast<unsigned int>(r));
      for (std::size_t k = 0; k < H_cur; ++k) {
        const T* d_U_slot = (k == 0) ? d_U_cur : (d_hist_U_.data() + prev_slot_ids[k - 1] * r * P);
        const double sb = std::sqrt(std::max(r2_betas[k], 0.0));
        round2_detail::r2_copy_scale_whiten_rows_kernel<T><<<cgrid, kBlockThreads, 0, ctx.stream()>>>(
            d_U_slot, d_m_inv_sqrt, sb, r, P, d_A_r + k * r * P);
      }
      if (use_r2_gauge) {
        const double gauge_scale = std::sqrt(std::max(cfg_.round2.gauge_weight / alpha_t, 0.0));
        round2_detail::r2_write_gauge_row_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_mu_eig, d_m_inv_sqrt, gauge_scale, P, d_A_r + R_eff * P);
      }
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(R_tot * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(R_tot));
      round2_detail::r2_mat_2dot_partials_kernel<T, kSplitK>
          <<<wgrid, kBlockThreads, 0, ctx.stream()>>>(ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P),
                                                      d_g_tilde, d_u_prev, need_uprev, d_dot_part);
      accumulate_row_dot_partials_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, R_tot, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
    } else {
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitK><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          U_cur_v, d_m_inv_sqrt, d_g_tilde, d_u_prev, need_uprev, d_dot_part);
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
    }

    T* d_G_w = ctx.arena().alloc<T>(R_tot * R_tot);
    fast_gram_aat<T>(ctx, d_A_r, R_tot, P, P, T(0), d_G_w, R_tot, /*mirror_lower=*/false);

    d_gw_sym_.resize(R_tot * R_tot, false, ctx.stream());
    d_gw_factor_.resize(R_tot * R_tot, false, ctx.stream());
    d_gw_eigs_.resize(R_tot, false, ctx.stream());
    gw_factor.attach(d_gw_sym_.data(), d_gw_factor_.data(), d_gw_eigs_.data());
    gw_factor.factor(ctx, d_G_w, R_tot, rho_t, cfg_.solver, d_info_, /*upper_only=*/true);

    double* d_rhs = ctx.arena().alloc<double>(R_tot);
    T* d_w = ctx.arena().alloc<T>(R_tot);
    T* d_u_unw = ctx.arena().alloc<T>(P);
    const std::size_t n_tiles_u = std::max<unsigned int>(p_blk, 1u);
    double* d_u_part = ctx.arena().alloc<double>(n_tiles_u);
    double* d_cos_part = need_snr_cos ? ctx.arena().alloc<double>(n_tiles_u) : nullptr;
    double* d_up_part = need_snr_cos ? ctx.arena().alloc<double>(n_tiles_u) : nullptr;

    // Solve A: exact EK-SPRING v2 Kaczmarz velocity `v_ek`:
    build_rhs1_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ar_g_f64, s_g, d_ar_uprev_f64, mu_t, R_tot, d_rhs);
    gw_factor.solve_vec_f64(ctx, d_rhs, d_w, d_info_);
    ekspring_mat_backproj_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_w, d_u_prev, mu_t, d_g_tilde, s_g,
        d_m_inv_sqrt, d_u_unw, d_u_part, d_cos_part, d_up_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_u_part, p_blk, 1, d_scalars_.data());
    small_vec_norm_f64_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_w, R_tot, d_scalars_.data() + 1);
    if (need_snr_cos) {
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_cos_part, p_blk, 1, d_scalars_.data() + 2);
      reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_up_part, p_blk, 1, d_scalars_.data() + 3);
    }
    curv_.lift_from_eigenbasis(ctx, d_u_unw, d_v_ek);
    double h_ek[4]{0.0, 0.0, 0.0, 0.0};
    d_scalars_.download(h_ek, need_snr_cos ? 4 : 2, ctx.stream());
    ctx.synchronize();
    ek_u_norm_sq = h_ek[0];
    ek_cos_dot = h_ek[2];
    ek_uprev_sq = h_ek[3];
    q_ek = std::max(one_m_alpha * h_ek[0] + alpha_t * (rho_t * rho_t) * h_ek[1], 0.0);

    // Solve B: instantaneous natural gradient `p_raw = F_eff(lambda_t)^{-1} g_t`:
    const double inv_1ma = 1.0 / one_m_alpha;
    build_rhs1_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ar_g_f64, inv_1ma, d_ar_uprev_f64, 0.0, R_tot, d_rhs);
    gw_factor.solve_vec_f64(ctx, d_rhs, d_w, d_info_);
    ekspring_mat_backproj_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_w, d_u_prev, 0.0, d_g_tilde, inv_1ma,
        d_m_inv_sqrt, d_u_unw, d_u_part);
    curv_.lift_from_eigenbasis(ctx, d_u_unw, d_p_raw);
  } else if (P > 0) {
    T* d_u_unw = ctx.arena().alloc<T>(P);
    prog_mul_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_m_inv_sqrt, d_g_tilde, P,
                                                                      d_u_unw);
    curv_.lift_from_eigenbasis(ctx, d_u_unw, d_p_raw);
    linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_p_raw, s_g, d_velocity_.data(), mu_t, d_v_ek, P);
    q_ek = compute_feff_quad(d_v_ek);
  }

  // 5. Scale-invariant unit-FS normalization of `p_t` before updating Adam `(m_t, v_t)`:
  //    Ensures `||p_hat||_{F_eff} == 1` across cold-start variance drops and outlier batches.
  const double q_p =
      (P > 0) ? std::max(dot_fp64_to_host<T>(ctx, P, d_p_raw, d_grad_all, d_scalars_), 0.0) : 0.0;
  const double s_in = (q_p > 1.0e-30) ? (1.0 / std::sqrt(q_p)) : 0.0;

  // 6. Exact EK-SPRING v2 natural FS radius `r_ek` & automatic progressive gate `w_t in [0, 1]`:
  const double r_ek = eff_lr * std::sqrt(q_ek);
  const double rho_inst = (r_max > 0.0) ? (r_ek / r_max) : 0.0;
  const double rho_decay = std::clamp(adam_cfg.rho_ema_decay, 0.0, 0.999);
  const double rho_ema = (nat_fs_ratio_ema_ < 0.0)
                             ? rho_inst
                             : (rho_decay * nat_fs_ratio_ema_ + (1.0 - rho_decay) * rho_inst);

  const std::int64_t next_k = prog_adam_step_ + 1;
  const double g_mat = 1.0 - std::pow(adam_cfg.b2, static_cast<double>(next_k));
  double g_snr = 1.0;
  if (adam_cfg.progressive && adam_cfg.rho_0 > 0.0) {
    const double ratio = rho_ema / adam_cfg.rho_0;
    const double r2 = ratio * ratio;
    g_snr = 1.0 / (1.0 + r2 * r2);
  }
  const double w_t = (adam_cfg.q_max > 1.0e-12) ? std::clamp(g_mat * g_snr, 0.0, 1.0) : 0.0;

  // 7. Target Fubini-Study radius (1.0x exact EK-SPRING at w=0, fs_scale * r_ek at w=1):
  const double c_t = 1.0 + w_t * (adam_cfg.fs_scale - 1.0);
  const double r_target = (r_max > 0.0) ? std::min(c_t * r_ek, r_max) : (c_t * r_ek);

  // 8. Continuous FS-unit-sphere interpolation between exact EK-SPRING `v_ek` and Adam `u_adam`:
  T* d_delta = ctx.arena().alloc<T>(std::max<std::size_t>(P, 1));
  double q_dir = q_ek;
  if (P > 0 && w_t > 1.0e-6 && adam_cfg.q_max > 1.0e-6 && r_target > 0.0) {
    const double inv_bc1 =
        1.0 / std::max(1.0 - std::pow(adam_cfg.b1, static_cast<double>(next_k)), 1.0e-12);
    const double inv_bc2 =
        1.0 / std::max(1.0 - std::pow(adam_cfg.b2, static_cast<double>(next_k)), 1.0e-12);

    const unsigned int nb = calc_reduce_blocks(P);
    double* d_vpart = ctx.arena().alloc<double>(nb);
    prog_adam_vbar_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_p_raw, d_prog_adam_nu_.data(), adam_cfg.b2, inv_bc2, s_in, P, d_vpart);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_vpart, nb, 1,
                                                                      d_scalars_.data());
    double v_sum = 0.0;
    d_scalars_.download(&v_sum, 1, ctx.stream());
    ctx.synchronize();
    const double v_bar = std::max(v_sum / static_cast<double>(P), 0.0);

    if (v_bar > 1.0e-60) {
      T* d_u_adam = ctx.arena().alloc<T>(P);
      const double inv_sqrt_vbar = 1.0 / std::sqrt(v_bar);
      prog_adam_direction_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_p_raw, d_prog_adam_mu_.data(), d_prog_adam_nu_.data(), adam_cfg.b1, adam_cfg.b2,
          inv_bc1, inv_bc2, s_in, inv_sqrt_vbar, adam_cfg.eps_rel, 2.0 * adam_cfg.q_max, P,
          d_u_adam);
      const double q_adam = compute_feff_quad(d_u_adam);
      if (q_adam > 1.0e-30 && q_ek > 1.0e-30) {
        T* d_blend = ctx.arena().alloc<T>(P);
        const double w_ek = (1.0 - w_t) / std::sqrt(q_ek);
        const double w_ad = w_t / std::sqrt(q_adam);
        linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_v_ek, w_ek, d_u_adam, w_ad, d_blend, P);
        q_dir = compute_feff_quad(d_blend);
        const double dir_scale = (q_dir > 1.0e-30) ? (-r_target / std::sqrt(q_dir)) : 0.0;
        scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_blend, dir_scale,
                                                                            d_delta, P);
      } else {
        const double dir_scale = (q_ek > 1.0e-30) ? (-r_target / std::sqrt(q_ek)) : 0.0;
        scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_ek, dir_scale,
                                                                            d_delta, P);
      }
    } else {
      const double dir_scale = (q_ek > 1.0e-30) ? (-r_target / std::sqrt(q_ek)) : 0.0;
      scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_ek, dir_scale,
                                                                          d_delta, P);
    }
  } else if (P > 0) {
    const double dir_scale = (q_ek > 1.0e-30 && r_target > 0.0) ? (-r_target / std::sqrt(q_ek)) : 0.0;
    scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_ek, dir_scale, d_delta,
                                                                        P);
  }

  // 9. Out-of-sample empirical Fubini-Study guard:
  //    Matches exact EK-SPRING v2 (`oos_fs_scale * r_max`) at `w_t = 0` so non-saturated early
  //    steps are never spuriously clipped, and tightens to `oos_fs_scale_adam * r_target` at `w_t = 1`.
  double d_sq = 0.0;
  double q_fs_oos = 0.0;
  double s_oos = 1.0;
  bool oos_invalid = false;
  const bool has_sub_cb = static_cast<bool>(hooks.sub_multi_fn);
  const double geo_weight = std::clamp(1.0 - w_t, 0.0, 1.0);
  const bool want_geo =
      cfg_.use_geodesic && has_sub_cb && (r > 0) && (P > 0) &&
      (t >= std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 1)) &&
      (geo_weight > 0.05) && (r_target > 0.0);
  if (P > 0 && r_target > 0.0 && ((cfg_.use_oos_trust_region && oos_eval_walkers > 0) || want_geo)) {
    d_sq = dot_fp64_to_host<T>(ctx, P, d_delta, nullptr, d_scalars_);
  }
  if (cfg_.use_oos_trust_region && oos_eval_walkers > 0 && P > 0 && r_target > 0.0) {
    q_fs_oos = eval_oos_fs_var_for_dir_gpu<T>(ctx, d_params_inout, d_delta, P, d_sq, 1.0,
                                              oos_eval_walkers, oos_log_psi_fn, hooks.oos_multi_fn);
    if (!std::isfinite(q_fs_oos) || q_fs_oos < 0.0) {
      oos_invalid = true;
      q_fs_oos = 0.0;
      s_oos = 0.0;
    } else {
      const double oos_ek_limit =
          (r_max > 0.0) ? (cfg_.oos_fs_scale * r_max) : (cfg_.oos_fs_scale * r_target);
      const double oos_adam_limit = adam_cfg.oos_fs_scale_adam * r_target;
      const double oos_limit = (1.0 - w_t) * oos_ek_limit + w_t * oos_adam_limit;
      if (oos_limit > 0.0 && q_fs_oos > oos_limit * oos_limit) {
        s_oos = oos_limit / std::sqrt(q_fs_oos);
      }
    }
  }

  // 10. Progressive Geodesic Acceleration (active at `geo_weight = 1 - w_t > 0.05`, skipped at
  //     late plateaus for zero extra overhead): matches exact RSE geodesic correction in early/mid
  //     descent and tapers smoothly as the Adam component takes over.
  const double delta1_feff_norm = oos_invalid ? 0.0 : (s_oos * r_target);
  const double oos_fs_norm = oos_invalid ? 0.0 : (s_oos * std::sqrt(std::max(q_fs_oos, 0.0)));
  ferminet::opt::RncDiagnostics geo_diag{};
  T* d_delta_commit = d_delta;
  double commit_scale = s_oos;
  if (want_geo && !oos_invalid && delta1_feff_norm > 1.0e-30 && std::isfinite(s_oos)) {
    const double prev_u_sq = dot_fp64_to_host<T>(ctx, P, d_u_prev, nullptr, d_scalars_);
    const double prev_vel_sq = dot_fp64_to_host<T>(ctx, P, d_velocity_.data(), nullptr, d_scalars_);
    small_vec_norm_f64_kernel<double>
        <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, R_tot, d_scalars_.data());
    double prev_ar_sq = 0.0;
    d_scalars_.download(&prev_ar_sq, 1, ctx.stream());
    ctx.synchronize();
    const double v_prev_feff =
        std::sqrt(std::max(one_m_alpha * prev_u_sq + alpha_t * prev_ar_sq, 0.0));

    if (v_prev_feff > 1.0e-12) {
      const double match_scale = -delta1_feff_norm / v_prev_feff;
      const double v_bar_euc = std::abs(match_scale) * std::sqrt(std::max(prev_vel_sq, 0.0));
      const double d1_euc = std::abs(s_oos) * std::sqrt(std::max(d_sq, 0.0));

      if (std::isfinite(v_bar_euc) && std::isfinite(d1_euc) && v_bar_euc > 1.0e-30 &&
          d1_euc > 1.0e-30) {
        double ca = 0.0, cb = 0.0, fd_scale = 0.0;
        if constexpr (std::is_same_v<T, float>) {
          double alpha_fd = std::clamp(0.05 / std::max(delta1_feff_norm, 1.0e-6), 0.5, 4.0);
          const double sqrt_p = std::sqrt(static_cast<double>(std::max<std::size_t>(P, 1)));
          const double min_rms = std::min(v_bar_euc, d1_euc) / sqrt_p;
          if (min_rms > 1.0e-30 && alpha_fd * min_rms < 5.0e-4) {
            const double alpha_max_fs = 0.15 / std::max(delta1_feff_norm, 1.0e-6);
            alpha_fd = std::min(5.0e-4 / min_rms, std::max(alpha_fd, alpha_max_fs));
          }
          const double max_rms = std::max(v_bar_euc, d1_euc) / sqrt_p;
          alpha_fd = std::min(alpha_fd, 0.1 / std::max(max_rms, 1.0e-30));
          ca = alpha_fd * match_scale;
          cb = alpha_fd;
          fd_scale = 1.0 / (4.0 * alpha_fd * alpha_fd);
        } else {
          const double h = 1.0e-5;
          ca = (match_scale >= 0.0 ? +1.0 : -1.0) *
               (h / std::max(v_bar_euc / std::abs(match_scale), 1.0e-30));
          cb = h / d1_euc;
          fd_scale = (v_bar_euc * d1_euc) / (4.0 * h * h);
        }

        T* d_delta1 = ctx.arena().alloc<T>(P);
        T* d_delta_geo = ctx.arena().alloc<T>(P);
        scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_delta, s_oos, d_delta1, P);

        DeviceArenaScope geo_scope(ctx.arena());
        T* d_lp_pp = ctx.arena().alloc<T>(r);
        T* d_lp_pm = ctx.arena().alloc<T>(r);
        T* d_lp_mp = ctx.arena().alloc<T>(r);
        T* d_lp_mm = ctx.arena().alloc<T>(r);
        T* d_f2 = ctx.arena().alloc<T>(r);
        T* d_F2_bar = ctx.arena().alloc<T>(r);
        T* d_c2 = ctx.arena().alloc<T>(R_tot);
        double* d_c2_f64 = ctx.arena().alloc<double>(R_tot);

        {
          DeviceArenaScope p4_scope(ctx.arena());
          T* d_p_pp = ctx.arena().alloc<T>(P);
          T* d_p_pm = ctx.arena().alloc<T>(P);
          T* d_p_mp = ctx.arena().alloc<T>(P);
          T* d_p_mm = ctx.arena().alloc<T>(P);
          build_4_perturbed_params_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_params_inout, d_velocity_.data(), ca, d_delta1, cb, P, d_p_pp, d_p_pm, d_p_mp,
              d_p_mm);
          const T* p4[4] = {d_p_pp, d_p_pm, d_p_mp, d_p_mm};
          T* lp4[4] = {d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm};
          hooks.sub_multi_fn(ctx, 4, p4, lp4);
        }

        fd_4pt_bilinear_kernel<T><<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm, fd_scale, r, d_f2);
        const double inv_sqrt_r =
            1.0 / std::sqrt(static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                                       : std::max<std::size_t>(r, 1)));
        center_scale_1d_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(d_f2, r, inv_sqrt_r, d_F2_bar);

        const T* d_f2_solve_rhs = d_F2_bar;
        if (use_r2_aug) {
          T* d_F2_bar_tot = ctx.arena().alloc<T>(R_tot);
          round2_detail::r2_pad_scale_f2_kernel<T><<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_F2_bar, r, R_tot, 1.0 / r2_sqrt_beta0, d_F2_bar_tot);
          d_f2_solve_rhs = d_F2_bar_tot;
        }
        gw_factor.solve_vec(ctx, d_f2_solve_rhs, d_c2, d_info_, d_c2_f64);

        T* d_u2_unw = ctx.arena().alloc<T>(P);
        double* d_gw_c2_f64 = ctx.arena().alloc<double>(R_tot);
        double* d_u2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
        ekspring_mat_backproj_u2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_c2, d_m_inv_sqrt, d_u2_unw, d_u2_part);
        reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_u2_part, p_blk, 1, d_scalars_.data());
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, R_tot, R_tot, 1.0, d_gw_sym_.data(),
                           R_tot, d_c2_f64, 0.0, d_gw_c2_f64);
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_gw_c2_f64, R_tot, d_scalars_.data() + 1);
        double h_g2[2]{0.0, 0.0};
        d_scalars_.download(h_g2, 2, ctx.stream());
        ctx.synchronize();

        const double v2_feff =
            std::sqrt(std::max(one_m_alpha * h_g2[0] + alpha_t * h_g2[1], 0.0));
        const double raw_geo_scale = std::min(
            1.0, (cfg_.geodesic_max_ratio * delta1_feff_norm) / std::max(0.5 * v2_feff, 1.0e-30));
        const double geo_scale = geo_weight * raw_geo_scale;

        T* d_delta2 = ctx.arena().alloc<T>(P);
        blas::scal<T>(ctx, P, static_cast<T>(geo_scale), d_u2_unw);
        curv_.lift_from_eigenbasis(ctx, d_u2_unw, d_delta2);

        geo_diag.accel_scale = geo_scale;
        geo_diag.d2_norm_sq = (geo_scale * v2_feff) * (geo_scale * v2_feff);

        const bool geo_guard_enabled =
            (cfg_.geodesic_guard.min_ess > 0.0 || cfg_.geodesic_guard.max_defect > 0.0);
        if (!geo_guard_enabled) {
          linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_delta1, 1.0, d_delta2, 0.5, d_delta_geo, P);
          d_delta_commit = d_delta_geo;
          commit_scale = 1.0;
          geo_diag.step_fraction = 1.0;
          geo_diag.ess = 1.0;
          geo_diag.defect = 0.0;
          geo_diag.backtracks = 0;
        } else {
          T* d_p_try = ctx.arena().alloc<T>(P);
          T* d_lp_try = ctx.arena().alloc<T>(r);
          T* d_y_lin = ctx.arena().alloc<T>(r);
          {
            DeviceArenaScope lin_scope(ctx.arena());
            T* d_z_eig = ctx.arena().alloc<T>(P);
            T* d_z_w = ctx.arena().alloc<T>(P);
            curv_.project_to_eigenbasis(ctx, d_delta1, d_z_eig);
            prog_div_vec_safe_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_z_eig, d_m_inv_sqrt, P, d_z_w);
            launch_row_dots_2vec<T>(ctx, ConstDeviceMatrixView<T>(d_A_r, r, P, P), d_z_w, nullptr,
                                    T(0), d_y_lin, nullptr);
          }

          const T* d_lp0_src = hooks.d_log_abs_sub0;
          T* d_lp0_alloc = (d_lp0_src == nullptr) ? ctx.arena().alloc<T>(r) : nullptr;
          linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_params_inout, 1.0, d_delta1, 1.0, d_delta2, 0.5, d_p_try, P);

          if (d_lp0_src != nullptr) {
            const T* p1[1] = {d_p_try};
            T* lp1[1] = {d_lp_try};
            hooks.sub_multi_fn(ctx, 1, p1, lp1);
          } else {
            const T* p2[2] = {d_params_inout, d_p_try};
            T* lp2[2] = {d_lp0_alloc, d_lp_try};
            hooks.sub_multi_fn(ctx, 2, p2, lp2);
            d_lp0_src = d_lp0_alloc;
          }

          std::vector<T> h_lp0(r), h_lp_try(r), h_y_lin(r);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp0.data(), d_lp0_src, r * sizeof(T),
                                              cudaMemcpyDeviceToHost, ctx.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp_try.data(), d_lp_try, r * sizeof(T),
                                              cudaMemcpyDeviceToHost, ctx.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_y_lin.data(), d_y_lin, r * sizeof(T),
                                              cudaMemcpyDeviceToHost, ctx.stream()));
          ctx.synchronize();

          double mean_dl = 0.0;
          bool ok_fin = true;
          std::vector<double> dl(r, 0.0);
          for (std::size_t i = 0; i < r; ++i) {
            dl[i] = static_cast<double>(h_lp_try[i]) - static_cast<double>(h_lp0[i]);
            if (!std::isfinite(dl[i])) ok_fin = false;
            mean_dl += dl[i];
          }
          mean_dl /= static_cast<double>(std::max<std::size_t>(r, 1));
          double ess = 0.0, defect = 1.0e30;
          if (ok_fin) {
            double max_2dl = -1.0e300;
            for (std::size_t i = 0; i < r; ++i) max_2dl = std::max(max_2dl, 2.0 * (dl[i] - mean_dl));
            double s1 = 0.0, s2 = 0.0, lin_sq = 0.0, def_sq = 0.0;
            const double sqrt_r = std::sqrt(static_cast<double>(r));
            const double sqrt_lin_r = 1.0 / inv_sqrt_r;
            for (std::size_t i = 0; i < r; ++i) {
              const double d_act = dl[i] - mean_dl;
              const double u = std::exp(2.0 * d_act - max_2dl);
              s1 += u;
              s2 += u * u;
              const double d_lin =
                  (sqrt_lin_r / (use_r2_aug ? r2_sqrt_beta0 : 1.0)) * static_cast<double>(h_y_lin[i]);
              lin_sq += d_lin * d_lin;
              def_sq += (d_act - d_lin) * (d_act - d_lin);
            }
            ess = (s2 > 0.0) ? ((s1 * s1) / (static_cast<double>(r) * s2)) : 0.0;
            const double denom = std::max(
                {std::sqrt(lin_sq), sqrt_r * oos_fs_norm, 0.25 * sqrt_r * delta1_feff_norm, 1.0e-12});
            defect = std::sqrt(def_sq) / denom;
          }
          const bool ess_ok =
              (cfg_.geodesic_guard.min_ess <= 0.0) || (ess >= cfg_.geodesic_guard.min_ess);
          const bool def_ok =
              (cfg_.geodesic_guard.max_defect <= 0.0) || (defect <= cfg_.geodesic_guard.max_defect);
          geo_diag.step_fraction = 1.0;
          geo_diag.ess = ess;
          geo_diag.defect = defect;
          if (ok_fin && ess_ok && def_ok) {
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_delta1, 1.0, d_delta2, 0.5, d_delta_geo, P);
            d_delta_commit = d_delta_geo;
            commit_scale = 1.0;
            geo_diag.backtracks = 0;
          } else {
            geo_diag.accel_scale = 0.0;
            geo_diag.backtracks = 1;
          }
        }
      }
    }
  }

  // Anti-windup write-back factor for carried EK-SPRING primal velocity `d_velocity_`:
  const double s_k_ek = (r_max > 0.0 && r_ek > r_max) ? (r_max / r_ek) : 1.0;
  const double s_buf = cfg_.constrain_momentum
                           ? ((cfg_.anti_windup_factor > 0.0)
                                  ? std::min(1.0, cfg_.anti_windup_factor * s_k_ek * s_oos)
                                  : 1.0)
                           : 1.0;

  if (!oos_invalid && cfg_.det_weights_wd > 0.0 && !det_weight_spans_.empty() && P > 0) {
    if (commit_scale != 1.0) {
      T* d_delta_wd = ctx.arena().alloc<T>(P);
      scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_delta_commit, commit_scale, d_delta_wd, P);
      d_delta_commit = d_delta_wd;
      commit_scale = 1.0;
    }
    const double dw_coeff = std::min(eff_lr * cfg_.det_weights_wd, 0.5);
    for (const auto& sp : det_weight_spans_) {
      if (sp.second > 0 && sp.first + sp.second <= P) {
        blas::axpy<T>(ctx, sp.second, static_cast<T>(-dw_coeff), d_params_inout + sp.first,
                      d_delta_commit + sp.first);
      }
    }
  }

  const bool finite_ok = !oos_invalid && std::isfinite(loss_re) && std::isfinite(s_oos) &&
                         std::isfinite(r_target) && std::isfinite(q_dir) &&
                         check_vec_all_finite_gpu<T>(ctx, d_delta_commit, P, d_info_);

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = clipped_variance;
  st.learning_rate = eff_lr;
  st.damping = lam_t;
  st.momentum = adam_cfg.b1;
  st.alpha = alpha_t;
  st.trust_scale = s_k_ek * s_oos;
  st.buffer_scale = w_t;  // Progressive Adam gate `w_t in [0, 1]`
  st.norm_constraint = r_target * r_target;
  st.step_norm = delta1_feff_norm;
  st.precond_norm_sq = q_ek;
  st.oos_fs_norm = oos_fs_norm;
  st.rnc = geo_diag;

  if (finite_ok) {
    if (P > 0) {
      prog_adam_commit_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_params_inout, d_velocity_.data(), d_prog_adam_mu_.data(), d_prog_adam_nu_.data(),
          d_p_raw, d_v_ek, d_delta_commit, adam_cfg.b1, adam_cfg.b2, s_in, s_buf, commit_scale, P);
      std::swap(d_ekfac_diag_ema_, d_ekfac_ema_backup_);
    }
    if (cfg_.round2.snr_trust_region) {
      double cos_t = std::numeric_limits<double>::quiet_NaN();
      if (need_snr_cos && ek_u_norm_sq > 1.0e-30 && ek_uprev_sq > 1.0e-30) {
        cos_t = ek_cos_dot / std::sqrt(ek_u_norm_sq * ek_uprev_sq);
      }
      const double kappa_oos =
          (q_fs_oos > 0.0 && r_target > 0.0) ? (std::sqrt(q_fs_oos) / std::max(r_target, 1.0e-12)) : 0.0;
      const double r_spike_cur = cfg_.round2.two_way_damping ? r2_state_.last_r_spike : 1.0;
      round2_detail::update_snr_trust_region_host(cos_t, kappa_oos, r_spike_cur, cfg_.round2,
                                                  r2_state_);
    }
    if (use_r2_hist && hist_ring_cap > 0) {
      const double step_fs =
          (oos_fs_norm > 0.0 && std::isfinite(oos_fs_norm)) ? oos_fs_norm : delta1_feff_norm;
      const double fs_inc = std::isfinite(step_fs) ? std::max(step_fs, 0.0) : 0.0;
      hist_slot_fs_[hist_head_] = fs_inc;
      for (std::size_t m = 0; m < n_prev_hist; ++m) {
        const std::size_t sidx = (hist_head_ + hist_ring_cap - 1 - m) % hist_ring_cap;
        hist_slot_fs_[sidx] += fs_inc;
      }
      hist_head_ = (hist_head_ + 1) % hist_ring_cap;
      hist_count_ = std::min(hist_count_ + 1, hist_keep_prev);
    }
    st.r2_history_slots = use_r2_hist ? static_cast<int>(H_cur) : 0;
    st.r2_cos_ema = r2_state_.cos_initialized ? r2_state_.cos_ema : 0.0;
    st.r2_r_spike = r2_state_.initialized ? r2_state_.last_r_spike : 1.0;
    st.r2_r_prog = r2_state_.initialized ? r2_state_.last_r_prog : 1.0;
    nat_fs_ratio_ema_ = rho_ema;
    last_prog_w_ = w_t;
    ++step_;
    ++prog_adam_step_;
  } else {
    ekfac_step_ = ekfac_step_backup;
    adaptive_var_ = adaptive_var_backup;
    r2_state_ = r2_state_backup;
    flush_history();
    flush_ring();
    st.nan_rolled_back = true;
  }
  return st;
}

template <typename T>
double compute_ps_clip_energy_weights_gpu(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_local_energy,
                                          double c_e,
                                          T* d_weights_out,
                                          double* unweighted_mean_out,
                                          double* unweighted_var_out,
                                          const double* d_base_weights_f64) {
  if (B == 0 || d_local_energy == nullptr || d_weights_out == nullptr) {
    if (unweighted_mean_out != nullptr) *unweighted_mean_out = 0.0;
    if (unweighted_var_out != nullptr) *unweighted_var_out = 0.0;
    return 1.0;
  }
  std::vector<T> h_el_t(B);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_el_t.data(), d_local_energy, B * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  std::vector<double> h_p_raw;
  if (d_base_weights_f64 != nullptr) {
    h_p_raw.resize(B);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_p_raw.data(), d_base_weights_f64, B * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
  }
  ctx.synchronize();

  // Normalize base weights `p_b` (`1/B` when `d_base_weights_f64 == nullptr`):
  std::vector<double> h_p(B, 1.0 / static_cast<double>(B));
  bool has_base_w = false;
  if (d_base_weights_f64 != nullptr) {
    double p_sum = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      if (std::isfinite(h_p_raw[b]) && h_p_raw[b] > 0.0) {
        h_p[b] = h_p_raw[b];
        p_sum += h_p_raw[b];
      } else {
        h_p[b] = 0.0;
      }
    }
    if (p_sum > 1.0e-30) {
      const double inv_p = 1.0 / p_sum;
      for (double& pb : h_p) pb *= inv_p;
      has_base_w = true;
    } else {
      std::fill(h_p.begin(), h_p.end(), 1.0 / static_cast<double>(B));
    }
  }

  std::vector<double> h_el(B);
  double mean = 0.0;
  bool all_fin = true;
  for (std::size_t b = 0; b < B; ++b) {
    const double e = static_cast<double>(h_el_t[b]);
    h_el[b] = e;
    if (!std::isfinite(e)) {
      if (!has_base_w || h_p[b] > 0.0) all_fin = false;
    } else {
      mean += h_p[b] * e;
    }
  }
  if (unweighted_mean_out != nullptr) {
    *unweighted_mean_out = all_fin ? mean : std::numeric_limits<double>::quiet_NaN();
  }
  if (unweighted_var_out != nullptr) {
    if (!all_fin) {
      *unweighted_var_out = std::numeric_limits<double>::quiet_NaN();
    } else {
      double v = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        if (h_p[b] > 0.0) {
          const double d = h_el[b] - mean;
          v += h_p[b] * d * d;
        }
      }
      *unweighted_var_out = v;
    }
  }
  const auto ps = robust_detail::compute_ps_clip_weights_host(
      has_base_w ? h_p.data() : nullptr, nullptr, h_el.data(), B, /*c_o=*/0.0, c_e,
      /*ess_min=*/0.0);
  std::vector<T> h_w(B);
  for (std::size_t b = 0; b < B; ++b) h_w[b] = static_cast<T>(ps.p_tilde[b]);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_weights_out, h_w.data(), B * sizeof(T),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  return ps.ess_ratio;
}

namespace {

__global__ void scale_f64_span_kernel(double* __restrict__ buf,
                                      std::size_t count,
                                      double scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    buf[idx] *= scale;
  }
}

__global__ void diag_det_cols_scale_f64_kernel(std::size_t rows,
                                               std::size_t K_det,
                                               std::size_t cols_per_det,
                                               const double* __restrict__ det_scales,
                                               double* __restrict__ diag_buf) {
  const std::size_t cols = K_det * cols_per_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  const std::size_t col = idx % cols;
  const std::size_t k = col / cols_per_det;
  diag_buf[idx] *= det_scales[k];
}

__global__ void kron_g_trace_ratio_kernel(const double* __restrict__ g_mat,
                                          std::size_t dg,
                                          std::size_t cols_per_det,
                                          const double* __restrict__ det_inv_c,
                                          double* __restrict__ tr_out2) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= dg) return;
  const double g_ii = g_mat[i * dg + i];
  if (isfinite(g_ii) && g_ii > 0.0) {
    const double d = det_inv_c[i / cols_per_det];
    atomicAdd(&tr_out2[0], g_ii);
    atomicAdd(&tr_out2[1], g_ii * d * d);
  }
}

__global__ void kron_g_congruent_scale_kernel(double* __restrict__ g_mat,
                                              std::size_t dg,
                                              std::size_t cols_per_det,
                                              const double* __restrict__ det_inv_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= dg * dg) return;
  const std::size_t i = idx / dg;
  const std::size_t j = idx % dg;
  g_mat[idx] *= det_inv_c[i / cols_per_det] * det_inv_c[j / cols_per_det];
}

}  // namespace

void scale_f64_span_cuda(CudaContext& ctx, double* d_buf, std::size_t count, double scale) {
  if (d_buf == nullptr || count == 0 || scale == 1.0) return;
  scale_f64_span_kernel<<<static_cast<unsigned int>((count + kBlockThreads - 1) / kBlockThreads),
                          kBlockThreads, 0, ctx.stream()>>>(d_buf, count, scale);
}

template <typename T>
void GpuKfacOptimizer<T>::rescale_diag_block_det_cols(CudaContext& ctx,
                                                      std::size_t block_idx,
                                                      std::size_t rows,
                                                      std::size_t K,
                                                      std::size_t cols_per_det,
                                                      const double* h_det_inv_c2) {
  if (!initialized_ || block_idx >= states_.size() || rows == 0 || K == 0 ||
      cols_per_det == 0 || h_det_inv_c2 == nullptr) {
    return;
  }
  BlockStateGpu& st = states_[block_idx];
  const std::size_t total = rows * K * cols_per_det;
  if (st.d_ema_diag.size() != total) return;
  DeviceArenaScope scope(ctx.arena());
  double* d_sc = ctx.arena().alloc<double>(K);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_sc, h_det_inv_c2, K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  diag_det_cols_scale_f64_kernel
      <<<static_cast<unsigned int>((total + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
         ctx.stream()>>>(rows, K, cols_per_det, d_sc, st.d_ema_diag.data());
  inverses_ready_ = false;
}

template <typename T>
double GpuKfacOptimizer<T>::rescale_kron_g_det_cols(CudaContext& ctx,
                                                    std::size_t block_idx,
                                                    std::size_t K,
                                                    std::size_t cols_per_det,
                                                    const double* h_det_inv_c) {
  if (!initialized_ || block_idx >= states_.size() || K == 0 || cols_per_det == 0 ||
      h_det_inv_c == nullptr) {
    return 1.0;
  }
  BlockStateGpu& st = states_[block_idx];
  if (st.kron.empty()) return 1.0;
  SubKroneckerGpu& sk = st.kron[0];
  const std::size_t dg = K * cols_per_det;
  if (sk.d_g != dg || sk.d_ema_g.size() < dg * dg) return 1.0;

  DeviceArenaScope scope(ctx.arena());
  double* d_inv_c = ctx.arena().alloc<double>(K);
  double* d_tr = ctx.arena().alloc<double>(2);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_inv_c, h_det_inv_c, K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_tr, 0, 2 * sizeof(double), ctx.stream()));
  kron_g_trace_ratio_kernel
      <<<static_cast<unsigned int>((dg + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
         ctx.stream()>>>(sk.d_ema_g.data(), dg, cols_per_det, d_inv_c, d_tr);
  const std::size_t total = dg * dg;
  kron_g_congruent_scale_kernel
      <<<static_cast<unsigned int>((total + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0,
         ctx.stream()>>>(sk.d_ema_g.data(), dg, cols_per_det, d_inv_c);
  double h_tr[2] = {0.0, 0.0};
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_tr, d_tr, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  inverses_ready_ = false;
  eigenbases_ready_ = false;
  if (h_tr[0] > 1.0e-300) {
    const double ratio = h_tr[1] / h_tr[0];
    if (std::isfinite(ratio) && ratio > 0.0) return ratio;
  }
  return 1.0;
}

template <typename T>
void GpuKfacOptimizer<T>::rescale_kron_block_scalars(CudaContext& ctx,
                                                     std::size_t block_idx,
                                                     double scale_a,
                                                     double scale_g) {
  if (!initialized_ || block_idx >= states_.size()) return;
  BlockStateGpu& st = states_[block_idx];
  if (st.kron.empty()) return;
  SubKroneckerGpu& sk = st.kron[0];
  if (sk.d_a > 0 && sk.d_ema_a.size() >= sk.d_a * sk.d_a && scale_a != 1.0) {
    scale_f64_span_cuda(ctx, sk.d_ema_a.data(), sk.d_a * sk.d_a, scale_a);
    inverses_ready_ = false;
    eigenbases_ready_ = false;
  }
  if (sk.d_g > 0 && sk.d_ema_g.size() >= sk.d_g * sk.d_g && scale_g != 1.0) {
    scale_f64_span_cuda(ctx, sk.d_ema_g.data(), sk.d_g * sk.d_g, scale_g);
    inverses_ready_ = false;
    eigenbases_ready_ = false;
  }
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_ema_diag(CudaContext& ctx,
                                                                 std::size_t block_idx) const {
  if (!initialized_ || block_idx >= states_.size()) return {};
  const auto& buf = states_[block_idx].d_ema_diag;
  if (buf.empty()) return {};
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_ema_a(CudaContext& ctx,
                                                              std::size_t block_idx,
                                                              std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_ema_a;
  if (buf.empty()) return {};
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

template <typename T>
std::vector<double> GpuKfacOptimizer<T>::download_block_ema_g(CudaContext& ctx,
                                                              std::size_t block_idx,
                                                              std::size_t sub_idx) const {
  if (!initialized_ || block_idx >= states_.size() || sub_idx >= states_[block_idx].kron.size()) {
    return {};
  }
  const auto& buf = states_[block_idx].kron[sub_idx].d_ema_g;
  if (buf.empty()) return {};
  std::vector<double> out(buf.size());
  buf.download(out.data(), out.size(), ctx.stream());
  ctx.synchronize();
  return out;
}

// =============================================================================
// Explicit Template Instantiations (`float` and `double`)
// =============================================================================

template double compute_ps_clip_energy_weights_gpu<float>(CudaContext&, std::size_t, const float*,
                                                          double, float*, double*, double*,
                                                          const double*);
template double compute_ps_clip_energy_weights_gpu<double>(CudaContext&, std::size_t, const double*,
                                                           double, double*, double*, double*,
                                                           const double*);

template void build_spherical_isotropy_target_gpu<float>(CudaContext&, const float*,
                                                         const std::vector<ParamBlockMeta>&,
                                                         std::size_t, float*);
template void build_spherical_isotropy_target_gpu<double>(CudaContext&, const double*,
                                                          const std::vector<ParamBlockMeta>&,
                                                          std::size_t, double*);

template class GpuAdamOptimizer<float>;
template class GpuAdamOptimizer<double>;

template class GpuLambOptimizer<float>;
template class GpuLambOptimizer<double>;

template class GpuKfacStats<float>;
template class GpuKfacStats<double>;

template class GpuKfacOptimizer<float>;
template class GpuKfacOptimizer<double>;

template class GpuSpringOptimizer<float>;
template class GpuSpringOptimizer<double>;

template class GpuKSpringOptimizer<float>;
template class GpuKSpringOptimizer<double>;

template class GpuEkSpringOptimizer<float>;
template class GpuEkSpringOptimizer<double>;

}  // namespace ferminet::cuda::opt
