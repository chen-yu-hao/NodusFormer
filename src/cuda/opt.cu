#include "ferminet/cuda/opt.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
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
    if (!isfinite(static_cast<double>(x[idx]))) {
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
                                          double g_scale,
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
    const double gj = g_scale * static_cast<double>(grad[j]);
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
                                           double g_clip_scale,
                                           double b1,
                                           double b2,
                                           double inv_bc1,
                                           double inv_bc2,
                                           double eps) {
  const double one_m_b1 = 1.0 - b1;
  const double one_m_b2 = 1.0 - b2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const double gj = g_clip_scale * static_cast<double>(grad[idx]);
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
                                                     double neg_lr_clip,
                                                     double momentum,
                                                     double* step_sq_partials) {
  __shared__ double smem[8];
  double local_sq = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       j < n;
       j += stride) {
    const double delta = neg_lr_clip * static_cast<double>(pgrad[j]) +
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

/// High-SM-occupancy Split-K Gram `G = beta * G + A * A^T` (`A` is `[B, nc]`, stride `lda`):
/// When `B <= 1024` and `nc >= 65536`, standard `cublasSsyrk` spawns too few `[B, B]` tiles to
/// fill all 128 SMs on RTX 4090 (`0.8 TFLOP/s` at `B=256`!). Splitting `K` across `S` strided-batched
/// GEMMs saturates all 128 SMs (`15-25 TFLOP/s`!) and reduces the tiny `[S, B, B]` slab in L2 cache!
template <typename T>
void launch_gram_syrk_fast(CudaContext& ctx,
                           const T* d_A,
                           std::size_t B,
                           std::size_t nc,
                           std::size_t lda,
                           T beta,
                           T* d_G) {
  ScopedHighPrecisionMatmul hp_mm(ctx);
  if (B <= 2048 && nc >= 65536) {
    const std::size_t num_slices = (B <= 512) ? 16 : 8;
    const std::size_t k_slice = (nc / num_slices) & ~static_cast<std::size_t>(3);  // 16B-aligned slice offset!
    if (k_slice >= 1024) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t bb = B * B;
      T* d_slices = ctx.arena().alloc<T>(num_slices * bb);
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B, B, k_slice, T(1), d_A, lda,
          static_cast<long long>(k_slice), d_A, lda, static_cast<long long>(k_slice), T(0),
          d_slices, B, static_cast<long long>(bb), num_slices);
      const std::size_t covered = num_slices * k_slice;
      if (covered < nc) {
        const std::size_t rem = nc - covered;
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B, B, rem, T(1),
                      d_A + covered, lda, d_A + covered, lda, T(1), d_slices, B);
      }
      const unsigned int blk = static_cast<unsigned int>((bb + kBlockThreads - 1) / kBlockThreads);
      reduce_gram_slices_kernel<T>
          <<<blk, kBlockThreads, 0, ctx.stream()>>>(d_slices, num_slices, bb, beta, d_G);
      return;
    }
  }
  blas::syrk<T>(ctx, blas::Transpose::kNoTrans, B, nc, T(1), d_A, lda, beta, d_G, B);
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

  double g_scale = 1.0;
  if (max_grad_norm_ > 0.0 && num_params > 0) {
    const double g_norm = std::sqrt(dot_fp64_to_host<T>(ctx, num_params, d_grad, nullptr, d_scalars_));
    if (g_norm > max_grad_norm_) {
      g_scale = max_grad_norm_ / g_norm;
    }
  }

  const double count_inc = static_cast<double>(t + 1);
  const double inv_bc1 = 1.0 / (1.0 - std::pow(cfg_.b1, count_inc));
  const double inv_bc2 = 1.0 / (1.0 - std::pow(cfg_.b2, count_inc));

  double step_sq = 0.0;
  if (num_params > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params);
    double* d_part = ctx.arena().alloc<double>(nb);
    adam_step_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_grad, d_mu_.data(), d_nu_.data(), num_params, g_scale, cfg_.b1, cfg_.b2,
        inv_bc1, inv_bc2, cfg_.eps, cfg_.eps_root, lr_t, d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&step_sq, 1, ctx.stream());
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.trust_scale = g_scale;
  st.step_norm = std::sqrt(std::max(step_sq, 0.0));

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

  double g_clip_scale = 1.0;
  if (cfg_.global_grad_clip > 0.0 && num_params > 0) {
    const double g_norm = std::sqrt(dot_fp64_to_host<T>(ctx, num_params, d_grad, nullptr, d_scalars_));
    if (g_norm > cfg_.global_grad_clip) {
      g_clip_scale = cfg_.global_grad_clip / g_norm;
    }
  }

  const double count_inc = static_cast<double>(t + 1);
  const double inv_bc1 = 1.0 / (1.0 - std::pow(cfg_.b1, count_inc));
  const double inv_bc2 = 1.0 / (1.0 - std::pow(cfg_.b2, count_inc));

  double step_sq = 0.0;
  if (num_params > 0) {
    const unsigned int full_blk =
        static_cast<unsigned int>((num_params + kBlockThreads - 1) / kBlockThreads);
    lamb_adam_direction_kernel<T><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_grad, d_mu_.data(), d_nu_.data(), d_u_.data(), num_params, g_clip_scale, cfg_.b1, cfg_.b2,
        inv_bc1, inv_bc2, cfg_.eps);

    if (!host_leaves_.empty()) {
      lamb_leaf_trust_ratios_kernel<T, GpuLeafSpan>
          <<<static_cast<unsigned int>(host_leaves_.size()), kBlockThreads, 0, ctx.stream()>>>(
              d_params_inout, d_u_.data(), d_leaves_.data(), host_leaves_.size(),
              d_leaf_ratios_.data());
    }

    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params);
    double* d_part = ctx.arena().alloc<double>(nb);
    lamb_apply_update_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_u_.data(), d_param_leaf_idx_.data(), d_leaf_ratios_.data(), num_params,
        lr_t, d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&step_sq, 1, ctx.stream());
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.trust_scale = g_clip_scale;
  st.step_norm = std::sqrt(std::max(step_sq, 0.0));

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
  return result;
}

template <typename T>
void GpuKfacOptimizer<T>::update_ema(CudaContext& ctx,
                                     const std::vector<GpuKfacBlockInput<T>>& block_inputs,
                                     double cov_ema_decay) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }
  if (block_inputs.empty()) return;

  auto update_wma = [&](double& weight, DeviceBuffer<double>& d_ema, const T* d_stat,
                        std::size_t sz, double bscale) {
    if (d_stat == nullptr || sz == 0) return;
    weight = cov_ema_decay * weight + 1.0;
    const double safe_w = std::max(weight, 1.0e-30);
    const double eta_old = 1.0 - (1.0 / safe_w);
    const double eta_new_scaled = bscale / safe_w;
    const unsigned int blk = static_cast<unsigned int>((sz + kBlockThreads - 1) / kBlockThreads);
    wma_update_scaled_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ema.data(), d_stat, sz, eta_old, eta_new_scaled);
  };

  const std::size_t nb = std::min(states_.size(), block_inputs.size());
  for (std::size_t bi = 0; bi < nb; ++bi) {
    BlockStateGpu& st = states_[bi];
    const GpuKfacBlockInput<T>& inp = block_inputs[bi];
    if (st.meta.kfac_type == ParamBlockType::DenseKronecker ||
        st.meta.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      SubKroneckerGpu& sk = st.kron[0];
      update_wma(sk.weight_a, sk.d_ema_a, inp.d_A, sk.d_a * sk.d_a, inp.batch_scale);
      update_wma(sk.weight_g, sk.d_ema_g, inp.d_G, sk.d_g * sk.d_g, inp.batch_scale);
    } else if (st.meta.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        SubKroneckerGpu& sk = st.kron[j];
        const T* ptr_a = (j < inp.sub_A.size() && inp.sub_A[j] != nullptr)
                             ? inp.sub_A[j]
                             : (inp.d_A != nullptr ? inp.d_A + j * sk.d_a * sk.d_a : nullptr);
        const T* ptr_g = (j < inp.sub_G.size() && inp.sub_G[j] != nullptr)
                             ? inp.sub_G[j]
                             : (inp.d_G != nullptr ? inp.d_G + j * sk.d_g * sk.d_g : nullptr);
        update_wma(sk.weight_a, sk.d_ema_a, ptr_a, sk.d_a * sk.d_a, inp.batch_scale);
        update_wma(sk.weight_g, sk.d_ema_g, ptr_g, sk.d_g * sk.d_g, inp.batch_scale);
      }
    } else {
      update_wma(st.weight_diag, st.d_ema_diag, inp.d_diag, st.meta.size, inp.batch_scale);
    }
  }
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

  const double sq_norm_grads =
      std::max(dot_fp64_to_host<T>(ctx, num_params_, d_pgrad_.data(), d_grad, d_scalars_), 0.0);
  const double sq_norm_scaled = sq_norm_grads * lr_t * lr_t;
  double clip_coeff = 1.0;
  if (cfg_.norm_constraint > 0.0 && sq_norm_scaled > 0.0) {
    clip_coeff = std::min(1.0, std::sqrt(cfg_.norm_constraint / sq_norm_scaled));
  }

  double step_sq = 0.0;
  if (num_params_ > 0) {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(num_params_);
    double* d_part = ctx.arena().alloc<double>(nb);
    kfac_momentum_update_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_velocities_.data(), d_pgrad_.data(), num_params_, -lr_t * clip_coeff,
        cfg_.momentum, d_part);
    reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_part, nb, 1,
                                                                      d_scalars_.data());
    d_scalars_.download(&step_sq, 1, ctx.stream());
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
  stats.trust_scale = clip_coeff;
  stats.norm_constraint = cfg_.norm_constraint;
  stats.precond_norm_sq = sq_norm_grads;
  stats.step_norm = std::sqrt(std::max(step_sq, 0.0));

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

__global__ void outer_scale_f64_kernel(const double* s_a,
                                       std::size_t d_a,
                                       const double* s_g,
                                       std::size_t d_g,
                                       double scale,
                                       double* out_da_x_dg) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= d_a * d_g) return;
  const std::size_t r = idx / d_g;
  const std::size_t c = idx % d_g;
  out_da_x_dg[idx] = scale * s_a[r] * s_g[c];
}

__global__ void copy_nonneg_scaled_diag_f64_kernel(const double* ema_diag,
                                                   double* dst,
                                                   std::size_t offset,
                                                   std::size_t len,
                                                   double scale,
                                                   double add_const) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < len) {
    dst[offset + idx] = scale * fmax(ema_diag[idx], 0.0) + add_const;
  }
}

/// 1-block FP64 exact 1D pi-adjusted Kronecker eigenvalues `m_pi = s * (s_a_pi kron s_g_pi)`.
__global__ void pi_adjusted_1d_outer_f64_kernel(const double* s_a,
                                                std::size_t d_a,
                                                const double* s_g,
                                                std::size_t d_g,
                                                double scale,
                                                double id_w,
                                                double* m_pi_da_x_dg) {
  __shared__ double smem[8];
  __shared__ double s_info[4];  // [n_a, n_g]

  double tr_a_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < d_a; i += blockDim.x) tr_a_loc += fmax(s_a[i], 0.0);
  const double tr_a = block_sum_f64(tr_a_loc, smem);
  __syncthreads();

  double tr_g_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < d_g; i += blockDim.x) tr_g_loc += fmax(s_g[i], 0.0);
  const double tr_g = block_sum_f64(tr_g_loc, smem);
  if (threadIdx.x == 0) {
    s_info[0] = (d_a > 0) ? (tr_a / static_cast<double>(d_a)) : 0.0;
    s_info[1] = (d_g > 0) ? (tr_g / static_cast<double>(d_g)) : 0.0;
  }
  __syncthreads();

  const std::size_t tot = d_a * d_g;
  if (scale <= 1.0e-30) {
    for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) m_pi_da_x_dg[idx] = id_w;
    return;
  }

  const double n_a = s_info[0];
  const double n_g = s_info[1];
  const double d_safe = fmax(id_w / scale, 1.0e-30);

  if (n_a <= 0.0 || n_g <= 0.0) {
    const double val = scale * d_safe;
    for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) m_pi_da_x_dg[idx] = val;
    return;
  }

  const int num_non_scalars = (d_a > 1 ? 1 : 0) + (d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    if (threadIdx.x == 0 && tot > 0) m_pi_da_x_dg[0] = scale * (n_a * n_g + d_safe);
    return;
  }

  const double c_k = exp(0.5 * (log(n_a) + log(n_g)));
  double d_hat = sqrt(d_safe) / c_k;
  if (num_non_scalars == 1) d_hat = d_safe / (c_k * c_k);
  const double scale_a = (d_a == 1) ? 0.0 : (c_k / n_a);
  const double add_a = (d_a == 1) ? c_k : (c_k * d_hat);
  const double scale_g = (d_g == 1) ? 0.0 : (c_k / n_g);
  const double add_g = (d_g == 1) ? c_k : (c_k * d_hat);

  for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const std::size_t r = idx / d_g;
    const std::size_t c = idx % d_g;
    const double va = (d_a == 1) ? c_k : (fmax(s_a[r], 0.0) * scale_a + add_a);
    const double vg = (d_g == 1) ? c_k : (fmax(s_g[c], 0.0) * scale_g + add_g);
    m_pi_da_x_dg[idx] = scale * va * vg;
  }
}

__global__ void compute_m_cross_f64_kernel(const double* m_pi,
                                           const double* kfac_diag,
                                           double* m_cross_out,
                                           std::size_t n,
                                           double id_w) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    m_cross_out[j] = fmax(m_pi[j] - kfac_diag[j], id_w);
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

/// 1-block FP64 per-block trace-matching calibration (`tr(ek_tm) == tr(kfac_diag)` w/ `dim <= 1` fallback).
__global__ void calibrate_ekfac_trace_block_f64_kernel(const double* ekfac_hat,
                                                       const double* kfac_diag,
                                                       double* out,
                                                       std::size_t o1,
                                                       std::size_t l1,
                                                       std::size_t o2,
                                                       std::size_t l2) {
  __shared__ double smem[8];
  __shared__ double s_ratio;
  __shared__ int s_safe;

  const std::size_t dim = l1 + l2;
  if (dim <= 1) {
    for (std::size_t i = threadIdx.x; i < l1; i += blockDim.x) out[o1 + i] = kfac_diag[o1 + i];
    for (std::size_t i = threadIdx.x; i < l2; i += blockDim.x) out[o2 + i] = kfac_diag[o2 + i];
    return;
  }

  double tr_k_loc = 0.0;
  double tr_e_loc = 0.0;
  for (std::size_t i = threadIdx.x; i < l1; i += blockDim.x) {
    tr_k_loc += kfac_diag[o1 + i];
    tr_e_loc += ekfac_hat[o1 + i];
  }
  for (std::size_t i = threadIdx.x; i < l2; i += blockDim.x) {
    tr_k_loc += kfac_diag[o2 + i];
    tr_e_loc += ekfac_hat[o2 + i];
  }
  const double tr_k = block_sum_f64(tr_k_loc, smem);
  __syncthreads();
  const double tr_e = block_sum_f64(tr_e_loc, smem);
  if (threadIdx.x == 0) {
    const bool safe = (tr_e > 1.0e-12 * fmax(tr_k, 1.0));
    s_safe = safe ? 1 : 0;
    s_ratio = safe ? (tr_k / fmax(tr_e, 1.0e-30)) : 1.0;
  }
  __syncthreads();

  if (s_safe != 0) {
    const double r = s_ratio;
    for (std::size_t i = threadIdx.x; i < l1; i += blockDim.x) out[o1 + i] = ekfac_hat[o1 + i] * r;
    for (std::size_t i = threadIdx.x; i < l2; i += blockDim.x) out[o2 + i] = ekfac_hat[o2 + i] * r;
  } else {
    for (std::size_t i = threadIdx.x; i < l1; i += blockDim.x) out[o1 + i] = kfac_diag[o1 + i];
    for (std::size_t i = threadIdx.x; i < l2; i += blockDim.x) out[o2 + i] = kfac_diag[o2 + i];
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

template <typename T>
void GpuKfacOptimizer<T>::update_eigenbases(CudaContext& ctx) {
  if (!initialized_) {
    init(ctx, blocks_, num_params_);
  }

  auto eig_factor = [&](const DeviceBuffer<double>& d_ema, std::size_t n,
                        DeviceBuffer<T>& d_q_out, DeviceBuffer<double>& d_s_out) {
    d_q_out.resize(n * n, false, ctx.stream());
    d_s_out.resize(n, false, ctx.stream());
    if (n == 0) return;
    if (n == 1) {
      const T one_t = T(1);
      d_q_out.upload(&one_t, 1, ctx.stream());
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s_out.data(), d_ema.data(), sizeof(double),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      clamp_nonneg_f64_kernel<<<1, 1, 0, ctx.stream()>>>(d_s_out.data(), 1);
      return;
    }
    DeviceArenaScope scope(ctx.arena());
    const std::size_t nn = n * n;
    const unsigned int blk_nn = static_cast<unsigned int>((nn + kBlockThreads - 1) / kBlockThreads);
    const unsigned int blk_n = static_cast<unsigned int>((n + kBlockThreads - 1) / kBlockThreads);
    double* d_sym = ctx.arena().alloc<double>(nn);
    double* d_q_f64 = ctx.arena().alloc<double>(nn);
    symmetrize_f64_inplace_kernel<<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(d_ema.data(), d_sym, n);
    blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_sym, n, n, n), d_s_out.data(),
                               DeviceMatrixView<double>(d_q_f64, n, n, n));
    clamp_nonneg_f64_kernel<<<blk_n, kBlockThreads, 0, ctx.stream()>>>(d_s_out.data(), n);
    cast_vec_kernel<double, T><<<blk_nn, kBlockThreads, 0, ctx.stream()>>>(d_q_f64, d_q_out.data(), nn);
  };

  for (auto& st : states_) {
    for (auto& sk : st.kron) {
      eig_factor(sk.d_ema_a, sk.d_a, sk.d_eig_q_a, sk.d_eig_s_a);
      eig_factor(sk.d_ema_g, sk.d_g, sk.d_eig_q_g, sk.d_eig_s_g);
    }
  }
  eigenbases_ready_ = true;
}

template <typename T>
void GpuKfacOptimizer<T>::extract_kfac_diag(CudaContext& ctx, double* d_kfac_diag_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_kfac_diag_out, 0, num_params_ * sizeof(double), ctx.stream()));

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    const double s = m.fixed_scale();
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      const std::size_t tot = sk.d_a * sk.d_g;
      if (tot == 0) continue;
      DeviceArenaScope scope(ctx.arena());
      double* d_E = ctx.arena().alloc<double>(tot);
      const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
      outer_scale_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
          sk.d_eig_s_a.data(), sk.d_a, sk.d_eig_s_g.data(), sk.d_g, s, d_E);
      if (!m.has_bias) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_kfac_diag_out + m.offset, d_E, tot * sizeof(double),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        unpack_dense_with_bias_kernel<double><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_E, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_kfac_diag_out);
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        DeviceArenaScope scope(ctx.arena());
        double* d_E = ctx.arena().alloc<double>(tot);
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        outer_scale_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
            sk.d_eig_s_a.data(), sk.d_a, sk.d_eig_s_g.data(), sk.d_g, s, d_E);
        unpack_qmc_atom_kernel<double><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_E, m.offset, n_atoms, j, n_orb, d_kfac_diag_out);
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        copy_nonneg_scaled_diag_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
            st.d_ema_diag.data(), d_kfac_diag_out, m.offset, len, s, 0.0);
      }
    }
  }
}

template <typename T>
void GpuKfacOptimizer<T>::compute_pi_damping_cross(CudaContext& ctx,
                                                   const double* d_kfac_diag,
                                                   double identity_weight,
                                                   double* d_m_cross_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  const double id_w = std::max(identity_weight, 1.0e-30);
  DeviceArenaScope scope(ctx.arena());
  double* d_m_pi = ctx.arena().alloc<double>(num_params_);
  const unsigned int full_blk =
      static_cast<unsigned int>((num_params_ + kBlockThreads - 1) / kBlockThreads);
  fill_const_kernel<double><<<full_blk, kBlockThreads, 0, ctx.stream()>>>(d_m_pi, num_params_, id_w);

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    const double s = m.fixed_scale();
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      const std::size_t tot = sk.d_a * sk.d_g;
      if (tot == 0) continue;
      DeviceArenaScope sub_s(ctx.arena());
      double* d_E = ctx.arena().alloc<double>(tot);
      pi_adjusted_1d_outer_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          sk.d_eig_s_a.data(), sk.d_a, sk.d_eig_s_g.data(), sk.d_g, s, id_w, d_E);
      if (!m.has_bias) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_m_pi + m.offset, d_E, tot * sizeof(double),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        unpack_dense_with_bias_kernel<double><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_E, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_m_pi);
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        DeviceArenaScope sub_s(ctx.arena());
        double* d_E = ctx.arena().alloc<double>(tot);
        pi_adjusted_1d_outer_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
            sk.d_eig_s_a.data(), sk.d_a, sk.d_eig_s_g.data(), sk.d_g, s, id_w, d_E);
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        unpack_qmc_atom_kernel<double><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_E, m.offset, n_atoms, j, n_orb, d_m_pi);
      }
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      if (len > 0) {
        const unsigned int blk = static_cast<unsigned int>((len + kBlockThreads - 1) / kBlockThreads);
        copy_nonneg_scaled_diag_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
            st.d_ema_diag.data(), d_m_pi, m.offset, len, s, id_w);
      }
    }
  }

  compute_m_cross_f64_kernel<<<full_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_m_pi, d_kfac_diag, d_m_cross_out, num_params_, id_w);
}

template <typename T>
void GpuKfacOptimizer<T>::calibrate_ekfac_diag(CudaContext& ctx,
                                               const double* d_ekfac_hat,
                                               const double* d_kfac_diag,
                                               ferminet::opt::EkfacMode mode,
                                               double* d_calibrated_out) const {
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

  // `EkfacMode::TraceMatched`: initialize with `kfac_diag` (covers uncovered params), then trace-match each block:
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_calibrated_out, d_kfac_diag, num_params_ * sizeof(double),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));
  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const std::size_t l1 = std::min(m.in_dim * m.out_dim,
                                      num_params_ > m.offset ? num_params_ - m.offset : 0);
      const std::size_t l2 =
          m.has_bias ? std::min(m.out_dim, num_params_ > m.bias_offset ? num_params_ - m.bias_offset : 0) : 0;
      calibrate_ekfac_trace_block_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_ekfac_hat, d_kfac_diag, d_calibrated_out, m.offset, l1, m.has_bias ? m.bias_offset : 0, l2);
    } else if (m.size > 0) {
      const std::size_t len = std::min(m.size, num_params_ > m.offset ? num_params_ - m.offset : 0);
      calibrate_ekfac_trace_block_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_ekfac_hat, d_kfac_diag, d_calibrated_out, m.offset, len, 0, 0);
    }
  }
}

template <typename T>
void GpuKfacOptimizer<T>::project_to_eigenbasis(CudaContext& ctx,
                                                const T* d_v_in,
                                                T* d_u_out) const {
  assert(eigenbases_ready_);
  if (num_params_ == 0) return;
  if (d_u_out != d_v_in) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_u_out, d_v_in, num_params_ * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      const std::size_t tot = sk.d_a * sk.d_g;
      if (tot == 0) continue;
      DeviceArenaScope scope(ctx.arena());
      T* d_tmp = ctx.arena().alloc<T>(tot);
      if (!m.has_bias) {
        // U = Q_A^T * V * Q_G
        blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, T(1), sk.d_eig_q_a.data(), sk.d_a, d_v_in + m.offset, sk.d_g, T(0),
                      d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0),
                      d_u_out + m.offset, sk.d_g);
      } else {
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_V = ctx.arena().alloc<T>(tot);
        T* d_U = ctx.arena().alloc<T>(tot);
        pack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_v_in, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_V);
        blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, T(1), sk.d_eig_q_a.data(), sk.d_a, d_V, sk.d_g, T(0), d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0), d_U, sk.d_g);
        unpack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_U, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_u_out);
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        DeviceArenaScope scope(ctx.arena());
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_V = ctx.arena().alloc<T>(tot);
        T* d_tmp = ctx.arena().alloc<T>(tot);
        T* d_U = ctx.arena().alloc<T>(tot);
        pack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_v_in, m.offset, n_atoms, j, n_orb, d_V);
        blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, T(1), sk.d_eig_q_a.data(), sk.d_a, d_V, sk.d_g, T(0), d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0), d_U, sk.d_g);
        unpack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_U, m.offset, n_atoms, j, n_orb, d_u_out);
      }
    }
  }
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

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      const std::size_t tot = sk.d_a * sk.d_g;
      if (tot == 0) continue;
      DeviceArenaScope scope(ctx.arena());
      T* d_V = ctx.arena().alloc<T>(M * tot);
      T* d_tmp = ctx.arena().alloc<T>(M * tot);
      const unsigned int x_blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
      const dim3 grid(x_blk, static_cast<unsigned int>(M));
      pack_dense_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_in, m.offset, m.bias_offset, m.has_bias, m.in_dim, m.out_dim, d_V);
      // 1. Right-multiply all M rows by `Q_G`: `[M * d_a, d_g] * [d_g, d_g]`
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M * sk.d_a, sk.d_g,
                    sk.d_g, T(1), d_V, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0), d_tmp, sk.d_g);
      // 2. Left-multiply each `[d_a, d_g]` by `Q_A^T` in ONE strided-batched GEMM:
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g, sk.d_a, T(1),
          sk.d_eig_q_a.data(), sk.d_a, 0LL, d_tmp, sk.d_g, static_cast<long long>(tot), T(0), d_V,
          sk.d_g, static_cast<long long>(tot), M);
      unpack_dense_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_V, M, m.offset, m.bias_offset, m.has_bias, m.in_dim, m.out_dim, d_U_out);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        DeviceArenaScope scope(ctx.arena());
        T* d_V = ctx.arena().alloc<T>(M * tot);
        T* d_tmp = ctx.arena().alloc<T>(M * tot);
        const unsigned int x_blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        const dim3 grid(x_blk, static_cast<unsigned int>(M));
        pack_qmc_atom_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_O_in, m.offset, n_atoms, j, n_orb, d_V);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M * sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_V, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0), d_tmp, sk.d_g);
        blas::gemm_strided_batched<T>(
            ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g, sk.d_a, T(1),
            sk.d_eig_q_a.data(), sk.d_a, 0LL, d_tmp, sk.d_g, static_cast<long long>(tot), T(0), d_V,
            sk.d_g, static_cast<long long>(tot), M);
        unpack_qmc_atom_batch_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
            d_V, M, m.offset, n_atoms, j, n_orb, d_U_out);
      }
    }
  }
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

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerGpu& sk = st.kron[0];
      const std::size_t tot = sk.d_a * sk.d_g;
      if (tot == 0) continue;
      DeviceArenaScope scope(ctx.arena());
      T* d_tmp = ctx.arena().alloc<T>(tot);
      if (!m.has_bias) {
        // V = Q_A * U * Q_G^T
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, T(1), sk.d_eig_q_a.data(), sk.d_a, d_u_in + m.offset, sk.d_g, T(0),
                      d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0),
                      d_v_out + m.offset, sk.d_g);
      } else {
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_U = ctx.arena().alloc<T>(tot);
        T* d_V = ctx.arena().alloc<T>(tot);
        pack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_u_in, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_U);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, T(1), sk.d_eig_q_a.data(), sk.d_a, d_U, sk.d_g, T(0), d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0), d_V, sk.d_g);
        unpack_dense_with_bias_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_V, m.offset, m.bias_offset, m.in_dim, m.out_dim, d_v_out);
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = st.kron.size();
      const std::size_t n_orb = m.out_dim / 3;
      for (std::size_t j = 0; j < n_atoms; ++j) {
        const SubKroneckerGpu& sk = st.kron[j];
        const std::size_t tot = sk.d_a * sk.d_g;
        if (tot == 0) continue;
        DeviceArenaScope scope(ctx.arena());
        const unsigned int blk = static_cast<unsigned int>((tot + kBlockThreads - 1) / kBlockThreads);
        T* d_U = ctx.arena().alloc<T>(tot);
        T* d_tmp = ctx.arena().alloc<T>(tot);
        T* d_V = ctx.arena().alloc<T>(tot);
        pack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_u_in, m.offset, n_atoms, j, n_orb, d_U);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, sk.d_a, sk.d_g,
                      sk.d_a, T(1), sk.d_eig_q_a.data(), sk.d_a, d_U, sk.d_g, T(0), d_tmp, sk.d_g);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, sk.d_a, sk.d_g,
                      sk.d_g, T(1), d_tmp, sk.d_g, sk.d_eig_q_g.data(), sk.d_g, T(0), d_V, sk.d_g);
        unpack_qmc_atom_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
            d_V, m.offset, n_atoms, j, n_orb, d_v_out);
      }
    }
  }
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
        multiply_o_tilde_T_fn) {
  const std::int64_t t = step_;
  const double gram_trace_mean = ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, B, false);
  const double damping =
      ferminet::opt::compute_damping(cfg_.damping, t, gram_trace_mean, variance, nullptr);
  const double lambda_safe = std::max(damping, 1.0e-30);

  // ---------------------------------------------------------------------------
  // FP64-Stabilized `[B, B]` Dual Gram Solve (`cusolverDnDpotrf` + `syevd` fallback)
  // ---------------------------------------------------------------------------
  d_G_f64_.resize(B * B, false, ctx.stream());
  d_G_chol_f64_.resize(B * B, false, ctx.stream());
  d_rhs_f64_.resize(2 * B, false, ctx.stream());
  d_dual_bk_.resize(2 * B, false, ctx.stream());
  d_o_bar_phi_f64_.resize(B, false, ctx.stream());

  {
    const unsigned int bb_blk = static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
    symmetrize_promote_gram_f64_kernel<T><<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), B, lambda_safe);

    const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
    build_dual_rhs_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_eps_bar_b_.data(), d_proj_bk_.data(), d_proj_bk_.data() + B, B, mu_t, need_o_prev,
        use_gauge, d_rhs_f64_.data());
  }

  const std::size_t k_rhs = use_gauge ? 2 : 1;
  bool used_cholesky = false;
  bool used_f32_cholesky = false;
  DeviceArenaScope chol_f32_scope(ctx.arena());
  float* d_G_chol_f32 = nullptr;

  auto solve_f32_refined_f64 = [&](double* d_b_inout, std::size_t nrhs) {
    ScopedHighPrecisionMatmul hp_mm(ctx);
    DeviceArenaScope ref_scope(ctx.arena());
    const std::size_t tot_rhs = B * nrhs;
    const unsigned int rhs_blk = static_cast<unsigned int>((tot_rhs + kBlockThreads - 1) / kBlockThreads);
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
        // `d_G_chol_f64_` was untouched by `Spotrf` and holds exact `G_sym + lambda_safe * I`!
        blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, nrhs, B,
                           -1.0, d_G_chol_f64_.data(), B, d_x, nrhs, 1.0, d_r, nrhs);
      }
      cast_vec_kernel<double, float><<<rhs_blk, kBlockThreads, 0, ctx.stream()>>>(d_r, d_d_f32, tot_rhs);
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

  if constexpr (std::is_same_v<T, float>) {
    if (cfg_.gram.solver == ferminet::opt::SolverType::Cholesky && B >= 128) {
      d_G_chol_f32 = ctx.arena().alloc<float>(B * B);
      const unsigned int bb_blk =
          static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
      cast_vec_kernel<double, float>
          <<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(d_G_chol_f64_.data(), d_G_chol_f32, B * B);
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
    const unsigned int bb_blk = static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
    scale_eigvecs_inv_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
    blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                       d_G_chol_f64_.data(), B, d_rhs_f64_.data(), k_rhs, 0.0, d_vt_rhs, k_rhs);
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B, k_rhs, B, 1.0,
                       d_Vs, B, d_vt_rhs, k_rhs, 0.0, d_rhs_f64_.data(), k_rhs);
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
      const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
      add_mu_oprev_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_proj_bk_.data(), B, mu_t);
    }
    if (use_gauge) {
      d_scalars_.download(&u_re_re, 1, ctx.stream());
    }
  }

  // Back-project `ot_c = O_tilde^T * dual_c` and `ot_u = O_tilde^T * u_re` as aligned `[k_rhs, P]`
  // (`vecs_bk` passed as `[k_rhs, B]` row-major, `out_pk` as `[k_rhs, P]` row-major — 100% aligned!):
  d_backproj_pk_.resize(P * 2, false, ctx.stream());
  multiply_o_tilde_T_fn(ConstDeviceMatrixView<T>(d_dual_bk_.data(), k_rhs, B, B),
                        DeviceMatrixView<T>(d_backproj_pk_.data(), k_rhs, P, P));

  // Assemble `phi_new` (`d_work_p1_`) and gauge vector `vg_re` (`d_work_p2_`):
  double gauge_denom = 1.0;
  double gauge_alpha_norm_sq = 0.0;
  {
    DeviceArenaScope scope(ctx.arena());
    const unsigned int nb = calc_reduce_blocks(P);
    double* d_part = ctx.arena().alloc<double>(2 * nb);
    spring_assemble_phi_and_gauge_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
        d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_.data(), d_backproj_pk_.data(),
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
      const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
      apply_gauge_to_obar_f64_kernel<T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_o_bar_phi_f64_.data(), d_rhs_f64_.data(), B, -lambda_safe * alpha);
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
      eff_lr, cfg_.norm_constraint, cfg_.trust_region_metric, fs_norm_sq, precond_norm_sq,
      phi_norm_sq);

  // Optional Decoupled / Nullspace Weight Decay (reusing already-factored FP64 `(G_c + lam I)`!):
  DeviceArenaScope wd_scope(ctx.arena());
  T* d_v_wd = nullptr;
  double wd_coeff = 0.0;
  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != ferminet::opt::WeightDecayMode::None) {
    wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    T* d_w_wd = ctx.arena().alloc<T>(P);
    d_v_wd = ctx.arena().alloc<T>(P);
    const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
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
      // Nullspace projection: `v_null = w_wd - D^{-1/2} O_tilde^T (G_c + lam I)^{-1} (O_bar w_wd)` + gauge lock
      T* d_qw_t = ctx.arena().alloc<T>(B);
      double* d_cw_f64 = ctx.arena().alloc<double>(B);
      T* d_cw_t = ctx.arena().alloc<T>(B);
      T* d_ot_cw = ctx.arena().alloc<T>(P);
      multiply_o_bar_fn(d_w_wd, d_qw_t);

      const unsigned int b_blk = static_cast<unsigned int>((B + kBlockThreads - 1) / kBlockThreads);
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
        const unsigned int bb_blk =
            static_cast<unsigned int>((B * B + kBlockThreads - 1) / kBlockThreads);
        scale_eigvecs_inv_f64_kernel<<<bb_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_chol_f64_.data(), d_eigvals_f64_.data(), d_Vs, B, 1.0, 0.0, lambda_safe);
        blas::gemv<double>(ctx, blas::Transpose::kTrans, B, B, 1.0, d_G_chol_f64_.data(), B,
                           d_cw_f64, 0.0, d_vt_q);
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, B, B, 1.0, d_Vs, B, d_vt_q, 0.0,
                           d_cw_f64);
      }
      cast_vec_kernel<double, T><<<b_blk, kBlockThreads, 0, ctx.stream()>>>(d_cw_f64, d_cw_t, B);
      multiply_o_tilde_T_fn(ConstDeviceMatrixView<T>(d_cw_t, 1, B, B),
                            DeviceMatrixView<T>(d_ot_cw, 1, P, P));
      compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
      if (use_gauge) {
        const double rhs_wd = dot_fp64_to_host<T>(ctx, P, d_mu_.data(), d_v_wd, d_scalars_);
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
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(&h_bad, d_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  }

  ferminet::opt::OptimizerStepStats stats;
  stats.step = t;
  stats.loss_re = loss_re;
  stats.variance = variance;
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

  if (h_bad == 0) {
    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
    spring_apply_step_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_phi_.data(), d_work_p1_.data(), d_v_wd, P, scale_1, wd_coeff, mom_scale);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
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
    const T* d_walker_weights) {
  const std::size_t B = d_O_inout.rows();
  const std::size_t P = d_O_inout.cols();
  if (!initialized_ || d_phi_.size() != P) {
    init(ctx, P, d_params_inout);
  }
  if (B == 0 || P == 0) return ferminet::opt::OptimizerStepStats{};

  const std::int64_t t = step_;
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0);
  const bool use_gauge = (cfg_.gram.mean_score_weight > 0.0);

  if (d_eps_bar != d_eps_bar_b_.data()) {
    d_eps_bar_b_.resize(B, false, ctx.stream());
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_eps_bar_b_.data(), d_eps_bar, B * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_walker_weights != d_weights_b_.data()) {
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
    // Single-pass coalesced transpose back-projection for 1 or 2 vectors simultaneously!
    const bool two = (vecs_kb.rows() >= 2);
    col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_O_inout, vecs_kb.row_ptr(0), two ? vecs_kb.row_ptr(1) : nullptr, out_kp.row_ptr(0),
        two ? out_kp.row_ptr(1) : nullptr);
  };

  return finish_gram_and_update(ctx, d_params_inout, B, P, loss_re, variance, eff_lr, mu_t,
                                gram_trace, need_o_prev, use_gauge, mul_o_bar, mul_otilde_T);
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
                                           mean_re, variance, d_weights_b_.data());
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
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale;
  const double mu_t = cfg_.momentum.eval(t);
  const bool need_o_prev = (mu_t != 0.0);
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
    const bool two = (vecs_kb.rows() >= 2);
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
      col_dots_1or2_kernel<T><<<c_blk, kBlockThreads, 0, ctx.stream()>>>(
          sub, vecs_kb.row_ptr(0), two ? vecs_kb.row_ptr(1) : nullptr, out_kp.row_ptr(0) + c0,
          two ? (out_kp.row_ptr(1) + c0) : nullptr);
    }
  };

  return finish_gram_and_update(ctx, d_params_inout, B, P, mean_re, variance, eff_lr, mu_t,
                                gram_trace, need_o_prev, use_gauge, mul_o_bar, mul_otilde_T);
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

  const double gram_trace_mean =
      ferminet::opt::compute_intensive_gram_trace_mean(gram_trace, M, /*is_complex=*/true);
  const double damping =
      ferminet::opt::compute_damping(cfg_.damping, t, gram_trace_mean, clip.variance, nullptr);
  const double lambda_safe = std::max(damping, 1.0e-30);

  // 7. FP64 `[M, M]` Dual Gram Solve (`k_rhs = 1` or `3`):
  const std::size_t k_rhs = use_gauge ? 3 : 1;
  d_G_f64_.resize(M * M, false, ctx.stream());
  d_G_chol_f64_.resize(M * M, false, ctx.stream());
  d_rhs_f64_.resize(M * k_rhs, false, ctx.stream());
  d_o_bar_phi_f64_.resize(M, false, ctx.stream());

  {
    const unsigned int mm_blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
    symmetrize_promote_gram_f64_kernel<T><<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_t_.data(), d_G_f64_.data(), d_G_chol_f64_.data(), M, lambda_safe);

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
        d_phi_.data(), d_D_inv_sqrt_.data(), d_mu_.data(), d_mu_im, d_ot_c, d_ot_ur, d_ot_ui, P,
        mu_t, use_gauge, d_work_p1_.data(), d_work_p2_.data(), d_vg_im, d_part);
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
      col_dots_1or2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          O_tilde_mp, d_cw_t, nullptr, d_ot_cw, nullptr);
      compute_nullspace_sub_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_w_wd, d_D_inv_sqrt_.data(), d_ot_cw, P, d_v_wd);
      if (use_gauge) {
        const double rhs0 = dot_fp64_to_host<T>(ctx, P, d_mu_.data(), d_v_wd, d_scalars_);
        const double rhs1 = dot_fp64_to_host<T>(ctx, P, d_mu_im, d_v_wd, d_scalars_);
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

  if (h_bad == 0) {
    const double scale_1 = -eff_lr * tr.trust_scale;
    const double mom_scale = cfg_.constrain_momentum ? tr.trust_scale : 1.0;
    spring_apply_step_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params_inout, d_phi_.data(), d_work_p1_.data(), d_v_wd, P, scale_1, wd_coeff, mom_scale);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_ema_.data(), d_ema_backup_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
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
}

template <typename T>
void GpuSpringOptimizer<T>::upload_state(CudaContext& ctx,
                                         const ferminet::opt::SpringState& host_state) {
  const std::size_t P = host_state.phi.size();
  init(ctx, P, nullptr);
  step_ = host_state.step;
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
__global__ void subsample_col_mean_kernel(ConstDeviceMatrixView<T> O_sub,
                                          T* mu_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = O_sub.rows();
  if (j >= O_sub.cols() || r == 0) return;
  double acc = 0.0;
  for (std::size_t i = 0; i < r; ++i) {
    acc += static_cast<double>(O_sub(i, j));
  }
  mu_out[j] = static_cast<T>(acc / static_cast<double>(r));
}

template <typename T>
__global__ void subsample_center_scale_kernel(ConstDeviceMatrixView<T> O_sub,
                                              const T* mu,
                                              double inv_sqrt_r,
                                              DeviceMatrixView<T> O_bar_out) {
  const std::size_t i = blockIdx.y;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= O_sub.rows() || j >= O_sub.cols()) return;
  O_bar_out(i, j) = static_cast<T>(
      inv_sqrt_r * (static_cast<double>(O_sub(i, j)) - static_cast<double>(mu[j])));
}

template <typename T>
__global__ void ekfac_sbatch_and_ema_kernel(ConstDeviceMatrixView<T> U_proj,
                                            double* ekfac_ema_inout,
                                            double* ekfac_hat_out,
                                            double beta_ek,
                                            double inv_bias_ek) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = U_proj.rows();
  if (j >= U_proj.cols()) return;
  double s_b = 0.0;
  for (std::size_t i = 0; i < r; ++i) {
    const double u = static_cast<double>(U_proj(i, j));
    s_b = fma(u, u, s_b);
  }
  const double ema = beta_ek * ekfac_ema_inout[j] + (1.0 - beta_ek) * s_b;
  ekfac_ema_inout[j] = ema;
  ekfac_hat_out[j] = ema * inv_bias_ek;
}

template <typename T>
__global__ void ekspring_compute_m_factors_kernel(const double* diag_eig,
                                                  const double* m_cross,
                                                  double id_w,
                                                  bool use_pi_damping,
                                                  std::size_t P,
                                                  T* m_sqrt_out,
                                                  T* m_inv_sqrt_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double mj = fmax(diag_eig[j] + (use_pi_damping ? m_cross[j] : id_w), 1.0e-30);
  const double s = sqrt(mj);
  m_sqrt_out[j] = static_cast<T>(s);
  m_inv_sqrt_out[j] = static_cast<T>(1.0 / s);
}

template <typename T>
__global__ void ekspring_scale_rows_by_vec_kernel(ConstDeviceMatrixView<T> U_in,
                                                  const T* scale_p,
                                                  DeviceMatrixView<T> A_out) {
  const std::size_t i = blockIdx.y;
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= U_in.rows() || j >= U_in.cols()) return;
  A_out(i, j) = static_cast<T>(static_cast<double>(U_in(i, j)) * static_cast<double>(scale_p[j]));
}

template <typename T>
__global__ void elemwise_mul_kernel(const T* a, const T* b, T* out, std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(static_cast<double>(a[j]) * static_cast<double>(b[j]));
  }
}

template <typename T>
__global__ void linear_comb_2_kernel(const T* a, double ca, const T* b, double cb, T* out, std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(ca * static_cast<double>(a[j]) + cb * static_cast<double>(b[j]));
  }
}

template <typename T>
__global__ void linear_comb_3_kernel(const T* a, double ca,
                                     const T* b, double cb,
                                     const T* c, double cc,
                                     T* out, std::size_t n) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n) {
    out[j] = static_cast<T>(ca * static_cast<double>(a[j]) +
                            cb * static_cast<double>(b[j]) +
                            cc * static_cast<double>(c[j]));
  }
}

template <typename T>
__global__ void ekspring_combine_uk_kernel(const T* u_prev,
                                           double mu_t,
                                           const T* g_tilde,
                                           double s_g,
                                           const T* art_w1,
                                           const T* m_inv_sqrt,
                                           std::size_t P,
                                           T* u_k_out,
                                           T* u_unw_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double uk = mu_t * static_cast<double>(u_prev[j]) +
                    s_g * static_cast<double>(g_tilde[j]) -
                    static_cast<double>(art_w1[j]);
  u_k_out[j] = static_cast<T>(uk);
  u_unw_out[j] = static_cast<T>(static_cast<double>(m_inv_sqrt[j]) * uk);
}

template <typename T>
__global__ void vec_var_f64_kernel(const T* x, std::size_t n, double* var_out) {
  __shared__ double smem[8];
  __shared__ double s_mean;
  double s = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) s += static_cast<double>(x[i]);
  const double tot = block_sum_f64(s, smem);
  if (threadIdx.x == 0) s_mean = (n > 0) ? (tot / static_cast<double>(n)) : 0.0;
  __syncthreads();
  double v = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    const double d = static_cast<double>(x[i]) - s_mean;
    v = fma(d, d, v);
  }
  const double v_tot = block_sum_f64(v, smem);
  if (threadIdx.x == 0) *var_out = (n > 0) ? (v_tot / static_cast<double>(n)) : 0.0;
}

/// Robust (median + MAD) winsorized variance of `x[0..n)` on host: non-finite entries are dropped,
/// samples are clipped to `median +/- clip_mad_mult * 1.4826 * MAD` (fallback: mean |x - median|),
/// then the population variance of the clipped samples is returned. 50% breakdown point, exact for
/// Gaussian batches at `clip_mad_mult = 10`, and a single NaN/Inf walker can no longer zero `q_fs_oos`.
inline double robust_winsorized_var_host(std::vector<double>& x, double clip_mad_mult) {
  std::size_t m = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (std::isfinite(x[i])) x[m++] = x[i];
  }
  x.resize(m);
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
  double s = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    x[i] = std::clamp(x[i], med - half_w, med + half_w);
    s += x[i];
  }
  const double mean = s / static_cast<double>(m);
  double v = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    const double d = x[i] - mean;
    v = std::fma(d, d, v);
  }
  return v / static_cast<double>(m);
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

/// Reusable FP64 `[r, r]` SPD Cholesky (with `syevd_device<double>` fallback) factorizer on GPU.
struct GpuSpdFactorF64 {
  std::size_t r = 0;
  double diag_reg = 1.0e-6;
  bool used_cholesky = false;
  DeviceBuffer<double> d_G_sym;
  DeviceBuffer<double> d_factor;
  DeviceBuffer<double> d_eigs;

  template <typename T>
  void factor(CudaContext& ctx,
              const T* d_G_t,
              std::size_t n,
              double reg,
              ferminet::opt::SolverType solver,
              DeviceBuffer<int>& d_info) {
    r = n;
    diag_reg = std::max(reg, 1.0e-30);
    used_cholesky = false;
    if (r == 0) return;
    if (d_info.size() < 2) d_info.resize(2, false, ctx.stream());
    d_G_sym.resize(r * r, false, ctx.stream());
    d_factor.resize(r * r, false, ctx.stream());

    const unsigned int blk = static_cast<unsigned int>((r * r + kBlockThreads - 1) / kBlockThreads);
    symmetrize_promote_gram_f64_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(
        d_G_t, d_G_sym.data(), d_factor.data(), r, diag_reg);

    if (solver == ferminet::opt::SolverType::Cholesky) {
      DeviceArenaScope scope(ctx.arena());
      const int ri = static_cast<int>(r);
      int lwork = 0;
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(
          ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri, d_factor.data(), ri, &lwork));
      double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri,
                                               d_factor.data(), ri, d_work, lwork, d_info.data()));
      const double min_pivot = 0.5 * std::sqrt(diag_reg);
      check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_factor.data(), r, min_pivot, d_info.data(), d_info.data() + 1);
      int h_ok = 0;
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info.data() + 1, sizeof(int),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      if (h_ok == 1) {
        used_cholesky = true;
        return;
      }
    }

    d_eigs.resize(r, false, ctx.stream());
    blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_G_sym.data(), r, r, r),
                               d_eigs.data(), DeviceMatrixView<double>(d_factor.data(), r, r, r));
  }

  template <typename T>
  void solve_vec(CudaContext& ctx, const T* d_rhs_t, T* d_sol_t, DeviceBuffer<int>& d_info) const {
    if (r == 0) return;
    DeviceArenaScope scope(ctx.arena());
    double* d_b = ctx.arena().alloc<double>(r);
    const unsigned int blk_r = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);
    cast_vec_kernel<T, double><<<blk_r, kBlockThreads, 0, ctx.stream()>>>(d_rhs_t, d_b, r);

    if (used_cholesky) {
      const int ri = static_cast<int>(r);
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ri, 1,
                                               d_factor.data(), ri, d_b, ri, d_info.data()));
    } else {
      double* d_vt_b = ctx.arena().alloc<double>(r);
      double* d_Vs = ctx.arena().alloc<double>(r * r);
      const unsigned int blk_rr = static_cast<unsigned int>((r * r + kBlockThreads - 1) / kBlockThreads);
      scale_eigvecs_inv_f64_kernel<<<blk_rr, kBlockThreads, 0, ctx.stream()>>>(
          d_factor.data(), d_eigs.data(), d_Vs, r, 1.0, 0.0, diag_reg);
      blas::gemv<double>(ctx, blas::Transpose::kTrans, r, r, 1.0, d_factor.data(), r, d_b, 0.0, d_vt_b);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, r, r, 1.0, d_Vs, r, d_vt_b, 0.0, d_b);
    }
    cast_vec_kernel<double, T><<<blk_r, kBlockThreads, 0, ctx.stream()>>>(d_b, d_sol_t, r);
  }
};

template <typename T>
bool check_vec_all_finite_gpu(CudaContext& ctx, const T* d_x, std::size_t n, DeviceBuffer<int>& d_info) {
  if (n == 0) return true;
  if (d_info.size() < 2) d_info.resize(2, false, ctx.stream());
  const int zero = 0;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_info.data(), &zero, sizeof(int), cudaMemcpyHostToDevice, ctx.stream()));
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
    const double inv_sqrt_r = 1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r, 1)));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r, O_bar_v);
  }

  // `Z_r = K_t^{-1} O_bar_r^T`, `G_K = O_bar_r Z_r^T` (`[r, r]`):
  curv_.apply_inverse_batch(ctx, O_bar_v, Z_r_v);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, r, r, P, T(1),
                d_O_bar, P, d_Z_r, P, T(0), d_G_K, r);

  GpuSpdFactorF64 ak_factor;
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
        return synced.optim.ekspring;
      }(), blocks, num_params, init_ctx, d_init_params) {}

template <typename T>
void GpuEkSpringOptimizer<T>::init(CudaContext& ctx, std::size_t num_params, const T* d_init_params) {
  ctx.bind_device();
  num_params_ = num_params;
  step_ = 0;
  ekfac_step_ = 0;
  adaptive_var_ = ferminet::opt::AdaptiveVarState{};
  curv_.init(ctx, blocks_, num_params_);
  d_velocity_.resize(num_params_, true, ctx.stream());
  d_kfac_diag_.resize(num_params_, true, ctx.stream());
  d_ekfac_diag_ema_.resize(num_params_, true, ctx.stream());
  d_ekfac_ema_backup_.resize(num_params_, true, ctx.stream());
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
                             d_O_oos_r_x_p, oos_eval_walkers, oos_log_psi_fn, sub_log_psi_fn, {});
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
  ctx.bind_device();
  const std::size_t P = d_O_sub_r_x_p.cols();
  const std::size_t r = d_O_sub_r_x_p.rows();
  if (!initialized_ || d_velocity_.size() != P) {
    init(ctx, P, d_params_inout);
  }

  // Backup EKFAC EMA & adaptive damping state for exact NaN rollback:
  if (P > 0) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ekfac_ema_backup_.data(), d_ekfac_diag_ema_.data(),
                                        P * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  const std::int64_t ekfac_step_backup = ekfac_step_;
  const ferminet::opt::AdaptiveVarState adaptive_var_backup = adaptive_var_;

  const std::int64_t t = step_;
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale;
  const double alpha_t = std::clamp(cfg_.alpha.eval(t), 1.0e-7, 1.0 - 1.0e-6);
  const double one_m_alpha = 1.0 - alpha_t;
  const double rho_t = one_m_alpha / alpha_t;
  const double mu_t = (t == 0) ? 0.0 : cfg_.momentum.eval(t);
  const double lam_t =
      ferminet::opt::compute_damping(cfg_.damping, t, 0.0, clipped_variance, &adaptive_var_);
  const double id_w = std::max(lam_t + cfg_.l2_reg, 1.0e-30);

  // Trap A: Lazy Kronecker covariance & eigenbasis refresh (+ cold-start warmup).
  // Checkpoints do not carry Kronecker EMAs / eigenbases: when they are missing (e.g. same-optimizer
  // restore at a non-cadence step) force a covariance update so eigenbases are never built from zeros.
  const bool eig_missing = !curv_.eigenbases_ready();
  if (!kfac_inputs.empty() && full_batch_walkers > 0 && (eig_missing || cfg_.should_update_cov(t))) {
    curv_.update_ema(ctx, kfac_inputs, cfg_.cov_ema_decay);
  }
  if (!skip_eigen_refresh && (eig_missing || cfg_.should_update_eig(t))) {
    curv_.update_eigenbases(ctx);
    curv_.extract_kfac_diag(ctx, d_kfac_diag_.data());
  }

  DeviceArenaScope scope(ctx.arena());
  const unsigned int p_blk = static_cast<unsigned int>((P + kBlockThreads - 1) / kBlockThreads);
  const unsigned int r_blk = static_cast<unsigned int>((r + kBlockThreads - 1) / kBlockThreads);

  // Each Kronecker block packs its parameters before writing its projected columns.
  // Reuse the centered score matrix for projection and subsequent row whitening.
  T* d_mu = ctx.arena().alloc<T>(P);
  const bool reuse_scores = !reusable_subsample_scores.empty() && d_O_oos_r_x_p.empty() &&
      reusable_subsample_scores.data() == d_O_sub_r_x_p.data() &&
      reusable_subsample_scores.rows() == r && reusable_subsample_scores.cols() == P &&
      reusable_subsample_scores.ld() == P && d_O_sub_r_x_p.ld() == P;
  T* d_A_r = reuse_scores ? reusable_subsample_scores.data() : ctx.arena().alloc<T>(r * P);
  T* d_G_w = ctx.arena().alloc<T>(r * r);
  DeviceMatrixView<T> A_r_v(d_A_r, r, P, P);

  subsample_col_mean_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_O_sub_r_x_p, d_mu);
  {
    const double inv_sqrt_r = 1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r, 1)));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r, A_r_v);
  }

  curv_.project_batch_to_eigenbasis(ctx, A_r_v, A_r_v);

  // Zero-extra-GEMM EKFAC diagonal second-moment EMA + TraceMatched calibration + 1D pi-damping:
  double* d_ekfac_hat = ctx.arena().alloc<double>(P);
  double* d_diag_eig = ctx.arena().alloc<double>(P);
  double* d_m_cross = ctx.arena().alloc<double>(P);
  T* d_m_sqrt = ctx.arena().alloc<T>(P);
  T* d_m_inv_sqrt = ctx.arena().alloc<T>(P);

  const double beta_ek = cfg_.ekfac_ema_decay;
  const double bias_ek =
      (beta_ek > 0.0)
          ? std::max(1.0 - std::pow(beta_ek, static_cast<double>(ekfac_step_ + 1)), 1.0e-12)
          : 1.0;
  ekfac_sbatch_and_ema_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      A_r_v, d_ekfac_diag_ema_.data(), d_ekfac_hat, beta_ek, 1.0 / bias_ek);
  ++ekfac_step_;

  if (cfg_.use_ekfac) {
    curv_.calibrate_ekfac_diag(ctx, d_ekfac_hat, d_kfac_diag_.data(), cfg_.ekfac_mode, d_diag_eig);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_diag_eig, d_kfac_diag_.data(), P * sizeof(double),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  if (cfg_.use_pi_damping) {
    curv_.compute_pi_damping_cross(ctx, d_kfac_diag_.data(), id_w, d_m_cross);
  }
  ekspring_compute_m_factors_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_diag_eig, d_m_cross, id_w, cfg_.use_pi_damping, P, d_m_sqrt, d_m_inv_sqrt);

  // Whitened rows `A_r = U_proj * m_inv_sqrt` and `G_w = A_r * A_r^T` (`[r, r]`):
  {
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    ekspring_scale_rows_by_vec_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        A_r_v, d_m_inv_sqrt, A_r_v);
  }
  // Full GEMM can split the long parameter reduction across SMs for FP32 score matrices.
  if (std::is_same_v<T, float> && ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && P > r) {
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, r, r, P,
                  T(1), d_A_r, P, d_A_r, P, T(0), d_G_w, r);
  } else {
    blas::syrk<T>(ctx, blas::Transpose::kNoTrans, r, P, T(1), d_A_r, P, T(0), d_G_w, r);
  }

  GpuSpdFactorF64 gw_factor;
  gw_factor.factor(ctx, d_G_w, r, rho_t, cfg_.solver, d_info_);

  // Trap B: Paired step-k projection of `g_eff` and primal-space `v_{k-1}` into whitened eigenbasis:
  T* d_g_eig = ctx.arena().alloc<T>(P);
  T* d_g_tilde = ctx.arena().alloc<T>(P);
  curv_.project_to_eigenbasis(ctx, d_grad_all, d_g_eig);
  elemwise_mul_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_g_eig, d_m_inv_sqrt, d_g_tilde, P);

  T* d_u_prev = ctx.arena().alloc<T>(P);
  if (t > 0) {
    T* d_v_eig = ctx.arena().alloc<T>(P);
    curv_.project_to_eigenbasis(ctx, d_velocity_.data(), d_v_eig);
    elemwise_mul_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_eig, d_m_sqrt, d_u_prev, P);
  } else {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_u_prev, 0, P * sizeof(T), ctx.stream()));
  }

  // Exact cancellation-free `r x r` whitened predictive-residual Woodbury solve:
  const double c_gain = (cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::UnitEma)
                            ? (rho_t * (1.0 - mu_t))
                            : ((cfg_.momentum_gain_mode == ferminet::opt::MomentumGainMode::Calibrated)
                                   ? (1.0 + rho_t * (1.0 - mu_t))
                                   : (1.0 - mu_t));
  const double s_g = c_gain / rho_t;

  T* d_ar_g = ctx.arena().alloc<T>(r);
  T* d_ar_uprev = ctx.arena().alloc<T>(r);
  T* d_rhs1 = ctx.arena().alloc<T>(r);
  T* d_w1 = ctx.arena().alloc<T>(r);
  blas::gemv<T>(ctx, blas::Transpose::kNoTrans, r, P, T(1), d_A_r, P, d_g_tilde, T(0), d_ar_g);
  if (t > 0 && (mu_t != 0.0 || cfg_.use_geodesic)) {
    blas::gemv<T>(ctx, blas::Transpose::kNoTrans, r, P, T(1), d_A_r, P, d_u_prev, T(0), d_ar_uprev);
  } else {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_ar_uprev, 0, r * sizeof(T), ctx.stream()));
  }
  linear_comb_2_kernel<T><<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_ar_g, s_g, d_ar_uprev, mu_t, d_rhs1, r);
  gw_factor.solve_vec(ctx, d_rhs1, d_w1, d_info_);

  T* d_art_w1 = ctx.arena().alloc<T>(P);
  T* d_u_k = ctx.arena().alloc<T>(P);
  T* d_u_unw = ctx.arena().alloc<T>(P);
  T* d_v_raw = ctx.arena().alloc<T>(P);
  blas::gemv<T>(ctx, blas::Transpose::kTrans, r, P, T(1), d_A_r, P, d_w1, T(0), d_art_w1);
  ekspring_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_u_prev, mu_t, d_g_tilde, s_g, d_art_w1, d_m_inv_sqrt, P, d_u_k, d_u_unw);
  curv_.lift_from_eigenbasis(ctx, d_u_unw, d_v_raw);

  // Trap C: Cosine-annealed `nc_t` + OOS empirical Fubini-Study trust region:
  const double nc_t = cfg_.norm_anneal.eval(t);
  const double u_norm_sq = dot_fp64_to_host<T>(ctx, P, d_u_k, nullptr, d_scalars_);
  const double w1_norm_sq = dot_fp64_to_host<T>(ctx, r, d_w1, nullptr, d_scalars_);
  const double ar_uk_sq = (rho_t * rho_t) * w1_norm_sq;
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

  // Out-of-sample empirical Fubini-Study variance `q_fs_oos` (exact `O_oos * v_raw` or 2 cheap forward passes):
  double q_fs_oos = 0.0;
  if (cfg_.use_oos_trust_region) {
    if (d_O_oos_r_x_p.rows() > 0 && d_O_oos_r_x_p.cols() == P) {
      const std::size_t r_oos = d_O_oos_r_x_p.rows();
      T* d_j_oos = ctx.arena().alloc<T>(r_oos);
      blas::gemv<T>(ctx, blas::Transpose::kNoTrans, r_oos, P, T(1), d_O_oos_r_x_p.data(),
                    d_O_oos_r_x_p.ld(), d_v_raw, T(0), d_j_oos);
      vec_var_f64_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(d_j_oos, r_oos, d_scalars_.data());
      d_scalars_.download(&q_fs_oos, 1, ctx.stream());
      ctx.synchronize();
    } else if (oos_log_psi_fn && oos_eval_walkers > 0) {
      const double v_norm = std::sqrt(std::max(dot_fp64_to_host<T>(ctx, P, d_v_raw, nullptr, d_scalars_), 0.0));
      if (v_norm > 1.0e-30 && std::isfinite(v_norm)) {
        // Scale FD perturbation to the candidate step (|Delta log|psi|| ~ 1e-2) and above
        // FP32 per-parameter ULP floor so 1M+ parameter networks never suffer FD underflow.
        double s_pre = 1.0;
        if (cfg_.trust_region_mode != ferminet::opt::TrustRegionMetric::None && nc_t > 0.0 && q_metric > 0.0) {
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

        T* d_p_tmp = ctx.arena().alloc<T>(P);
        T* d_lp_p = ctx.arena().alloc<T>(oos_eval_walkers);
        T* d_lp_m = ctx.arena().alloc<T>(oos_eval_walkers);
        T* d_j_oos = ctx.arena().alloc<T>(oos_eval_walkers);

        linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_params_inout, 1.0, d_v_raw, +step_dir, d_p_tmp, P);
        oos_log_psi_fn(ctx, d_p_tmp, d_lp_p);
        linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_params_inout, 1.0, d_v_raw, -step_dir, d_p_tmp, P);
        oos_log_psi_fn(ctx, d_p_tmp, d_lp_m);

        const unsigned int o_blk =
            static_cast<unsigned int>((oos_eval_walkers + kBlockThreads - 1) / kBlockThreads);
        fd_centered_j_kernel<T><<<o_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_lp_p, d_lp_m, 1.0 / (2.0 * step_dir), oos_eval_walkers, d_j_oos);
        // Robust median + 10*1.4826*MAD (~10 sigma) winsorization leaves Gaussian batches exact while
        // bounding single-walker nodal singularities (and dropping NaN/Inf walkers) on the host.
        std::vector<T> h_j_t(oos_eval_walkers);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_j_t.data(), d_j_oos, oos_eval_walkers * sizeof(T),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        std::vector<double> h_j(h_j_t.begin(), h_j_t.end());
        q_fs_oos = robust_winsorized_var_host(h_j, 10.0);
      }
    }
    if (!std::isfinite(q_fs_oos) || q_fs_oos < 0.0) q_fs_oos = 0.0;
    if (cfg_.trust_region_mode != ferminet::opt::TrustRegionMetric::None && nc_t > 0.0 &&
        cfg_.oos_fs_scale > 0.0) {
      q_metric = std::max(q_metric, q_fs_oos / (cfg_.oos_fs_scale * cfg_.oos_fs_scale));
    }
  }

  double s_k = 1.0;
  if (cfg_.trust_region_mode != ferminet::opt::TrustRegionMetric::None && nc_t > 0.0 && q_metric > 0.0) {
    s_k = std::min(1.0, std::sqrt(nc_t) / std::max(eff_lr * std::sqrt(q_metric), 1.0e-30));
  }
  const double step_norm = eff_lr * s_k * std::sqrt(std::max(q_metric, 0.0));
  const double delta1_feff_norm = eff_lr * s_k * std::sqrt(std::max(q_feff, 0.0));
  const double oos_fs_norm = eff_lr * s_k * std::sqrt(std::max(q_fs_oos, 0.0));

  const double scale_1 = -eff_lr * s_k;
  T* d_delta1 = ctx.arena().alloc<T>(P);
  T* d_delta_theta = ctx.arena().alloc<T>(P);
  scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_raw, scale_1, d_delta1, P);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_delta_theta, d_delta1, P * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));

  // Challenge 2: Zero-Bias Cross-Step Polarized Bilinear Geodesic Guard on GPU:
  ferminet::opt::RncDiagnostics geo_diag{};
  if (cfg_.use_geodesic && sub_log_psi_fn &&
      t >= std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 1) && delta1_feff_norm > 1.0e-30) {
    const double prev_u_sq = dot_fp64_to_host<T>(ctx, P, d_u_prev, nullptr, d_scalars_);
    const double prev_ar_sq = dot_fp64_to_host<T>(ctx, r, d_ar_uprev, nullptr, d_scalars_);
    const double v_prev_feff = std::sqrt(std::max(one_m_alpha * prev_u_sq + alpha_t * prev_ar_sq, 0.0));

    if (v_prev_feff > 1.0e-12) {
      const double match_scale = -delta1_feff_norm / v_prev_feff;
      const double v_bar_euc =
          std::abs(match_scale) *
          std::sqrt(std::max(dot_fp64_to_host<T>(ctx, P, d_velocity_.data(), nullptr, d_scalars_), 0.0));
      const double d1_euc =
          std::sqrt(std::max(dot_fp64_to_host<T>(ctx, P, d_delta1, nullptr, d_scalars_), 0.0));

      if (std::isfinite(v_bar_euc) && std::isfinite(d1_euc) && v_bar_euc > 1.0e-30 && d1_euc > 1.0e-30) {
        double ca = 0.0, cb = 0.0, fd_scale = 0.0;
        if constexpr (std::is_same_v<T, float>) {
          // Calibrate 4-pt bilinear stencil to |Delta log|psi|| ~ 0.05 per axis so the
          // second-order signal (~2.5e-3) stays far above FP32 log|psi| and param ULP floors.
          double alpha_fd = std::clamp(0.05 / std::max(delta1_feff_norm, 1.0e-6), 0.5, 4.0);
          const double sqrt_p = std::sqrt(static_cast<double>(std::max<std::size_t>(P, 1)));
          const double min_rms = std::min(v_bar_euc, d1_euc) / sqrt_p;
          if (min_rms > 1.0e-30 && alpha_fd * min_rms < 5.0e-4) {
            const double alpha_max_fs = 0.15 / std::max(delta1_feff_norm, 1.0e-6);
            alpha_fd = std::min(5.0e-4 / min_rms, std::max(alpha_fd, alpha_max_fs));
          }
          // Never over-perturb the larger-norm axis: cap per-parameter RMS displacement at 0.1
          // (mirrors the OOS FD `step_cap`), keeping the 4-pt stencil local under ill-conditioned `M_k`.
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

        T* d_p_tmp = ctx.arena().alloc<T>(P);
        T* d_lp_pp = ctx.arena().alloc<T>(r);
        T* d_lp_pm = ctx.arena().alloc<T>(r);
        T* d_lp_mp = ctx.arena().alloc<T>(r);
        T* d_lp_mm = ctx.arena().alloc<T>(r);
        T* d_f2 = ctx.arena().alloc<T>(r);
        T* d_F2_bar = ctx.arena().alloc<T>(r);
        T* d_c2 = ctx.arena().alloc<T>(r);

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

        fd_4pt_bilinear_kernel<T><<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm, fd_scale, r, d_f2);
        const double inv_sqrt_r = 1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r, 1)));
        center_scale_1d_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(d_f2, r, inv_sqrt_r, d_F2_bar);

        // Reuse ALREADY-FACTORED `(rho I_r + G_w)` FP64 Cholesky (ZERO extra Cholesky!):
        gw_factor.solve_vec(ctx, d_F2_bar, d_c2, d_info_);

        T* d_u2 = ctx.arena().alloc<T>(P);
        T* d_gw_c2 = ctx.arena().alloc<T>(r);
        blas::gemv<T>(ctx, blas::Transpose::kTrans, r, P, T(-1), d_A_r, P, d_c2, T(0), d_u2);
        blas::gemv<T>(ctx, blas::Transpose::kNoTrans, r, r, T(1), d_G_w, r, d_c2, T(0), d_gw_c2);
        const double u2_sq = dot_fp64_to_host<T>(ctx, P, d_u2, nullptr, d_scalars_);
        const double gwc2_sq = dot_fp64_to_host<T>(ctx, r, d_gw_c2, nullptr, d_scalars_);
        const double v2_feff = std::sqrt(std::max(one_m_alpha * u2_sq + alpha_t * gwc2_sq, 0.0));
        const double geo_scale = std::min(1.0, (cfg_.geodesic_max_ratio * delta1_feff_norm) /
                                                   std::max(0.5 * v2_feff, 1.0e-30));

        T* d_u2_unw = ctx.arena().alloc<T>(P);
        T* d_delta2 = ctx.arena().alloc<T>(P);
        elemwise_mul_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_u2, d_m_inv_sqrt, d_u2_unw, P);
        blas::scal<T>(ctx, P, static_cast<T>(geo_scale), d_u2_unw);
        curv_.lift_from_eigenbasis(ctx, d_u2_unw, d_delta2);

        geo_diag.accel_scale = geo_scale;
        geo_diag.d2_norm_sq = (geo_scale * v2_feff) * (geo_scale * v2_feff);

        const bool geo_guard_enabled =
            (cfg_.geodesic_guard.min_ess > 0.0 || cfg_.geodesic_guard.max_defect > 0.0);
        if (!geo_guard_enabled) {
          linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_delta1, 1.0, d_delta2, 0.5, d_delta_theta, P);
          geo_diag.step_fraction = 1.0;
          geo_diag.ess = 1.0;
          geo_diag.defect = 0.0;
          geo_diag.backtracks = 0;
        } else {
          // Binary accept/reject geodesic guard (matches JAX PR #18): never backtrack/shrink
          // first-order `d_delta1`; either accept `d_delta1 + 0.5 * d_delta2` or keep full `d_delta1`.
          T* d_lp0 = ctx.arena().alloc<T>(r);
          T* d_lp_try = ctx.arena().alloc<T>(r);
          sub_log_psi_fn(ctx, d_params_inout, d_lp0);

          linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_params_inout, 1.0, d_delta1, 1.0, d_delta2, 0.5, d_p_tmp, P);
          sub_log_psi_fn(ctx, d_p_tmp, d_lp_try);

          std::vector<T> h_lp0(r), h_lp_try(r), h_w1(r);
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp0.data(), d_lp0, r * sizeof(T),
                                              cudaMemcpyDeviceToHost, ctx.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_lp_try.data(), d_lp_try, r * sizeof(T),
                                              cudaMemcpyDeviceToHost, ctx.stream()));
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_w1.data(), d_w1, r * sizeof(T),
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
            for (std::size_t i = 0; i < r; ++i) {
              const double d_act = dl[i] - mean_dl;
              const double u = std::exp(2.0 * d_act - max_2dl);
              s1 += u;
              s2 += u * u;
              const double d_lin = scale_1 * rho_t * static_cast<double>(h_w1[i]) * sqrt_r;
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
                d_delta1, 1.0, d_delta2, 0.5, d_delta_theta, P);
            geo_diag.backtracks = 0;
          } else {
            geo_diag.accel_scale = 0.0;
            geo_diag.backtracks = 1;
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_delta_theta, d_delta1, P * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          }
        }
      }
    }
  }

  // Decoupled anti-windup velocity write-back `s_buf = min(1, gamma_aw * s_k)`:
  const double s_buf = cfg_.constrain_momentum
                           ? ((cfg_.anti_windup_factor > 0.0)
                                  ? std::min(1.0, cfg_.anti_windup_factor * s_k)
                                  : 1.0)
                           : 1.0;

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
    blas::axpy<T>(ctx, P, static_cast<T>(-wd_coeff), d_w_wd, d_delta_theta);
  }

  const bool finite_ok = std::isfinite(loss_re) &&
                         check_vec_all_finite_gpu<T>(ctx, d_delta_theta, P, d_info_) &&
                         check_vec_all_finite_gpu<T>(ctx, d_v_raw, P, d_info_);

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
  st.rnc = geo_diag;

  if (finite_ok) {
    blas::axpy<T>(ctx, P, T(1), d_delta_theta, d_params_inout);
    scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_v_raw, s_buf, d_velocity_.data(), P);
    ++step_;
  } else {
    if (P > 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(),
                                          P * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    ekfac_step_ = ekfac_step_backup;
    adaptive_var_ = adaptive_var_backup;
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
  }
}

template <typename T>
void GpuEkSpringOptimizer<T>::reset_velocity(CudaContext& ctx) {
  if (num_params_ > 0 && d_velocity_.size() == num_params_) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_velocity_.data(), 0, num_params_ * sizeof(T), ctx.stream()));
  }
}

template <typename T>
void GpuEkSpringOptimizer<T>::upload_state(CudaContext& ctx,
                                           const ferminet::opt::EkSpringState& host_state) {
  const std::size_t P = host_state.velocity.size();
  if (!initialized_ || d_velocity_.size() != P) init(ctx, P, nullptr);
  step_ = host_state.step;
  ekfac_step_ = host_state.ekfac_step;
  adaptive_var_ = host_state.adaptive_var;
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

// =============================================================================
// Explicit Template Instantiations (`float` and `double`)
// =============================================================================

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
