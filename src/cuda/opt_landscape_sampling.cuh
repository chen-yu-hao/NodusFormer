#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ferminet/cuda/runtime.hpp"

namespace ferminet::cuda::detail {

struct ImportanceWeightStats {
  double ess_norm = 1.0;       ///< Normalized ESS: 1 / (B * sum_b p_b^2) in [1/B, 1]
  double ess_rel = 1.0;        ///< Relative ESS vs base weights (== ess_norm when base is uniform)
  double kl_div = 0.0;         ///< Forward KL D_KL(p || uniform) = sum_b p_b * log(B * p_b) >= 0
  double kl_rel = 0.0;         ///< Relative KL D_KL(p || p_base) = sum_b p_b * log(p_b / p_base) >= 0
  double energy_is = 0.0;      ///< Importance-reweighted mean energy: sum_b p_b * E_L(x_b)
  double energy_var = 0.0;     ///< Importance-reweighted variance: sum_b p_b * (E_L(x_b) - energy_is)^2
  double energy_se = 0.0;      ///< Importance-reweighted SE: sqrt(sum_b p_b^2 * (E_L(x_b) - energy_is)^2)
  double logw_median = 0.0;    ///< Median finite raw log-weight used for gauge-invariant centering
  std::size_t num_finite = 0;  ///< Count of walkers with finite log-weights
  bool finite = true;          ///< True iff sum_w > 0 and computed statistics are finite
};

/// Compute exact Born importance weights `p_b = softmax(log_w)` for tempered-Born sampling
/// `x_b ~ |Psi|^{alpha_t}` (`delta_alpha = 2.0 - alpha_t`), with optional upper log-weight clip
/// `log_w_b - median(log_w) <= logw_clip` (`logw_clip <= 0` disables clipping).
template <typename T>
ImportanceWeightStats compute_tempered_born_weights_cuda(CudaContext& ctx,
                                                         std::size_t B,
                                                         const T* d_log_abs,
                                                         const T* d_E_L,
                                                         double delta_alpha,
                                                         double logw_clip,
                                                         T* d_weights_out,
                                                         double* d_weights_f64_out = nullptr);

/// Compute exact off-policy Born importance weights `p_b = softmax(log_r)` from sampling density
/// `|Psi_{theta_0}|^{sampling_alpha}` (`d_log_abs_ref0`) to current target `|Psi_{theta^{(m)}}|^2`
/// (`d_log_abs_cur`), with gauge-invariant median centering:
///   - parameter-move ratio `2 * (ln|Psi_cur| - ln|Psi_ref0|)` centered by median & clipped to `[-logr_clip,
///   +logr_clip]`
///   - static tempering ratio `(2 - sampling_alpha) * ln|Psi_ref0|` centered by median & upper-clipped at
///   `tempered_logw_clip`
/// Also computes `ess_norm`, `ess_rel`, `kl_div`, `kl_rel`, `energy_is`, `energy_var`, and `energy_se`.
template <typename T>
ImportanceWeightStats compute_off_policy_weights_cuda(CudaContext& ctx,
                                                      std::size_t B,
                                                      const T* d_log_abs_cur,
                                                      const T* d_log_abs_ref0,
                                                      const T* d_E_L_cur,
                                                      double sampling_alpha,
                                                      double logr_clip,
                                                      double tempered_logw_clip,
                                                      const double* d_base_weights_f64,
                                                      double base_ess_norm,
                                                      T* d_weights_out,
                                                      double* d_weights_f64_out = nullptr);

/// On-device low-variance systematic importance resampling of `r` indices in `[0, B)` from
/// normalized FP64 weights `d_weights_f64[0..B-1]` (`u0 in [0, 1)`). Zero PCIe traffic!
void systematic_resample_indices_cuda(CudaContext& ctx,
                                      std::size_t B,
                                      std::size_t r,
                                      const double* d_weights_f64,
                                      double u0,
                                      std::size_t* d_indices_out);

/// Telemetry from one Round-2 #R2 parallel-tempering replica-exchange sweep.
struct PtSwapStats {
  std::size_t attempted = 0;
  std::size_t accepted = 0;
  double accept_rate = 0.0;
};

/// Round-2 #R2 zero-extra-`log_psi` replica exchange between adjacent temperature rungs
/// (`parity = 0` pairs `(0<->1, 2<->3, ...)`, `parity = 1` pairs `(1<->2, 3<->4, ...)`),
/// swapping `(R, sign, log_abs [, grad_r] [, log_psi_prev])` and resampling GHMC momentum on
/// swapped walkers. Preserves 100% exact detailed balance across all rungs.
template <typename T>
PtSwapStats pt_replica_exchange_cuda(CudaContext& ctx,
                                     std::size_t B,
                                     std::size_t D,
                                     int L,
                                     const double* h_rung_alphas_L,
                                     int parity,
                                     std::size_t shift_k,
                                     std::uint64_t rng_seed,
                                     std::uint64_t step_tag,
                                     T* d_R_b_x_d,
                                     T* d_sign_b,
                                     T* d_log_abs_b,
                                     T* d_grad_r_b_x_d = nullptr,
                                     double* d_log_psi_prev = nullptr,
                                     double* d_momentum_b_x_d = nullptr);

/// Round-2 #R2 exact inverse-variance stratified Born weights across `L` PT rungs:
///   - Within each rung `ell`, computes self-normalized importance weights `q_{ell, k}` (exact
///     uniform `1/M` on cold rung `alpha_0 = 2.0` when on-policy) and `ESS_ell`.
///   - Combines rungs via `lambda_ell = ESS_ell / sum_j ESS_j` -> `p_{ell, k} = lambda_ell * q_{ell, k}`,
///     strictly guaranteeing `ESS(p) = sum_ell ESS_ell >= B / L` (when cold rung is finite & on-policy).
///   - Supports optional off-policy composition (`d_log_abs_ref0 != nullptr`).
template <typename T>
ImportanceWeightStats compute_pt_stratified_weights_cuda(CudaContext& ctx,
                                                         std::size_t B,
                                                         int L,
                                                         const double* h_rung_alphas_L,
                                                         const T* d_log_abs_cur,
                                                         const T* d_E_L_cur,
                                                         double pt_logw_clip,
                                                         T* d_weights_out,
                                                         double* d_weights_f64_out = nullptr,
                                                         const T* d_log_abs_ref0 = nullptr,
                                                         double off_policy_logr_clip = 0.0,
                                                         const double* d_base_weights_f64 = nullptr,
                                                         double base_ess_norm = 1.0);

/// Round-2 #R2 subsample rank fix: draws `r_cold = min(max(r/2, 1), M)` strictly unique walkers
/// uniformly WITHOUT replacement from cold rung 0 (`[0, M)`) + `r - r_cold` importance-resampled
/// walkers from hot rungs `[M, B)`. Optionally also draws `r_oos` disjoint OOS indices.
void pt_stratified_subsample_indices_cuda(CudaContext& ctx,
                                          std::size_t B,
                                          int L,
                                          std::size_t r,
                                          const double* d_weights_f64,
                                          std::uint64_t rng_seed,
                                          std::size_t* d_sub_indices_out,
                                          std::size_t r_oos = 0,
                                          std::size_t* d_oos_indices_out = nullptr);

#if defined(__CUDACC__)

namespace landscape_kernels {

constexpr unsigned int kLandscapeFullMask = 0xffffffffu;
constexpr std::size_t kLandscapeBitonicTile = 2048;

__device__ __forceinline__ double warp_sum_f64_ls(double v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(kLandscapeFullMask, v, off);
  }
  return v;
}

__device__ __forceinline__ double warp_max_f64_ls(double v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double other = __shfl_down_sync(kLandscapeFullMask, v, off);
    v = fmax(v, other);
  }
  return v;
}

__device__ __forceinline__ double block_sum_f64_ls(double v) {
  __shared__ double s_warp[8];
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int wid = threadIdx.x >> 5;
  v = warp_sum_f64_ls(v);
  if (lane == 0u)
    s_warp[wid] = v;
  __syncthreads();
  double out = 0.0;
  if (wid == 0u) {
    out = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0;
    out = warp_sum_f64_ls(out);
  }
  // Prevent WAR data race when consecutive calls reuse function-scope `s_warp`.
  __syncthreads();
  return out;
}

__device__ __forceinline__ double block_max_f64_ls(double v) {
  __shared__ double s_warp[8];
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int wid = threadIdx.x >> 5;
  v = warp_max_f64_ls(v);
  if (lane == 0u)
    s_warp[wid] = v;
  __syncthreads();
  double out = -1.0 / 0.0;
  if (wid == 0u) {
    out = (lane < (blockDim.x >> 5)) ? s_warp[lane] : (-1.0 / 0.0);
    out = warp_max_f64_ls(out);
  }
  __syncthreads();
  return out;
}

// -----------------------------------------------------------------------------
// Fast On-Device FP64 Bitonic Sort (for exact finite-value medians on GPU)
// -----------------------------------------------------------------------------

static __global__ void bitonic_sort_f64_block_init_kernel(double* data, unsigned int len) {
  __shared__ double s[kLandscapeBitonicTile];
  const unsigned int tid = threadIdx.x;
  const unsigned int half = len >> 1;
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(len);

  s[tid] = data[base + tid];
  s[tid + half] = data[base + tid + half];
  __syncthreads();

  for (unsigned int k = 2u; k <= len; k <<= 1) {
    for (unsigned int j = k >> 1; j > 0u; j >>= 1) {
      const unsigned int low_mask = j - 1u;
      const unsigned int lo = ((tid & ~low_mask) << 1) | (tid & low_mask);
      const unsigned int hi = lo | j;
      const bool ascending = (((base + lo) & static_cast<std::size_t>(k)) == 0);
      const double a = s[lo];
      const double b = s[hi];
      if (ascending ? (b < a) : (a < b)) {
        s[lo] = b;
        s[hi] = a;
      }
      __syncthreads();
    }
  }

  data[base + tid] = s[tid];
  data[base + tid + half] = s[tid + half];
}

static __global__ void bitonic_merge_f64_block_kernel(double* data, std::size_t k) {
  __shared__ double s[kLandscapeBitonicTile];
  const unsigned int tid = threadIdx.x;
  constexpr unsigned int half = static_cast<unsigned int>(kLandscapeBitonicTile >> 1);
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * kLandscapeBitonicTile;
  const bool ascending = ((base & k) == 0);

  s[tid] = data[base + tid];
  s[tid + half] = data[base + tid + half];
  __syncthreads();

  for (unsigned int j = half; j > 0u; j >>= 1) {
    const unsigned int low_mask = j - 1u;
    const unsigned int lo = ((tid & ~low_mask) << 1) | (tid & low_mask);
    const unsigned int hi = lo | j;
    const double a = s[lo];
    const double b = s[hi];
    if (ascending ? (b < a) : (a < b)) {
      s[lo] = b;
      s[hi] = a;
    }
    __syncthreads();
  }

  data[base + tid] = s[tid];
  data[base + tid + half] = s[tid + half];
}

static __global__ void bitonic_sort_f64_step_kernel(double* data, std::size_t N_pow2, std::size_t j, std::size_t k) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= (N_pow2 >> 1))
    return;
  const std::size_t low_mask = j - 1;
  const std::size_t lo = ((tid & ~low_mask) << 1) | (tid & low_mask);
  const std::size_t hi = lo | j;
  const bool ascending = ((lo & k) == 0);
  const double a = data[lo];
  const double b = data[hi];
  if (ascending ? (b < a) : (a < b)) {
    data[lo] = b;
    data[hi] = a;
  }
}

inline void run_bitonic_sort_f64(CudaContext& ctx, double* d_buf, std::size_t N_pow2) {
  if (N_pow2 <= 1)
    return;
  const std::size_t len = std::min(N_pow2, kLandscapeBitonicTile);
  const unsigned int tile_threads = static_cast<unsigned int>(len >> 1);
  const unsigned int tile_blocks = static_cast<unsigned int>(N_pow2 / len);
  bitonic_sort_f64_block_init_kernel<<<tile_blocks, tile_threads, 0, ctx.stream()>>>(d_buf,
                                                                                     static_cast<unsigned int>(len));
  FERMINET_CUDA_LAUNCH_CHECK();

  if (N_pow2 <= kLandscapeBitonicTile)
    return;

  constexpr unsigned int kStepThreads = 256;
  const unsigned int step_blocks = static_cast<unsigned int>(((N_pow2 >> 1) + kStepThreads - 1) / kStepThreads);
  for (std::size_t k = kLandscapeBitonicTile << 1; k <= N_pow2; k <<= 1) {
    for (std::size_t j = k >> 1; j >= kLandscapeBitonicTile; j >>= 1) {
      bitonic_sort_f64_step_kernel<<<step_blocks, kStepThreads, 0, ctx.stream()>>>(d_buf, N_pow2, j, k);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    bitonic_merge_f64_block_kernel<<<tile_blocks, tile_threads, 0, ctx.stream()>>>(d_buf, k);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

static __global__ void extract_finite_median_kernel(const double* sorted_vals,
                                                    const unsigned int* num_finite_in,
                                                    double* median_out) {
  const unsigned int nf = *num_finite_in;
  if (nf == 0u) {
    *median_out = 0.0;
    return;
  }
  const double pos = 0.5 * static_cast<double>(nf - 1u);
  const unsigned int lo = static_cast<unsigned int>(floor(pos));
  const unsigned int hi = static_cast<unsigned int>(ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  *median_out = (1.0 - frac) * sorted_vals[lo] + frac * sorted_vals[hi];
}

// -----------------------------------------------------------------------------
// Raw Log-Weight Preparation Kernels (Tempered-Born & Off-Policy)
// -----------------------------------------------------------------------------

template <typename T>
static __global__ void prep_tempered_logw_kernel(std::size_t B,
                                                 std::size_t N_pow2,
                                                 const T* log_abs,
                                                 double delta_alpha,
                                                 double* raw_out,
                                                 double* sort_out,
                                                 unsigned int* num_finite_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned int fin = 0u;
  if (idx < B) {
    const double la = static_cast<double>(log_abs[idx]);
    if (isfinite(la)) {
      const double lw = delta_alpha * la;
      raw_out[idx] = lw;
      if (sort_out != nullptr)
        sort_out[idx] = lw;
      fin = 1u;
    } else {
      raw_out[idx] = -1.0 / 0.0;
      if (sort_out != nullptr)
        sort_out[idx] = 1.0 / 0.0;
    }
  } else if (idx < N_pow2 && sort_out != nullptr) {
    sort_out[idx] = 1.0 / 0.0;
  }

  const unsigned int mask = __ballot_sync(kLandscapeFullMask, fin != 0u);
  if ((threadIdx.x & 31) == 0 && mask != 0u) {
    atomicAdd(num_finite_out, static_cast<unsigned int>(__popc(mask)));
  }
}

template <typename T>
static __global__ void prep_off_policy_logr_kernel(std::size_t B,
                                                   std::size_t N_pow2,
                                                   const T* log_abs_cur,
                                                   const T* log_abs_ref0,
                                                   double delta_alpha,
                                                   bool has_tempering,
                                                   double* move_raw_out,
                                                   double* move_sort_out,
                                                   double* temp_raw_out,
                                                   double* temp_sort_out,
                                                   unsigned int* num_finite_move_out,
                                                   unsigned int* num_finite_temp_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned int fin_m = 0u;
  unsigned int fin_t = 0u;
  if (idx < B) {
    const double lc = static_cast<double>(log_abs_cur[idx]);
    const double l0 = static_cast<double>(log_abs_ref0[idx]);
    if (isfinite(lc) && isfinite(l0)) {
      const double mv = 2.0 * (lc - l0);
      move_raw_out[idx] = mv;
      if (move_sort_out != nullptr)
        move_sort_out[idx] = mv;
      fin_m = 1u;
    } else {
      move_raw_out[idx] = -1.0 / 0.0;
      if (move_sort_out != nullptr)
        move_sort_out[idx] = 1.0 / 0.0;
    }
    if (has_tempering) {
      if (isfinite(l0)) {
        const double tv = delta_alpha * l0;
        temp_raw_out[idx] = tv;
        if (temp_sort_out != nullptr)
          temp_sort_out[idx] = tv;
        fin_t = 1u;
      } else {
        temp_raw_out[idx] = -1.0 / 0.0;
        if (temp_sort_out != nullptr)
          temp_sort_out[idx] = 1.0 / 0.0;
      }
    }
  } else if (idx < N_pow2) {
    if (move_sort_out != nullptr)
      move_sort_out[idx] = 1.0 / 0.0;
    if (has_tempering && temp_sort_out != nullptr)
      temp_sort_out[idx] = 1.0 / 0.0;
  }

  const unsigned int mask_m = __ballot_sync(kLandscapeFullMask, fin_m != 0u);
  if ((threadIdx.x & 31) == 0 && mask_m != 0u) {
    atomicAdd(num_finite_move_out, static_cast<unsigned int>(__popc(mask_m)));
  }
  if (has_tempering) {
    const unsigned int mask_t = __ballot_sync(kLandscapeFullMask, fin_t != 0u);
    if ((threadIdx.x & 31) == 0 && mask_t != 0u) {
      atomicAdd(num_finite_temp_out, static_cast<unsigned int>(__popc(mask_t)));
    }
  }
}

// -----------------------------------------------------------------------------
// Clip + Softmax + ESS + KL + Importance-Reweighted Energy / Var / SE Kernels
// -----------------------------------------------------------------------------

static __global__ void clip_and_combine_logw_kernel(std::size_t B,
                                                    const double* move_raw,
                                                    const double* move_median_in,
                                                    double sym_clip,
                                                    bool symmetric_clip,
                                                    const double* temp_raw,
                                                    const double* temp_median_in,
                                                    double temp_upper_clip,
                                                    double* logw_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;

  const double m_med = (move_median_in != nullptr) ? (*move_median_in) : 0.0;
  double v = move_raw[b];
  if (!isfinite(v)) {
    logw_out[b] = -1.0 / 0.0;
    return;
  }
  v -= m_med;
  if (sym_clip > 0.0) {
    if (symmetric_clip) {
      v = fmin(fmax(v, -sym_clip), sym_clip);
    } else {
      v = fmin(v, sym_clip);
    }
  }

  if (temp_raw != nullptr) {
    double tv = temp_raw[b];
    if (!isfinite(tv)) {
      logw_out[b] = -1.0 / 0.0;
      return;
    }
    const double t_med = (temp_median_in != nullptr) ? (*temp_median_in) : 0.0;
    tv -= t_med;
    if (temp_upper_clip > 0.0) {
      tv = fmin(tv, temp_upper_clip);
    }
    v += tv;
  }
  logw_out[b] = v;
}

// Single-block 256-thread exact softmax + statistics reduction (zero multi-block atomic race
// for max/sum, handles arbitrary B with strided loops in < 5 us for B <= 4096!).
template <typename T>
static __global__ __launch_bounds__(256) void softmax_and_stats_kernel(std::size_t B,
                                                                       const double* logw_in,
                                                                       const T* E_L_opt,
                                                                       const double* base_w_opt,
                                                                       T* w_t_out,
                                                                       double* w_f64_out,
                                                                       double* stats_9_out) {
  __shared__ double s_max_lw;
  __shared__ double s_sum_w;
  __shared__ double s_mean_e;

  const unsigned int tid = threadIdx.x;

  // 1. Max finite log-weight
  double loc_max = -1.0 / 0.0;
  for (std::size_t b = tid; b < B; b += blockDim.x) {
    const double lw = logw_in[b];
    if (isfinite(lw))
      loc_max = fmax(loc_max, lw);
  }
  const double blk_max = block_max_f64_ls(loc_max);
  if (tid == 0u)
    s_max_lw = blk_max;
  __syncthreads();
  const double max_lw = s_max_lw;

  // 2. Sum of exp(lw - max_lw)
  double loc_sum = 0.0;
  if (isfinite(max_lw)) {
    for (std::size_t b = tid; b < B; b += blockDim.x) {
      const double lw = logw_in[b];
      if (isfinite(lw))
        loc_sum += exp(lw - max_lw);
    }
  }
  const double blk_sum = block_sum_f64_ls(loc_sum);
  if (tid == 0u)
    s_sum_w = blk_sum;
  __syncthreads();

  const double sum_w = s_sum_w;
  const bool valid_w = (sum_w > 0.0) && isfinite(sum_w) && isfinite(max_lw);
  const double inv_sum_w = valid_w ? (1.0 / sum_w) : 0.0;
  const double inv_B = (B > 0) ? (1.0 / static_cast<double>(B)) : 0.0;
  const double B_dbl = static_cast<double>(B);

  // 3. Normalized weights p_b, sum_p2, KL(p || u), KL(p || p_base), mean E_IS, bad-E check
  double loc_p2 = 0.0;
  double loc_kl = 0.0;
  double loc_kl_rel = 0.0;
  double loc_e = 0.0;
  double loc_bad_e = 0.0;
  for (std::size_t b = tid; b < B; b += blockDim.x) {
    double p = inv_B;
    if (valid_w) {
      const double lw = logw_in[b];
      p = isfinite(lw) ? (exp(lw - max_lw) * inv_sum_w) : 0.0;
    }
    if (w_t_out != nullptr)
      w_t_out[b] = static_cast<T>(p);
    if (w_f64_out != nullptr)
      w_f64_out[b] = p;

    loc_p2 += p * p;
    if (p > 0.0) {
      loc_kl += p * log(B_dbl * p);
      if (base_w_opt != nullptr) {
        const double p0 = fmax(base_w_opt[b], 1.0e-300);
        loc_kl_rel += p * (log(p) - log(p0));
      }
      if (E_L_opt != nullptr) {
        const double ev = static_cast<double>(E_L_opt[b]);
        if (isfinite(ev)) {
          loc_e += p * ev;
        } else {
          loc_bad_e += 1.0;
        }
      }
    }
  }

  const double sum_p2 = block_sum_f64_ls(loc_p2);
  const double sum_kl = block_sum_f64_ls(loc_kl);
  const double sum_kl_rel = block_sum_f64_ls(loc_kl_rel);
  const double mean_e = block_sum_f64_ls(loc_e);
  const double bad_e = block_sum_f64_ls(loc_bad_e);
  if (tid == 0u)
    s_mean_e = mean_e;
  __syncthreads();

  // 4. Second pass for exact weighted variance & IS standard error SE = sqrt(sum_b p_b^2 (E_b - E_IS)^2)
  double loc_var = 0.0;
  double loc_se2 = 0.0;
  if (E_L_opt != nullptr) {
    const double em = s_mean_e;
    for (std::size_t b = tid; b < B; b += blockDim.x) {
      double p = inv_B;
      if (valid_w) {
        const double lw = logw_in[b];
        p = isfinite(lw) ? (exp(lw - max_lw) * inv_sum_w) : 0.0;
      }
      if (p > 0.0) {
        const double ev = static_cast<double>(E_L_opt[b]);
        if (isfinite(ev)) {
          const double d = ev - em;
          loc_var += p * d * d;
          loc_se2 += (p * p) * (d * d);
        }
      }
    }
  }
  const double sum_var = block_sum_f64_ls(loc_var);
  const double sum_se2 = block_sum_f64_ls(loc_se2);

  if (tid == 0u) {
    stats_9_out[0] = (valid_w && sum_p2 > 0.0) ? (1.0 / (B_dbl * sum_p2)) : 0.0;
    stats_9_out[1] = fmax(sum_kl, 0.0);
    stats_9_out[2] = (base_w_opt != nullptr) ? fmax(sum_kl_rel, 0.0) : fmax(sum_kl, 0.0);
    stats_9_out[3] = mean_e;
    stats_9_out[4] = fmax(sum_var, 0.0);
    stats_9_out[5] = sqrt(fmax(sum_se2, 0.0));
    stats_9_out[6] = valid_w ? 1.0 : 0.0;
    stats_9_out[7] = bad_e;
    stats_9_out[8] = sum_w;
  }
}

// -----------------------------------------------------------------------------
// On-Device Systematic Importance Resampling (1-Block Tiled Scan + Binary Search)
// -----------------------------------------------------------------------------

static __global__ void build_cdf_f64_kernel(std::size_t B, const double* weights_f64, double* cdf_out) {
  __shared__ double s_warp_tot[8];
  __shared__ double s_warp_off[8];

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int wid = tid >> 5;
  double running = 0.0;

  for (std::size_t base = 0; base < B; base += 256) {
    const std::size_t idx = base + tid;
    double v = 0.0;
    if (idx < B) {
      const double w = weights_f64[idx];
      v = (isfinite(w) && w > 0.0) ? w : 0.0;
    }

#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const double up = __shfl_up_sync(kLandscapeFullMask, v, off);
      if (lane >= static_cast<unsigned int>(off))
        v += up;
    }
    if (lane == 31u)
      s_warp_tot[wid] = v;
    __syncthreads();

    if (tid == 0u) {
      double acc = 0.0;
      for (int w = 0; w < 8; ++w) {
        s_warp_off[w] = acc;
        acc += s_warp_tot[w];
      }
    }
    __syncthreads();

    if (idx < B) {
      cdf_out[idx] = running + s_warp_off[wid] + v;
    }
    running += s_warp_off[7] + s_warp_tot[7];
    __syncthreads();
  }

  // Normalize CDF cleanly so cdf[B - 1] == 1.0 (handles any tiny FP drift or unnormalized weights)
  const double total = running;
  if (total > 0.0 && isfinite(total)) {
    const double inv_tot = 1.0 / total;
    for (std::size_t idx = tid; idx < B; idx += 256) {
      cdf_out[idx] = (idx + 1 == B) ? 1.0 : (cdf_out[idx] * inv_tot);
    }
  } else {
    const double inv_B = 1.0 / static_cast<double>(B);
    for (std::size_t idx = tid; idx < B; idx += 256) {
      cdf_out[idx] = (idx + 1 == B) ? 1.0 : (static_cast<double>(idx + 1) * inv_B);
    }
  }
}

static __global__ void systematic_resample_search_kernel(std::size_t B,
                                                         std::size_t r,
                                                         const double* cdf,
                                                         double u0,
                                                         std::size_t* indices_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= r || B == 0)
    return;

  const double target = (u0 + static_cast<double>(k)) / static_cast<double>(r);
  std::size_t lo = 0;
  std::size_t hi = B - 1;
  while (lo < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (cdf[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  indices_out[k] = lo;
}

// -----------------------------------------------------------------------------
// Round-2 #R2: Zero-Extra-Eval PT Replica Exchange, Stratified Born & Subsample
// -----------------------------------------------------------------------------

struct PtAlphas16 {
  double a[16];
};

__device__ __forceinline__ std::uint64_t pt_splitmix64_dev(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ double pt_u01_dev(std::uint64_t bits) {
  // Open interval (0, 1) with 53-bit precision
  return (static_cast<double>(bits >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ std::size_t pt_feistel_perm_dev(std::size_t x,
                                                           std::size_t M,
                                                           unsigned int half_bits,
                                                           std::uint64_t half_mask,
                                                           std::uint64_t key) {
  if (M <= 1)
    return 0;
  std::uint64_t v = static_cast<std::uint64_t>(x);
  do {
    std::uint64_t L = (v >> half_bits) & half_mask;
    std::uint64_t R = v & half_mask;
#pragma unroll
    for (int round = 0; round < 4; ++round) {
      const std::uint64_t f =
          pt_splitmix64_dev(R ^ (key + static_cast<std::uint64_t>(round) * 0x9E3779B97F4A7C15ULL)) & half_mask;
      const std::uint64_t next_R = L ^ f;
      L = R;
      R = next_R;
    }
    v = (L << half_bits) | R;
  } while (v >= static_cast<std::uint64_t>(M));
  return static_cast<std::size_t>(v);
}

template <typename T>
static __global__ void pt_replica_exchange_kernel(std::size_t M,
                                                  std::size_t D,
                                                  int num_pairs,
                                                  int parity,
                                                  std::size_t shift_k,
                                                  PtAlphas16 alphas,
                                                  std::uint64_t rng_seed,
                                                  std::uint64_t step_tag,
                                                  T* R_b_x_d,
                                                  T* sign_b,
                                                  T* log_abs_b,
                                                  T* grad_r_b_x_d,
                                                  double* log_psi_prev,
                                                  double* momentum_b_x_d,
                                                  unsigned long long* acc_count_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(num_pairs) * M;
  if (idx >= total)
    return;

  const int p = static_cast<int>(idx / M);
  const std::size_t k = idx % M;
  const int ell = parity + 2 * p;
  const std::size_t i = static_cast<std::size_t>(ell) * M + k;
  const std::size_t j = static_cast<std::size_t>(ell + 1) * M + ((k + shift_k) % M);

  const double s_i = static_cast<double>(sign_b[i]);
  const double la_i = static_cast<double>(log_abs_b[i]);
  const double s_j = static_cast<double>(sign_b[j]);
  const double la_j = static_cast<double>(log_abs_b[j]);
  const bool valid = (s_i != 0.0) && isfinite(la_i) && (s_j != 0.0) && isfinite(la_j);

  const double d_alpha = alphas.a[ell] - alphas.a[ell + 1];
  const double log_acc = d_alpha * (la_j - la_i);

  const std::uint64_t h0 = pt_splitmix64_dev(rng_seed ^ (step_tag * 0x9E3779B97F4A7C15ULL) ^
                                             (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL));
  const double u = pt_u01_dev(h0);
  const bool accept = valid && isfinite(log_acc) && (log_acc >= 0.0 || log(u) < log_acc);
  if (!accept)
    return;

  T* Ri = R_b_x_d + i * D;
  T* Rj = R_b_x_d + j * D;
  for (std::size_t d = 0; d < D; ++d) {
    const T tmp = Ri[d];
    Ri[d] = Rj[d];
    Rj[d] = tmp;
  }
  {
    const T tmp_s = sign_b[i];
    sign_b[i] = sign_b[j];
    sign_b[j] = tmp_s;
    const T tmp_la = log_abs_b[i];
    log_abs_b[i] = log_abs_b[j];
    log_abs_b[j] = tmp_la;
  }
  if (grad_r_b_x_d != nullptr) {
    T* gi = grad_r_b_x_d + i * D;
    T* gj = grad_r_b_x_d + j * D;
    for (std::size_t d = 0; d < D; ++d) {
      const T tmp = gi[d];
      gi[d] = gj[d];
      gj[d] = tmp;
    }
  }
  if (log_psi_prev != nullptr) {
    const double tmp_lp = log_psi_prev[i];
    log_psi_prev[i] = log_psi_prev[j];
    log_psi_prev[j] = tmp_lp;
  }
  if (momentum_b_x_d != nullptr) {
    // Resample fresh stationary N(0, 1) GHMC momentum on both swapped walkers (exact detailed balance!)
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    double* mi = momentum_b_x_d + i * D;
    double* mj = momentum_b_x_d + j * D;
    std::uint64_t st = h0 ^ 0x47484D4353574150ULL;
    for (std::size_t d = 0; d < D; ++d) {
      st = pt_splitmix64_dev(st);
      const double u1 = pt_u01_dev(st);
      st = pt_splitmix64_dev(st);
      const double u2 = pt_u01_dev(st);
      const double r_bm = sqrt(-2.0 * log(u1));
      const double ang = kTwoPi * u2;
      mi[d] = r_bm * cos(ang);
      mj[d] = r_bm * sin(ang);
    }
  }
  atomicAdd(acc_count_out, 1ULL);
}

template <typename T>
static __global__ __launch_bounds__(256) void pt_stratified_combine_and_stats_kernel(std::size_t B,
                                                                                     std::size_t M,
                                                                                     int L,
                                                                                     const double* logw_in,
                                                                                     const T* E_L_opt,
                                                                                     const double* base_w_opt,
                                                                                     T* w_t_out,
                                                                                     double* w_f64_out,
                                                                                     double* stats_9_out) {
  __shared__ double s_max[16];
  __shared__ double s_sum[16];
  __shared__ double s_ess[16];
  __shared__ double s_lam[16];
  __shared__ double s_valid;
  __shared__ double s_mean_e;

  const unsigned int tid = threadIdx.x;

  // 1. Per-rung softmax normalizers & exact within-rung ESS_ell:
  for (int ell = 0; ell < L; ++ell) {
    const std::size_t base = static_cast<std::size_t>(ell) * M;
    double loc_max = -1.0 / 0.0;
    for (std::size_t k = tid; k < M; k += blockDim.x) {
      const double lw = logw_in[base + k];
      if (isfinite(lw))
        loc_max = fmax(loc_max, lw);
    }
    const double r_max = block_max_f64_ls(loc_max);
    if (tid == 0u)
      s_max[ell] = r_max;
    __syncthreads();

    double loc_sum = 0.0;
    if (isfinite(s_max[ell])) {
      for (std::size_t k = tid; k < M; k += blockDim.x) {
        const double lw = logw_in[base + k];
        if (isfinite(lw))
          loc_sum += exp(lw - s_max[ell]);
      }
    }
    const double r_sum = block_sum_f64_ls(loc_sum);
    if (tid == 0u)
      s_sum[ell] = r_sum;
    __syncthreads();

    double loc_q2 = 0.0;
    const bool ok_r = isfinite(s_max[ell]) && isfinite(s_sum[ell]) && (s_sum[ell] > 0.0);
    if (ok_r) {
      const double inv_s = 1.0 / s_sum[ell];
      for (std::size_t k = tid; k < M; k += blockDim.x) {
        const double lw = logw_in[base + k];
        if (isfinite(lw)) {
          const double q = exp(lw - s_max[ell]) * inv_s;
          loc_q2 += q * q;
        }
      }
    }
    const double r_q2 = block_sum_f64_ls(loc_q2);
    if (tid == 0u) {
      s_ess[ell] = (ok_r && r_q2 > 0.0 && isfinite(r_q2)) ? (1.0 / r_q2) : 0.0;
    }
    __syncthreads();
  }

  // 2. Inverse-variance convex combination weights `lambda_ell = ESS_ell / sum_j ESS_j`:
  if (tid == 0u) {
    double tot_ess = 0.0;
    for (int ell = 0; ell < L; ++ell)
      tot_ess += s_ess[ell];
    if (tot_ess > 0.0 && isfinite(tot_ess)) {
      const double inv_e = 1.0 / tot_ess;
      for (int ell = 0; ell < L; ++ell)
        s_lam[ell] = s_ess[ell] * inv_e;
      s_valid = 1.0;
    } else {
      for (int ell = 0; ell < L; ++ell)
        s_lam[ell] = 0.0;
      s_valid = 0.0;
    }
  }
  __syncthreads();

  const bool valid_w = (s_valid > 0.5);
  const double inv_B = (B > 0) ? (1.0 / static_cast<double>(B)) : 0.0;
  const double B_dbl = static_cast<double>(B);

  // 3. Emit exact normalized weights `p_{ell, k} = lambda_ell * q_{ell, k}` & first-pass stats:
  double loc_p2 = 0.0;
  double loc_kl = 0.0;
  double loc_kl_rel = 0.0;
  double loc_e = 0.0;
  double loc_bad_e = 0.0;
  for (std::size_t b = tid; b < B; b += blockDim.x) {
    double p = inv_B;
    if (valid_w) {
      const int ell = static_cast<int>(b / M);
      const double lw = logw_in[b];
      if (s_lam[ell] > 0.0 && isfinite(lw) && s_sum[ell] > 0.0) {
        p = s_lam[ell] * (exp(lw - s_max[ell]) / s_sum[ell]);
      } else {
        p = 0.0;
      }
    }
    if (w_t_out != nullptr)
      w_t_out[b] = static_cast<T>(p);
    if (w_f64_out != nullptr)
      w_f64_out[b] = p;

    loc_p2 += p * p;
    if (p > 0.0) {
      loc_kl += p * log(B_dbl * p);
      if (base_w_opt != nullptr) {
        const double p0 = fmax(base_w_opt[b], 1.0e-300);
        loc_kl_rel += p * (log(p) - log(p0));
      }
      if (E_L_opt != nullptr) {
        const double ev = static_cast<double>(E_L_opt[b]);
        if (isfinite(ev)) {
          loc_e += p * ev;
        } else {
          loc_bad_e += 1.0;
        }
      }
    }
  }

  const double sum_p2 = block_sum_f64_ls(loc_p2);
  const double sum_kl = block_sum_f64_ls(loc_kl);
  const double sum_kl_rel = block_sum_f64_ls(loc_kl_rel);
  const double mean_e = block_sum_f64_ls(loc_e);
  const double bad_e = block_sum_f64_ls(loc_bad_e);
  if (tid == 0u)
    s_mean_e = mean_e;
  __syncthreads();

  // 4. Second pass: exact weighted variance & IS standard error:
  double loc_var = 0.0;
  double loc_se2 = 0.0;
  if (E_L_opt != nullptr) {
    const double em = s_mean_e;
    for (std::size_t b = tid; b < B; b += blockDim.x) {
      double p = inv_B;
      if (valid_w) {
        const int ell = static_cast<int>(b / M);
        const double lw = logw_in[b];
        p = (s_lam[ell] > 0.0 && isfinite(lw) && s_sum[ell] > 0.0) ? (s_lam[ell] * (exp(lw - s_max[ell]) / s_sum[ell]))
                                                                   : 0.0;
      }
      if (p > 0.0) {
        const double ev = static_cast<double>(E_L_opt[b]);
        if (isfinite(ev)) {
          const double d = ev - em;
          loc_var += p * d * d;
          loc_se2 += (p * p) * (d * d);
        }
      }
    }
  }
  const double sum_var = block_sum_f64_ls(loc_var);
  const double sum_se2 = block_sum_f64_ls(loc_se2);

  if (tid == 0u) {
    stats_9_out[0] = (valid_w && sum_p2 > 0.0) ? (1.0 / (B_dbl * sum_p2)) : 0.0;
    stats_9_out[1] = fmax(sum_kl, 0.0);
    stats_9_out[2] = (base_w_opt != nullptr) ? fmax(sum_kl_rel, 0.0) : fmax(sum_kl, 0.0);
    stats_9_out[3] = mean_e;
    stats_9_out[4] = fmax(sum_var, 0.0);
    stats_9_out[5] = sqrt(fmax(sum_se2, 0.0));
    stats_9_out[6] = valid_w ? 1.0 : 0.0;
    stats_9_out[7] = bad_e;
    stats_9_out[8] = 1.0;
  }
}

static __global__ void pt_cold_unique_indices_kernel(std::size_t M,
                                                     std::size_t start_rank,
                                                     std::size_t count,
                                                     unsigned int half_bits,
                                                     std::uint64_t half_mask,
                                                     std::uint64_t key,
                                                     std::size_t* indices_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count || M == 0)
    return;
  const std::size_t rank = (start_rank + k) % M;
  indices_out[k] = pt_feistel_perm_dev(rank, M, half_bits, half_mask, key);
}

static __global__ void systematic_resample_offset_search_kernel(std::size_t n_hot,
                                                                std::size_t offset,
                                                                std::size_t r_hot,
                                                                const double* cdf_hot,
                                                                double u0,
                                                                std::size_t* indices_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= r_hot || n_hot == 0)
    return;

  const double target = (u0 + static_cast<double>(k)) / static_cast<double>(r_hot);
  std::size_t lo = 0;
  std::size_t hi = n_hot - 1;
  while (lo < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (cdf_hot[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  indices_out[k] = offset + lo;
}

}  // namespace landscape_kernels

#if defined(__GNUC__) || defined(__clang__)
#define FERMINET_LANDSCAPE_HOST_EXPORT_INLINE inline __attribute__((used))
#else
#define FERMINET_LANDSCAPE_HOST_EXPORT_INLINE inline
#endif

template <typename T>
inline ImportanceWeightStats compute_tempered_born_weights_cuda(CudaContext& ctx,
                                                                std::size_t B,
                                                                const T* d_log_abs,
                                                                const T* d_E_L,
                                                                double delta_alpha,
                                                                double logw_clip,
                                                                T* d_weights_out,
                                                                double* d_weights_f64_out) {
  ImportanceWeightStats out{};
  if (B == 0)
    return out;
  ctx.bind_device();

  std::size_t n_pow2 = 1;
  while (n_pow2 < B)
    n_pow2 <<= 1;

  DeviceArenaScope scope(ctx.arena());
  double* d_raw = ctx.arena().alloc<double>(B);
  double* d_logw = ctx.arena().alloc<double>(B);
  double* d_sort = (logw_clip > 0.0) ? ctx.arena().alloc<double>(n_pow2) : nullptr;
  double* d_med = ctx.arena().alloc_zero<double>(1, ctx.stream());
  unsigned int* d_nfin = ctx.arena().alloc_zero<unsigned int>(1, ctx.stream());
  double* d_stats = ctx.arena().alloc<double>(9);

  constexpr unsigned int kThreads = 256;
  const unsigned int p2_blocks = static_cast<unsigned int>((n_pow2 + kThreads - 1) / kThreads);
  const unsigned int b_blocks = static_cast<unsigned int>((B + kThreads - 1) / kThreads);

  landscape_kernels::prep_tempered_logw_kernel<T>
      <<<p2_blocks, kThreads, 0, ctx.stream()>>>(B, n_pow2, d_log_abs, delta_alpha, d_raw, d_sort, d_nfin);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (logw_clip > 0.0) {
    landscape_kernels::run_bitonic_sort_f64(ctx, d_sort, n_pow2);
    landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_sort, d_nfin, d_med);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  landscape_kernels::clip_and_combine_logw_kernel<<<b_blocks, kThreads, 0, ctx.stream()>>>(
      B, d_raw, (logw_clip > 0.0) ? d_med : nullptr, logw_clip, /*symmetric_clip=*/false, nullptr, nullptr, 0.0,
      d_logw);
  FERMINET_CUDA_LAUNCH_CHECK();

  landscape_kernels::softmax_and_stats_kernel<T>
      <<<1, kThreads, 0, ctx.stream()>>>(B, d_logw, d_E_L, nullptr, d_weights_out, d_weights_f64_out, d_stats);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* h_stage = ctx.staging_ptr<double>(11);
  auto* h_nfin = reinterpret_cast<unsigned int*>(h_stage + 10);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_stage, d_stats, 9 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_stage + 9, d_med, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_nfin, d_nfin, sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  out.ess_norm = h_stage[0];
  out.ess_rel = h_stage[0];
  out.kl_div = h_stage[1];
  out.kl_rel = h_stage[2];
  out.energy_is = h_stage[3];
  out.energy_var = h_stage[4];
  out.energy_se = h_stage[5];
  out.logw_median = h_stage[9];
  out.num_finite = static_cast<std::size_t>(*h_nfin);
  const bool valid_w = (h_stage[6] > 0.5);
  const bool no_bad_e = (h_stage[7] < 0.5);
  out.finite = valid_w && no_bad_e && std::isfinite(out.ess_norm) && std::isfinite(out.kl_div) &&
               std::isfinite(out.energy_is) && std::isfinite(out.energy_var) && std::isfinite(out.energy_se);
  return out;
}

template <typename T>
inline ImportanceWeightStats compute_off_policy_weights_cuda(CudaContext& ctx,
                                                             std::size_t B,
                                                             const T* d_log_abs_cur,
                                                             const T* d_log_abs_ref0,
                                                             const T* d_E_L_cur,
                                                             double sampling_alpha,
                                                             double logr_clip,
                                                             double tempered_logw_clip,
                                                             const double* d_base_weights_f64,
                                                             double base_ess_norm,
                                                             T* d_weights_out,
                                                             double* d_weights_f64_out) {
  ImportanceWeightStats out{};
  if (B == 0)
    return out;
  ctx.bind_device();

  std::size_t n_pow2 = 1;
  while (n_pow2 < B)
    n_pow2 <<= 1;

  const double delta_alpha = 2.0 - sampling_alpha;
  const bool has_tempering = (std::fabs(delta_alpha) > 1.0e-12);

  DeviceArenaScope scope(ctx.arena());
  double* d_move_raw = ctx.arena().alloc<double>(B);
  double* d_move_sort = ctx.arena().alloc<double>(n_pow2);
  double* d_temp_raw = has_tempering ? ctx.arena().alloc<double>(B) : nullptr;
  double* d_temp_sort = (has_tempering && tempered_logw_clip > 0.0) ? ctx.arena().alloc<double>(n_pow2) : nullptr;
  double* d_logw = ctx.arena().alloc<double>(B);
  double* d_meds = ctx.arena().alloc_zero<double>(2, ctx.stream());  // [0]=move_med, [1]=temp_med
  unsigned int* d_nfins = ctx.arena().alloc_zero<unsigned int>(2, ctx.stream());
  double* d_stats = ctx.arena().alloc<double>(9);

  constexpr unsigned int kThreads = 256;
  const unsigned int p2_blocks = static_cast<unsigned int>((n_pow2 + kThreads - 1) / kThreads);
  const unsigned int b_blocks = static_cast<unsigned int>((B + kThreads - 1) / kThreads);

  landscape_kernels::prep_off_policy_logr_kernel<T><<<p2_blocks, kThreads, 0, ctx.stream()>>>(
      B, n_pow2, d_log_abs_cur, d_log_abs_ref0, delta_alpha, has_tempering, d_move_raw, d_move_sort, d_temp_raw,
      d_temp_sort, d_nfins + 0, d_nfins + 1);
  FERMINET_CUDA_LAUNCH_CHECK();

  landscape_kernels::run_bitonic_sort_f64(ctx, d_move_sort, n_pow2);
  landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_move_sort, d_nfins + 0, d_meds + 0);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (has_tempering && tempered_logw_clip > 0.0) {
    landscape_kernels::run_bitonic_sort_f64(ctx, d_temp_sort, n_pow2);
    landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_temp_sort, d_nfins + 1, d_meds + 1);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  landscape_kernels::clip_and_combine_logw_kernel<<<b_blocks, kThreads, 0, ctx.stream()>>>(
      B, d_move_raw, d_meds + 0, logr_clip, /*symmetric_clip=*/true, d_temp_raw,
      (has_tempering && tempered_logw_clip > 0.0) ? (d_meds + 1) : nullptr, tempered_logw_clip, d_logw);
  FERMINET_CUDA_LAUNCH_CHECK();

  landscape_kernels::softmax_and_stats_kernel<T><<<1, kThreads, 0, ctx.stream()>>>(
      B, d_logw, d_E_L_cur, d_base_weights_f64, d_weights_out, d_weights_f64_out, d_stats);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* h_stage = ctx.staging_ptr<double>(11);
  auto* h_nfin = reinterpret_cast<unsigned int*>(h_stage + 10);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_stage, d_stats, 9 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_stage + 9, d_meds + 0, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_nfin, d_nfins + 0, sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  out.ess_norm = h_stage[0];
  out.ess_rel = (d_base_weights_f64 != nullptr && base_ess_norm > 1.0e-12) ? (h_stage[0] / base_ess_norm) : h_stage[0];
  out.kl_div = h_stage[1];
  out.kl_rel = h_stage[2];
  out.energy_is = h_stage[3];
  out.energy_var = h_stage[4];
  out.energy_se = h_stage[5];
  out.logw_median = h_stage[9];
  out.num_finite = static_cast<std::size_t>(*h_nfin);
  const bool valid_w = (h_stage[6] > 0.5);
  const bool no_bad_e = (h_stage[7] < 0.5);
  out.finite = valid_w && no_bad_e && std::isfinite(out.ess_norm) && std::isfinite(out.ess_rel) &&
               std::isfinite(out.kl_div) && std::isfinite(out.kl_rel) && std::isfinite(out.energy_is) &&
               std::isfinite(out.energy_var) && std::isfinite(out.energy_se);
  return out;
}

FERMINET_LANDSCAPE_HOST_EXPORT_INLINE void systematic_resample_indices_cuda(CudaContext& ctx,
                                                                            std::size_t B,
                                                                            std::size_t r,
                                                                            const double* d_weights_f64,
                                                                            double u0,
                                                                            std::size_t* d_indices_out) {
  if (B == 0 || r == 0 || d_weights_f64 == nullptr || d_indices_out == nullptr)
    return;
  ctx.bind_device();
  const double u_safe = std::clamp(u0, 1.0e-9, 1.0 - 1.0e-9);
  DeviceArenaScope scope(ctx.arena());
  double* d_cdf = ctx.arena().alloc<double>(B);
  landscape_kernels::build_cdf_f64_kernel<<<1, 256, 0, ctx.stream()>>>(B, d_weights_f64, d_cdf);
  FERMINET_CUDA_LAUNCH_CHECK();
  const unsigned int r_blocks = static_cast<unsigned int>((r + 255) / 256);
  landscape_kernels::systematic_resample_search_kernel<<<r_blocks, 256, 0, ctx.stream()>>>(B, r, d_cdf, u_safe,
                                                                                           d_indices_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
inline PtSwapStats pt_replica_exchange_cuda(CudaContext& ctx,
                                            std::size_t B,
                                            std::size_t D,
                                            int L,
                                            const double* h_rung_alphas_L,
                                            int parity,
                                            std::size_t shift_k,
                                            std::uint64_t rng_seed,
                                            std::uint64_t step_tag,
                                            T* d_R_b_x_d,
                                            T* d_sign_b,
                                            T* d_log_abs_b,
                                            T* d_grad_r_b_x_d,
                                            double* d_log_psi_prev,
                                            double* d_momentum_b_x_d) {
  PtSwapStats out{};
  if (B == 0 || L < 2 || L > 16 || (B % static_cast<std::size_t>(L)) != 0 || h_rung_alphas_L == nullptr) {
    return out;
  }
  ctx.bind_device();
  const int p_eff = (L == 2) ? 0 : (parity & 1);
  const int num_pairs = (L - 1 - p_eff >= 0) ? ((L - 1 - p_eff + 1) / 2) : 0;
  if (num_pairs <= 0)
    return out;

  const std::size_t M = B / static_cast<std::size_t>(L);
  const std::size_t total_swaps = static_cast<std::size_t>(num_pairs) * M;
  landscape_kernels::PtAlphas16 alphas{};
  for (int ell = 0; ell < L; ++ell)
    alphas.a[ell] = h_rung_alphas_L[ell];

  DeviceArenaScope scope(ctx.arena());
  unsigned long long* d_acc = ctx.arena().alloc_zero<unsigned long long>(1, ctx.stream());
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total_swaps + kThreads - 1) / kThreads);
  landscape_kernels::pt_replica_exchange_kernel<T><<<blocks, kThreads, 0, ctx.stream()>>>(
      M, D, num_pairs, p_eff, shift_k % M, alphas, rng_seed, step_tag, d_R_b_x_d, d_sign_b, d_log_abs_b, d_grad_r_b_x_d,
      d_log_psi_prev, d_momentum_b_x_d, d_acc);
  FERMINET_CUDA_LAUNCH_CHECK();

  unsigned long long h_acc = 0ULL;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_acc, d_acc, sizeof(unsigned long long), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  out.attempted = total_swaps;
  out.accepted = static_cast<std::size_t>(h_acc);
  out.accept_rate = (total_swaps > 0) ? (static_cast<double>(out.accepted) / static_cast<double>(total_swaps)) : 0.0;
  return out;
}

template <typename T>
inline ImportanceWeightStats compute_pt_stratified_weights_cuda(CudaContext& ctx,
                                                                std::size_t B,
                                                                int L,
                                                                const double* h_rung_alphas_L,
                                                                const T* d_log_abs_cur,
                                                                const T* d_E_L_cur,
                                                                double pt_logw_clip,
                                                                T* d_weights_out,
                                                                double* d_weights_f64_out,
                                                                const T* d_log_abs_ref0,
                                                                double off_policy_logr_clip,
                                                                const double* d_base_weights_f64,
                                                                double base_ess_norm) {
  ImportanceWeightStats out{};
  if (B == 0 || L < 2 || L > 16 || (B % static_cast<std::size_t>(L)) != 0 || h_rung_alphas_L == nullptr) {
    out.finite = false;
    return out;
  }
  ctx.bind_device();
  const std::size_t M = B / static_cast<std::size_t>(L);
  std::size_t m_pow2 = 1;
  while (m_pow2 < M)
    m_pow2 <<= 1;

  DeviceArenaScope scope(ctx.arena());
  double* d_logw = ctx.arena().alloc<double>(B);
  double* d_move_raw = ctx.arena().alloc<double>(M);
  double* d_move_sort = (d_log_abs_ref0 != nullptr || pt_logw_clip > 0.0) ? ctx.arena().alloc<double>(m_pow2) : nullptr;
  double* d_temp_raw = (d_log_abs_ref0 != nullptr) ? ctx.arena().alloc<double>(M) : nullptr;
  double* d_temp_sort = (d_log_abs_ref0 != nullptr && pt_logw_clip > 0.0) ? ctx.arena().alloc<double>(m_pow2) : nullptr;
  double* d_meds = ctx.arena().alloc_zero<double>(2, ctx.stream());
  unsigned int* d_nfins = ctx.arena().alloc_zero<unsigned int>(2, ctx.stream());
  double* d_stats = ctx.arena().alloc<double>(9);

  constexpr unsigned int kThreads = 256;
  const unsigned int p2_blocks = static_cast<unsigned int>((m_pow2 + kThreads - 1) / kThreads);
  const unsigned int m_blocks = static_cast<unsigned int>((M + kThreads - 1) / kThreads);

  for (int ell = 0; ell < L; ++ell) {
    const std::size_t base = static_cast<std::size_t>(ell) * M;
    const double delta_alpha = 2.0 - h_rung_alphas_L[ell];
    const bool has_temp = (std::fabs(delta_alpha) > 1.0e-12);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_nfins, 0, 2 * sizeof(unsigned int), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_meds, 0, 2 * sizeof(double), ctx.stream()));

    if (d_log_abs_ref0 == nullptr) {
      const bool do_clip = has_temp && (pt_logw_clip > 0.0);
      landscape_kernels::prep_tempered_logw_kernel<T>
          <<<p2_blocks, kThreads, 0, ctx.stream()>>>(M, m_pow2, d_log_abs_cur + base, has_temp ? delta_alpha : 0.0,
                                                     d_move_raw, do_clip ? d_move_sort : nullptr, d_nfins + 0);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (do_clip) {
        landscape_kernels::run_bitonic_sort_f64(ctx, d_move_sort, m_pow2);
        landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_move_sort, d_nfins + 0,
                                                                                   d_meds + 0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      landscape_kernels::clip_and_combine_logw_kernel<<<m_blocks, kThreads, 0, ctx.stream()>>>(
          M, d_move_raw, do_clip ? (d_meds + 0) : nullptr, do_clip ? pt_logw_clip : 0.0,
          /*symmetric_clip=*/false, nullptr, nullptr, 0.0, d_logw + base);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      const bool do_temp_clip = has_temp && (pt_logw_clip > 0.0);
      landscape_kernels::prep_off_policy_logr_kernel<T><<<p2_blocks, kThreads, 0, ctx.stream()>>>(
          M, m_pow2, d_log_abs_cur + base, d_log_abs_ref0 + base, delta_alpha, has_temp, d_move_raw, d_move_sort,
          d_temp_raw, do_temp_clip ? d_temp_sort : nullptr, d_nfins + 0, d_nfins + 1);
      FERMINET_CUDA_LAUNCH_CHECK();
      landscape_kernels::run_bitonic_sort_f64(ctx, d_move_sort, m_pow2);
      landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_move_sort, d_nfins + 0, d_meds + 0);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (do_temp_clip) {
        landscape_kernels::run_bitonic_sort_f64(ctx, d_temp_sort, m_pow2);
        landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_temp_sort, d_nfins + 1,
                                                                                   d_meds + 1);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      landscape_kernels::clip_and_combine_logw_kernel<<<m_blocks, kThreads, 0, ctx.stream()>>>(
          M, d_move_raw, d_meds + 0, off_policy_logr_clip, /*symmetric_clip=*/true, has_temp ? d_temp_raw : nullptr,
          do_temp_clip ? (d_meds + 1) : nullptr, pt_logw_clip, d_logw + base);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  landscape_kernels::pt_stratified_combine_and_stats_kernel<T><<<1, kThreads, 0, ctx.stream()>>>(
      B, M, L, d_logw, d_E_L_cur, d_base_weights_f64, d_weights_out, d_weights_f64_out, d_stats);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* h_stage = ctx.staging_ptr<double>(9);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_stage, d_stats, 9 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  out.ess_norm = h_stage[0];
  out.ess_rel = (d_base_weights_f64 != nullptr && base_ess_norm > 1.0e-12) ? (h_stage[0] / base_ess_norm) : h_stage[0];
  out.kl_div = h_stage[1];
  out.kl_rel = h_stage[2];
  out.energy_is = h_stage[3];
  out.energy_var = h_stage[4];
  out.energy_se = h_stage[5];
  out.logw_median = 0.0;
  out.num_finite = B;
  const bool valid_w = (h_stage[6] > 0.5);
  const bool no_bad_e = (h_stage[7] < 0.5);
  out.finite = valid_w && no_bad_e && std::isfinite(out.ess_norm) && std::isfinite(out.ess_rel) &&
               std::isfinite(out.kl_div) && std::isfinite(out.kl_rel) && std::isfinite(out.energy_is) &&
               std::isfinite(out.energy_var) && std::isfinite(out.energy_se);
  return out;
}

FERMINET_LANDSCAPE_HOST_EXPORT_INLINE void pt_stratified_subsample_indices_cuda(CudaContext& ctx,
                                                                                std::size_t B,
                                                                                int L,
                                                                                std::size_t r,
                                                                                const double* d_weights_f64,
                                                                                std::uint64_t rng_seed,
                                                                                std::size_t* d_sub_indices_out,
                                                                                std::size_t r_oos,
                                                                                std::size_t* d_oos_indices_out) {
  if (B == 0 || r == 0 || d_weights_f64 == nullptr || d_sub_indices_out == nullptr)
    return;
  ctx.bind_device();
  const auto mix64 = [](std::uint64_t x) -> std::uint64_t {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  };
  const double u0 = (static_cast<double>(mix64(rng_seed ^ 0x55AA33CCULL) >> 11) + 0.5) / 9007199254740992.0;

  if (L < 2 || (B % static_cast<std::size_t>(L)) != 0) {
    systematic_resample_indices_cuda(ctx, B, r, d_weights_f64, u0, d_sub_indices_out);
    if (d_oos_indices_out != nullptr && r_oos > 0) {
      systematic_resample_indices_cuda(ctx, B, r_oos, d_weights_f64, std::fmod(u0 + 0.5, 1.0), d_oos_indices_out);
    }
    return;
  }

  const std::size_t M = B / static_cast<std::size_t>(L);
  const std::size_t n_hot = B - M;
  const std::size_t r_cold = std::min(M, std::max<std::size_t>(r / 2, 1));
  const std::size_t r_hot = r - r_cold;

  unsigned int half_bits = 1;
  while ((1ULL << (2u * half_bits)) < static_cast<std::uint64_t>(M))
    ++half_bits;
  const std::uint64_t half_mask = (1ULL << half_bits) - 1ULL;
  const std::uint64_t perm_key = mix64(rng_seed ^ 0xC01DCAFE12345678ULL);

  // 1. Strictly unique cold-rung indices `[0, M)` without replacement:
  if (r_cold > 0) {
    const unsigned int cb = static_cast<unsigned int>((r_cold + 255) / 256);
    landscape_kernels::pt_cold_unique_indices_kernel<<<cb, 256, 0, ctx.stream()>>>(M, 0, r_cold, half_bits, half_mask,
                                                                                   perm_key, d_sub_indices_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 2. Importance-resampled hot-rung indices `[M, B)`:
  DeviceArenaScope scope(ctx.arena());
  double* d_cdf_hot = nullptr;
  const bool need_hot_cdf = (r_hot > 0) || (d_oos_indices_out != nullptr && r_oos > 0);
  if (need_hot_cdf && n_hot > 0) {
    d_cdf_hot = ctx.arena().alloc<double>(n_hot);
    landscape_kernels::build_cdf_f64_kernel<<<1, 256, 0, ctx.stream()>>>(n_hot, d_weights_f64 + M, d_cdf_hot);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (r_hot > 0 && n_hot > 0) {
    const double u_safe = std::clamp(u0, 1.0e-9, 1.0 - 1.0e-9);
    const unsigned int hb = static_cast<unsigned int>((r_hot + 255) / 256);
    landscape_kernels::systematic_resample_offset_search_kernel<<<hb, 256, 0, ctx.stream()>>>(
        n_hot, M, r_hot, d_cdf_hot, u_safe, d_sub_indices_out + r_cold);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 3. Optional disjoint OOS indices (remaining unique cold walkers + hot systematic shifted by 0.5):
  if (d_oos_indices_out != nullptr && r_oos > 0) {
    const std::size_t rem_cold = (M > r_cold) ? (M - r_cold) : 0;
    const std::size_t r_oos_cold = std::min(rem_cold, std::max<std::size_t>(r_oos / 2, 1));
    const std::size_t r_oos_hot = r_oos - r_oos_cold;
    if (r_oos_cold > 0) {
      const unsigned int ocb = static_cast<unsigned int>((r_oos_cold + 255) / 256);
      landscape_kernels::pt_cold_unique_indices_kernel<<<ocb, 256, 0, ctx.stream()>>>(
          M, r_cold, r_oos_cold, half_bits, half_mask, perm_key, d_oos_indices_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (r_oos_hot > 0 && n_hot > 0) {
      const double u_oos = std::clamp(std::fmod(u0 + 0.5, 1.0), 1.0e-9, 1.0 - 1.0e-9);
      const unsigned int ohb = static_cast<unsigned int>((r_oos_hot + 255) / 256);
      landscape_kernels::systematic_resample_offset_search_kernel<<<ohb, 256, 0, ctx.stream()>>>(
          n_hot, M, r_oos_hot, d_cdf_hot, u_oos, d_oos_indices_out + r_oos_cold);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

#undef FERMINET_LANDSCAPE_HOST_EXPORT_INLINE

#endif  // defined(__CUDACC__)

}  // namespace ferminet::cuda::detail
