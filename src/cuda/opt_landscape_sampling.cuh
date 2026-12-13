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
///   - parameter-move ratio `2 * (ln|Psi_cur| - ln|Psi_ref0|)` centered by median & clipped to `[-logr_clip, +logr_clip]`
///   - static tempering ratio `(2 - sampling_alpha) * ln|Psi_ref0|` centered by median & upper-clipped at `tempered_logw_clip`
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
  if (lane == 0u) s_warp[wid] = v;
  __syncthreads();
  double out = 0.0;
  if (wid == 0u) {
    out = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0;
    out = warp_sum_f64_ls(out);
  }
  return out;
}

__device__ __forceinline__ double block_max_f64_ls(double v) {
  __shared__ double s_warp[8];
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int wid = threadIdx.x >> 5;
  v = warp_max_f64_ls(v);
  if (lane == 0u) s_warp[wid] = v;
  __syncthreads();
  double out = -1.0 / 0.0;
  if (wid == 0u) {
    out = (lane < (blockDim.x >> 5)) ? s_warp[lane] : (-1.0 / 0.0);
    out = warp_max_f64_ls(out);
  }
  return out;
}

// -----------------------------------------------------------------------------
// Fast On-Device FP64 Bitonic Sort (for exact finite-value medians on GPU)
// -----------------------------------------------------------------------------

__global__ void bitonic_sort_f64_block_init_kernel(double* data, unsigned int len) {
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

__global__ void bitonic_merge_f64_block_kernel(double* data, std::size_t k) {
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

__global__ void bitonic_sort_f64_step_kernel(double* data, std::size_t N_pow2, std::size_t j, std::size_t k) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= (N_pow2 >> 1)) return;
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
  if (N_pow2 <= 1) return;
  const std::size_t len = std::min(N_pow2, kLandscapeBitonicTile);
  const unsigned int tile_threads = static_cast<unsigned int>(len >> 1);
  const unsigned int tile_blocks = static_cast<unsigned int>(N_pow2 / len);
  bitonic_sort_f64_block_init_kernel<<<tile_blocks, tile_threads, 0, ctx.stream()>>>(
      d_buf, static_cast<unsigned int>(len));

  if (N_pow2 <= kLandscapeBitonicTile) return;

  constexpr unsigned int kStepThreads = 256;
  const unsigned int step_blocks =
      static_cast<unsigned int>(((N_pow2 >> 1) + kStepThreads - 1) / kStepThreads);
  for (std::size_t k = kLandscapeBitonicTile << 1; k <= N_pow2; k <<= 1) {
    for (std::size_t j = k >> 1; j >= kLandscapeBitonicTile; j >>= 1) {
      bitonic_sort_f64_step_kernel<<<step_blocks, kStepThreads, 0, ctx.stream()>>>(d_buf, N_pow2, j, k);
    }
    bitonic_merge_f64_block_kernel<<<tile_blocks, tile_threads, 0, ctx.stream()>>>(d_buf, k);
  }
}

__global__ void extract_finite_median_kernel(const double* sorted_vals,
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
__global__ void prep_tempered_logw_kernel(std::size_t B,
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
      if (sort_out != nullptr) sort_out[idx] = lw;
      fin = 1u;
    } else {
      raw_out[idx] = -1.0 / 0.0;
      if (sort_out != nullptr) sort_out[idx] = 1.0 / 0.0;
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
__global__ void prep_off_policy_logr_kernel(std::size_t B,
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
      if (move_sort_out != nullptr) move_sort_out[idx] = mv;
      fin_m = 1u;
    } else {
      move_raw_out[idx] = -1.0 / 0.0;
      if (move_sort_out != nullptr) move_sort_out[idx] = 1.0 / 0.0;
    }
    if (has_tempering) {
      if (isfinite(l0)) {
        const double tv = delta_alpha * l0;
        temp_raw_out[idx] = tv;
        if (temp_sort_out != nullptr) temp_sort_out[idx] = tv;
        fin_t = 1u;
      } else {
        temp_raw_out[idx] = -1.0 / 0.0;
        if (temp_sort_out != nullptr) temp_sort_out[idx] = 1.0 / 0.0;
      }
    }
  } else if (idx < N_pow2) {
    if (move_sort_out != nullptr) move_sort_out[idx] = 1.0 / 0.0;
    if (has_tempering && temp_sort_out != nullptr) temp_sort_out[idx] = 1.0 / 0.0;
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

__global__ void clip_and_combine_logw_kernel(std::size_t B,
                                             const double* move_raw,
                                             const double* move_median_in,
                                             double sym_clip,
                                             bool symmetric_clip,
                                             const double* temp_raw,
                                             const double* temp_median_in,
                                             double temp_upper_clip,
                                             double* logw_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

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
__global__ void softmax_and_stats_kernel(std::size_t B,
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
    if (isfinite(lw)) loc_max = fmax(loc_max, lw);
  }
  const double blk_max = block_max_f64_ls(loc_max);
  if (tid == 0u) s_max_lw = blk_max;
  __syncthreads();
  const double max_lw = s_max_lw;

  // 2. Sum of exp(lw - max_lw)
  double loc_sum = 0.0;
  if (isfinite(max_lw)) {
    for (std::size_t b = tid; b < B; b += blockDim.x) {
      const double lw = logw_in[b];
      if (isfinite(lw)) loc_sum += exp(lw - max_lw);
    }
  }
  const double blk_sum = block_sum_f64_ls(loc_sum);
  if (tid == 0u) s_sum_w = blk_sum;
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
    if (w_t_out != nullptr) w_t_out[b] = static_cast<T>(p);
    if (w_f64_out != nullptr) w_f64_out[b] = p;

    loc_p2 += p * p;
    if (p > 0.0) {
      loc_kl += p * log(B_dbl * p);
      if (base_w_opt != nullptr) {
        const double p0 = base_w_opt[b];
        if (p0 > 1.0e-300) {
          loc_kl_rel += p * log(p / p0);
        }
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
  if (tid == 0u) s_mean_e = mean_e;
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

__global__ void build_cdf_f64_kernel(std::size_t B,
                                     const double* weights_f64,
                                     double* cdf_out) {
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
      if (lane >= static_cast<unsigned int>(off)) v += up;
    }
    if (lane == 31u) s_warp_tot[wid] = v;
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

__global__ void systematic_resample_search_kernel(std::size_t B,
                                                  std::size_t r,
                                                  const double* cdf,
                                                  double u0,
                                                  std::size_t* indices_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= r || B == 0) return;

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

}  // namespace landscape_kernels

template <typename T>
ImportanceWeightStats compute_tempered_born_weights_cuda(CudaContext& ctx,
                                                         std::size_t B,
                                                         const T* d_log_abs,
                                                         const T* d_E_L,
                                                         double delta_alpha,
                                                         double logw_clip,
                                                         T* d_weights_out,
                                                         double* d_weights_f64_out) {
  ImportanceWeightStats out{};
  if (B == 0) return out;

  std::size_t n_pow2 = 1;
  while (n_pow2 < B) n_pow2 <<= 1;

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

  landscape_kernels::prep_tempered_logw_kernel<T><<<p2_blocks, kThreads, 0, ctx.stream()>>>(
      B, n_pow2, d_log_abs, delta_alpha, d_raw, d_sort, d_nfin);

  if (logw_clip > 0.0) {
    landscape_kernels::run_bitonic_sort_f64(ctx, d_sort, n_pow2);
    landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_sort, d_nfin, d_med);
  }

  landscape_kernels::clip_and_combine_logw_kernel<<<b_blocks, kThreads, 0, ctx.stream()>>>(
      B, d_raw, (logw_clip > 0.0) ? d_med : nullptr, logw_clip, /*symmetric_clip=*/false,
      nullptr, nullptr, 0.0, d_logw);

  landscape_kernels::softmax_and_stats_kernel<T><<<1, kThreads, 0, ctx.stream()>>>(
      B, d_logw, d_E_L, nullptr, d_weights_out, d_weights_f64_out, d_stats);

  double* h_stage = ctx.staging_ptr<double>(11);
  auto* h_nfin = reinterpret_cast<unsigned int*>(h_stage + 10);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_stage, d_stats, 9 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_stage + 9, d_med, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_nfin, d_nfin, sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream()));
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
               std::isfinite(out.energy_is) && std::isfinite(out.energy_var) &&
               std::isfinite(out.energy_se);
  return out;
}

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
                                                      double* d_weights_f64_out) {
  ImportanceWeightStats out{};
  if (B == 0) return out;

  std::size_t n_pow2 = 1;
  while (n_pow2 < B) n_pow2 <<= 1;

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
      B, n_pow2, d_log_abs_cur, d_log_abs_ref0, delta_alpha, has_tempering,
      d_move_raw, d_move_sort, d_temp_raw, d_temp_sort, d_nfins + 0, d_nfins + 1);

  landscape_kernels::run_bitonic_sort_f64(ctx, d_move_sort, n_pow2);
  landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(
      d_move_sort, d_nfins + 0, d_meds + 0);

  if (has_tempering && tempered_logw_clip > 0.0) {
    landscape_kernels::run_bitonic_sort_f64(ctx, d_temp_sort, n_pow2);
    landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(
        d_temp_sort, d_nfins + 1, d_meds + 1);
  }

  landscape_kernels::clip_and_combine_logw_kernel<<<b_blocks, kThreads, 0, ctx.stream()>>>(
      B, d_move_raw, d_meds + 0, logr_clip, /*symmetric_clip=*/true,
      d_temp_raw, (has_tempering && tempered_logw_clip > 0.0) ? (d_meds + 1) : nullptr,
      tempered_logw_clip, d_logw);

  landscape_kernels::softmax_and_stats_kernel<T><<<1, kThreads, 0, ctx.stream()>>>(
      B, d_logw, d_E_L_cur, d_base_weights_f64, d_weights_out, d_weights_f64_out, d_stats);

  double* h_stage = ctx.staging_ptr<double>(11);
  auto* h_nfin = reinterpret_cast<unsigned int*>(h_stage + 10);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_stage, d_stats, 9 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_stage + 9, d_meds + 0, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_nfin, d_nfins + 0, sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  out.ess_norm = h_stage[0];
  out.ess_rel = (d_base_weights_f64 != nullptr && base_ess_norm > 1.0e-12)
                    ? (h_stage[0] / base_ess_norm)
                    : h_stage[0];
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
               std::isfinite(out.kl_div) && std::isfinite(out.kl_rel) &&
               std::isfinite(out.energy_is) && std::isfinite(out.energy_var) &&
               std::isfinite(out.energy_se);
  return out;
}

void systematic_resample_indices_cuda(CudaContext& ctx,
                                      std::size_t B,
                                      std::size_t r,
                                      const double* d_weights_f64,
                                      double u0,
                                      std::size_t* d_indices_out) {
  if (B == 0 || r == 0 || d_weights_f64 == nullptr || d_indices_out == nullptr) return;
  const double u_safe = std::clamp(u0, 1.0e-9, 1.0 - 1.0e-9);
  DeviceArenaScope scope(ctx.arena());
  double* d_cdf = ctx.arena().alloc<double>(B);
  landscape_kernels::build_cdf_f64_kernel<<<1, 256, 0, ctx.stream()>>>(B, d_weights_f64, d_cdf);
  const unsigned int r_blocks = static_cast<unsigned int>((r + 255) / 256);
  landscape_kernels::systematic_resample_search_kernel<<<r_blocks, 256, 0, ctx.stream()>>>(
      B, r, d_cdf, u_safe, d_indices_out);
}

#endif  // defined(__CUDACC__)

}  // namespace ferminet::cuda::detail
