#pragma once

// =============================================================================
// src/cuda/opt_round2.cuh
//
// Round-2 surgical CUDA optimizer breakthroughs (included inside
// `namespace ferminet::cuda::opt` from `src/cuda/opt.cu`):
//   #R1. Geodesic-Decayed Sliding-Window History-QGT + Rank-1 Mean-Score Gauge Lock
//   #R3. Two-Way Fast/Slow Dual-EMA Damping + Directional-SNR Adaptive Trust Region
// =============================================================================

namespace round2_detail {

constexpr unsigned int kR2Threads = 256;

// -----------------------------------------------------------------------------
// #R1 Host Helper: Geodesic-Decayed History Slot Weights (sum == 1.0 strictly)
// -----------------------------------------------------------------------------

inline std::vector<double> compute_history_geodesic_weights_host(
    std::size_t H_cur,
    const double* cum_fs_ages,
    double gamma,
    double sigma_fs) {
  std::vector<double> betas(H_cur, 0.0);
  if (H_cur == 0) return betas;
  const double g = std::clamp(gamma, 1.0e-6, 1.0);
  const double s = std::max(sigma_fs, 1.0e-12);
  const double inv_2s2 = 0.5 / (s * s);

  double sum_b = 0.0;
  double g_pow = 1.0;
  for (std::size_t k = 0; k < H_cur; ++k) {
    const double dk = (k == 0 || cum_fs_ages == nullptr) ? 0.0 : std::max(cum_fs_ages[k], 0.0);
    const double expo = std::min(dk * dk * inv_2s2, 700.0);
    const double b = g_pow * std::exp(-expo);
    betas[k] = b;
    sum_b += b;
    g_pow *= g;
  }
  if (sum_b > 1.0e-30 && std::isfinite(sum_b)) {
    const double inv_s = 1.0 / sum_b;
    for (double& b : betas) b *= inv_s;
  } else {
    betas[0] = 1.0;
    for (std::size_t k = 1; k < H_cur; ++k) betas[k] = 0.0;
  }
  return betas;
}

// -----------------------------------------------------------------------------
// #R3 Host Helpers: Two-Way Dual-EMA Damping & Directional-SNR Trust Region
// -----------------------------------------------------------------------------

inline double eval_two_way_damping_host(double lambda_0,
                                        double energy_var,
                                        const ferminet::opt::Round2OptConfig& r2,
                                        ferminet::opt::Round2AdaptiveState& st,
                                        bool hold_rprog_unity = false) noexcept {
  const double lam_lo = std::max(r2.damping_min, 1.0e-30);
  const double lam_hi = std::max(r2.damping_max, lam_lo);
  const double eff_lo = hold_rprog_unity ? std::max(lam_lo, lambda_0) : lam_lo;
  const double eff_hi = std::max(lam_hi, eff_lo);
  if (!std::isfinite(energy_var) || energy_var <= 0.0) {
    return std::clamp(lambda_0, eff_lo, eff_hi);
  }
  constexpr double kBetaFast = 0.90;
  constexpr double kBetaSlow = 0.99;
  if (!st.initialized) {
    st.v_fast = energy_var;
    st.v_slow = energy_var;
    st.v_0 = energy_var;
    st.var_steps = 1;
    st.initialized = true;
  } else {
    st.v_fast = kBetaFast * st.v_fast + (1.0 - kBetaFast) * energy_var;
    st.v_slow = kBetaSlow * st.v_slow + (1.0 - kBetaSlow) * energy_var;
    ++st.var_steps;
    if (st.var_steps <= std::max(1, r2.snr_warmup_steps)) {
      st.v_0 = st.v_slow;
    }
  }
  const double r_spike = hold_rprog_unity
                             ? std::clamp(st.v_fast / std::max(st.v_slow, 1.0e-30), 1.0, 25.0)
                             : std::clamp(st.v_fast / std::max(st.v_slow, 1.0e-30), 0.5, 25.0);
  const double r_prog = hold_rprog_unity
                            ? 1.0
                            : std::clamp(st.v_slow / std::max(st.v_0, 1.0e-30), 0.01, 1.0);
  st.last_r_spike = r_spike;
  st.last_r_prog = r_prog;
  const double lam = lambda_0 * std::pow(r_spike, 0.75) * std::pow(r_prog, 0.35);
  return std::clamp(lam, eff_lo, eff_hi);
}

inline double eval_snr_trust_region_nc_host(std::int64_t step,
                                            double base_nc,
                                            const ferminet::opt::Round2OptConfig& r2,
                                            ferminet::opt::Round2AdaptiveState& st) noexcept {
  const double nc_lo = std::max(r2.nc_min, 1.0e-12);
  const double nc_hi = std::max(r2.nc_max, nc_lo);
  if (!st.nc_initialized) {
    st.nc_dyn = std::clamp(base_nc > 0.0 ? base_nc : nc_lo, nc_lo, nc_hi);
    st.nc_initialized = true;
  }
  double nc_eff = std::clamp(st.nc_dyn, nc_lo, nc_hi);

  // Optional final cosine polish cap down to `nc_min` over final `snr_polish_frac` of horizon:
  if (r2.snr_polish_frac > 0.0 && r2.total_iterations > 0) {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    const double T = static_cast<double>(r2.total_iterations);
    const double t_pol = (1.0 - std::clamp(r2.snr_polish_frac, 0.0, 1.0)) * T;
    if (static_cast<double>(step) >= t_pol) {
      const double span = std::max(T - t_pol, 1.0);
      const double tau = std::clamp((static_cast<double>(step) - t_pol) / span, 0.0, 1.0);
      const double nc_cap = nc_lo + (nc_hi - nc_lo) * 0.5 * (1.0 + std::cos(kPi * tau));
      nc_eff = std::min(nc_eff, nc_cap);
    }
  }
  return nc_eff;
}

inline void update_snr_trust_region_host(double cos_t,
                                         double kappa_oos,
                                         double r_spike,
                                         const ferminet::opt::Round2OptConfig& r2,
                                         ferminet::opt::Round2AdaptiveState& st) noexcept {
  const double nc_lo = std::max(r2.nc_min, 1.0e-12);
  const double nc_hi = std::max(r2.nc_max, nc_lo);
  if (!st.nc_initialized) {
    st.nc_dyn = nc_lo;
    st.nc_initialized = true;
  }
  if (std::isfinite(cos_t)) {
    const double c_clamped = std::clamp(cos_t, -1.0, 1.0);
    if (!st.cos_initialized) {
      st.cos_ema = c_clamped;
      st.cos_initialized = true;
    } else {
      st.cos_ema = 0.90 * st.cos_ema + 0.10 * c_clamped;
    }
  }
  const double span = std::max(r2.snr_c_hi - r2.snr_c_lo, 1.0e-12);
  const double frac = std::clamp((st.cos_ema - r2.snr_c_lo) / span, 0.0, 1.0);
  const double nc_tgt = nc_lo + (nc_hi - nc_lo) * (frac * frac);

  const bool oos_spike = std::isfinite(kappa_oos) && (kappa_oos > r2.snr_oos_cap);
  const bool var_spike = std::isfinite(r_spike) && (r_spike > 1.5);
  if (oos_spike || var_spike) {
    st.nc_dyn = std::max(nc_lo, 0.85 * st.nc_dyn);
  } else {
    st.nc_dyn = std::clamp(0.95 * st.nc_dyn + 0.05 * nc_tgt, nc_lo, nc_hi);
  }
}

// -----------------------------------------------------------------------------
// #R1 CUDA Kernels: History Ring-Buffer Assembly, Gauge Row & PS-Clip on U_cur
// -----------------------------------------------------------------------------

/// Copy & whiten one `[r, P]` unwhitened eigenbasis slot `U_slot` into `A_dst[0..r-1, 0..P-1]`
/// scaled by `sqrt_beta * m_inv_sqrt[j]` (`grid = (p_blk, r)`).
template <typename T>
__global__ void r2_copy_scale_whiten_rows_kernel(const T* U_slot,
                                                 const T* m_inv_sqrt,
                                                 double sqrt_beta,
                                                 std::size_t r,
                                                 std::size_t P,
                                                 T* A_dst) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i = static_cast<std::size_t>(blockIdx.y);
  if (j < P && i < r) {
    const double val =
        sqrt_beta * static_cast<double>(U_slot[i * P + j]) * static_cast<double>(m_inv_sqrt[j]);
    A_dst[i * P + j] = static_cast<T>(val);
  }
}

/// Write rank-1 mean-score gauge lock row: `row[j] = gauge_scale * mu_eig[j] * m_inv_sqrt[j]`.
template <typename T>
__global__ void r2_write_gauge_row_kernel(const T* mu_eig,
                                          const T* m_inv_sqrt,
                                          double gauge_scale,
                                          std::size_t P,
                                          T* row_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    row_out[j] = static_cast<T>(gauge_scale * static_cast<double>(mu_eig[j]) *
                                static_cast<double>(m_inv_sqrt[j]));
  }
}

/// Compute per-row whitened squared norms `||U_cur[i] * m_inv_sqrt||_2^2` (`grid = (r,)`).
template <typename T>
__global__ void r2_row_whitened_norms_f64_kernel(const T* U_cur,
                                                 const T* m_inv_sqrt,
                                                 std::size_t r,
                                                 std::size_t P,
                                                 double* row_norm_sq_out) {
  __shared__ double s_warp[8];
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= r) return;
  const T* row = U_cur + i * P;
  double acc = 0.0;
  for (std::size_t j = threadIdx.x; j < P; j += blockDim.x) {
    const double v = static_cast<double>(row[j]) * static_cast<double>(m_inv_sqrt[j]);
    acc += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int wid = threadIdx.x >> 5;
  if (lane == 0u) s_warp[wid] = acc;
  __syncthreads();
  if (wid == 0u) {
    double v = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0;
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0u) row_norm_sq_out[i] = v;
  }
}

/// Apply PS-Clip `(I - u u^T) Q` to `[r, P]` matrix `U_cur` IN-PLACE, and optionally update
/// eigenbasis mean score `mu_eig[j] += sum_i w_shift[i] * U_cur[i, j]` BEFORE overwriting `U_cur`.
template <typename T>
__global__ void r2_apply_ps_clip_to_U_and_mu_kernel(T* U_cur,
                                                    T* mu_eig_inout,
                                                    const double* ps_q,
                                                    const double* ps_u,
                                                    const double* ps_wshift,
                                                    std::size_t r,
                                                    std::size_t P) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  double dot_uqu = 0.0;
  double mu_shift = 0.0;
  for (std::size_t i = 0; i < r; ++i) {
    const double u_ij = static_cast<double>(U_cur[i * P + j]);
    const double qu_ij = ps_q[i] * u_ij;
    dot_uqu += ps_u[i] * qu_ij;
    if (mu_eig_inout != nullptr && ps_wshift != nullptr) {
      mu_shift += ps_wshift[i] * u_ij;
    }
  }
  if (mu_eig_inout != nullptr && ps_wshift != nullptr) {
    mu_eig_inout[j] = static_cast<T>(static_cast<double>(mu_eig_inout[j]) + mu_shift);
  }
  for (std::size_t i = 0; i < r; ++i) {
    const double u_ij = static_cast<double>(U_cur[i * P + j]);
    U_cur[i * P + j] = static_cast<T>(ps_q[i] * u_ij - ps_u[i] * dot_uqu);
  }
}

/// Compute `(A_tot * g_tilde, A_tot * u_prev)` without modifying `A_tot` (`grid = (kSplitK, R_tot)`).
template <typename T, unsigned int kSplitK>
__global__ void r2_mat_2dot_partials_kernel(ConstDeviceMatrixView<T> A_tot,
                                            const T* g_tilde,
                                            const T* u_prev,
                                            bool need_uprev,
                                            double* dot_partials) {
  __shared__ double s_g[8];
  __shared__ double s_u[8];
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  const std::size_t R_tot = A_tot.rows();
  const std::size_t P = A_tot.cols();
  if (row >= R_tot) return;
  const std::size_t split = static_cast<std::size_t>(blockIdx.x);
  const T* a_row = A_tot.row_ptr(row);
  const std::size_t stride = static_cast<std::size_t>(kSplitK) * blockDim.x;
  double acc_g = 0.0;
  double acc_u = 0.0;
  for (std::size_t j = split * blockDim.x + threadIdx.x; j < P; j += stride) {
    const double a = static_cast<double>(a_row[j]);
    acc_g += a * static_cast<double>(g_tilde[j]);
    if (need_uprev) acc_u += a * static_cast<double>(u_prev[j]);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
    if (need_uprev) acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
  }
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int wid = threadIdx.x >> 5;
  if (lane == 0u) {
    s_g[wid] = acc_g;
    if (need_uprev) s_u[wid] = acc_u;
  }
  __syncthreads();
  if (wid == 0u) {
    double vg = (lane < (blockDim.x >> 5)) ? s_g[lane] : 0.0;
    double vu = (need_uprev && lane < (blockDim.x >> 5)) ? s_u[lane] : 0.0;
    for (int off = 16; off > 0; off >>= 1) {
      vg += __shfl_down_sync(0xffffffffu, vg, off);
      if (need_uprev) vu += __shfl_down_sync(0xffffffffu, vu, off);
    }
    if (lane == 0u) {
      const std::size_t out_idx = (row * kSplitK + split) * 2;
      dot_partials[out_idx + 0] = vg;
      dot_partials[out_idx + 1] = need_uprev ? vu : 0.0;
    }
  }
}

/// Pack current-step geodesic `F2_bar[0..r-1]` into `R_tot`-length `F2_bar_tot` scaled by `scale`
/// (typically `1 / sqrt(beta_0)` so `A_tot^T F2_tot = (sqrt(beta_0) A_0)^T (F2_bar / sqrt(beta_0))`).
template <typename T>
__global__ void r2_pad_scale_f2_kernel(const T* f2_cur,
                                       std::size_t r,
                                       std::size_t R_tot,
                                       double scale,
                                       T* f2_tot_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < R_tot) {
    f2_tot_out[i] = (i < r) ? static_cast<T>(scale * static_cast<double>(f2_cur[i])) : T(0);
  }
}

}  // namespace round2_detail
