#include "opt_common.cuh"

namespace ferminet::cuda::opt {

#include "opt_robust_adaptive.cuh"
#include "opt_round2.cuh"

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
  validate_blocks_against_num_params(blocks_, num_params, "GpuKSpringOptimizer::init");
  if ((initialized_ || num_params_ > 0) && num_params != num_params_) {
    throw std::invalid_argument("GpuKSpringOptimizer::init: num_params mismatch");
  }
  num_params_ = num_params;
  step_ = 0;
  curv_.init(ctx, blocks_, num_params_);
  d_velocity_.resize(num_params_, true, ctx.stream());
  const std::vector<double> h_wd = ferminet::opt::build_weight_decay_mask(blocks_, num_params_);
  std::vector<T> h_wd_t(num_params_);
  for (std::size_t j = 0; j < num_params_; ++j) h_wd_t[j] = static_cast<T>(h_wd[j]);
  d_wd_mask_.upload(h_wd_t.data(), num_params_, ctx.stream());
  ctx.synchronize();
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
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params_inout);
  } else if (num_params_ != P || d_velocity_.size() != P) {
    throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer: num_params mismatch");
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
  FERMINET_CUDA_LAUNCH_CHECK();
  {
    const T inv_sqrt_r = static_cast<T>(1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r, 1))));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r, O_bar_v);
    FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
  FERMINET_CUDA_LAUNCH_CHECK();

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
  FERMINET_CUDA_LAUNCH_CHECK();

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
      FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer::upload_state: num_params mismatch");
    }
    init(ctx, P, nullptr);
  } else if (num_params_ != P || d_velocity_.size() != P) {
    throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer::upload_state: num_params mismatch");
  }
  step_ = host_state.step;
  if (P > 0) {
    std::vector<T> tmp(P);
    for (std::size_t j = 0; j < P; ++j) tmp[j] = static_cast<T>(host_state.velocity[j]);
    d_velocity_.upload(tmp.data(), P, ctx.stream());
    ctx.synchronize();
    if (!host_state.anchor_params.empty()) {
      tmp.resize(host_state.anchor_params.size());
      for (std::size_t j = 0; j < tmp.size(); ++j) tmp[j] = static_cast<T>(host_state.anchor_params[j]);
      d_anchor_params_.upload(tmp.data(), tmp.size(), ctx.stream());
      ctx.synchronize();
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
  validate_blocks_against_num_params(blocks_, num_params, "GpuEkSpringOptimizer::init");
  if ((initialized_ || num_params_ > 0) && num_params != num_params_) {
    throw std::invalid_argument("GpuEkSpringOptimizer::init: num_params mismatch");
  }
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
  ctx.synchronize();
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
    if (need_diag_mask || need_damp_mult) {
      ctx.synchronize();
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
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params_inout);
  } else if (num_params_ != P || d_velocity_.size() != P) {
    throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer: num_params mismatch");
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
          FERMINET_CUDA_LAUNCH_CHECK();

          // 2. Two huge dense GEMMs (accelerated via Ozaki-II / DMMA / 3x-FP16 TC) or batched QMC pair:
          if (pb.n_sub == 1) {
            const KronDesc& sd = curv_.host_kron_descs_[pb.sub0];
            kron_amg_gemm_pair<T>(ctx, pb.d_a, pb.d_g, r, sd.d_eig_q_a, sd.d_eig_q_g, d_V_buf,
                                  d_tmp_buf);
          } else {
            DeviceArenaScope ptr_scope(ctx.arena());
            const std::size_t ptr_bytes = ((pb.n_sub * sizeof(T*) + 15) / 16) * 16;
            auto* h_p = ctx.staging_ptr<std::uint8_t>(4 * ptr_bytes);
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
            ctx.synchronize();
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
          FERMINET_CUDA_LAUNCH_CHECK();
          if (need_kron_trace) {
            finalize_1block_trace_ratio_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_trace_part, blk_ctas, pb.tot_blk, (ekfac_mode_int == 3), d_ratio_scalar);
            FERMINET_CUDA_LAUNCH_CHECK();
          }

          // 4. Fused calibration + 1D pi-damping + `(m_inv_sqrt, g_tilde, u_prev)` in packed layout:
          slab_amg_finalize_m_kernel<T, KronDesc><<<blk_ctas, kBlockThreads, 0, ctx.stream()>>>(
              curv_.d_kron_descs_.data(),
              cfg_.use_pi_damping ? curv_.d_kron_pi_coeffs_.data() : nullptr, pb.sub0, pb.n_sub,
              pb.d_a, pb.d_g, pb.packed_off, d_ekhat_blk, d_kfac_diag_.data(), d_ratio_scalar,
              ekfac_mode_int, shrink_tau, cfg_.use_ekfac, cfg_.use_pi_damping, use_centered_pi,
              id_w, (t > 0), d_g_eig_packed, d_v_eig_packed, d_m_inv_sqrt, d_g_tilde, d_u_prev,
              d_m_diag_cur);
          FERMINET_CUDA_LAUNCH_CHECK();

          // 5. Fused whiten + transpose into `d_A_slab` (`[r, sr.K]`) + deterministic `(ar_g, ar_uprev)`:
          unsigned int n_tiles_x = 0;
          if (pb.n_sub == 1 && pb.d_g >= 64) {
            n_tiles_x = static_cast<unsigned int>(pb.d_a);
            const dim3 wgrid(static_cast<unsigned int>(r), n_tiles_x);
            slab_amg_whiten_row_2dot_kernel<T><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
                d_V_buf, r, pb.d_a, pb.d_g, d_m_inv_sqrt + pb.packed_off,
                d_g_tilde + pb.packed_off, d_u_prev + pb.packed_off, need_uprev, d_A_slab, sr.K,
                pb.packed_off - sr.col0, d_dot_part);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            n_tiles_x =
                static_cast<unsigned int>((pb.tot_blk + 4 * kBlockThreads - 1) / (4 * kBlockThreads));
            const dim3 wgrid(n_tiles_x, static_cast<unsigned int>(r));
            slab_amg_whiten_transpose_2dot_kernel<T><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
                d_V_buf, r, pb.d_a, pb.d_g, pb.n_sub, d_m_inv_sqrt + pb.packed_off,
                d_g_tilde + pb.packed_off, d_u_prev + pb.packed_off, need_uprev, d_A_slab, sr.K,
                pb.packed_off - sr.col0, d_dot_part);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_dot_part, r, n_tiles_x, need_uprev, /*overwrite=*/false, d_ar_g_f64, d_ar_uprev_f64);
          FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
      const bool use_diag_pi = !cfg_.diag_raw_ekfac && cfg_.use_pi_damping && !use_ck;
      if (!cfg_.diag_raw_ekfac && (need_tm || use_diag_pi) &&
          !curv_.host_diag_descs_.empty()) {
        nonkron_diag_tracematch_kernel<DiagDesc>
            <<<static_cast<unsigned int>(curv_.host_diag_descs_.size()), kBlockThreads, 0,
               ctx.stream()>>>(curv_.d_diag_descs_.data(), curv_.host_diag_descs_.size(), d_ekhat_g,
                               d_kfac_diag_.data(), need_tm, use_diag_pi, id_w, d_deig_g,
                               d_mcross_g);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
      nonkron_finalize_m_kernel<T><<<nk_blk, kBlockThreads, 0, ctx.stream()>>>(
          curv_.d_nonkron_indices_.data(), nnk, curv_.total_kron_elems_, d_deig_g, d_mcross_g,
          d_dmult, id_w, (t > 0), d_g_eig_packed, d_v_eig_packed, d_m_inv_sqrt, d_g_tilde, d_u_prev,
          d_m_diag_cur);
      FERMINET_CUDA_LAUNCH_CHECK();

      constexpr unsigned int kSplitNk = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitNk * 2);
      const dim3 wgrid(kSplitNk, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitNk><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          DeviceMatrixView<T>(d_A_nk, r, nnk, nnk), d_m_inv_sqrt + curv_.total_kron_elems_,
          d_g_tilde + curv_.total_kron_elems_, d_u_prev + curv_.total_kron_elems_, need_uprev,
          d_dot_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitNk, need_uprev, /*overwrite=*/false, d_ar_g_f64, d_ar_uprev_f64);
      FERMINET_CUDA_LAUNCH_CHECK();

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
      FERMINET_CUDA_LAUNCH_CHECK();
      const double denom_r =
          static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                     : std::max<std::size_t>(r, 1));
      const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
      const dim3 grid(p_blk, static_cast<unsigned int>(r));
      subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, U_cur_v);
      FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();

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
      FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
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
        ctx.synchronize();
        round2_detail::r2_apply_ps_clip_to_U_and_mu_kernel<T>
            <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_U_cur, d_mu_eig, d_ps_q, d_ps_u,
                                                        d_ps_wshift, r, P);
            FERMINET_CUDA_LAUNCH_CHECK();
        // Recompute `d_ekfac_ema_backup_` cleanly from outlier-weighted `U_cur`:
        DeviceArenaScope ema_scope(ctx.arena());
        double* d_ek_tmp = ctx.arena().alloc<double>(P);
        ekfac_sbatch_and_ema_pingpong_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            U_cur_v, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data(), d_ek_tmp, beta_ek,
            inv_bias_ek);
        FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (use_r2_gauge) {
      const double gauge_scale = std::sqrt(std::max(r2_eff.gauge_weight / alpha_t, 0.0));
      round2_detail::r2_write_gauge_row_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_mu_eig, d_m_inv_sqrt, gauge_scale, P, d_A_r + R_eff * P);
      FERMINET_CUDA_LAUNCH_CHECK();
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
          FERMINET_CUDA_LAUNCH_CHECK();
      accumulate_row_dot_partials_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, R_tot, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
      FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
      const double denom_r =
          static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                     : std::max<std::size_t>(r, 1));
      const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
      const dim3 grid(p_blk, static_cast<unsigned int>(r));
      subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
          d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, A_r_v);
      FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();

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
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    // Fused native-`T` in-place whitening + deterministic 2-stage `(ar_g, ar_uprev)` dot products:
    {
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitK><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          A_r_v, d_m_inv_sqrt, d_g_tilde, d_u_prev, need_uprev, d_dot_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
      FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, 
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
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (ring_ld_ > P) {
        zero_ring_slot_pad_kernel<RingElemT>
            <<<static_cast<unsigned int>(r), static_cast<unsigned int>(ring_ld_ - P), 0,
               ctx.stream()>>>(r, P, ring_ld_, d_ring_slot);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      const unsigned int ld_blk =
          static_cast<unsigned int>((ring_ld_ + kBlockThreads - 1) / kBlockThreads);
      const dim3 cgrid(ld_blk, static_cast<unsigned int>(r));
      copy_mat_to_ring_slot_kernel<T, RingElemT><<<cgrid, kBlockThreads, 0, ctx.stream()>>>(
          d_A_r, r, P, ring_ld_, d_ring_slot);
      FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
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
    ctx.synchronize();

    d_gw_sym_.resize(R_act * R_act, false, ctx.stream());
    d_gw_factor_.resize(R_act * R_act, false, ctx.stream());
    d_gw_eigs_.resize(R_act, false, ctx.stream());

    const unsigned int g_blk =
        static_cast<unsigned int>((R_act * R_act + kBlockThreads - 1) / kBlockThreads);
    ring_weight_gram_f64_kernel<<<g_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ring_G_raw_.data(), R_cap, R_act, r, d_ring_sw, d_gw_sym_.data());
    FERMINET_CUDA_LAUNCH_CHECK();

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
          FERMINET_CUDA_LAUNCH_CHECK();
      const unsigned int R_blk_dot =
          static_cast<unsigned int>((R_act + kBlockThreads - 1) / kBlockThreads);
      accumulate_row_dot_partials_f64_kernel<<<R_blk_dot, kBlockThreads, 0, ctx.stream()>>>(
          d_rdot_part, R_act, kSplitR, need_uprev, /*overwrite=*/true, d_ring_ar_g,
          d_ring_ar_uprev);
      FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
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
      ctx.synchronize();

      // Symmetrize & promote upper triangle of `d_G_w` -> `d_gw_sym_`, then re-center in O(r^2):
      symmetrize_promote_upper_gram_f64_kernel<T><<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_G_w, d_gw_sym_.data(), d_gw_factor_.data(), r, 0.0);
      FERMINET_CUDA_LAUNCH_CHECK();
      robust_detail::launch_ps_clip_scale_gram_f64(ctx, d_gw_sym_.data(), d_ps_q, r);
      double* d_gqu = ctx.arena().alloc<double>(r);
      double* d_utgqu = ctx.arena().alloc<double>(1);
      blas::gemv<double>(ctx, blas::Transpose::kNoTrans, r, r, 1.0, d_gw_sym_.data(), r, d_ps_u,
                         0.0, d_gqu);
      {
        const unsigned int nb_r = calc_reduce_blocks(r);
        double* d_part_r = ctx.arena().alloc<double>(nb_r);
        dot_partials_f64_kernel<double>
            <<<nb_r, kBlockThreads, 0, ctx.stream()>>>(d_ps_u, d_gqu, r, d_part_r);
            FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, d_part_r, nb_r, 1,
                                                                          d_utgqu);
      }
      robust_detail::launch_ps_clip_recenter_gram_f64(ctx, d_gw_sym_.data(), nullptr, d_ps_u, d_gqu,
                                                      d_utgqu, r, 0.0);

      // Transform `d_ar_g_f64` and `d_ar_uprev_f64` consistently by `(I - u u^T) Q`:
      robust_detail::ps_clip_apply_proj_q_vec_kernel<double><<<1, kBlockThreads, 0, ctx.stream()>>>(
          d_ar_g_f64, d_ps_q, d_ps_u, r, d_ar_g_f64);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (need_uprev) {
        robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ps_q, d_ps_u, r,
                                                    d_ar_uprev_f64);
            FERMINET_CUDA_LAUNCH_CHECK();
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
              FERMINET_CUDA_LAUNCH_CHECK();
        } else if (!use_packed_slab_path) {
          robust_detail::ps_clip_recompute_ekfac_ema_mat_kernel<T>
              <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_r, r, P, P), d_m_inv_sqrt, d_ps_q, d_ps_wshift,
                  beta_ek, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data());
              FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, d_part_p, nb_p, 1,
                                                                          d_scalars_.data());
        robust_detail::vec_pair_dots_f64_kernel<double, double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ar_g_f64, R_tot,
                                                    d_scalars_.data() + 1);
            FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    build_rhs1_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_ar_g_f64, s_g, d_ar_uprev_f64, mu_t, R_tot, d_rhs1_f64);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  double* d_w1_ms_f64 = nullptr;
  double* d_ar_uk_saved = use_ms_sr ? ctx.arena().alloc<double>(R_tot) : nullptr;
  if (use_ms_sr) {
    d_w1_ms_f64 = ctx.arena().alloc<double>(R_tot);
    const auto ms = robust_detail::run_ms_sr_eigenspace_f64(
        ctx, d_gw_factor_.data(), d_gw_eigs_.data(), h_sigma_gw, d_rhs1_f64, R_tot, rho_t,
        cfg_.robust, d_w1_ms_f64, 1);
    cast_vec_kernel<double, T><<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(d_w1_ms_f64, d_w1, R_tot);
    FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();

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
          FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, 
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
          FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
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
              FERMINET_CUDA_LAUNCH_CHECK();
          launch_reduce_finalize_f64(ctx, 
              d_u_part, total_slab_tiles, 1, d_scalars_.data());
          if (need_snr_cos) {
            launch_reduce_finalize_f64(ctx, 
                d_cos_part, total_slab_tiles, 1, d_scalars_.data() + 9);
            launch_reduce_finalize_f64(ctx, 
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
          FERMINET_CUDA_LAUNCH_CHECK();
          launch_reduce_finalize_f64(ctx, 
              d_u_part, p_blk, 1, d_scalars_.data());
          if (need_snr_cos) {
            launch_reduce_finalize_f64(ctx, 
                d_cos_part, p_blk, 1, d_scalars_.data() + 9);
            launch_reduce_finalize_f64(ctx, 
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
        robust_detail::launch_sub_vec_f64(ctx, 
            d_rhs1_f64, d_gw_w1, R_tot, d_ar_uk_saved);
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uk_saved, R_tot, d_scalars_.data() + 1);
            FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        small_vec_norm_f64_kernel<T>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_w1, R_tot, d_scalars_.data() + 1);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data() + 2, 0, sizeof(int), ctx.stream()));
    if (P > 0) {
      const unsigned int nb = calc_reduce_blocks(P);
      double* d_npart = ctx.arena().alloc<double>(3 * nb);
      ekspring_norms_and_finite_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_v_raw, d_u_prev, d_velocity_.data(), need_geo_norms, P, d_npart, d_info_.data() + 2);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, 
          d_npart, nb, need_geo_norms ? 3 : 1, d_scalars_.data() + 2);
    } else {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_scalars_.data() + 2, 0, 3 * sizeof(double), ctx.stream()));
    }
    if (need_geo_norms) {
      if (use_ring) {
        ring_weighted_vec_norm_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
            d_ring_ar_uprev, d_ring_sw, r, R_act, d_scalars_.data() + 5);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, R_tot, d_scalars_.data() + 5);
            FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    pack_flags_to_scalars_kernel<<<1, 1, 0, ctx.stream()>>>(
        d_info_.data() + 1, d_info_.data() + 2, d_scalars_.data() + 7, d_scalars_.data() + 8);
    FERMINET_CUDA_LAUNCH_CHECK();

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
            FERMINET_CUDA_LAUNCH_CHECK();
            const T* p_list[2] = {d_p_plus, d_p_minus};
            T* lp_list[2] = {d_lp_p, d_lp_m};
            hooks.oos_multi_fn(ctx, 2, p_list, lp_list);
          } else {
            T* d_p_tmp = ctx.arena().alloc<T>(P);
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_v_raw, +step_dir, d_p_tmp, P);
            FERMINET_CUDA_LAUNCH_CHECK();
            oos_log_psi_fn(ctx, d_p_tmp, d_lp_p);
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_v_raw, -step_dir, d_p_tmp, P);
            FERMINET_CUDA_LAUNCH_CHECK();
            oos_log_psi_fn(ctx, d_p_tmp, d_lp_m);
          }

          const unsigned int o_blk =
              static_cast<unsigned int>((oos_eval_walkers + kBlockThreads - 1) / kBlockThreads);
          fd_centered_j_kernel<T><<<o_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_lp_p, d_lp_m, 1.0 / (2.0 * step_dir), oos_eval_walkers, d_j_oos);
          FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();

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
            FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_p);
            linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_delta1, -alpha_fd, d_p_tmp, P);
            FERMINET_CUDA_LAUNCH_CHECK();
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_m);
          }
          fd_2pt_self_d2_kernel<T><<<f2_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_lp_p, d_lp_m, d_lp0_ptr, inv_a2, n_f2, d_f2);
          FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
            const T* p4[4] = {d_p_pp, d_p_pm, d_p_mp, d_p_mm};
            T* lp4[4] = {d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm};
            active_multi_fn(ctx, 4, p4, lp4);
          } else {
            T* d_p_tmp = ctx.arena().alloc<T>(P);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), +ca, d_delta1, +cb, d_p_tmp, P);
            FERMINET_CUDA_LAUNCH_CHECK();
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_pp);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), +ca, d_delta1, -cb, d_p_tmp, P);
            FERMINET_CUDA_LAUNCH_CHECK();
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_pm);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), -ca, d_delta1, +cb, d_p_tmp, P);
            FERMINET_CUDA_LAUNCH_CHECK();
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_mp);
            linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_params_inout, 1.0, d_velocity_.data(), -ca, d_delta1, -cb, d_p_tmp, P);
            FERMINET_CUDA_LAUNCH_CHECK();
            sub_log_psi_fn(ctx, d_p_tmp, d_lp_mm);
          }
          fd_4pt_bilinear_kernel<T><<<f2_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm, fd_scale, n_f2, d_f2);
          FERMINET_CUDA_LAUNCH_CHECK();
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
            ctx.synchronize();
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
            FERMINET_CUDA_LAUNCH_CHECK();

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
                    FERMINET_CUDA_LAUNCH_CHECK();
                accumulate_row_dot_partials_f64_kernel<<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                    d_rdot_part, R_act, kSplitR, /*need_uprev=*/false, /*overwrite=*/false,
                    d_ar_g2, nullptr);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
              ring_scale_f64_by_sw_kernel<<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_ar_g2, d_ring_sw, r, R_act, d_rhs2_f64);
              FERMINET_CUDA_LAUNCH_CHECK();
              gw_factor.solve_vec_f64(ctx, d_rhs2_f64, d_c2, d_info_, d_c2_f64);
              T* d_c2_weighted = ctx.arena().alloc<T>(R_act);
              ring_scale_by_sw_kernel<T><<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_c2_f64, d_ring_sw, r, R_act, d_c2_weighted);
              FERMINET_CUDA_LAUNCH_CHECK();
              double* d_v2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
              ekspring_ring_backproj_vjp_u2_kernel<T, RingElemT>
                  <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                      d_ring_A_.data(), R_act, P, ring_ld_, d_c2_weighted, d_g_geo_tilde,
                      inv_one_m_alpha, d_m_inv_sqrt, d_u2_unw, d_v2_part);
                  FERMINET_CUDA_LAUNCH_CHECK();
              launch_reduce_finalize_f64(ctx, 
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
                    FERMINET_CUDA_LAUNCH_CHECK();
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
                      FERMINET_CUDA_LAUNCH_CHECK();
                  accumulate_row_dot_partials_f64_kernel
                      <<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
                          d_rdot_part, R_tot, kSplitR, /*need_uprev=*/false, /*overwrite=*/false,
                          d_rhs2_f64, nullptr);
                      FERMINET_CUDA_LAUNCH_CHECK();
                }
                if (ps_clip_reweighted) {
                  robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
                      <<<1, kBlockThreads, 0, ctx.stream()>>>(d_rhs2_f64, d_ps_q, d_ps_u, r,
                                                              d_rhs2_f64);
                      FERMINET_CUDA_LAUNCH_CHECK();
                }
                gw_factor.solve_vec_f64(ctx, d_rhs2_f64, d_c2, d_info_, d_c2_f64);
                if (ps_clip_reweighted) {
                  T* d_c2_mapped = ctx.arena().alloc<T>(R_tot);
                  robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T>
                      <<<1, kBlockThreads, 0, ctx.stream()>>>(
                          ConstDeviceMatrixView<T>(d_c2, 1, R_tot, R_tot), d_ps_q, d_ps_u,
                          DeviceMatrixView<T>(d_c2_mapped, 1, R_tot, R_tot));
                      FERMINET_CUDA_LAUNCH_CHECK();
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
                    FERMINET_CUDA_LAUNCH_CHECK();
                launch_reduce_finalize_f64(ctx, 
                    d_v2_part, total_slab_tiles, 1, d_scalars_.data());
              } else {
                double* d_v2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
                ekspring_mat_backproj_vjp_u2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                    ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_c2_bp, d_g_geo_tilde,
                    inv_one_m_alpha, d_m_inv_sqrt, d_u2_unw, d_v2_part);
                FERMINET_CUDA_LAUNCH_CHECK();
                launch_reduce_finalize_f64(ctx, 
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
          FERMINET_CUDA_LAUNCH_CHECK();
          if (ps_clip_reweighted || r2_cur_ps_clipped) {
            robust_detail::ps_clip_apply_proj_q_vec_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
                d_F2_bar, d_ps_q, d_ps_u, r, d_F2_bar);
            FERMINET_CUDA_LAUNCH_CHECK();
          }

          double* d_gw_c2_f64 = ctx.arena().alloc<double>(R_act);
          if (use_ring) {
            double* d_rhs2_f64 = ctx.arena().alloc_zero<double>(R_act, ctx.stream());
            ring_place_geo_rhs_f64_kernel<T><<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_F2_bar, ring_sw_cur, r, ring_s_cur * r, d_rhs2_f64);
            FERMINET_CUDA_LAUNCH_CHECK();
            gw_factor.solve_vec_f64(ctx, d_rhs2_f64, d_c2, d_info_, d_c2_f64);
            T* d_c2_weighted = ctx.arena().alloc<T>(R_act);
            ring_scale_by_sw_kernel<T><<<R_blk, kBlockThreads, 0, ctx.stream()>>>(
                d_c2_f64, d_ring_sw, r, R_act, d_c2_weighted);
            FERMINET_CUDA_LAUNCH_CHECK();
            double* d_u2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
            ekspring_ring_backproj_u2_kernel<T, RingElemT>
                <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                    d_ring_A_.data(), R_act, P, ring_ld_, d_c2_weighted, d_m_inv_sqrt, d_u2_unw,
                    d_u2_part);
                FERMINET_CUDA_LAUNCH_CHECK();
            launch_reduce_finalize_f64(ctx, 
                d_u2_part, p_blk, 1, d_scalars_.data());
          } else {
            const T* d_f2_solve_rhs = d_F2_bar;
            if (use_r2_aug) {
              T* d_F2_bar_tot = ctx.arena().alloc<T>(R_tot);
              round2_detail::r2_pad_scale_f2_kernel<T><<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_F2_bar, r, R_tot, 1.0 / r2_sqrt_beta0, d_F2_bar_tot);
              FERMINET_CUDA_LAUNCH_CHECK();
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
                  FERMINET_CUDA_LAUNCH_CHECK();
              d_c2_bp = d_c2_mapped;
            }

            if (use_packed_slab_path) {
              double* d_u2_part =
                  ctx.arena().alloc<double>(std::max<std::uint32_t>(total_slab_tiles, 1u));
              ekspring_slabs_backproj_u2_kernel<T>
                  <<<total_slab_tiles, kBlockThreads, 0, ctx.stream()>>>(
                      d_A_r, R_tot, d_slabs, host_slabs.size(), d_c2_bp, d_m_inv_sqrt, d_u2_unw,
                      d_u2_part);
                  FERMINET_CUDA_LAUNCH_CHECK();
              launch_reduce_finalize_f64(ctx, 
                  d_u2_part, total_slab_tiles, 1, d_scalars_.data());
            } else {
              double* d_u2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
              ekspring_mat_backproj_u2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_c2_bp, d_m_inv_sqrt, d_u2_unw,
                  d_u2_part);
              FERMINET_CUDA_LAUNCH_CHECK();
              launch_reduce_finalize_f64(ctx, 
                  d_u2_part, p_blk, 1, d_scalars_.data());
            }
          }
          blas::gemv<double>(ctx, blas::Transpose::kNoTrans, R_act, R_act, 1.0, d_gw_sym_.data(),
                             R_act, d_c2_f64, 0.0, d_gw_c2_f64);
          small_vec_norm_f64_kernel<double>
              <<<1, kBlockThreads, 0, ctx.stream()>>>(d_gw_c2_f64, R_act, d_scalars_.data() + 1);
              FERMINET_CUDA_LAUNCH_CHECK();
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
              FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();

            T* d_p1_try = cfg_.geodesic_compare_tangent ? ctx.arena().alloc<T>(P) : nullptr;
            T* d_lp1_try = cfg_.geodesic_compare_tangent ? ctx.arena().alloc<T>(n_guard) : nullptr;
            if (cfg_.geodesic_compare_tangent) {
              linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  d_params_inout, 1.0, d_delta1, 1.0, d_p1_try, P);
              FERMINET_CUDA_LAUNCH_CHECK();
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
              FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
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
          FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, d_z_part, nb_z, 1,
                                                                        d_scalars_.data());

      // Exact `||A_r z||_2^2` for exact hybrid-KL / FS radius matching:
      if (R_tot > 0) {
        double* d_ar_z = ctx.arena().alloc<double>(R_tot);
        if (use_packed_slab_path) {
          robust_detail::ekspring_slabs_row_dot_1vec_kernel<T, EkSlabDesc>
              <<<static_cast<unsigned int>(R_tot), kBlockThreads, 0, ctx.stream()>>>(
                  d_A_r, R_tot, d_slabs, host_slabs.size(), d_z_noise, d_ar_z);
              FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          robust_detail::ekspring_mat_row_dot_1vec_kernel<T>
              <<<static_cast<unsigned int>(R_tot), kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_z_noise, d_ar_z);
              FERMINET_CUDA_LAUNCH_CHECK();
        }
        if (ps_clip_reweighted) {
          robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
              <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_z, d_ps_q, d_ps_u, R_tot, d_ar_z);
              FERMINET_CUDA_LAUNCH_CHECK();
        }
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_z, R_tot, d_scalars_.data() + 1);
            FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        } else {
          curv_.lift_from_eigenbasis(ctx, d_u_noise_unw, d_xi_noise);
        }

        if (!delta_theta_modified) {
          scale_copy_vec_kernel<T>
              <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_raw, scale_1, d_delta_theta, P);
              FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        ekspring_commit_params_vel_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_params_inout, d_velocity_.data(), d_v_raw, scale_1, s_buf, P);
        FERMINET_CUDA_LAUNCH_CHECK();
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
  if (!initialized_) {
    init(ctx, num_params_, nullptr);
  } else if (d_kfac_diag_.size() != num_params_) {
    throw std::invalid_argument("GpuEkSpringOptimizer::warmup_curvature: num_params mismatch");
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
  if (!initialized_) {
    init(ctx, num_params_, nullptr);
  } else if (d_kfac_diag_.size() != num_params_) {
    throw std::invalid_argument("GpuEkSpringOptimizer::warmup_curvature_from_scores: num_params mismatch");
  }
  if (d_O_sub_r_x_p.cols() != num_params_) {
    throw std::invalid_argument("GpuEkSpringOptimizer::warmup_curvature_from_scores: score matrix num_params mismatch");
  }
  if (d_O_sub_r_x_p.rows() > 0) {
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
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuEkSpringOptimizer::prepare_and_generate_candidates: num_params mismatch");
    }
    init(ctx, P, d_params);
  } else if (num_params_ != P || d_velocity_.size() != P) {
    throw std::invalid_argument("GpuEkSpringOptimizer::prepare_and_generate_candidates: num_params mismatch");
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
    FERMINET_CUDA_LAUNCH_CHECK();
    const double denom_r =
        static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                   : std::max<std::size_t>(r, 1));
    const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, U_r_v);
    FERMINET_CUDA_LAUNCH_CHECK();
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
  FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();

    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_A_work, d_U_r, r * P * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    {
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitK><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          A_work_v, d_m_inv_sqrt, d_g_tilde, d_u_prev, need_uprev_m, d_dot_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitK, need_uprev_m, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
      FERMINET_CUDA_LAUNCH_CHECK();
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
          FERMINET_CUDA_LAUNCH_CHECK();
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
        ctx.synchronize();

        symmetrize_promote_upper_gram_f64_kernel<T><<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_w, d_gw_sym_.data(), d_gw_factor_.data(), r, 0.0);
        FERMINET_CUDA_LAUNCH_CHECK();
        robust_detail::launch_ps_clip_scale_gram_f64(ctx, d_gw_sym_.data(), d_ps_q, r);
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
              FERMINET_CUDA_LAUNCH_CHECK();
          launch_reduce_finalize_f64(ctx, d_part_r, nb_r, 1,
                                                                            d_utgqu);
          robust_detail::launch_ps_clip_recenter_gram_f64(ctx, d_gw_sym_.data(), nullptr, d_ps_u,
                                                          d_gqu, d_utgqu, r, 0.0);
        }

        robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_g_f64, d_ps_q, d_ps_u, r, d_ar_g_f64);
            FERMINET_CUDA_LAUNCH_CHECK();
        if (need_uprev_m) {
          robust_detail::ps_clip_apply_proj_q_vec_kernel<double>
              <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ps_q, d_ps_u, r,
                                                      d_ar_uprev_f64);
              FERMINET_CUDA_LAUNCH_CHECK();
        }
        if (m == m_ref && P > 0) {
          robust_detail::ps_clip_recompute_ekfac_ema_mat_kernel<T>
              <<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
                  ConstDeviceMatrixView<T>(d_A_work, r, P, P), d_m_inv_sqrt, d_ps_q, d_ps_wshift,
                  beta_ek, d_ekfac_diag_ema_.data(), d_ekfac_ema_backup_.data());
              FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }

    if (eval_prime_now) {
      if (!ps_clip_reweighted_m) {
        symmetrize_promote_upper_gram_f64_kernel<T><<<rr_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_G_w, d_gw_sym_.data(), d_gw_factor_.data(), r, rho_t);
        FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, d_part_p, nb_p, 1,
                                                                          d_scalars_.data());
        robust_detail::vec_pair_dots_f64_kernel<double, double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_ar_uprev_f64, d_ar_g_f64, r,
                                                    d_scalars_.data() + 1);
            FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
    gw_factor.solve_vec_f64(ctx, d_rhs1_f64, d_w1, d_info_);

    const T* d_w1_bp = d_w1;
    if (ps_clip_reweighted_m && r > 0) {
      T* d_w1_mapped = ctx.arena().alloc<T>(r);
      robust_detail::ps_clip_apply_q_proj_T_rows_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
          ConstDeviceMatrixView<T>(d_w1, 1, r, r), d_ps_q, d_ps_u,
          DeviceMatrixView<T>(d_w1_mapped, 1, r, r));
      FERMINET_CUDA_LAUNCH_CHECK();
      d_w1_bp = d_w1_mapped;
    }

    double h_sc[4]{0.0, 0.0, 0.0, 0.0};  // [u_norm_sq, w1_norm_sq, v_raw_norm_sq, bad_flag]
    {
      DeviceArenaScope bp_scope(ctx.arena());
      double* d_u_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
      ekspring_mat_backproj_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
          ConstDeviceMatrixView<T>(d_A_work, r, P, P), d_w1_bp, d_u_prev, mu_m, d_g_tilde, s_g,
          d_m_inv_sqrt, d_u_unw, d_u_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, 
          d_u_part, p_blk, 1, d_scalars_.data());
      curv_.lift_from_eigenbasis(ctx, d_u_unw, d_v_raw);

      small_vec_norm_f64_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(d_w1, r, d_scalars_.data() + 1);
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_info_.data() + 2, 0, sizeof(int), ctx.stream()));
      const unsigned int nb = calc_reduce_blocks(P);
      double* d_npart = ctx.arena().alloc<double>(3 * nb);
      ekspring_norms_and_finite_partials_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(
          d_v_raw, d_u_prev, d_velocity_.data(), false, P, d_npart, d_info_.data() + 2);
      FERMINET_CUDA_LAUNCH_CHECK();
      launch_reduce_finalize_f64(ctx, 
          d_npart, nb, 1, d_scalars_.data() + 2);
      pack_flags_to_scalars_kernel<<<1, 1, 0, ctx.stream()>>>(
          d_info_.data() + 2, d_info_.data() + 2, d_scalars_.data() + 3, d_scalars_.data() + 4);
      FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();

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
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer::upload_state: num_params mismatch");
    }
    init(ctx, P, nullptr);
  } else if (num_params_ != P || d_velocity_.size() != P) {
    throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer::upload_state: num_params mismatch");
  }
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
    ctx.synchronize();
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
    ctx.synchronize();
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
    FERMINET_CUDA_LAUNCH_CHECK();
    const T* p_list[2] = {d_p_plus, d_p_minus};
    T* lp_list[2] = {d_lp_p, d_lp_m};
    oos_multi_fn(ctx, 2, p_list, lp_list);
  } else {
    T* d_p_tmp = ctx.arena().alloc<T>(P);
    linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params, 1.0, d_dir, +step_dir, d_p_tmp, P);
    FERMINET_CUDA_LAUNCH_CHECK();
    oos_log_psi_fn(ctx, d_p_tmp, d_lp_p);
    linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_params, 1.0, d_dir, -step_dir, d_p_tmp, P);
    FERMINET_CUDA_LAUNCH_CHECK();
    oos_log_psi_fn(ctx, d_p_tmp, d_lp_m);
  }

  fd_centered_j_kernel<T><<<o_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_lp_p, d_lp_m, 1.0 / (2.0 * step_dir), oos_eval_walkers, d_j_oos);
  FERMINET_CUDA_LAUNCH_CHECK();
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
    ctx.synchronize();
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
  if (!initialized_) {
    if (num_params_ > 0 && P != num_params_) {
      throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer: num_params mismatch");
    }
    init(ctx, P, d_params_inout);
  } else if (num_params_ != P || d_velocity_.size() != P) {
    throw std::invalid_argument("GpuKSpring/GpuEkSpringOptimizer: num_params mismatch");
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
    FERMINET_CUDA_LAUNCH_CHECK();
    const double denom_r =
        static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                   : std::max<std::size_t>(r, 1));
    const T inv_sqrt_r_t = static_cast<T>(1.0 / std::sqrt(denom_r));
    const dim3 grid(p_blk, static_cast<unsigned int>(r));
    subsample_center_scale_native_kernel<T><<<grid, kBlockThreads, 0, ctx.stream()>>>(
        d_O_sub_r_x_p, d_mu, inv_sqrt_r_t, U_cur_v);
    FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (use_r2_gauge) {
        const double gauge_scale = std::sqrt(std::max(cfg_.round2.gauge_weight / alpha_t, 0.0));
        round2_detail::r2_write_gauge_row_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_mu_eig, d_m_inv_sqrt, gauge_scale, P, d_A_r + R_eff * P);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(R_tot * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(R_tot));
      round2_detail::r2_mat_2dot_partials_kernel<T, kSplitK>
          <<<wgrid, kBlockThreads, 0, ctx.stream()>>>(ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P),
                                                      d_g_tilde, d_u_prev, need_uprev, d_dot_part);
          FERMINET_CUDA_LAUNCH_CHECK();
      accumulate_row_dot_partials_f64_kernel<<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, R_tot, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      DeviceArenaScope dot_scope(ctx.arena());
      constexpr unsigned int kSplitK = 16;
      double* d_dot_part = ctx.arena().alloc<double>(r * kSplitK * 2);
      const dim3 wgrid(kSplitK, static_cast<unsigned int>(r));
      mat_whiten_inplace_2dot_partials_kernel<T, kSplitK><<<wgrid, kBlockThreads, 0, ctx.stream()>>>(
          U_cur_v, d_m_inv_sqrt, d_g_tilde, d_u_prev, need_uprev, d_dot_part);
      FERMINET_CUDA_LAUNCH_CHECK();
      accumulate_row_dot_partials_f64_kernel<<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
          d_dot_part, r, kSplitK, need_uprev, /*overwrite=*/true, d_ar_g_f64, d_ar_uprev_f64);
      FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
    gw_factor.solve_vec_f64(ctx, d_rhs, d_w, d_info_);
    ekspring_mat_backproj_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_w, d_u_prev, mu_t, d_g_tilde, s_g,
        d_m_inv_sqrt, d_u_unw, d_u_part, d_cos_part, d_up_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, 
        d_u_part, p_blk, 1, d_scalars_.data());
    small_vec_norm_f64_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(
        d_w, R_tot, d_scalars_.data() + 1);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (need_snr_cos) {
      launch_reduce_finalize_f64(ctx, 
          d_cos_part, p_blk, 1, d_scalars_.data() + 2);
      launch_reduce_finalize_f64(ctx, 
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
    FERMINET_CUDA_LAUNCH_CHECK();
    gw_factor.solve_vec_f64(ctx, d_rhs, d_w, d_info_);
    ekspring_mat_backproj_combine_uk_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_w, d_u_prev, 0.0, d_g_tilde, inv_1ma,
        d_m_inv_sqrt, d_u_unw, d_u_part);
    FERMINET_CUDA_LAUNCH_CHECK();
    curv_.lift_from_eigenbasis(ctx, d_u_unw, d_p_raw);
  } else if (P > 0) {
    T* d_u_unw = ctx.arena().alloc<T>(P);
    prog_mul_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_m_inv_sqrt, d_g_tilde, P,
                                                                      d_u_unw);
    FERMINET_CUDA_LAUNCH_CHECK();
    curv_.lift_from_eigenbasis(ctx, d_u_unw, d_p_raw);
    linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_p_raw, s_g, d_velocity_.data(), mu_t, d_v_ek, P);
    FERMINET_CUDA_LAUNCH_CHECK();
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
    FERMINET_CUDA_LAUNCH_CHECK();
    launch_reduce_finalize_f64(ctx, d_vpart, nb, 1,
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
      FERMINET_CUDA_LAUNCH_CHECK();
      const double q_adam = compute_feff_quad(d_u_adam);
      if (q_adam > 1.0e-30 && q_ek > 1.0e-30) {
        T* d_blend = ctx.arena().alloc<T>(P);
        const double w_ek = (1.0 - w_t) / std::sqrt(q_ek);
        const double w_ad = w_t / std::sqrt(q_adam);
        linear_comb_2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_v_ek, w_ek, d_u_adam, w_ad, d_blend, P);
        FERMINET_CUDA_LAUNCH_CHECK();
        q_dir = compute_feff_quad(d_blend);
        const double dir_scale = (q_dir > 1.0e-30) ? (-r_target / std::sqrt(q_dir)) : 0.0;
        scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_blend, dir_scale,
                                                                            d_delta, P);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        const double dir_scale = (q_ek > 1.0e-30) ? (-r_target / std::sqrt(q_ek)) : 0.0;
        scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_ek, dir_scale,
                                                                            d_delta, P);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      const double dir_scale = (q_ek > 1.0e-30) ? (-r_target / std::sqrt(q_ek)) : 0.0;
      scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_ek, dir_scale,
                                                                          d_delta, P);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else if (P > 0) {
    const double dir_scale = (q_ek > 1.0e-30 && r_target > 0.0) ? (-r_target / std::sqrt(q_ek)) : 0.0;
    scale_copy_vec_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(d_v_ek, dir_scale, d_delta,
                                                                        P);
    FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();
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
        FERMINET_CUDA_LAUNCH_CHECK();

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
          FERMINET_CUDA_LAUNCH_CHECK();
          const T* p4[4] = {d_p_pp, d_p_pm, d_p_mp, d_p_mm};
          T* lp4[4] = {d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm};
          hooks.sub_multi_fn(ctx, 4, p4, lp4);
        }

        fd_4pt_bilinear_kernel<T><<<r_blk, kBlockThreads, 0, ctx.stream()>>>(
            d_lp_pp, d_lp_pm, d_lp_mp, d_lp_mm, fd_scale, r, d_f2);
        FERMINET_CUDA_LAUNCH_CHECK();
        const double inv_sqrt_r =
            1.0 / std::sqrt(static_cast<double>(use_ck ? std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)
                                                       : std::max<std::size_t>(r, 1)));
        center_scale_1d_kernel<T><<<1, kBlockThreads, 0, ctx.stream()>>>(d_f2, r, inv_sqrt_r, d_F2_bar);
        FERMINET_CUDA_LAUNCH_CHECK();

        const T* d_f2_solve_rhs = d_F2_bar;
        if (use_r2_aug) {
          T* d_F2_bar_tot = ctx.arena().alloc<T>(R_tot);
          round2_detail::r2_pad_scale_f2_kernel<T><<<rtot_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_F2_bar, r, R_tot, 1.0 / r2_sqrt_beta0, d_F2_bar_tot);
          FERMINET_CUDA_LAUNCH_CHECK();
          d_f2_solve_rhs = d_F2_bar_tot;
        }
        gw_factor.solve_vec(ctx, d_f2_solve_rhs, d_c2, d_info_, d_c2_f64);

        T* d_u2_unw = ctx.arena().alloc<T>(P);
        double* d_gw_c2_f64 = ctx.arena().alloc<double>(R_tot);
        double* d_u2_part = ctx.arena().alloc<double>(std::max<unsigned int>(p_blk, 1u));
        ekspring_mat_backproj_u2_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
            ConstDeviceMatrixView<T>(d_A_r, R_tot, P, P), d_c2, d_m_inv_sqrt, d_u2_unw, d_u2_part);
        FERMINET_CUDA_LAUNCH_CHECK();
        launch_reduce_finalize_f64(ctx, 
            d_u2_part, p_blk, 1, d_scalars_.data());
        blas::gemv<double>(ctx, blas::Transpose::kNoTrans, R_tot, R_tot, 1.0, d_gw_sym_.data(),
                           R_tot, d_c2_f64, 0.0, d_gw_c2_f64);
        small_vec_norm_f64_kernel<double>
            <<<1, kBlockThreads, 0, ctx.stream()>>>(d_gw_c2_f64, R_tot, d_scalars_.data() + 1);
            FERMINET_CUDA_LAUNCH_CHECK();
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
          FERMINET_CUDA_LAUNCH_CHECK();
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
            FERMINET_CUDA_LAUNCH_CHECK();
            launch_row_dots_2vec<T>(ctx, ConstDeviceMatrixView<T>(d_A_r, r, P, P), d_z_w, nullptr,
                                    T(0), d_y_lin, nullptr);
          }

          const T* d_lp0_src = hooks.d_log_abs_sub0;
          T* d_lp0_alloc = (d_lp0_src == nullptr) ? ctx.arena().alloc<T>(r) : nullptr;
          linear_comb_3_kernel<T><<<p_blk, kBlockThreads, 0, ctx.stream()>>>(
              d_params_inout, 1.0, d_delta1, 1.0, d_delta2, 0.5, d_p_try, P);
          FERMINET_CUDA_LAUNCH_CHECK();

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
            FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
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
      FERMINET_CUDA_LAUNCH_CHECK();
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


template class GpuKSpringOptimizer<float>;
template class GpuKSpringOptimizer<double>;

template class GpuEkSpringOptimizer<float>;
template class GpuEkSpringOptimizer<double>;

}  // namespace ferminet::cuda::opt
