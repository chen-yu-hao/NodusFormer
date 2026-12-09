#pragma once

#include "net_fir_nodusformer_attn.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ferminet::cuda::fir_jas {

// =============================================================================
// 0. Analytic `simple_ee` Jastrow Primal + Parameter VJP Directly From `d_R`
//    (Zero dense `d_ee` / `d_r_ee` buffers; exact match to `ferminet/net/jastrow.hpp`)
// =============================================================================

template <typename T>
__global__ void fir_simple_ee_primal_vjp_kernel(std::size_t B_c,
                                                detail::GpuJastrowParams jp,
                                                const T* __restrict__ params,
                                                const T* __restrict__ d_R,
                                                T* __restrict__ j_val_out,
                                                T* __restrict__ dj_anti_out,
                                                T* __restrict__ dj_par_out) {
  const std::size_t b =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c) return;

  const std::size_t ne = static_cast<std::size_t>(jp.nelec);
  const std::size_t na = static_cast<std::size_t>(jp.n_alpha);
  const T* R_b = d_R + b * 3 * ne;

  auto sgn_d = [](double x) -> double { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); };
  const double raw_anti = static_cast<double>(params[jp.off_ee_anti]);
  const double raw_par = static_cast<double>(params[jp.off_ee_par]);
  const double a_anti = fabs(raw_anti);
  const double a_par = fabs(raw_par);
  const double sgn_anti = sgn_d(raw_anti);
  const double sgn_par = sgn_d(raw_par);
  constexpr double kCuspPar3D = 0.25;
  constexpr double kCuspAnti3D = 0.50;
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;
  const bool need_vjp = (dj_anti_out != nullptr) || (dj_par_out != nullptr);

  double j_loc = 0.0, dja_loc = 0.0, djp_loc = 0.0;
  const std::size_t n_upairs = (ne * (ne - 1)) >> 1;
  for (std::size_t up = static_cast<std::size_t>(lane); up < n_upairs; up += 32) {
    // Unpack upper-triangular index `up` -> `(i < j)` in O(1):
    const double disc = static_cast<double>(2 * ne - 1);
    std::size_t i = static_cast<std::size_t>(
        floor(0.5 * (disc - sqrt(fmax(0.0, disc * disc - 8.0 * static_cast<double>(up))))));
    while ((i + 1) * (2 * ne - i - 2) / 2 <= up) ++i;
    while (i * (2 * ne - i - 1) / 2 > up) --i;
    const std::size_t j = (i + 1) + (up - i * (2 * ne - i - 1) / 2);

    const T* ri = R_b + i * 3;
    const T* rj = R_b + j * 3;
    const double vx = static_cast<double>(rj[0]) - static_cast<double>(ri[0]);
    const double vy = static_cast<double>(rj[1]) - static_cast<double>(ri[1]);
    const double vz = static_cast<double>(rj[2]) - static_cast<double>(ri[2]);
    const double r = sqrt(vx * vx + vy * vy + vz * vz);
    const bool same_sp = ((i < na) == (j < na));
    if (same_sp) {
      const double inv = 1.0 / (a_par + r);
      j_loc += num_par * inv;
      if (need_vjp) djp_loc += -kCuspPar3D * sgn_par * a_par * (a_par + 2.0 * r) * inv * inv;
    } else {
      const double inv = 1.0 / (a_anti + r);
      j_loc += num_anti * inv;
      if (need_vjp) dja_loc += -kCuspAnti3D * sgn_anti * a_anti * (a_anti + 2.0 * r) * inv * inv;
    }
  }

  j_loc = fir_math::warp_sum<double>(j_loc);
  if (need_vjp) {
    dja_loc = fir_math::warp_sum<double>(dja_loc);
    djp_loc = fir_math::warp_sum<double>(djp_loc);
  }
  if (lane == 0) {
    if (j_val_out != nullptr) j_val_out[b] = static_cast<T>(j_loc);
    if (dj_anti_out != nullptr) dj_anti_out[b] = static_cast<T>(dja_loc);
    if (dj_par_out != nullptr) dj_par_out[b] = static_cast<T>(djp_loc);
  }
}

template <typename T>
inline void launch_fir_simple_ee_primal_and_vjp(CudaContext& ctx,
                                                DeviceArena& arena,
                                                std::size_t B_c,
                                                std::size_t B_total,
                                                const detail::GpuJastrowParams& jp,
                                                const T* d_params,
                                                const T* d_R_c,
                                                T* d_j_val_out,
                                                bool do_vjp,
                                                const T* d_walker_weights,
                                                T* d_grad_params_acc,
                                                DeviceMatrixView<T> spring_dO,
                                                DeviceKfacStats<T>* kfac_stats) {
  if (B_c == 0) return;
  if (!jp.enabled || jp.nelec < 2) {
    if (d_j_val_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_j_val_out, 0, B_c * sizeof(T), ctx.stream()));
    }
    return;
  }
  DeviceArenaScope scope(arena);
  T* d_dj_anti = do_vjp ? arena.alloc<T>(B_c) : nullptr;
  T* d_dj_par = do_vjp ? arena.alloc<T>(B_c) : nullptr;
  fir_simple_ee_primal_vjp_kernel<T>
      <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, jp, d_params, d_R_c, d_j_val_out, d_dj_anti, d_dj_par);
  if (!do_vjp) return;
  const std::size_t b_tot = (B_total > 0) ? B_total : B_c;
  detail::commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_anti, jp.off_ee_anti, 1,
                                           d_walker_weights, d_grad_params_acc, spring_dO,
                                           kfac_stats, jp.blk_ee_anti);
  detail::commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_par, jp.off_ee_par, 1,
                                           d_walker_weights, d_grad_params_acc, spring_dO,
                                           kfac_stats, jp.blk_ee_par);
}

// =============================================================================
// 1. Combined p=4 C^2 Cutoff * Rational Damping Helper (Spec §5.2)
// =============================================================================

template <typename T>
__device__ __forceinline__ bool eval_combined_damping_u(T u_sq,
                                                        T c_J,
                                                        T s_J,
                                                        T alpha_J,
                                                        double& d0,
                                                        double& d1,
                                                        double& d2) {
  T g_t = T(0), g1_t = T(0), g2_t = T(0);
  if (!fir_math::eval_p4_cutoff_u<T>(u_sq, c_J, g_t, g1_t, g2_t)) {
    d0 = 0.0;
    d1 = 0.0;
    d2 = 0.0;
    return false;
  }
  const double u = static_cast<double>(u_sq);
  const double s = static_cast<double>(s_J);
  const double a = static_cast<double>(alpha_J);
  const double g = static_cast<double>(g_t);
  const double g1 = static_cast<double>(g1_t);
  const double g2 = static_cast<double>(g2_t);
  const double q = 1.0 / (1.0 + a * u);
  const double r0 = s * q;
  const double r1 = -s * a * q * q;
  const double r2 = 2.0 * s * a * a * q * q * q;
  d0 = r0 * g;
  d1 = r1 * g + r0 * g1;
  d2 = r2 * g + 2.0 * r1 * g1 + r0 * g2;
  return true;
}

template <typename T>
__device__ __forceinline__ T silu_val_dev(T x) {
  const double xd = static_cast<double>(x);
  double sig = 0.0;
  if (xd >= 0.0) {
    sig = 1.0 / (1.0 + exp(-xd));
  } else {
    const double ex = exp(xd);
    sig = ex / (1.0 + ex);
  }
  return static_cast<T>(xd * sig);
}

// =============================================================================
// 2. Cutoff-Sparse Bounded Neural Pair Jastrow (Fixed-Cap & Exact-CSR)
// =============================================================================

template <typename T>
__global__ void build_nj_pctx_fixed_cap_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t jas_upair_cap,
                                               std::size_t d_u,
                                               const int* __restrict__ jas_edge_cnt,
                                               const std::uint32_t* __restrict__ jas_upair_ab,
                                               const T* __restrict__ pair_f_u,
                                               const T* __restrict__ nj_u,
                                               T* __restrict__ pctx_out) {
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * jas_upair_cap * pair_in) return;

  const std::size_t col = idx % pair_in;
  const std::size_t up = idx / pair_in;
  const std::size_t b = up / jas_upair_cap;
  const int u_loc = static_cast<int>(up % jas_upair_cap);
  if (u_loc >= jas_edge_cnt[b]) {
    pctx_out[idx] = T(0);
    return;
  }

  if (col < fir_math::kPairFeatDim) {
    pctx_out[idx] = pair_f_u[up * fir_math::kPairFeatDim + col];
    return;
  }
  const std::uint32_t ab = jas_upair_ab[up];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const std::size_t rem = col - fir_math::kPairFeatDim;
  if (rem < d_u) {
    const T ui = nj_u[(b * ne + i) * d_u + rem];
    const T uj = nj_u[(b * ne + j) * d_u + rem];
    pctx_out[idx] = static_cast<T>(0.5) * (ui + uj);
  } else {
    const std::size_t c = rem - d_u;
    const T diff = nj_u[(b * ne + i) * d_u + c] - nj_u[(b * ne + j) * d_u + c];
    pctx_out[idx] = static_cast<T>(0.5) * diff * diff;
  }
}

template <typename T>
__global__ void build_nj_pctx_csr_kernel(std::size_t E_jas_u_total,
                                         std::size_t ne,
                                         std::size_t d_u,
                                         const int* __restrict__ jas_upair_w,
                                         const std::uint32_t* __restrict__ jas_upair_ab,
                                         const T* __restrict__ pair_f_u,
                                         const T* __restrict__ nj_u,
                                         T* __restrict__ pctx_out) {
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_jas_u_total * pair_in) return;

  const std::size_t col = idx % pair_in;
  const std::size_t u = idx / pair_in;
  if (col < fir_math::kPairFeatDim) {
    pctx_out[idx] = pair_f_u[u * fir_math::kPairFeatDim + col];
    return;
  }
  const std::size_t b = static_cast<std::size_t>(jas_upair_w[u]);
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const std::size_t rem = col - fir_math::kPairFeatDim;
  if (rem < d_u) {
    const T ui = nj_u[(b * ne + i) * d_u + rem];
    const T uj = nj_u[(b * ne + j) * d_u + rem];
    pctx_out[idx] = static_cast<T>(0.5) * (ui + uj);
  } else {
    const std::size_t c = rem - d_u;
    const T diff = nj_u[(b * ne + i) * d_u + c] - nj_u[(b * ne + j) * d_u + c];
    pctx_out[idx] = static_cast<T>(0.5) * diff * diff;
  }
}

template <typename T>
__global__ void tanh_add_bias_kernel(std::size_t rows,
                                     std::size_t cols,
                                     const T* __restrict__ bias,
                                     T* __restrict__ mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  mat[idx] = fir_math::tanh_t(mat[idx] + bias[idx % cols]);
}

template <typename T>
__global__ void nj_damped_tanh_sum_fixed_cap_kernel(std::size_t B_c,
                                                    std::size_t ne,
                                                    std::size_t jas_upair_cap,
                                                    T c_J,
                                                    T s_J,
                                                    T alpha_J,
                                                    const T* __restrict__ d_R,
                                                    const int* __restrict__ jas_edge_cnt,
                                                    const std::uint32_t* __restrict__ jas_upair_ab,
                                                    const T* __restrict__ z_u,
                                                    T* __restrict__ j_neural_out,
                                                    T* __restrict__ dz_u_out,
                                                    T* __restrict__ d_u_damp_out) {
  const std::size_t b =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c) return;

  const int cnt = jas_edge_cnt[b];
  const std::size_t base = b * jas_upair_cap;

  double sum_j = 0.0;
  for (int u_loc = lane; u_loc < static_cast<int>(jas_upair_cap); u_loc += 32) {
    const std::size_t up = base + static_cast<std::size_t>(u_loc);
    if (u_loc >= cnt) {
      if (dz_u_out != nullptr) dz_u_out[up] = T(0);
      if (d_u_damp_out != nullptr) d_u_damp_out[up] = T(0);
      continue;
    }
    const std::uint32_t ab = jas_upair_ab[up];
    const std::size_t i = static_cast<std::size_t>(ab >> 16);
    const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
    const T* ri = d_R + (b * ne + i) * 3;
    const T* rj = d_R + (b * ne + j) * 3;
    const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;

    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    eval_combined_damping_u<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2);
    const double th = tanh(static_cast<double>(z_u[up]));
    sum_j += d0 * th;
    if (dz_u_out != nullptr) dz_u_out[up] = static_cast<T>(d0 * (1.0 - th * th));
    if (d_u_damp_out != nullptr) d_u_damp_out[up] = static_cast<T>(d1 * th);
  }
  sum_j = fir_math::warp_sum<double>(sum_j);
  if (lane == 0 && j_neural_out != nullptr) {
    j_neural_out[b] = static_cast<T>(sum_j);
  }
}

template <typename T>
__global__ void nj_damped_tanh_sum_csr_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              T c_J,
                                              T s_J,
                                              T alpha_J,
                                              const T* __restrict__ d_R,
                                              const std::size_t* __restrict__ jas_u_row_ptr,
                                              const std::uint32_t* __restrict__ jas_upair_ab,
                                              const T* __restrict__ z_u,
                                              const T* __restrict__ slater_weights,
                                              T* __restrict__ j_neural_out,
                                              T* __restrict__ dz_u_out,
                                              T* __restrict__ d_u_damp_out) {
  const std::size_t b =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c) return;

  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];
  const double wb = (slater_weights != nullptr) ? static_cast<double>(slater_weights[b]) : 1.0;

  double sum_j = 0.0;
  for (std::size_t u = u0 + static_cast<std::size_t>(lane); u < u1; u += 32) {
    const std::uint32_t ab = jas_upair_ab[u];
    const std::size_t i = static_cast<std::size_t>(ab >> 16);
    const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
    const T* ri = d_R + (b * ne + i) * 3;
    const T* rj = d_R + (b * ne + j) * 3;
    const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;

    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    eval_combined_damping_u<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2);
    const double th = tanh(static_cast<double>(z_u[u]));
    sum_j += d0 * th;
    if (dz_u_out != nullptr) dz_u_out[u] = static_cast<T>(wb * d0 * (1.0 - th * th));
    if (d_u_damp_out != nullptr) d_u_damp_out[u] = static_cast<T>(wb * d1 * th);
  }
  sum_j = fir_math::warp_sum<double>(sum_j);
  if (lane == 0 && j_neural_out != nullptr) {
    j_neural_out[b] = static_cast<T>(sum_j);
  }
}

template <typename T>
__global__ void nj_dz_to_dh_kernel(std::size_t M_u,
                                   std::size_t d_h,
                                   const T* __restrict__ dz_u,
                                   const T* __restrict__ W2,
                                   const T* __restrict__ h_u,
                                   T* __restrict__ dh_u_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M_u * d_h) return;
  const std::size_t c = idx % d_h;
  const std::size_t u = idx / d_h;
  const T h = h_u[idx];
  dh_u_out[idx] = dz_u[u] * W2[c] * (T(1) - h * h);
}

/// Fixed-Cap Neural Pair Jastrow `val_grad` scatter: scatters `dpctx_u` into `du` AND adds
/// spatial `u_sq` gradient (damping + RBF) directly into `grad_r_acc` (handling `d_metric`)!
template <typename T>
__global__ void nj_scatter_val_grad_fixed_cap_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t jas_upair_cap,
    std::size_t d_u,
    const int* __restrict__ jas_edge_cnt,
    const std::uint32_t* __restrict__ jas_upair_ab,
    const T* __restrict__ d_R,
    const T* __restrict__ d_spins,
    const T* __restrict__ d_metric,
    const T* __restrict__ pair_d1_u,
    const T* __restrict__ d_u_damp,
    const T* __restrict__ nj_u,
    const T* __restrict__ dpctx_u,
    T* __restrict__ du_acc,
    T* __restrict__ grad_r_acc) {
  const std::size_t up = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (up >= B_c * jas_upair_cap) return;
  const std::size_t b = up / jas_upair_cap;
  const int u_loc = static_cast<int>(up % jas_upair_cap);
  if (u_loc >= jas_edge_cnt[b]) return;

  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::uint32_t ab = jas_upair_ab[up];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const std::size_t bi = b * ne + i;
  const std::size_t bj = b * ne + j;

  const T* dp = dpctx_u + up * pair_in;
  double du_sc = static_cast<double>(d_u_damp[up]);
  const std::size_t sp_off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
  const T* d1 = pair_d1_u + up * fir_math::kNumRbfPerSpin;
  for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
    du_sc += static_cast<double>(dp[sp_off + k]) * static_cast<double>(d1[k]);
  }

  T u_sq = T(0), du_i[3], du_j[3], dummy_sq = T(0), dummy_lap = T(0);
  fir_math::eval_pair_u_derivs<T>(b, i, j, ne, d_R, d_metric, u_sq, du_i, du_j, dummy_sq,
                                  dummy_lap);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    fir_math::atomic_add_t<T>(&grad_r_acc[bi * 3 + c], static_cast<T>(du_sc * static_cast<double>(du_i[c])));
    fir_math::atomic_add_t<T>(&grad_r_acc[bj * 3 + c], static_cast<T>(du_sc * static_cast<double>(du_j[c])));
  }

  const T* dp_sum = dp + fir_math::kPairFeatDim;
  const T* dp_diff = dp + fir_math::kPairFeatDim + d_u;
  const T* ui = nj_u + bi * d_u;
  const T* uj = nj_u + bj * d_u;
  for (std::size_t c = 0; c < d_u; ++c) {
    const T half_s = static_cast<T>(0.5) * dp_sum[c];
    const T term_d = dp_diff[c] * (ui[c] - uj[c]);
    fir_math::atomic_add_t<T>(&du_acc[bi * d_u + c], half_s + term_d);
    fir_math::atomic_add_t<T>(&du_acc[bj * d_u + c], half_s - term_d);
  }
}

/// Zero-atomic CSR gather `dpctx_u -> du` (works identically for `i < j` and `i > j`!).
template <typename T>
__global__ void nj_gather_dpctx_to_du_csr_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t d_u,
                                                 const std::size_t* __restrict__ jas_row_ptr,
                                                 const int* __restrict__ jas_col_idx,
                                                 const std::size_t* __restrict__ jas_edge_to_upair,
                                                 const T* __restrict__ nj_u,
                                                 const T* __restrict__ dpctx_u,
                                                 T* __restrict__ du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u) return;
  const std::size_t c = idx % d_u;
  const std::size_t bi = idx / d_u;
  const std::size_t b = bi / ne;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const T ui = nj_u[idx];

  const std::size_t p0 = jas_row_ptr[bi];
  const std::size_t p1 = jas_row_ptr[bi + 1];
  double acc = 0.0;
  for (std::size_t p = p0; p < p1; ++p) {
    const std::size_t j = static_cast<std::size_t>(jas_col_idx[p]);
    const std::size_t u = jas_edge_to_upair[p];
    const T* dp = dpctx_u + u * pair_in;
    const T uj = nj_u[(b * ne + j) * d_u + c];
    acc += 0.5 * static_cast<double>(dp[fir_math::kPairFeatDim + c]) +
           static_cast<double>(dp[fir_math::kPairFeatDim + d_u + c]) *
               (static_cast<double>(ui) - static_cast<double>(uj));
  }
  du_out[idx] = static_cast<T>(acc);
}

/// Fixed-Cap Neural Pair Jastrow primal (and optional `val_grad` reverse pass into `dg_cur` & `grad_r`)!
template <typename T>
inline void launch_fir_nj_fixed_cap(CudaContext& ctx,
                                    DeviceArena& arena,
                                    const fir_nbr::FixedCapGraphs& g,
                                    const net::FirNodusFormerConfig& cfg,
                                    const net::FirNodusFormerWavefunction::Layout& lay,
                                    const T* P,
                                    const T* d_R,
                                    const T* d_spins,
                                    const T* d_metric,
                                    const T* pair_f_jas_u,
                                    const T* pair_d1_jas_u,
                                    ConstDeviceMatrixView<T> g_cur,
                                    T* j_neural_out,
                                    bool do_val_grad,
                                    DeviceMatrixView<T> dg_cur_inout,
                                    T* grad_r_acc) {
  if (!lay.nj.enabled || g.B_c == 0) return;
  if (g.ne < 2 || g.jas_upair_cap == 0) {
    if (j_neural_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
    }
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t M_cap = g.B_c * g.jas_upair_cap;

  DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), nj_u);

  DeviceMatrixView<T> pctx_u = make_device_arena_matrix<T>(arena, M_cap, pair_in);
  build_nj_pctx_fixed_cap_kernel<T>
      <<<static_cast<unsigned int>((M_cap * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, g.jas_upair_cap, d_u, g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u,
          nj_u.data(), pctx_u.data());

  DeviceMatrixView<T> h_u = make_device_arena_matrix<T>(arena, M_cap, d_h);
  blas::gemm<T>(ctx, pctx_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_u);
  tanh_add_bias_kernel<T>
      <<<static_cast<unsigned int>((M_cap * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
          M_cap, d_h, P + lay.nj.b1.off, h_u.data());

  DeviceMatrixView<T> z_u = make_device_arena_matrix<T>(arena, M_cap, 1);
  blas::gemm<T>(ctx, h_u, ConstDeviceMatrixView<T>(P + lay.nj.w2.off_w, d_h, 1), z_u);

  T* dz_u = do_val_grad ? arena.alloc<T>(M_cap) : nullptr;
  T* d_u_damp = do_val_grad ? arena.alloc<T>(M_cap) : nullptr;
  const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
  const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
  const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));

  nj_damped_tanh_sum_fixed_cap_kernel<T>
      <<<static_cast<unsigned int>((g.B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          g.B_c, g.ne, g.jas_upair_cap, c_J, s_J, alpha_J, d_R, g.jas_edge_cnt, g.jas_upair_ab,
          z_u.data(), j_neural_out, dz_u, d_u_damp);

  if (!do_val_grad) return;

  DeviceMatrixView<T> dh_u = make_device_arena_matrix<T>(arena, M_cap, d_h);
  nj_dz_to_dh_kernel<T>
      <<<static_cast<unsigned int>((M_cap * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
          M_cap, d_h, dz_u, P + lay.nj.w2.off_w, h_u.data(), dh_u.data());

  DeviceMatrixView<T> dpctx_u = make_device_arena_matrix<T>(arena, M_cap, pair_in);
  blas::gemm<T>(ctx, dh_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), dpctx_u,
                T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

  DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(du.data(), 0, du.size() * sizeof(T), ctx.stream()));
  nj_scatter_val_grad_fixed_cap_kernel<T>
      <<<static_cast<unsigned int>((M_cap + 255) / 256), 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, g.jas_upair_cap, d_u, g.jas_edge_cnt, g.jas_upair_ab, d_R, d_spins,
          d_metric, pair_d1_jas_u, d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);

  blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), dg_cur_inout,
                T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
}

template <typename T>
__global__ void nj_u_scalar_csr_kernel(std::size_t E_jas_u_total,
                                       std::size_t pair_in,
                                       const std::uint32_t* __restrict__ jas_upair_ab,
                                       const T* __restrict__ d_spins,
                                       const T* __restrict__ dpctx_u,
                                       const T* __restrict__ pair_d1_jas_u,
                                       const T* __restrict__ d_u_damp,
                                       T* __restrict__ d_u_sc_out) {
  const std::size_t u = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u >= E_jas_u_total) return;
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const std::size_t sp_off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
  const T* dp = dpctx_u + u * pair_in + sp_off;
  const T* d1 = pair_d1_jas_u + u * fir_math::kNumRbfPerSpin;
  double acc = static_cast<double>(d_u_damp[u]);
  for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
    acc += static_cast<double>(dp[k]) * static_cast<double>(d1[k]);
  }
  d_u_sc_out[u] = static_cast<T>(acc);
}

/// Complete Exact-CSR Neural Pair Jastrow primal + `val_grad` (uses `nj_u_scalar_csr_kernel`!).
template <typename T>
inline void launch_fir_nj_csr(CudaContext& ctx,
                              DeviceArena& arena,
                              const fir_nbr::ExactCsrGraphs& g,
                              const net::FirNodusFormerConfig& cfg,
                              const net::FirNodusFormerWavefunction::Layout& lay,
                              const T* P,
                              const T* d_R,
                              const T* d_spins,
                              const T* d_metric,
                              const T* pair_f_jas_u,
                              const T* pair_d1_jas_u,
                              ConstDeviceMatrixView<T> g_cur,
                              T* j_neural_out,
                              bool do_val_grad,
                              DeviceMatrixView<T> dg_cur_inout,
                              T* grad_r_acc) {
  if (!lay.nj.enabled || g.B_c == 0) return;
  if (g.E_jas_u_total == 0) {
    if (j_neural_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
    }
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t E_u = g.E_jas_u_total;
  const std::size_t E_alloc = g.E_jas_u_alloc;

  DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), nj_u);

  T* pctx_buf = arena.alloc<T>(E_alloc * pair_in);
  DeviceMatrixView<T> pctx_u(pctx_buf, E_u, pair_in);
  build_nj_pctx_csr_kernel<T>
      <<<static_cast<unsigned int>((E_u * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
          E_u, g.ne, d_u, g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u, nj_u.data(), pctx_u.data());

  T* h_buf = arena.alloc<T>(E_alloc * d_h);
  DeviceMatrixView<T> h_u(h_buf, E_u, d_h);
  blas::gemm<T>(ctx, pctx_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_u);
  tanh_add_bias_kernel<T>
      <<<static_cast<unsigned int>((E_u * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
          E_u, d_h, P + lay.nj.b1.off, h_u.data());

  T* z_buf = arena.alloc<T>(E_alloc);
  DeviceMatrixView<T> z_u(z_buf, E_u, 1);
  blas::gemm<T>(ctx, h_u, ConstDeviceMatrixView<T>(P + lay.nj.w2.off_w, d_h, 1), z_u);

  T* dz_u = do_val_grad ? arena.alloc<T>(E_alloc) : nullptr;
  T* d_u_damp = do_val_grad ? arena.alloc<T>(E_alloc) : nullptr;
  const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
  const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
  const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));

  nj_damped_tanh_sum_csr_kernel<T>
      <<<static_cast<unsigned int>((g.B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          g.B_c, g.ne, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, z_u.data(),
          nullptr, j_neural_out, dz_u, d_u_damp);

  if (!do_val_grad) return;

  T* dh_buf = arena.alloc<T>(E_alloc * d_h);
  DeviceMatrixView<T> dh_u(dh_buf, E_u, d_h);
  nj_dz_to_dh_kernel<T>
      <<<static_cast<unsigned int>((E_u * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
          E_u, d_h, dz_u, P + lay.nj.w2.off_w, h_u.data(), dh_u.data());

  T* dpctx_buf = arena.alloc<T>(E_alloc * pair_in);
  DeviceMatrixView<T> dpctx_u(dpctx_buf, E_u, pair_in);
  blas::gemm<T>(ctx, dh_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), dpctx_u,
                T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

  T* d_u_sc = arena.alloc<T>(E_alloc);
  nj_u_scalar_csr_kernel<T><<<static_cast<unsigned int>((E_u + 255) / 256), 256, 0, ctx.stream()>>>(
      E_u, pair_in, g.jas_upair_ab, d_spins, dpctx_u.data(), pair_d1_jas_u, d_u_damp, d_u_sc);
  fir_attn::accum_pair_coord_grad_csr_kernel<T>
      <<<static_cast<unsigned int>((g.B_c * g.ne + 255) / 256), 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, d_R, d_metric, d_u_sc,
          grad_r_acc);

  DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  nj_gather_dpctx_to_du_csr_kernel<T>
      <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, d_u, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, nj_u.data(),
          dpctx_u.data(), du.data());
  blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), dg_cur_inout,
                T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
}

// -----------------------------------------------------------------------------
// 2b. Exact-CSR 8-Plane Neural Pair Jastrow Forward-Laplacian Jet (Spec §5.2)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void build_nj_pctx_8p_csr_kernel(std::size_t E_jas_u_total,
                                            std::size_t ne,
                                            std::size_t d_u,
                                            const int* __restrict__ jas_upair_w,
                                            const std::uint32_t* __restrict__ jas_upair_ab,
                                            const T* __restrict__ rbf_8p_u,
                                            ConstDeviceJetView<T> u_5p,
                                            T* __restrict__ pctx_8p_out) {
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_jas_u_total * pair_in) return;

  const std::size_t col = idx % pair_in;
  const std::size_t u = idx / pair_in;
  T* dst = pctx_8p_out + u * (8 * pair_in);

  if (col < fir_math::kPairFeatDim) {
    const T* src = rbf_8p_u + u * (8 * fir_math::kPairFeatDim);
#pragma unroll
    for (int pl = 0; pl < 8; ++pl) {
      dst[static_cast<std::size_t>(pl) * pair_in + col] =
          src[static_cast<std::size_t>(pl) * fir_math::kPairFeatDim + col];
    }
    return;
  }

  const std::size_t b = static_cast<std::size_t>(jas_upair_w[u]);
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const std::size_t rem = col - fir_math::kPairFeatDim;
  const std::size_t c = (rem < d_u) ? rem : (rem - d_u);
  const std::size_t oi = i * d_u + c;
  const std::size_t oj = j * d_u + c;

  const T ui_v = u_5p.val_ptr(b)[oi];
  const T ui_g0 = u_5p.grad_ptr(b, 0)[oi];
  const T ui_g1 = u_5p.grad_ptr(b, 1)[oi];
  const T ui_g2 = u_5p.grad_ptr(b, 2)[oi];
  const T ui_l = u_5p.lap_ptr(b)[oi];

  const T uj_v = u_5p.val_ptr(b)[oj];
  const T uj_g0 = u_5p.grad_ptr(b, 0)[oj];
  const T uj_g1 = u_5p.grad_ptr(b, 1)[oj];
  const T uj_g2 = u_5p.grad_ptr(b, 2)[oj];
  const T uj_l = u_5p.lap_ptr(b)[oj];

  if (rem < d_u) {
    dst[0 * pair_in + col] = static_cast<T>(0.5) * (ui_v + uj_v);
    dst[1 * pair_in + col] = static_cast<T>(0.5) * ui_g0;
    dst[2 * pair_in + col] = static_cast<T>(0.5) * ui_g1;
    dst[3 * pair_in + col] = static_cast<T>(0.5) * ui_g2;
    dst[4 * pair_in + col] = static_cast<T>(0.5) * uj_g0;
    dst[5 * pair_in + col] = static_cast<T>(0.5) * uj_g1;
    dst[6 * pair_in + col] = static_cast<T>(0.5) * uj_g2;
    dst[7 * pair_in + col] = static_cast<T>(0.5) * (ui_l + uj_l);
  } else {
    const T d = ui_v - uj_v;
    dst[0 * pair_in + col] = static_cast<T>(0.5) * d * d;
    dst[1 * pair_in + col] = d * ui_g0;
    dst[2 * pair_in + col] = d * ui_g1;
    dst[3 * pair_in + col] = d * ui_g2;
    dst[4 * pair_in + col] = -d * uj_g0;
    dst[5 * pair_in + col] = -d * uj_g1;
    dst[6 * pair_in + col] = -d * uj_g2;
    dst[7 * pair_in + col] = d * (ui_l - uj_l) +
                             (ui_g0 * ui_g0 + ui_g1 * ui_g1 + ui_g2 * ui_g2 +
                              uj_g0 * uj_g0 + uj_g1 * uj_g1 + uj_g2 * uj_g2);
  }
}

template <typename T>
__global__ void nj_8p_tanh_w2_damped_accum_kernel(std::size_t E_jas_u_total,
                                                  std::size_t ne,
                                                  std::size_t d_h,
                                                  T c_J,
                                                  T s_J,
                                                  T alpha_J,
                                                  const T* __restrict__ d_R,
                                                  const T* __restrict__ d_metric,
                                                  const int* __restrict__ jas_upair_w,
                                                  const std::uint32_t* __restrict__ jas_upair_ab,
                                                  const T* __restrict__ pre_h_8p,
                                                  const T* __restrict__ b1,
                                                  const T* __restrict__ w2,
                                                  T* __restrict__ d_log_abs_inout,
                                                  T* __restrict__ d_grad_inout,
                                                  T* __restrict__ d_lap_inout) {
  const std::size_t u =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (u >= E_jas_u_total) return;

  const T* pu = pre_h_8p + u * (8 * d_h);
  double zv = 0.0, zgi0 = 0.0, zgi1 = 0.0, zgi2 = 0.0;
  double zgj0 = 0.0, zgj1 = 0.0, zgj2 = 0.0, zl = 0.0;

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_h; c += 32) {
    const double x0 = static_cast<double>(pu[0 * d_h + c]) + static_cast<double>(b1[c]);
    const double gi0 = static_cast<double>(pu[1 * d_h + c]);
    const double gi1 = static_cast<double>(pu[2 * d_h + c]);
    const double gi2 = static_cast<double>(pu[3 * d_h + c]);
    const double gj0 = static_cast<double>(pu[4 * d_h + c]);
    const double gj1 = static_cast<double>(pu[5 * d_h + c]);
    const double gj2 = static_cast<double>(pu[6 * d_h + c]);
    const double xl = static_cast<double>(pu[7 * d_h + c]);

    const double th = tanh(x0);
    const double s2 = 1.0 - th * th;
    const double tpp = -2.0 * th * s2;
    const double gn2 = gi0 * gi0 + gi1 * gi1 + gi2 * gi2 + gj0 * gj0 + gj1 * gj1 + gj2 * gj2;
    const double wc = static_cast<double>(w2[c]);

    zv += wc * th;
    zgi0 += wc * (s2 * gi0);
    zgi1 += wc * (s2 * gi1);
    zgi2 += wc * (s2 * gi2);
    zgj0 += wc * (s2 * gj0);
    zgj1 += wc * (s2 * gj1);
    zgj2 += wc * (s2 * gj2);
    zl += wc * (s2 * xl + tpp * gn2);
  }

  zv = fir_math::warp_sum<double>(zv);
  zgi0 = fir_math::warp_sum<double>(zgi0);
  zgi1 = fir_math::warp_sum<double>(zgi1);
  zgi2 = fir_math::warp_sum<double>(zgi2);
  zgj0 = fir_math::warp_sum<double>(zgj0);
  zgj1 = fir_math::warp_sum<double>(zgj1);
  zgj2 = fir_math::warp_sum<double>(zgj2);
  zl = fir_math::warp_sum<double>(zl);

  if (lane != 0) return;

  const std::size_t b = static_cast<std::size_t>(jas_upair_w[u]);
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

  T u_sq = T(0), du_i[3], du_j[3], du_sq = T(0), du_lap = T(0);
  fir_math::eval_pair_u_derivs<T>(b, i, j, ne, d_R, d_metric, u_sq, du_i, du_j, du_sq, du_lap);

  double d0 = 0.0, d1 = 0.0, d2 = 0.0;
  if (!eval_combined_damping_u<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2)) return;

  const double dgi0 = d1 * static_cast<double>(du_i[0]);
  const double dgi1 = d1 * static_cast<double>(du_i[1]);
  const double dgi2 = d1 * static_cast<double>(du_i[2]);
  const double dgj0 = d1 * static_cast<double>(du_j[0]);
  const double dgj1 = d1 * static_cast<double>(du_j[1]);
  const double dgj2 = d1 * static_cast<double>(du_j[2]);
  const double dl = d1 * static_cast<double>(du_lap) + d2 * static_cast<double>(du_sq);

  const double tz = tanh(zv);
  const double ts2 = 1.0 - tz * tz;
  const double ttpp = -2.0 * tz * ts2;
  const double z_gn2 =
      zgi0 * zgi0 + zgi1 * zgi1 + zgi2 * zgi2 + zgj0 * zgj0 + zgj1 * zgj1 + zgj2 * zgj2;
  const double tgi0 = ts2 * zgi0, tgi1 = ts2 * zgi1, tgi2 = ts2 * zgi2;
  const double tgj0 = ts2 * zgj0, tgj1 = ts2 * zgj1, tgj2 = ts2 * zgj2;
  const double tl = ts2 * zl + ttpp * z_gn2;

  const double yv = d0 * tz;
  const double ygi0 = dgi0 * tz + d0 * tgi0;
  const double ygi1 = dgi1 * tz + d0 * tgi1;
  const double ygi2 = dgi2 * tz + d0 * tgi2;
  const double ygj0 = dgj0 * tz + d0 * tgj0;
  const double ygj1 = dgj1 * tz + d0 * tgj1;
  const double ygj2 = dgj2 * tz + d0 * tgj2;
  const double yl = dl * tz + d0 * tl +
                    2.0 * (dgi0 * tgi0 + dgi1 * tgi1 + dgi2 * tgi2 +
                           dgj0 * tgj0 + dgj1 * tgj1 + dgj2 * tgj2);

  if (d_log_abs_inout != nullptr) fir_math::atomic_add_t<T>(&d_log_abs_inout[b], static_cast<T>(yv));
  if (d_grad_inout != nullptr) {
    const std::size_t D = 3 * ne;
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * i + 0], static_cast<T>(ygi0));
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * i + 1], static_cast<T>(ygi1));
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * i + 2], static_cast<T>(ygi2));
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * j + 0], static_cast<T>(ygj0));
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * j + 1], static_cast<T>(ygj1));
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * j + 2], static_cast<T>(ygj2));
  }
  if (d_lap_inout != nullptr) fir_math::atomic_add_t<T>(&d_lap_inout[b], static_cast<T>(yl));
}

template <typename T>
inline void launch_fir_nj_jet_accum_csr(CudaContext& ctx,
                                        DeviceArena& arena,
                                        const fir_nbr::ExactCsrGraphs& g,
                                        const net::FirNodusFormerConfig& cfg,
                                        const net::FirNodusFormerWavefunction::Layout& lay,
                                        const T* P,
                                        const T* d_R,
                                        const T* d_spins,
                                        const T* d_metric,
                                        const T* ee_pair_rbf_8p_u,
                                        ConstDeviceJetView<T> g_cur_5p,
                                        T* d_log_abs_inout,
                                        T* d_grad_inout,
                                        T* d_lap_inout) {
  if (!lay.nj.enabled || g.B_c == 0 || g.E_jas_u_total == 0) return;

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t E_u = g.E_jas_u_total;
  const std::size_t E_alloc = g.E_jas_u_alloc;

  DeviceJetView<T> u_5p = make_device_arena_jet<T>(arena, g.B_c, 3, g.ne, d_u);
  cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u),
                     nullptr, u_5p);

  const T* jas_rbf_8p = ee_pair_rbf_8p_u;
  if (!lay.share_ee_jastrow_graph) {
    T* sep_buf = arena.alloc<T>(E_alloc * 8 * fir_math::kPairFeatDim);
    fir_nbr::build_active_upair_rbf_8p_csr_kernel<T>
        <<<static_cast<unsigned int>((E_u * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(E_u, g.ne, static_cast<T>(lay.effective_jastrow_cutoff), d_R, d_spins,
                           d_metric, g.jas_upair_w, g.jas_upair_ab, sep_buf, nullptr);
    jas_rbf_8p = sep_buf;
  }

  T* pctx_8p = arena.alloc<T>(E_alloc * 8 * pair_in);
  build_nj_pctx_8p_csr_kernel<T>
      <<<static_cast<unsigned int>((E_u * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
          E_u, g.ne, d_u, g.jas_upair_w, g.jas_upair_ab, jas_rbf_8p, u_5p, pctx_8p);

  T* pre_h_8p = arena.alloc<T>(E_alloc * 8 * d_h);
  blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pctx_8p, 8 * E_u, pair_in),
                ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h),
                DeviceMatrixView<T>(pre_h_8p, 8 * E_u, d_h));

  const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
  const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
  const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));
  nj_8p_tanh_w2_damped_accum_kernel<T>
      <<<static_cast<unsigned int>((E_u * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          E_u, g.ne, d_h, c_J, s_J, alpha_J, d_R, d_metric, g.jas_upair_w, g.jas_upair_ab,
          pre_h_8p, P + lay.nj.b1.off, P + lay.nj.w2.off_w, d_log_abs_inout, d_grad_inout,
          d_lap_inout);
}

// -----------------------------------------------------------------------------
// 2c. Exact-CSR Neural Pair Jastrow Parameter VJP + Bit-Consistent Sparse KFAC
// -----------------------------------------------------------------------------

template <typename T>
__global__ void scale_rows_by_walker_weight_kernel(std::size_t E_u,
                                                   std::size_t cols,
                                                   const int* __restrict__ upair_w,
                                                   const T* __restrict__ walker_weights,
                                                   const T* __restrict__ src,
                                                   T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_u * cols) return;
  const std::size_t u = idx / cols;
  dst[idx] = walker_weights[upair_w[u]] * src[idx];
}

template <typename T>
__global__ void nj_segmented_vec_sum_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t cols,
                                            const std::size_t* __restrict__ jas_u_row_ptr,
                                            const T* __restrict__ src_u,
                                            T* __restrict__ per_w_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * cols) return;
  const std::size_t c = idx % cols;
  const std::size_t b = idx / cols;
  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];
  double acc = 0.0;
  for (std::size_t u = u0; u < u1; ++u) {
    acc += static_cast<double>(src_u[u * cols + c]);
  }
  per_w_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void nj_segmented_mat_spring_O_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t c_in,
                                                 std::size_t c_out,
                                                 std::size_t off_w,
                                                 const std::size_t* __restrict__ jas_u_row_ptr,
                                                 const T* __restrict__ X_u,
                                                 const T* __restrict__ dY_u,
                                                 DeviceMatrixView<T> spring_dO) {
  const std::size_t sz = c_in * c_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * sz) return;
  const std::size_t b = idx / sz;
  const std::size_t mc = idx % sz;
  const std::size_t m = mc / c_out;
  const std::size_t c = mc % c_out;
  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];
  double acc = 0.0;
  for (std::size_t u = u0; u < u1; ++u) {
    acc += static_cast<double>(X_u[u * c_in + m]) * static_cast<double>(dY_u[u * c_out + c]);
  }
  spring_dO.row_ptr(b)[off_w + mc] = static_cast<T>(acc);
}

template <typename T>
struct FirNjVjpCache {
  DeviceMatrixView<T> nj_u;
  DeviceMatrixView<T> pctx_u;
  DeviceMatrixView<T> h_u;
  T* dz_u = nullptr;
};

template <typename T>
inline FirNjVjpCache<T> launch_fir_nj_csr_forward_for_vjp(
    CudaContext& ctx,
    DeviceArena& arena,
    const fir_nbr::ExactCsrGraphs& g,
    const net::FirNodusFormerConfig& cfg,
    const net::FirNodusFormerWavefunction::Layout& lay,
    const T* P,
    const T* d_R,
    const T* pair_f_jas_u,
    ConstDeviceMatrixView<T> g_cur,
    const T* slater_weights,
    T* j_neural_out) {
  FirNjVjpCache<T> cache{};
  if (!lay.nj.enabled || g.B_c == 0) return cache;

  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;

  // ALWAYS evaluate `nj_u = g_cur @ W_u` so `nj.w_u` KFAC `A` is exact even when `E_jas_u_total == 0`!
  cache.nj_u = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), cache.nj_u);

  if (g.E_jas_u_total == 0) {
    if (j_neural_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
    }
    return cache;
  }

  const std::size_t E_u = g.E_jas_u_total;
  const std::size_t E_alloc = g.E_jas_u_alloc;

  T* pctx_buf = arena.alloc<T>(E_alloc * pair_in);
  cache.pctx_u = DeviceMatrixView<T>(pctx_buf, E_u, pair_in);
  build_nj_pctx_csr_kernel<T>
      <<<static_cast<unsigned int>((E_u * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
          E_u, g.ne, d_u, g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u, cache.nj_u.data(),
          cache.pctx_u.data());

  T* h_buf = arena.alloc<T>(E_alloc * d_h);
  cache.h_u = DeviceMatrixView<T>(h_buf, E_u, d_h);
  blas::gemm<T>(ctx, cache.pctx_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h),
                cache.h_u);
  tanh_add_bias_kernel<T>
      <<<static_cast<unsigned int>((E_u * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
          E_u, d_h, P + lay.nj.b1.off, cache.h_u.data());

  cache.dz_u = arena.alloc<T>(E_alloc);
  {
    DeviceArenaScope z_scope(arena);
    T* z_buf = arena.alloc<T>(E_alloc);
    DeviceMatrixView<T> z_u(z_buf, E_u, 1);
    blas::gemm<T>(ctx, cache.h_u, ConstDeviceMatrixView<T>(P + lay.nj.w2.off_w, d_h, 1), z_u);
    const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
    const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
    const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));
    nj_damped_tanh_sum_csr_kernel<T>
        <<<static_cast<unsigned int>((g.B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            g.B_c, g.ne, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, z_u.data(),
            slater_weights, j_neural_out, cache.dz_u, nullptr);
  }
  return cache;
}

template <typename T>
inline void launch_fir_nj_csr_vjp_kfac(CudaContext& ctx,
                                       DeviceArena& arena,
                                       const fir_nbr::ExactCsrGraphs& g,
                                       std::size_t B_total,
                                       const net::FirNodusFormerConfig& cfg,
                                       const net::FirNodusFormerWavefunction::Layout& lay,
                                       const T* P,
                                       ConstDeviceMatrixView<T> g_cur,
                                       const FirNjVjpCache<T>& cache,
                                       DeviceMatrixView<T> dg_cur_inout,
                                       T* eff_grad_acc,
                                       DeviceMatrixView<T> spring_buf,
                                       DeviceKfacStats<T>* kfac_stats,
                                       const T* linear_walker_weights) {
  if (!lay.nj.enabled || g.B_c == 0) return;

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t E_u = g.E_jas_u_total;
  const std::size_t E_alloc = g.E_jas_u_alloc;

  DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  if (E_u == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(du.data(), 0, du.size() * sizeof(T), ctx.stream()));
  } else {
    const T scale_a = static_cast<T>(2.0 / static_cast<double>(B_total * lay.m_rep_jas));
    const T scale_g = static_cast<T>(1.0 / static_cast<double>(B_total * lay.m_rep_jas));

    // 1. `neural_jastrow/w2` (`A`: `2/(B*M_rep) H^T H`, `G`: `1/(B*M_rep) dz^T dz`)
    ConstDeviceMatrixView<T> dz_mat(cache.dz_u, E_u, 1);
    if (kfac_stats != nullptr && B_total > 0 && lay.nj.w2.blk_idx < kfac_stats->num_blocks() &&
        (*kfac_stats)[lay.nj.w2.blk_idx].has_kronecker()) {
      auto& kp = (*kfac_stats)[lay.nj.w2.blk_idx].kron[0];
      blas::gemm<T>(ctx, cache.h_u, cache.h_u, kp.A_view(), scale_a, T(1),
                    blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      blas::gemm<T>(ctx, dz_mat, dz_mat, kp.G_view(), scale_g, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }
    if (!spring_buf.empty()) {
      nj_segmented_mat_spring_O_kernel<T>
          <<<static_cast<unsigned int>((g.B_c * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
              g.B_c, g.ne, d_h, 1, lay.nj.w2.off_w, g.jas_u_row_ptr, cache.h_u.data(), cache.dz_u,
              spring_buf);
    }
    if (eff_grad_acc != nullptr) {
      ConstDeviceMatrixView<T> dz_eff = dz_mat;
      T* dz_w = nullptr;
      if (linear_walker_weights != nullptr) {
        dz_w = arena.alloc<T>(E_alloc);
        scale_rows_by_walker_weight_kernel<T>
            <<<static_cast<unsigned int>((E_u + 255) / 256), 256, 0, ctx.stream()>>>(
                E_u, 1, g.jas_upair_w, linear_walker_weights, cache.dz_u, dz_w);
        dz_eff = ConstDeviceMatrixView<T>(dz_w, E_u, 1);
      }
      DeviceMatrixView<T> dW2(eff_grad_acc + lay.nj.w2.off_w, d_h, 1);
      blas::gemm<T>(ctx, cache.h_u, dz_eff, dW2, T(1), T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }

    // 2. `dh_u = (dz_u @ W2^T) * (1 - H_u^2)`
    T* dh_buf = arena.alloc<T>(E_alloc * d_h);
    DeviceMatrixView<T> dh_u(dh_buf, E_u, d_h);
    nj_dz_to_dh_kernel<T>
        <<<static_cast<unsigned int>((E_u * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
            E_u, d_h, cache.dz_u, P + lay.nj.w2.off_w, cache.h_u.data(), dh_u.data());

    // 3. `neural_jastrow/b1` (`ScaleShiftDiagonal`, per-walker sum -> `commit_per_walker_param_block`)
    T* db1_b = arena.alloc<T>(g.B_c * d_h);
    nj_segmented_vec_sum_kernel<T>
        <<<static_cast<unsigned int>((g.B_c * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
            g.B_c, g.ne, d_h, g.jas_u_row_ptr, dh_u.data(), db1_b);
    detail::commit_per_walker_param_block<T>(ctx, g.B_c, B_total, db1_b, lay.nj.b1.off, d_h,
                                             linear_walker_weights, eff_grad_acc, spring_buf,
                                             kfac_stats, lay.nj.b1.blk_idx);

    // 4. `neural_jastrow/w1` (`A`: `2/(B*M_rep) P^T P`, `G`: `1/(B*M_rep) dh^T dh`)
    if (kfac_stats != nullptr && B_total > 0 && lay.nj.w1.blk_idx < kfac_stats->num_blocks() &&
        (*kfac_stats)[lay.nj.w1.blk_idx].has_kronecker()) {
      auto& kp = (*kfac_stats)[lay.nj.w1.blk_idx].kron[0];
      blas::gemm<T>(ctx, cache.pctx_u, cache.pctx_u, kp.A_view(), scale_a, T(1),
                    blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      blas::gemm<T>(ctx, dh_u, dh_u, kp.G_view(), scale_g, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }
    if (!spring_buf.empty()) {
      nj_segmented_mat_spring_O_kernel<T>
          <<<static_cast<unsigned int>((g.B_c * pair_in * d_h + 255) / 256), 256, 0,
             ctx.stream()>>>(g.B_c, g.ne, pair_in, d_h, lay.nj.w1.off_w, g.jas_u_row_ptr,
                             cache.pctx_u.data(), dh_u.data(), spring_buf);
    }
    if (eff_grad_acc != nullptr) {
      ConstDeviceMatrixView<T> dh_eff = dh_u;
      T* dh_w = nullptr;
      if (linear_walker_weights != nullptr) {
        dh_w = arena.alloc<T>(E_alloc * d_h);
        scale_rows_by_walker_weight_kernel<T>
            <<<static_cast<unsigned int>((E_u * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
                E_u, d_h, g.jas_upair_w, linear_walker_weights, dh_u.data(), dh_w);
        dh_eff = ConstDeviceMatrixView<T>(dh_w, E_u, d_h);
      }
      DeviceMatrixView<T> dW1(eff_grad_acc + lay.nj.w1.off_w, pair_in, d_h);
      blas::gemm<T>(ctx, cache.pctx_u, dh_eff, dW1, T(1), T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }

    // 5. `dpctx_u = dh_u @ W1^T` -> zero-atomic CSR gather into `du`
    T* dpctx_buf = arena.alloc<T>(E_alloc * pair_in);
    DeviceMatrixView<T> dpctx_u(dpctx_buf, E_u, pair_in);
    blas::gemm<T>(ctx, dh_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), dpctx_u,
                  T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    nj_gather_dpctx_to_du_csr_kernel<T>
        <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            g.B_c, g.ne, d_u, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, cache.nj_u.data(),
            dpctx_u.data(), du.data());
  }

  // 6. ALWAYS run `linear_vjp_chunked` for `neural_jastrow/w_u` (exact KFAC `A` even when `E_u == 0`!)
  detail::linear_vjp_chunked<T>(
      ctx, g.B_c, B_total, g.ne, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u),
      du, dg_cur_inout,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.nj.w_u.off_w, d_g, d_u)
                   : DeviceMatrixView<T>{},
      nullptr, true, true, kfac_stats, lay.nj.w_u.blk_idx, false, spring_buf, lay.nj.w_u.off_w, 0,
      linear_walker_weights);
}

// =============================================================================
// 3. FiRE O(N) Spin-Separated Global Register Cross-Attention Jastrow (Spec §5.3)
// =============================================================================

template <typename T>
__global__ void reg_pool_primal_kernel(std::size_t B_c,
                                       std::size_t ne,
                                       std::size_t N_reg,
                                       std::size_t d_reg,
                                       double inv_sqrt_dreg,
                                       const T* __restrict__ d_spins,
                                       const T* __restrict__ q_mat,
                                       const T* __restrict__ v_mat,
                                       const T* __restrict__ k_reg,
                                       T* __restrict__ V_flat_out,
                                       T* __restrict__ beta_out) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * 2 * N_reg) return;

  const std::size_t r = warp_id % N_reg;
  const std::size_t rem = warp_id / N_reg;
  const std::size_t sigma = rem % 2;
  const std::size_t b = rem / 2;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;

  const T* kr = k_reg + r * d_reg;
  T* v_dst = V_flat_out + b * D_pool + (sigma * N_reg + r) * d_reg;

  // Pass 1: count `n_sigma` and max score `m_{sigma, r}`
  int n_sig = 0;
  double max_s = -INFINITY;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
    if (si != sigma) continue;
    ++n_sig;
    const T* qir = q_mat + (b * ne + i) * D_reg + r * d_reg;
    double dot = 0.0;
    for (std::size_t c = 0; c < d_reg; ++c) {
      dot += static_cast<double>(qir[c]) * static_cast<double>(kr[c]);
    }
    const double sc = -dot * inv_sqrt_dreg;
    if (sc > max_s) max_s = sc;
  }
  n_sig = fir_math::warp_sum<int>(n_sig);
  if (n_sig == 0) {
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
      v_dst[c] = T(0);
    }
    return;
  }
  max_s = fir_math::warp_max<double>(max_s);

  // Pass 2: denominator `Z_{sigma, r}`
  double z_loc = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
    if (si != sigma) continue;
    const T* qir = q_mat + (b * ne + i) * D_reg + r * d_reg;
    double dot = 0.0;
    for (std::size_t c = 0; c < d_reg; ++c) {
      dot += static_cast<double>(qir[c]) * static_cast<double>(kr[c]);
    }
    z_loc += exp(-dot * inv_sqrt_dreg - max_s);
  }
  const double inv_Z = 1.0 / fir_math::warp_sum<double>(z_loc);

  // Pass 3: pooled `V_flat` + optional `beta[(b*ne + i)*N_reg + r]`
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
    v_dst[c] = T(0);
  }
  for (std::size_t i0 = 0; i0 < ne; i0 += 32) {
    const std::size_t i = i0 + static_cast<std::size_t>(lane);
    double beta_t = 0.0;
    int active_t = 0;
    if (i < ne) {
      const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
      if (si == sigma) {
        active_t = 1;
        const T* qir = q_mat + (b * ne + i) * D_reg + r * d_reg;
        double dot = 0.0;
        for (std::size_t c = 0; c < d_reg; ++c) {
          dot += static_cast<double>(qir[c]) * static_cast<double>(kr[c]);
        }
        beta_t = exp(-dot * inv_sqrt_dreg - max_s) * inv_Z;
        if (beta_out != nullptr) beta_out[(b * ne + i) * N_reg + r] = static_cast<T>(beta_t);
      }
    }
    const int n_chunk = (ne - i0 < 32) ? static_cast<int>(ne - i0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int act = __shfl_sync(fir_math::kFullMask, active_t, t);
      if (!act) continue;
      const double bt = __shfl_sync(fir_math::kFullMask, beta_t, t);
      const T* vir = v_mat + (b * ne + i0 + static_cast<std::size_t>(t)) * D_reg + r * d_reg;
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
        v_dst[c] = static_cast<T>(static_cast<double>(v_dst[c]) + bt * static_cast<double>(vir[c]));
      }
    }
  }
}

template <typename T>
__global__ void reg_bias_silu_kernel(std::size_t B_c,
                                     std::size_t d_mlp,
                                     const T* __restrict__ b1,
                                     T* __restrict__ h_pre_inout,
                                     T* __restrict__ h_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * d_mlp) return;
  const T x = h_pre_inout[idx] + b1[idx % d_mlp];
  h_pre_inout[idx] = x;
  h_out[idx] = silu_val_dev<T>(x);
}

template <typename T>
__global__ void reg_scale_primal_and_upstream_kernel(std::size_t B_c,
                                                     const T* __restrict__ reg_scale_ptr,
                                                     const T* __restrict__ y_reg,
                                                     const T* __restrict__ slater_weights,
                                                     T* __restrict__ j_reg_out,
                                                     T* __restrict__ dy_reg_out,
                                                     T* __restrict__ dreg_scale_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  const T sc = *reg_scale_ptr;
  const T y = y_reg[b];
  if (j_reg_out != nullptr) j_reg_out[b] = sc * y;
  const T wb = (slater_weights != nullptr) ? slater_weights[b] : T(1);
  if (dy_reg_out != nullptr) dy_reg_out[b] = wb * sc;
  if (dreg_scale_b_out != nullptr) dreg_scale_b_out[b] = wb * y;
}

/// Zero-atomic Register Pooling VJP (`1 warp per (b, r)` covering BOTH spins `sigma = 0, 1`!):
/// Writes `dq [B_c*ne, D_reg]`, `dv [B_c*ne, D_reg]`, and optional per-walker `dk_reg_b [B_c, D_reg]`.
template <typename T>
__global__ void reg_pool_vjp_kernel(std::size_t B_c,
                                    std::size_t ne,
                                    std::size_t N_reg,
                                    std::size_t d_reg,
                                    double inv_sqrt_dreg,
                                    const T* __restrict__ d_spins,
                                    const T* __restrict__ q_mat,
                                    const T* __restrict__ v_mat,
                                    const T* __restrict__ k_reg,
                                    const T* __restrict__ beta_saved,
                                    const T* __restrict__ V_flat,
                                    const T* __restrict__ dV_flat,
                                    T* __restrict__ dq_out,
                                    T* __restrict__ dv_out,
                                    T* __restrict__ dk_reg_b_out) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * N_reg) return;

  const std::size_t r = warp_id % N_reg;
  const std::size_t b = warp_id / N_reg;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;

  const T* kr = k_reg + r * d_reg;
  const T* V0 = V_flat + b * D_pool + (0 * N_reg + r) * d_reg;
  const T* V1 = V_flat + b * D_pool + (1 * N_reg + r) * d_reg;
  const T* dV0 = dV_flat + b * D_pool + (0 * N_reg + r) * d_reg;
  const T* dV1 = dV_flat + b * D_pool + (1 * N_reg + r) * d_reg;

  double mu0 = 0.0, mu1 = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
    mu0 += static_cast<double>(dV0[c]) * static_cast<double>(V0[c]);
    mu1 += static_cast<double>(dV1[c]) * static_cast<double>(V1[c]);
  }
  mu0 = fir_math::warp_sum<double>(mu0);
  mu1 = fir_math::warp_sum<double>(mu1);

  T* dk_dst = (dk_reg_b_out != nullptr) ? (dk_reg_b_out + b * D_reg + r * d_reg) : nullptr;
  if (dk_dst != nullptr) {
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
      dk_dst[c] = T(0);
    }
  }

  for (std::size_t i = 0; i < ne; ++i) {
    const std::size_t bi = b * ne + i;
    const bool is_up = (d_spins[i] > T(0));
    const T* dVs = is_up ? dV0 : dV1;
    const double mus = is_up ? mu0 : mu1;
    const double beta = static_cast<double>(beta_saved[bi * N_reg + r]);

    const T* qir = q_mat + bi * D_reg + r * d_reg;
    const T* vir = v_mat + bi * D_reg + r * d_reg;
    T* dq_dst = dq_out + bi * D_reg + r * d_reg;
    T* dv_dst = dv_out + bi * D_reg + r * d_reg;

    double dot_dvv = 0.0;
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
      dot_dvv += static_cast<double>(dVs[c]) * static_cast<double>(vir[c]);
    }
    dot_dvv = fir_math::warp_sum<double>(dot_dvv);
    const double ds = beta * (dot_dvv - mus);
    const double q_scale = -ds * inv_sqrt_dreg;

    for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
      dv_dst[c] = static_cast<T>(beta * static_cast<double>(dVs[c]));
      dq_dst[c] = static_cast<T>(q_scale * static_cast<double>(kr[c]));
      if (dk_dst != nullptr) {
        dk_dst[c] =
            static_cast<T>(static_cast<double>(dk_dst[c]) + q_scale * static_cast<double>(qir[c]));
      }
    }
  }
}

/// Register Jastrow Primal (+ optional `val_grad` reverse pass into `dg_cur` & `da_cur`)!
/// CUDA-Graph capture safe (reads `reg_scale` from `P` on device!).
template <typename T>
inline void launch_fir_reg_jastrow_primal_or_val_grad(
    CudaContext& ctx,
    DeviceArena& arena,
    std::size_t B_c,
    std::size_t ne,
    const net::FirNodusFormerConfig& cfg,
    const net::FirNodusFormerWavefunction::Layout& lay,
    const T* P,
    const T* d_spins,
    ConstDeviceMatrixView<T> g_cur,
    ConstDeviceMatrixView<T> a_cur,
    T* j_reg_out,
    bool do_val_grad,
    DeviceMatrixView<T> dg_cur_inout,
    DeviceMatrixView<T> da_cur_inout) {
  if (!lay.reg.enabled || B_c == 0) return;

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

  DeviceMatrixView<T> q_mat = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  DeviceMatrixView<T> v_mat = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_gq.off_w, d_g, D_reg), q_mat);
  blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_aq.off_w, d_a, D_reg), q_mat,
                T(1), T(1));
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_gv.off_w, d_g, D_reg), v_mat);
  blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_av.off_w, d_a, D_reg), v_mat,
                T(1), T(1));

  DeviceMatrixView<T> V_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  T* beta_saved = do_val_grad ? arena.alloc<T>(B_c * ne * N_reg) : nullptr;
  reg_pool_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c * 2 * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, ne, N_reg, d_reg, inv_sqrt_dreg, d_spins, q_mat.data(), v_mat.data(),
          P + lay.reg.off_k_reg, V_flat.data(), beta_saved);

  DeviceMatrixView<T> h_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  DeviceMatrixView<T> h_act = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  blas::gemm<T>(ctx, V_flat, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp),
                h_pre);
  reg_bias_silu_kernel<T>
      <<<static_cast<unsigned int>((B_c * d_mlp + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, d_mlp, P + lay.reg.mlp_w1.off_b, h_pre.data(), h_act.data());

  DeviceMatrixView<T> y_reg = make_device_arena_matrix<T>(arena, B_c, 1);
  blas::gemm<T>(ctx, h_act, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), y_reg);

  DeviceMatrixView<T> dy_reg =
      do_val_grad ? make_device_arena_matrix<T>(arena, B_c, 1) : DeviceMatrixView<T>{};
  reg_scale_primal_and_upstream_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, P + lay.reg.reg_scale.off, y_reg.data(), nullptr, j_reg_out,
          do_val_grad ? dy_reg.data() : nullptr, nullptr);

  if (!do_val_grad) return;

  DeviceMatrixView<T> dh = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  blas::gemm<T>(ctx, dy_reg, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), dh,
                T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  DeviceMatrixView<T> dh_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  cuda_silu_vjp<T>(ctx, h_pre.data(), dh.data(), dh_pre.data(), B_c * d_mlp, false);

  DeviceMatrixView<T> dV_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  blas::gemm<T>(ctx, dh_pre, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp),
                dV_flat, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

  DeviceMatrixView<T> dq = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  DeviceMatrixView<T> dv = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  reg_pool_vjp_kernel<T>
      <<<static_cast<unsigned int>((B_c * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, ne, N_reg, d_reg, inv_sqrt_dreg, d_spins, q_mat.data(), v_mat.data(),
          P + lay.reg.off_k_reg, beta_saved, V_flat.data(), dV_flat.data(), dq.data(), dv.data(),
          nullptr);

  blas::gemm<T>(ctx, dq, ConstDeviceMatrixView<T>(P + lay.reg.w_gq.off_w, d_g, D_reg), dg_cur_inout,
                T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  blas::gemm<T>(ctx, dv, ConstDeviceMatrixView<T>(P + lay.reg.w_gv.off_w, d_g, D_reg), dg_cur_inout,
                T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  blas::gemm<T>(ctx, dq, ConstDeviceMatrixView<T>(P + lay.reg.w_aq.off_w, d_a, D_reg), da_cur_inout,
                T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  blas::gemm<T>(ctx, dv, ConstDeviceMatrixView<T>(P + lay.reg.w_av.off_w, d_a, D_reg), da_cur_inout,
                T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
}

// -----------------------------------------------------------------------------
// 3b. Register Jastrow Forward-Laplacian Jet (Zero-Atomic Reverse-CSR Scatter!)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void reg_jet_max_shift_kernel(std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t N_reg,
                                         std::size_t d_reg,
                                         double inv_sqrt_dreg,
                                         const T* __restrict__ d_spins,
                                         const T* __restrict__ q_val,
                                         const T* __restrict__ k_reg,
                                         double* __restrict__ m_reg_out,
                                         int* __restrict__ n_sig_out) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * 2 * N_reg) return;

  const std::size_t r = warp_id % N_reg;
  const std::size_t rem = warp_id / N_reg;
  const std::size_t sigma = rem % 2;
  const std::size_t b = rem / 2;
  const std::size_t D_reg = N_reg * d_reg;
  const T* kr = k_reg + r * d_reg;

  int n_sig = 0;
  double max_s = -INFINITY;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
    if (si != sigma) continue;
    ++n_sig;
    const T* qir = q_val + (b * ne + i) * D_reg + r * d_reg;
    double dot = 0.0;
    for (std::size_t c = 0; c < d_reg; ++c) {
      dot += static_cast<double>(qir[c]) * static_cast<double>(kr[c]);
    }
    const double sc = -dot * inv_sqrt_dreg;
    if (sc > max_s) max_s = sc;
  }
  n_sig = fir_math::warp_sum<int>(n_sig);
  max_s = fir_math::warp_max<double>(max_s);
  if (lane == 0) {
    m_reg_out[warp_id] = (n_sig > 0) ? max_s : 0.0;
    if (r == 0) n_sig_out[b * 2 + sigma] = n_sig;
  }
}

/// Compute per-electron `w_tilde [B_c*ne, N_reg]`, `lap_w [B_c*ne, N_reg]`, and per-slot
/// `dw_tilde [S_tot, 3, N_reg]` (`1 warp per (bi, r)`).
template <typename T>
__global__ void reg_jet_per_elec_weights_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t N_reg,
                                                std::size_t d_reg,
                                                double inv_sqrt_dreg,
                                                const std::size_t* __restrict__ ee_row_ptr,
                                                const T* __restrict__ d_spins,
                                                const T* __restrict__ q_val,
                                                const T* __restrict__ q_lap,
                                                const T* __restrict__ q_jac,
                                                const T* __restrict__ k_reg,
                                                const double* __restrict__ m_reg,
                                                double* __restrict__ w_tilde_out,
                                                double* __restrict__ lap_w_out,
                                                double* __restrict__ dw_tilde_out) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (warp_id >= bn * N_reg) return;

  const std::size_t r = warp_id % N_reg;
  const std::size_t bi = warp_id / N_reg;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t sigma = (d_spins[i] > T(0)) ? 0 : 1;
  const std::size_t D_reg = N_reg * d_reg;
  const T* kr = k_reg + r * d_reg;

  const T* qv = q_val + bi * D_reg + r * d_reg;
  const T* ql = q_lap + bi * D_reg + r * d_reg;
  double dot_v = 0.0, dot_l = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
    const double krc = static_cast<double>(kr[c]);
    dot_v += static_cast<double>(qv[c]) * krc;
    dot_l += static_cast<double>(ql[c]) * krc;
  }
  dot_v = fir_math::warp_sum<double>(dot_v);
  dot_l = fir_math::warp_sum<double>(dot_l);

  const double m = m_reg[(b * 2 + sigma) * N_reg + r];
  const double wt = exp(-dot_v * inv_sqrt_dreg - m);
  const double lap_s = -dot_l * inv_sqrt_dreg;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  double gn2_s = 0.0;
  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    for (int g = 0; g < 3; ++g) {
      const T* dq = q_jac + (slot * 3 + static_cast<std::size_t>(g)) * D_reg + r * d_reg;
      double d_loc = 0.0;
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
        d_loc += static_cast<double>(dq[c]) * static_cast<double>(kr[c]);
      }
      const double ds = -fir_math::warp_sum<double>(d_loc) * inv_sqrt_dreg;
      gn2_s += ds * ds;
      if (lane == 0) {
        dw_tilde_out[(slot * 3 + static_cast<std::size_t>(g)) * N_reg + r] = wt * ds;
      }
    }
  }
  if (lane == 0) {
    w_tilde_out[bi * N_reg + r] = wt;
    lap_w_out[bi * N_reg + r] = wt * (lap_s + gn2_s);
  }
}

/// Accumulate spin-summed `Z_val`, `Z_lap`, `V_val = N_val / Z_val`, and `N_lap` (`1 warp per (b, sigma, r)`).
template <typename T>
__global__ void reg_jet_val_and_nlap_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t N_reg,
                                            std::size_t d_reg,
                                            const std::size_t* __restrict__ ee_row_ptr,
                                            const T* __restrict__ d_spins,
                                            const int* __restrict__ n_sig_in,
                                            const double* __restrict__ w_tilde,
                                            const double* __restrict__ lap_w,
                                            const double* __restrict__ dw_tilde,
                                            const T* __restrict__ v_val,
                                            const T* __restrict__ v_lap,
                                            const T* __restrict__ v_jac,
                                            double* __restrict__ inv_Z_out,
                                            double* __restrict__ Z_lap_out,
                                            double* __restrict__ N_lap_out,
                                            DeviceJetView<T> V_jet) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (warp_id >= B_c * 2 * N_reg) return;

  const std::size_t r = warp_id % N_reg;
  const std::size_t rem = warp_id / N_reg;
  const std::size_t sigma = rem % 2;
  const std::size_t b = rem / 2;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t col0 = (sigma * N_reg + r) * d_reg;
  T* Vv = V_jet.val_ptr(b) + col0;
  double* Nl = N_lap_out + b * (2 * D_reg) + col0;

  if (n_sig_in[b * 2 + sigma] == 0) {
    if (lane == 0) {
      inv_Z_out[warp_id] = 0.0;
      Z_lap_out[warp_id] = 0.0;
    }
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
      Vv[c] = T(0);
      Nl[c] = 0.0;
    }
    return;
  }

  double Zv = 0.0, Zl = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
    if (si != sigma) continue;
    const std::size_t bi = b * ne + i;
    Zv += w_tilde[bi * N_reg + r];
    Zl += lap_w[bi * N_reg + r];
  }
  Zv = fir_math::warp_sum<double>(Zv);
  Zl = fir_math::warp_sum<double>(Zl);
  const double inv_Z = 1.0 / Zv;
  if (lane == 0) {
    inv_Z_out[warp_id] = inv_Z;
    Z_lap_out[warp_id] = Zl;
  }

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
    double nv = 0.0;
    double nl = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
      if (si != sigma) continue;
      const std::size_t bi = b * ne + i;
      const double wt = w_tilde[bi * N_reg + r];
      const double lw = lap_w[bi * N_reg + r];
      const double vv = static_cast<double>(v_val[bi * D_reg + r * d_reg + c]);
      const double vl = static_cast<double>(v_lap[bi * D_reg + r * d_reg + c]);
      nv += wt * vv;
      nl += lw * vv + wt * vl;

      const std::size_t p0 = ee_row_ptr[bi];
      const std::size_t p1 = ee_row_ptr[bi + 1];
      const std::size_t deg = p1 - p0;
      for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
        const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
#pragma unroll
        for (int g = 0; g < 3; ++g) {
          const double dw = dw_tilde[(slot * 3 + static_cast<std::size_t>(g)) * N_reg + r];
          const double dv =
              static_cast<double>(v_jac[(slot * 3 + static_cast<std::size_t>(g)) * D_reg + r * d_reg + c]);
          nl += 2.0 * dw * dv;
        }
      }
    }
    Vv[c] = static_cast<T>(nv * inv_Z);
    Nl[c] = nl;
  }
}

/// Zero-atomic reverse-CSR gather for `V_jet.grad[ec]` AND `gZ_buf[b, sigma, r, ec]`!
template <typename T>
__global__ void reg_jet_rev_csr_grad_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t N_reg,
                                            std::size_t d_reg,
                                            const std::size_t* __restrict__ ee_row_ptr,
                                            const int* __restrict__ ee_col_idx,
                                            const std::size_t* __restrict__ ee_rev_edge,
                                            const T* __restrict__ d_spins,
                                            const int* __restrict__ n_sig_in,
                                            const double* __restrict__ inv_Z_in,
                                            const double* __restrict__ w_tilde,
                                            const double* __restrict__ dw_tilde,
                                            const T* __restrict__ v_val,
                                            const T* __restrict__ v_jac,
                                            double* __restrict__ gZ_out,
                                            DeviceJetView<T> V_jet) {
  const std::size_t D = 3 * ne;
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (warp_id >= B_c * 2 * N_reg * D) return;

  const std::size_t ec = warp_id % D;
  const std::size_t bsr = warp_id / D;
  const std::size_t r = bsr % N_reg;
  const std::size_t rem = bsr / N_reg;
  const std::size_t sigma = rem % 2;
  const std::size_t b = rem / 2;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t col0 = (sigma * N_reg + r) * d_reg;

  T* dV_dst = V_jet.grad_ptr(b, ec) + col0;
  if (n_sig_in[b * 2 + sigma] == 0) {
    if (lane == 0) gZ_out[warp_id] = 0.0;
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) dV_dst[c] = T(0);
    return;
  }

  const std::size_t e = ec / 3;
  const std::size_t gamma = ec % 3;
  const std::size_t be = b * ne + e;
  const std::size_t p0 = ee_row_ptr[be];
  const std::size_t p1 = ee_row_ptr[be + 1];
  const std::size_t deg = p1 - p0;
  const double inv_Z = inv_Z_in[bsr];

  double dZ = 0.0;
  for (std::size_t u_idx = static_cast<std::size_t>(lane); u_idx <= deg; u_idx += 32) {
    const std::size_t i =
        (u_idx == 0) ? e : static_cast<std::size_t>(ee_col_idx[p0 + u_idx - 1]);
    const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
    if (si != sigma) continue;
    const std::size_t slot =
        (u_idx == 0) ? be : (bn + ee_rev_edge[p0 + u_idx - 1]);
    dZ += dw_tilde[(slot * 3 + gamma) * N_reg + r];
  }
  const double gZ = fir_math::warp_sum<double>(dZ) * inv_Z;
  if (lane == 0) gZ_out[warp_id] = gZ;

  const T* Vv = V_jet.val_ptr(b) + col0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
    double dN = 0.0;
    for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
      const std::size_t i =
          (u_idx == 0) ? e : static_cast<std::size_t>(ee_col_idx[p0 + u_idx - 1]);
      const std::size_t si = (d_spins[i] > T(0)) ? 0 : 1;
      if (si != sigma) continue;
      const std::size_t bi = b * ne + i;
      const std::size_t slot =
          (u_idx == 0) ? be : (bn + ee_rev_edge[p0 + u_idx - 1]);
      const double dw = dw_tilde[(slot * 3 + gamma) * N_reg + r];
      const double wt = w_tilde[bi * N_reg + r];
      const double vv = static_cast<double>(v_val[bi * D_reg + r * d_reg + c]);
      const double dv =
          static_cast<double>(v_jac[(slot * 3 + gamma) * D_reg + r * d_reg + c]);
      dN += dw * vv + wt * dv;
    }
    dV_dst[c] = static_cast<T>(dN * inv_Z - gZ * static_cast<double>(Vv[c]));
  }
}

/// Finalize `V_jet.lap` via compact global quotient rule!
template <typename T>
__global__ void reg_jet_finalize_lap_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t N_reg,
                                            std::size_t d_reg,
                                            const int* __restrict__ n_sig_in,
                                            const double* __restrict__ inv_Z_in,
                                            const double* __restrict__ Z_lap_in,
                                            const double* __restrict__ N_lap_in,
                                            const double* __restrict__ gZ_in,
                                            DeviceJetView<T> V_jet) {
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * D_pool) return;

  const std::size_t col = idx % D_pool;
  const std::size_t b = idx / D_pool;
  const std::size_t sigma = col / D_reg;
  const std::size_t rem = col % D_reg;
  const std::size_t r = rem / d_reg;
  const std::size_t bsr = (b * 2 + sigma) * N_reg + r;

  if (n_sig_in[b * 2 + sigma] == 0) {
    V_jet.lap_ptr(b)[col] = T(0);
    return;
  }

  const std::size_t D = 3 * ne;
  const double inv_Z = inv_Z_in[bsr];
  const double LZ = Z_lap_in[bsr] * inv_Z;
  const double LN = N_lap_in[idx] * inv_Z;
  const double Vv = static_cast<double>(V_jet.val_ptr(b)[col]);
  const double* gZ_row = gZ_in + bsr * D;

  double cross = 0.0;
  for (std::size_t ec = 0; ec < D; ++ec) {
    cross += gZ_row[ec] * static_cast<double>(V_jet.grad_ptr(b, ec)[col]);
  }
  V_jet.lap_ptr(b)[col] = static_cast<T>(LN - LZ * Vv - 2.0 * cross);
}

template <typename T>
__global__ void accum_scaled_scalar_jet_kernel(std::size_t B_c,
                                               std::size_t D,
                                               const T* __restrict__ scale_ptr,
                                               ConstDeviceJetView<T> y_jet,
                                               T* __restrict__ d_log_abs_inout,
                                               T* __restrict__ d_grad_inout,
                                               T* __restrict__ d_lap_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const double sc = static_cast<double>(*scale_ptr);
  const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
  if (tid == 0) {
    if (d_log_abs_inout != nullptr) {
      d_log_abs_inout[b] =
          static_cast<T>(static_cast<double>(d_log_abs_inout[b]) +
                         sc * static_cast<double>(y_jet.val_ptr(b)[0]));
    }
    if (d_lap_inout != nullptr) {
      d_lap_inout[b] =
          static_cast<T>(static_cast<double>(d_lap_inout[b]) +
                         sc * static_cast<double>(y_jet.lap_ptr(b)[0]));
    }
  }
  if (d_grad_inout != nullptr) {
    for (std::size_t ec = tid; ec < D; ec += blockDim.x) {
      d_grad_inout[b * D + ec] =
          static_cast<T>(static_cast<double>(d_grad_inout[b * D + ec]) +
                         sc * static_cast<double>(y_jet.grad_ptr(b, ec)[0]));
    }
  }
}

template <typename T>
inline void launch_fir_reg_jastrow_jet_accum(CudaContext& ctx,
                                             DeviceArena& arena,
                                             const fir_nbr::ExactCsrGraphs& g,
                                             const net::FirNodusFormerConfig& cfg,
                                             const net::FirNodusFormerWavefunction::Layout& lay,
                                             const T* P,
                                             const T* d_spins,
                                             ConstDeviceJetView<T> g_cur_5p,
                                             const fir_attn::FirSparseJetView<T>& a_sparse,
                                             T* d_log_abs_inout,
                                             T* d_grad_inout,
                                             T* d_lap_inout) {
  if (!lay.reg.enabled || g.B_c == 0) return;

  DeviceArenaScope scope(arena);
  const std::size_t B_c = g.B_c;
  const std::size_t ne = g.ne;
  const std::size_t D = 3 * ne;
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

  // 1. 1-hop sparse Jets `q_sparse` and `v_sparse` (packed cuBLAS GEMMs on `a_sparse` + 5p GEMM on `g_cur_5p`)
  auto q_sp = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, D_reg);
  auto v_sp = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, D_reg);
  {
    DeviceArenaScope tmp_scope(arena);
    DeviceJetView<T> tmp_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, D_reg);
    fir_attn::launch_sparse_linear_jet<T>(
        ctx, a_sparse, ConstDeviceMatrixView<T>(P + lay.reg.w_aq.off_w, d_a, D_reg), nullptr, q_sp);
    cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + lay.reg.w_gq.off_w, d_g, D_reg),
                       nullptr, tmp_5p);
    fir_attn::launch_add_5p_to_sparse_jet<T>(ctx, tmp_5p, q_sp);

    fir_attn::launch_sparse_linear_jet<T>(
        ctx, a_sparse, ConstDeviceMatrixView<T>(P + lay.reg.w_av.off_w, d_a, D_reg), nullptr, v_sp);
    cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + lay.reg.w_gv.off_w, d_g, D_reg),
                       nullptr, tmp_5p);
    fir_attn::launch_add_5p_to_sparse_jet<T>(ctx, tmp_5p, v_sp);
  }

  // 2. Per-electron scores/weights & zero-atomic reverse-CSR scatter into `V_jet [B_c, 3*ne+2, 1, D_pool]`
  DeviceJetView<T> V_jet = make_device_arena_jet<T>(arena, B_c, D, 1, D_pool);
  {
    DeviceArenaScope pool_scope(arena);
    const std::size_t bn = B_c * ne;
    const std::size_t s_alloc = bn + std::max(g.E_dir_total, g.E_dir_alloc);

    double* m_reg = arena.alloc<double>(B_c * 2 * N_reg);
    int* n_sig = arena.alloc<int>(B_c * 2);
    double* w_tilde = arena.alloc<double>(bn * N_reg);
    double* lap_w = arena.alloc<double>(bn * N_reg);
    double* dw_tilde = arena.alloc<double>(s_alloc * 3 * N_reg);
    double* inv_Z = arena.alloc<double>(B_c * 2 * N_reg);
    double* Z_lap = arena.alloc<double>(B_c * 2 * N_reg);
    double* N_lap = arena.alloc<double>(B_c * D_pool);
    double* gZ_buf = arena.alloc<double>(B_c * 2 * N_reg * D);

    reg_jet_max_shift_kernel<T>
        <<<static_cast<unsigned int>((B_c * 2 * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            B_c, ne, N_reg, d_reg, inv_sqrt_dreg, d_spins, q_sp.val, P + lay.reg.off_k_reg, m_reg,
            n_sig);

    reg_jet_per_elec_weights_kernel<T>
        <<<static_cast<unsigned int>((bn * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            B_c, ne, N_reg, d_reg, inv_sqrt_dreg, g.ee_row_ptr, d_spins, q_sp.val, q_sp.lap,
            q_sp.jac, P + lay.reg.off_k_reg, m_reg, w_tilde, lap_w, dw_tilde);

    reg_jet_val_and_nlap_kernel<T>
        <<<static_cast<unsigned int>((B_c * 2 * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            B_c, ne, N_reg, d_reg, g.ee_row_ptr, d_spins, n_sig, w_tilde, lap_w, dw_tilde,
            v_sp.val, v_sp.lap, v_sp.jac, inv_Z, Z_lap, N_lap, V_jet);

    reg_jet_rev_csr_grad_kernel<T>
        <<<static_cast<unsigned int>((B_c * 2 * N_reg * D * 32 + 127) / 128), 128, 0,
           ctx.stream()>>>(B_c, ne, N_reg, d_reg, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge,
                           d_spins, n_sig, inv_Z, w_tilde, dw_tilde, v_sp.val, v_sp.jac, gZ_buf,
                           V_jet);

    reg_jet_finalize_lap_kernel<T>
        <<<static_cast<unsigned int>((B_c * D_pool + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, N_reg, d_reg, n_sig, inv_Z, Z_lap, N_lap, gZ_buf, V_jet);
  }

  // 3. Global single-token 2-layer SiLU MLP + `reg_scale` Jet
  DeviceJetView<T> h_pre_jet = make_device_arena_jet<T>(arena, B_c, D, 1, d_mlp);
  DeviceJetView<T> h_jet = make_device_arena_jet<T>(arena, B_c, D, 1, d_mlp);
  DeviceJetView<T> y_jet = make_device_arena_jet<T>(arena, B_c, D, 1, 1);

  cuda_linear_jet<T>(ctx, V_jet, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp),
                     P + lay.reg.mlp_w1.off_b, h_pre_jet);
  cuda_silu_jet<T>(ctx, h_pre_jet, h_jet);
  cuda_linear_jet<T>(ctx, h_jet, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1),
                     nullptr, y_jet);

  accum_scaled_scalar_jet_kernel<T>
      <<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
          B_c, D, P + lay.reg.reg_scale.off, y_jet, d_log_abs_inout, d_grad_inout, d_lap_inout);
}

// -----------------------------------------------------------------------------
// 3c. Register Jastrow Parameter VJP + KFAC (Spec §5.3 & §7.2)
// -----------------------------------------------------------------------------

template <typename T>
struct FirRegVjpCache {
  DeviceMatrixView<T> q_mat;
  DeviceMatrixView<T> v_mat;
  T* beta = nullptr;
  DeviceMatrixView<T> V_flat;
  DeviceMatrixView<T> h_pre;
  DeviceMatrixView<T> h_act;
  DeviceMatrixView<T> y_reg;
};

template <typename T>
inline FirRegVjpCache<T> launch_fir_reg_forward_for_vjp(
    CudaContext& ctx,
    DeviceArena& arena,
    std::size_t B_c,
    std::size_t ne,
    const net::FirNodusFormerConfig& cfg,
    const net::FirNodusFormerWavefunction::Layout& lay,
    const T* P,
    const T* d_spins,
    ConstDeviceMatrixView<T> g_cur,
    ConstDeviceMatrixView<T> a_cur,
    T* j_reg_out) {
  FirRegVjpCache<T> cache{};
  if (!lay.reg.enabled || B_c == 0) return cache;

  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

  cache.q_mat = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  cache.v_mat = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_gq.off_w, d_g, D_reg),
                cache.q_mat);
  blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_aq.off_w, d_a, D_reg),
                cache.q_mat, T(1), T(1));
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_gv.off_w, d_g, D_reg),
                cache.v_mat);
  blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_av.off_w, d_a, D_reg),
                cache.v_mat, T(1), T(1));

  cache.V_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  cache.beta = arena.alloc<T>(B_c * ne * N_reg);
  reg_pool_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c * 2 * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, ne, N_reg, d_reg, inv_sqrt_dreg, d_spins, cache.q_mat.data(), cache.v_mat.data(),
          P + lay.reg.off_k_reg, cache.V_flat.data(), cache.beta);

  cache.h_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  cache.h_act = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  blas::gemm<T>(ctx, cache.V_flat, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp),
                cache.h_pre);
  reg_bias_silu_kernel<T>
      <<<static_cast<unsigned int>((B_c * d_mlp + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, d_mlp, P + lay.reg.mlp_w1.off_b, cache.h_pre.data(), cache.h_act.data());

  cache.y_reg = make_device_arena_matrix<T>(arena, B_c, 1);
  blas::gemm<T>(ctx, cache.h_act, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1),
                cache.y_reg);

  reg_scale_primal_and_upstream_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, P + lay.reg.reg_scale.off, cache.y_reg.data(), nullptr, j_reg_out, nullptr, nullptr);
  return cache;
}

template <typename T>
inline void launch_fir_reg_vjp_kfac(CudaContext& ctx,
                                    DeviceArena& arena,
                                    std::size_t B_c,
                                    std::size_t B_total,
                                    std::size_t ne,
                                    const net::FirNodusFormerConfig& cfg,
                                    const net::FirNodusFormerWavefunction::Layout& lay,
                                    const T* P,
                                    const T* d_spins,
                                    ConstDeviceMatrixView<T> g_cur,
                                    ConstDeviceMatrixView<T> a_cur,
                                    const FirRegVjpCache<T>& cache,
                                    const T* slater_weights,
                                    DeviceMatrixView<T> dg_cur_inout,
                                    DeviceMatrixView<T> da_cur_inout,
                                    T* eff_grad_acc,
                                    DeviceMatrixView<T> spring_buf,
                                    DeviceKfacStats<T>* kfac_stats,
                                    const T* linear_walker_weights) {
  if (!lay.reg.enabled || B_c == 0) return;

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const double inv_sqrt_dreg = 1.0 / std::sqrt(static_cast<double>(d_reg));

  // 1. `reg_scale` (`ScaleShiftDiagonal`, size 1) + `dy_reg`
  DeviceMatrixView<T> dy_reg = make_device_arena_matrix<T>(arena, B_c, 1);
  T* dreg_scale_b = arena.alloc<T>(B_c);
  reg_scale_primal_and_upstream_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, P + lay.reg.reg_scale.off, cache.y_reg.data(), slater_weights, nullptr,
          dy_reg.data(), dreg_scale_b);
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dreg_scale_b, lay.reg.reg_scale.off,
                                           1, linear_walker_weights, eff_grad_acc, spring_buf,
                                           kfac_stats, lay.reg.reg_scale.blk_idx);

  // 2. `mlp_w2` (`DenseKronecker`, `num_tokens = 1`, `has_bias = false`)
  DeviceMatrixView<T> dh = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, 1, cache.h_act,
      ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), dy_reg, dh,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.mlp_w2.off_w, d_mlp, 1)
                   : DeviceMatrixView<T>{},
      nullptr, true, false, kfac_stats, lay.reg.mlp_w2.blk_idx, false, spring_buf,
      lay.reg.mlp_w2.off_w, 0, linear_walker_weights);

  // 3. `SiLU` VJP
  DeviceMatrixView<T> dh_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  cuda_silu_vjp<T>(ctx, cache.h_pre.data(), dh.data(), dh_pre.data(), B_c * d_mlp, false);

  // 4. `mlp_w1` (`DenseKronecker`, `num_tokens = 1`, `has_bias = true`)
  DeviceMatrixView<T> dV_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, 1, cache.V_flat,
      ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp), dh_pre, dV_flat,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.mlp_w1.off_w, D_pool, d_mlp)
                   : DeviceMatrixView<T>{},
      eff_grad_acc ? (eff_grad_acc + lay.reg.mlp_w1.off_b) : nullptr, true, false, kfac_stats,
      lay.reg.mlp_w1.blk_idx, true, spring_buf, lay.reg.mlp_w1.off_w, lay.reg.mlp_w1.off_b,
      linear_walker_weights);

  // 5. Pooling VJP (`dq`, `dv`, per-walker `dk_reg_b` -> `Diagonal` block)
  DeviceMatrixView<T> dq = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  DeviceMatrixView<T> dv = make_device_arena_matrix<T>(arena, B_c * ne, D_reg);
  T* dk_reg_b = arena.alloc<T>(B_c * D_reg);
  reg_pool_vjp_kernel<T>
      <<<static_cast<unsigned int>((B_c * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, ne, N_reg, d_reg, inv_sqrt_dreg, d_spins, cache.q_mat.data(), cache.v_mat.data(),
          P + lay.reg.off_k_reg, cache.beta, cache.V_flat.data(), dV_flat.data(), dq.data(),
          dv.data(), dk_reg_b);
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dk_reg_b, lay.reg.off_k_reg, D_reg,
                                           linear_walker_weights, eff_grad_acc, spring_buf,
                                           kfac_stats, lay.reg.blk_k_reg);

  // 6. Input projections (`RepeatedDenseKronecker`, `num_tokens = ne`, `accumulate_dx = true`)
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, g_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_gq.off_w, d_g, D_reg),
      dq, dg_cur_inout,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.w_gq.off_w, d_g, D_reg)
                   : DeviceMatrixView<T>{},
      nullptr, true, true, kfac_stats, lay.reg.w_gq.blk_idx, false, spring_buf, lay.reg.w_gq.off_w,
      0, linear_walker_weights);
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, g_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_gv.off_w, d_g, D_reg),
      dv, dg_cur_inout,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.w_gv.off_w, d_g, D_reg)
                   : DeviceMatrixView<T>{},
      nullptr, true, true, kfac_stats, lay.reg.w_gv.blk_idx, false, spring_buf, lay.reg.w_gv.off_w,
      0, linear_walker_weights);
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, a_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_aq.off_w, d_a, D_reg),
      dq, da_cur_inout,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.w_aq.off_w, d_a, D_reg)
                   : DeviceMatrixView<T>{},
      nullptr, true, true, kfac_stats, lay.reg.w_aq.blk_idx, false, spring_buf, lay.reg.w_aq.off_w,
      0, linear_walker_weights);
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, a_cur, ConstDeviceMatrixView<T>(P + lay.reg.w_av.off_w, d_a, D_reg),
      dv, da_cur_inout,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.w_av.off_w, d_a, D_reg)
                   : DeviceMatrixView<T>{},
      nullptr, true, true, kfac_stats, lay.reg.w_av.blk_idx, false, spring_buf, lay.reg.w_av.off_w,
      0, linear_walker_weights);
}

}  // namespace ferminet::cuda::fir_jas
