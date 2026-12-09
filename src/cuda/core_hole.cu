#include "ferminet/cuda/core_hole.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_CH_CU_UNDEF_EXT 1
#define __extension__
#endif
#include "../ham/tables_internal.hpp"
#if defined(FERMINET_CUDA_CH_CU_UNDEF_EXT)
#undef __extension__
#undef FERMINET_CUDA_CH_CU_UNDEF_EXT
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace {

constexpr int kMaxGtoL = 6;
constexpr int kMaxCart = (kMaxGtoL + 1) * (kMaxGtoL + 2) / 2;  // 28
constexpr int kMaxFastK = 32;
constexpr double kTwoPi = 6.283185307179586476925286766559005768;
constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
constexpr double kSqrt2OverPi = 0.797884560802865355879892119868763737;

// =============================================================================
// Stateless Philox4x32-10 RNG & Shoemake SO(3) Quaternion Rotation (FP64)
// =============================================================================

__device__ __forceinline__ uint4 philox4x32_10_ch(uint4 ctr, uint2 key) {
  constexpr std::uint32_t kM0 = 0xD2511F53u;
  constexpr std::uint32_t kM1 = 0xCD9E8D57u;
  constexpr std::uint32_t kW0 = 0x9E3779B9u;
  constexpr std::uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const std::uint32_t hi0 = __umulhi(kM0, ctr.x);
    const std::uint32_t lo0 = kM0 * ctr.x;
    const std::uint32_t hi1 = __umulhi(kM1, ctr.z);
    const std::uint32_t lo1 = kM1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += kW0;
    key.y += kW1;
  }
  return ctr;
}

__device__ __forceinline__ double u32_pair_open01_ch(std::uint32_t lo, std::uint32_t hi) {
  const std::uint64_t u53 = ((static_cast<std::uint64_t>(hi) << 32) | lo) >> 11;
  return (static_cast<double>(u53) + 0.5) * 0x1.0p-53;
}

__device__ __forceinline__ void sample_so3_philox_ch(std::uint64_t seed,
                                                     std::uint64_t step,
                                                     std::uint64_t uid,
                                                     double R_out[9]) {
  const uint2 key = make_uint2(static_cast<std::uint32_t>(seed ^ 0x517CC1B7u),
                               static_cast<std::uint32_t>((seed >> 32) ^ 0x27220A95u));
  const uint4 c0 = make_uint4(static_cast<std::uint32_t>(uid * 2ULL + 0ULL),
                              static_cast<std::uint32_t>((uid * 2ULL + 0ULL) >> 32),
                              static_cast<std::uint32_t>(step),
                              static_cast<std::uint32_t>(step >> 32));
  const uint4 c1 = make_uint4(static_cast<std::uint32_t>(uid * 2ULL + 1ULL),
                              static_cast<std::uint32_t>((uid * 2ULL + 1ULL) >> 32),
                              static_cast<std::uint32_t>(step),
                              static_cast<std::uint32_t>(step >> 32));
  const uint4 r0 = philox4x32_10_ch(c0, key);
  const uint4 r1 = philox4x32_10_ch(c1, key);

  const double u0 = u32_pair_open01_ch(r0.x, r0.y);
  const double u1 = u32_pair_open01_ch(r0.z, r0.w);
  const double u2 = u32_pair_open01_ch(r1.x, r1.y);
  const double u3 = u32_pair_open01_ch(r1.z, r1.w);

  const double m0 = sqrt(-2.0 * log(u0));
  const double m1 = sqrt(-2.0 * log(u2));
  double s0 = 0.0, cs0 = 0.0, s1 = 0.0, cs1 = 0.0;
  sincos(kTwoPi * u1, &s0, &cs0);
  sincos(kTwoPi * u3, &s1, &cs1);

  double q0 = m0 * cs0;
  double q1 = m0 * s0;
  double q2 = m1 * cs1;
  double q3 = m1 * s1;
  const double n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
  if (n2 > 1e-24) {
    const double inv_n = rsqrt(n2);
    q0 *= inv_n;
    q1 *= inv_n;
    q2 *= inv_n;
    q3 *= inv_n;
  } else {
    q0 = 1.0;
    q1 = q2 = q3 = 0.0;
  }

  R_out[0] = 1.0 - 2.0 * (q2 * q2 + q3 * q3);
  R_out[1] = 2.0 * (q1 * q2 - q0 * q3);
  R_out[2] = 2.0 * (q1 * q3 + q0 * q2);
  R_out[3] = 2.0 * (q1 * q2 + q0 * q3);
  R_out[4] = 1.0 - 2.0 * (q1 * q1 + q3 * q3);
  R_out[5] = 2.0 * (q2 * q3 - q0 * q1);
  R_out[6] = 2.0 * (q1 * q3 - q0 * q2);
  R_out[7] = 2.0 * (q2 * q3 + q0 * q1);
  R_out[8] = 1.0 - 2.0 * (q1 * q1 + q2 * q2);
}

// =============================================================================
// Device POD GTO Shell & Register-Resident `\chi(r)` Evaluator (IEEE FP64)
// =============================================================================

struct DevChiShell {
  double center[3];
  int l;
  int n_prim;
  int n_ctr;
  int n_cart;
  int n_ang;
  int exp_offset;
  int coeff_offset;
  int c2s_offset;  // -1 if Cartesian
  int chi_offset;  // offset into packed `d_chi_coeffs` (`n_ctr * n_ang`)
};

__device__ __forceinline__ double eval_chi_point_dev(double rx,
                                                     double ry,
                                                     double rz,
                                                     int n_shells,
                                                     const DevChiShell* __restrict__ shells,
                                                     const double* __restrict__ exps,
                                                     const double* __restrict__ norm_coeffs,
                                                     const double* __restrict__ c2s_pool,
                                                     const double* __restrict__ chi_coeffs) {
  double poly[kMaxCart];
  double ang[kMaxCart];
  double px[kMaxGtoL + 1], py[kMaxGtoL + 1], pz[kMaxGtoL + 1];
  px[0] = py[0] = pz[0] = 1.0;

  double chi_total = 0.0;
  for (int s_i = 0; s_i < n_shells; ++s_i) {
    const DevChiShell& sh = shells[s_i];
    const double x = rx - sh.center[0];
    const double y = ry - sh.center[1];
    const double z = rz - sh.center[2];
    const double r2 = x * x + y * y + z * z;

    for (int k = 1; k <= sh.l; ++k) {
      px[k] = px[k - 1] * x;
      py[k] = py[k - 1] * y;
      pz[k] = pz[k - 1] * z;
    }
    int c_idx = 0;
    for (int lx = sh.l; lx >= 0; --lx) {
      for (int ly = sh.l - lx; ly >= 0; --ly) {
        poly[c_idx++] = px[lx] * py[ly] * pz[sh.l - lx - ly];
      }
    }

    if (sh.c2s_offset < 0) {
      for (int m = 0; m < sh.n_ang; ++m) ang[m] = poly[m];
    } else {
      const double* c2s = c2s_pool + sh.c2s_offset;
      for (int m = 0; m < sh.n_ang; ++m) {
        double s_val = 0.0;
        for (int c = 0; c < sh.n_cart; ++c) {
          s_val = fma(poly[c], c2s[c * sh.n_ang + m], s_val);
        }
        ang[m] = s_val;
      }
    }

    // Block contractions in groups of 8 so `exp(-alpha * r2)` is computed only once per primitive!
    for (int ic0 = 0; ic0 < sh.n_ctr; ic0 += 8) {
      const int nc_blk = (sh.n_ctr - ic0 < 8) ? (sh.n_ctr - ic0) : 8;
      double ang_dot[8];
      bool any_nonzero = false;
      for (int b_c = 0; b_c < nc_blk; ++b_c) {
        const double* cc = chi_coeffs + sh.chi_offset + (ic0 + b_c) * sh.n_ang;
        double d_val = 0.0;
        for (int m = 0; m < sh.n_ang; ++m) {
          d_val = fma(ang[m], cc[m], d_val);
        }
        ang_dot[b_c] = d_val;
        if (d_val != 0.0) any_nonzero = true;
      }
      if (!any_nonzero) continue;

      double rad_blk[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (int p = 0; p < sh.n_prim; ++p) {
        const double e = exp(-exps[sh.exp_offset + p] * r2);
        const double* cp = norm_coeffs + sh.coeff_offset + p * sh.n_ctr + ic0;
        for (int b_c = 0; b_c < nc_blk; ++b_c) {
          rad_blk[b_c] = fma(cp[b_c], e, rad_blk[b_c]);
        }
      }
      for (int b_c = 0; b_c < nc_blk; ++b_c) {
        chi_total = fma(rad_blk[b_c], ang_dot[b_c], chi_total);
      }
    }
  }
  return chi_total;
}

__device__ __forceinline__ double proposal_log_density_dev(double r2,
                                                           int n_comp,
                                                           const double* __restrict__ prop_log_w_norm,
                                                           const double* __restrict__ prop_inv_2sig2) {
  double max_lc = -1e300;
  for (int k = 0; k < n_comp; ++k) {
    const double lc = prop_log_w_norm[k] - r2 * prop_inv_2sig2[k];
    if (lc > max_lc) max_lc = lc;
  }
  double sum_e = 0.0;
  for (int k = 0; k < n_comp; ++k) {
    const double lc = prop_log_w_norm[k] - r2 * prop_inv_2sig2[k];
    sum_e += exp(lc - max_lc);
  }
  return max_lc + log(sum_e);
}

__device__ __forceinline__ double proposal_radial_cdf_dev(double r,
                                                          int n_comp,
                                                          const double* __restrict__ prop_w,
                                                          const double* __restrict__ prop_sig) {
  if (r <= 0.0) return 0.0;
  double acc = 0.0;
  for (int k = 0; k < n_comp; ++k) {
    const double x = r / prop_sig[k];
    const double c = erf(x / kSqrt2) - kSqrt2OverPi * x * exp(-0.5 * x * x);
    acc = fma(prop_w[k], c, acc);
  }
  return acc;
}

__device__ __forceinline__ double proposal_radial_inv_cdf_dev(double u,
                                                              int n_comp,
                                                              double max_sig,
                                                              const double* __restrict__ prop_w,
                                                              const double* __restrict__ prop_sig) {
  double lo = 0.0;
  double hi = 12.0 * max_sig;
  for (int it = 0; it < 48; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (proposal_radial_cdf_dev(mid, n_comp, prop_w, prop_sig) < u) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

// =============================================================================
// Kernel 1: Top-k Electron Selection, `\chi(r_j)`, `max_chi_excl` & HT Sampling
// =============================================================================

template <typename T>
__global__ void core_hole_select_electrons_kernel(std::size_t B,
                                                  int ne,
                                                  int spin_offset,
                                                  int n_spin,
                                                  int k,
                                                  int sample_electrons,
                                                  double ht_eps,
                                                  double cx,
                                                  double cy,
                                                  double cz,
                                                  int n_shells,
                                                  const DevChiShell* __restrict__ shells,
                                                  const double* __restrict__ exps,
                                                  const double* __restrict__ norm_coeffs,
                                                  const double* __restrict__ c2s_pool,
                                                  const double* __restrict__ chi_coeffs,
                                                  std::uint64_t seed,
                                                  std::uint64_t step,
                                                  const T* __restrict__ R_b_x_d,
                                                  int* __restrict__ eval_eidx_out,
                                                  double* __restrict__ eval_eweight_out,
                                                  double* __restrict__ max_excl_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  const T* Rw = R_b_x_d + b * static_cast<std::size_t>(3 * ne);

  // Single-pass top-k insertion sort by squared distance (strict `<` preserves stable tie order)
  // while tracking `max_excl = max_{m not in top-k} |chi_m|`!
  double best_d2[kMaxFastK];
  int best_m[kMaxFastK];
  double best_chi[kMaxFastK];
  int count = 0;
  double max_excl = 0.0;

  for (int m = 0; m < n_spin; ++m) {
    const int ge = spin_offset + m;
    const double rx = static_cast<double>(Rw[3 * ge + 0]);
    const double ry = static_cast<double>(Rw[3 * ge + 1]);
    const double rz = static_cast<double>(Rw[3 * ge + 2]);
    const double dx = rx - cx;
    const double dy = ry - cy;
    const double dz = rz - cz;
    const double d2 = dx * dx + dy * dy + dz * dz;
    const double chi_m =
        eval_chi_point_dev(rx, ry, rz, n_shells, shells, exps, norm_coeffs, c2s_pool, chi_coeffs);

    if (count < k) {
      int pos = count;
      while (pos > 0 && d2 < best_d2[pos - 1]) {
        best_d2[pos] = best_d2[pos - 1];
        best_m[pos] = best_m[pos - 1];
        best_chi[pos] = best_chi[pos - 1];
        --pos;
      }
      best_d2[pos] = d2;
      best_m[pos] = m;
      best_chi[pos] = chi_m;
      ++count;
    } else if (d2 < best_d2[k - 1]) {
      max_excl = fmax(max_excl, fabs(best_chi[k - 1]));
      int pos = k - 1;
      while (pos > 0 && d2 < best_d2[pos - 1]) {
        best_d2[pos] = best_d2[pos - 1];
        best_m[pos] = best_m[pos - 1];
        best_chi[pos] = best_chi[pos - 1];
        --pos;
      }
      best_d2[pos] = d2;
      best_m[pos] = m;
      best_chi[pos] = chi_m;
    } else {
      max_excl = fmax(max_excl, fabs(chi_m));
    }
  }

  max_excl_out[b] = max_excl;

  if (sample_electrons == 1) {
    double z_sum = 0.0;
    for (int j = 0; j < k; ++j) z_sum += fabs(best_chi[j]);

    double probs[kMaxFastK];
    const double inv_k = 1.0 / static_cast<double>(k);
    if (z_sum > 0.0) {
      const double inv_z = 1.0 / z_sum;
      for (int j = 0; j < k; ++j) {
        const double bp = fabs(best_chi[j]) * inv_z;
        probs[j] = (ht_eps > 0.0) ? ((1.0 - ht_eps) * bp + ht_eps * inv_k) : bp;
      }
    } else {
      for (int j = 0; j < k; ++j) probs[j] = inv_k;
    }

    const uint2 key = make_uint2(static_cast<std::uint32_t>(seed ^ 0x0C0E0001u),
                                 static_cast<std::uint32_t>((seed >> 32) ^ 0xA5A55A5Au));
    const uint4 ctr = make_uint4(static_cast<std::uint32_t>(b),
                                 static_cast<std::uint32_t>(b >> 32),
                                 static_cast<std::uint32_t>(step),
                                 static_cast<std::uint32_t>(step >> 32));
    const uint4 rv = philox4x32_10_ch(ctr, key);
    const double u_cat = u32_pair_open01_ch(rv.x, rv.y);

    int j_idx = k - 1;
    double cdf = 0.0;
    for (int j = 0; j < k; ++j) {
      cdf += probs[j];
      if (u_cat < cdf) {
        j_idx = j;
        break;
      }
    }

    const double chi_j = best_chi[j_idx];
    double ht_w = 0.0;
    if (ht_eps == 0.0) {
      if (chi_j > 0.0) ht_w = z_sum;
      else if (chi_j < 0.0) ht_w = -z_sum;
    } else if (probs[j_idx] > 0.0) {
      ht_w = chi_j / probs[j_idx];
    }

    eval_eidx_out[b] = spin_offset + best_m[j_idx];
    eval_eweight_out[b] = ht_w;
  } else {
    for (int j = 0; j < k; ++j) {
      eval_eidx_out[b * static_cast<std::size_t>(k) + static_cast<std::size_t>(j)] =
          spin_offset + best_m[j];
      eval_eweight_out[b * static_cast<std::size_t>(k) + static_cast<std::size_t>(j)] = best_chi[j];
    }
  }
}

__global__ void core_hole_build_se_groups_kernel(std::size_t b0,
                                                 std::size_t bc,
                                                 int n_eval_e,
                                                 int n_pts,
                                                 const int* __restrict__ eval_eidx,
                                                 int* __restrict__ group_walker_out,
                                                 int* __restrict__ group_elec_out,
                                                 int* __restrict__ group_q_offsets_out) {
  const std::size_t num_groups = bc * static_cast<std::size_t>(n_eval_e);
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g > num_groups) return;
  group_q_offsets_out[g] = static_cast<int>(g * static_cast<std::size_t>(n_pts));
  if (g == num_groups) return;
  const std::size_t b_rel = g / static_cast<std::size_t>(n_eval_e);
  const std::size_t e_slot = g - b_rel * static_cast<std::size_t>(n_eval_e);
  group_walker_out[g] = static_cast<int>(b_rel);
  group_elec_out[g] = eval_eidx[(b0 + b_rel) * static_cast<std::size_t>(n_eval_e) + e_slot];
}

// =============================================================================
// Kernel 2: Build Displaced Walker Coordinates & `w_pt * \chi(r')`
// =============================================================================

template <typename T>
__global__ void core_hole_build_points_kernel(std::size_t b0,
                                              std::size_t bc,
                                              int ne,
                                              int n_eval_e,
                                              int n_pts,
                                              int estimator_kind,
                                              int n_rad,
                                              int n_ang,
                                              bool antithetic,
                                              double cx,
                                              double cy,
                                              double cz,
                                              const double* __restrict__ rad_r,
                                              const double* __restrict__ rad_w,
                                              const double* __restrict__ ang_pts,
                                              int n_prop_comp,
                                              double prop_max_sig,
                                              const double* __restrict__ prop_w,
                                              const double* __restrict__ prop_cdf,
                                              const double* __restrict__ prop_sig,
                                              const double* __restrict__ prop_log_w_norm,
                                              const double* __restrict__ prop_inv_2sig2,
                                              int n_shells,
                                              const DevChiShell* __restrict__ shells,
                                              const double* __restrict__ exps,
                                              const double* __restrict__ norm_coeffs,
                                              const double* __restrict__ c2s_pool,
                                              const double* __restrict__ chi_coeffs,
                                              const T* __restrict__ R_b_x_d,
                                              const int* __restrict__ eval_eidx,
                                              const double* __restrict__ fixed_so3_rots_f64,
                                              std::uint64_t seed,
                                              std::uint64_t step,
                                              T* __restrict__ R_disp_out,
                                              T* __restrict__ move_pos_3_out,
                                              int* __restrict__ move_group_out,
                                              double* __restrict__ point_wchi_out) {
  const std::size_t pts_per_w = static_cast<std::size_t>(n_eval_e) * static_cast<std::size_t>(n_pts);
  const std::size_t total_q = bc * pts_per_w;
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total_q) return;

  const std::size_t b_rel = q / pts_per_w;
  const std::size_t rem = q - b_rel * pts_per_w;
  const int e_slot = static_cast<int>(rem / static_cast<std::size_t>(n_pts));
  const int p_idx = static_cast<int>(rem - static_cast<std::size_t>(e_slot) * static_cast<std::size_t>(n_pts));
  const std::size_t b = b0 + b_rel;

  double rx = cx, ry = cy, rz = cz;
  double w_pt = 0.0;

  if (estimator_kind == 0) {
    // Gauss-Laguerre quadrature x SO(3)-rotated spherical design
    const int ir = p_idx / n_ang;
    const int ia = p_idx - ir * n_ang;
    const std::size_t rot_uid =
        (b * static_cast<std::size_t>(n_eval_e) + static_cast<std::size_t>(e_slot)) *
            static_cast<std::size_t>(n_rad) +
        static_cast<std::size_t>(ir);

    double rot[9];
    if (fixed_so3_rots_f64 != nullptr) {
      const double* src = fixed_so3_rots_f64 + rot_uid * 9ULL;
#pragma unroll
      for (int i = 0; i < 9; ++i) rot[i] = src[i];
    } else {
      sample_so3_philox_ch(seed ^ 0x0C0E0002ULL, step, rot_uid, rot);
    }

    const double ux = ang_pts[3 * ia + 0];
    const double uy = ang_pts[3 * ia + 1];
    const double uz = ang_pts[3 * ia + 2];
    const double r_rad = rad_r[ir];
    rx = cx + r_rad * (rot[0] * ux + rot[1] * uy + rot[2] * uz);
    ry = cy + r_rad * (rot[3] * ux + rot[4] * uy + rot[5] * uz);
    rz = cz + r_rad * (rot[6] * ux + rot[7] * uy + rot[8] * uz);
    w_pt = rad_w[ir];
  } else if (estimator_kind == 2) {
    // Stratified radial inverse-CDF x SO(3)-rotated spherical design
    const int ir = p_idx / n_ang;
    const int ia = p_idx - ir * n_ang;
    const std::size_t shell_uid =
        (b * static_cast<std::size_t>(n_eval_e) + static_cast<std::size_t>(e_slot)) *
            static_cast<std::size_t>(n_rad) +
        static_cast<std::size_t>(ir);

    const uint2 key_r = make_uint2(static_cast<std::uint32_t>(seed ^ 0x0C0E0003u),
                                   static_cast<std::uint32_t>((seed >> 32) ^ 0x3C6EF372u));
    const uint4 ctr_r = make_uint4(static_cast<std::uint32_t>(shell_uid),
                                   static_cast<std::uint32_t>(shell_uid >> 32),
                                   static_cast<std::uint32_t>(step),
                                   static_cast<std::uint32_t>(step >> 32));
    const uint4 rv = philox4x32_10_ch(ctr_r, key_r);
    const double u_rad =
        (static_cast<double>(ir) + u32_pair_open01_ch(rv.x, rv.y)) / static_cast<double>(n_rad);
    const double r_rad = proposal_radial_inv_cdf_dev(u_rad, n_prop_comp, prop_max_sig, prop_w, prop_sig);

    double rot[9];
    if (fixed_so3_rots_f64 != nullptr) {
      const double* src = fixed_so3_rots_f64 + shell_uid * 9ULL;
#pragma unroll
      for (int i = 0; i < 9; ++i) rot[i] = src[i];
    } else {
      sample_so3_philox_ch(seed ^ 0x0C0E0004ULL, step, shell_uid, rot);
    }

    const double ux = ang_pts[3 * ia + 0];
    const double uy = ang_pts[3 * ia + 1];
    const double uz = ang_pts[3 * ia + 2];
    rx = cx + r_rad * (rot[0] * ux + rot[1] * uy + rot[2] * uz);
    ry = cy + r_rad * (rot[3] * ux + rot[4] * uy + rot[5] * uz);
    rz = cz + r_rad * (rot[6] * ux + rot[7] * uy + rot[8] * uz);
    const double log_q = proposal_log_density_dev(r_rad * r_rad, n_prop_comp, prop_log_w_norm, prop_inv_2sig2);
    w_pt = exp(-log_q) / static_cast<double>(n_pts);
  } else {
    // Unbiased Gaussian-mixture importance sampling (with optional antithetic pairs)
    const int half_m = antithetic ? (n_pts / 2) : n_pts;
    const int m_pair = (antithetic && p_idx >= half_m) ? (p_idx - half_m) : p_idx;
    const double sgn = (antithetic && p_idx >= half_m) ? -1.0 : 1.0;

    const std::size_t sample_uid =
        (b * static_cast<std::size_t>(n_eval_e) + static_cast<std::size_t>(e_slot)) *
            static_cast<std::size_t>(half_m) +
        static_cast<std::size_t>(m_pair);

    const uint2 key_s = make_uint2(static_cast<std::uint32_t>(seed ^ 0x0C0E0005u),
                                   static_cast<std::uint32_t>((seed >> 32) ^ 0x9E3779B9u));
    const uint4 c0 = make_uint4(static_cast<std::uint32_t>(sample_uid * 2ULL + 0ULL),
                                static_cast<std::uint32_t>((sample_uid * 2ULL + 0ULL) >> 32),
                                static_cast<std::uint32_t>(step),
                                static_cast<std::uint32_t>(step >> 32));
    const uint4 c1 = make_uint4(static_cast<std::uint32_t>(sample_uid * 2ULL + 1ULL),
                                static_cast<std::uint32_t>((sample_uid * 2ULL + 1ULL) >> 32),
                                static_cast<std::uint32_t>(step),
                                static_cast<std::uint32_t>(step >> 32));
    const uint4 r0 = philox4x32_10_ch(c0, key_s);
    const uint4 r1 = philox4x32_10_ch(c1, key_s);

    const double u_cat = u32_pair_open01_ch(r0.x, r0.y);
    int comp = n_prop_comp - 1;
    for (int k = 0; k < n_prop_comp; ++k) {
      if (u_cat < prop_cdf[k]) {
        comp = k;
        break;
      }
    }
    const double sig = prop_sig[comp];

    // 3 standard normals from Box-Muller using remaining 3 pairs (r0.z/w, r1.x/y, r1.z/w + extra)
    const uint4 c2 = make_uint4(static_cast<std::uint32_t>(sample_uid * 2ULL + 0x80000000ULL),
                                static_cast<std::uint32_t>((sample_uid * 2ULL + 0x80000000ULL) >> 32),
                                static_cast<std::uint32_t>(step),
                                static_cast<std::uint32_t>(step >> 32));
    const uint4 r2 = philox4x32_10_ch(c2, key_s);

    const double u0 = u32_pair_open01_ch(r0.z, r0.w);
    const double u1 = u32_pair_open01_ch(r1.x, r1.y);
    const double u2 = u32_pair_open01_ch(r1.z, r1.w);
    const double u3 = u32_pair_open01_ch(r2.x, r2.y);

    const double m0 = sqrt(-2.0 * log(u0));
    const double m1 = sqrt(-2.0 * log(u2));
    double s0 = 0.0, cs0 = 0.0, s1 = 0.0, cs1 = 0.0;
    sincos(kTwoPi * u1, &s0, &cs0);
    sincos(kTwoPi * u3, &s1, &cs1);

    const double ux = sgn * sig * (m0 * cs0);
    const double uy = sgn * sig * (m0 * s0);
    const double uz = sgn * sig * (m1 * cs1);

    rx = cx + ux;
    ry = cy + uy;
    rz = cz + uz;
    const double r2_u = ux * ux + uy * uy + uz * uz;
    const double log_q = proposal_log_density_dev(r2_u, n_prop_comp, prop_log_w_norm, prop_inv_2sig2);
    w_pt = exp(-log_q) / static_cast<double>(n_pts);
  }

  const double chi_p =
      eval_chi_point_dev(rx, ry, rz, n_shells, shells, exps, norm_coeffs, c2s_pool, chi_coeffs);
  point_wchi_out[q] = w_pt * chi_p;

  if (R_disp_out != nullptr) {
    const int D = 3 * ne;
    const T* R_src = R_b_x_d + b * static_cast<std::size_t>(D);
    T* R_dst = R_disp_out + q * static_cast<std::size_t>(D);
    for (int d = 0; d < D; ++d) {
      R_dst[d] = R_src[d];
    }
    const int e_global = eval_eidx[b * static_cast<std::size_t>(n_eval_e) + static_cast<std::size_t>(e_slot)];
    R_dst[3 * e_global + 0] = static_cast<T>(rx);
    R_dst[3 * e_global + 1] = static_cast<T>(ry);
    R_dst[3 * e_global + 2] = static_cast<T>(rz);
  }
  if (move_pos_3_out != nullptr) {
    move_pos_3_out[q * 3 + 0] = static_cast<T>(rx);
    move_pos_3_out[q * 3 + 1] = static_cast<T>(ry);
    move_pos_3_out[q * 3 + 2] = static_cast<T>(rz);
  }
  if (move_group_out != nullptr) {
    move_group_out[q] = static_cast<int>(b_rel * static_cast<std::size_t>(n_eval_e) +
                                         static_cast<std::size_t>(e_slot));
  }
}

// =============================================================================
// Kernel 3: Per-Walker FP64 Accumulation of `N_L(R)` & Optional `E_tot += lam * N_L`
// =============================================================================

template <typename T>
__global__ void core_hole_reduce_walkers_kernel(std::size_t b0,
                                                std::size_t bc,
                                                int n_eval_e,
                                                int n_pts,
                                                double log_ratio_clip,
                                                double lam,
                                                const T* __restrict__ denom_sign,
                                                const T* __restrict__ denom_log_abs,
                                                const T* __restrict__ num_sign,
                                                const T* __restrict__ num_log_abs,
                                                const double* __restrict__ eval_eweight,
                                                const double* __restrict__ point_wchi,
                                                double* __restrict__ n_local_f64_out,
                                                T* __restrict__ n_local_t_out,
                                                T* __restrict__ add_to_energy_inout) {
  const std::size_t b_rel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b_rel >= bc) return;
  const std::size_t b = b0 + b_rel;

  const double den_s = static_cast<double>(denom_sign[b]);
  const double den_la = static_cast<double>(denom_log_abs[b]);

  double n_l = 0.0;
  if (isfinite(den_s) && den_s != 0.0 && isfinite(den_la)) {
    const std::size_t pts_per_w = static_cast<std::size_t>(n_eval_e) * static_cast<std::size_t>(n_pts);
    const std::size_t q_base = b_rel * pts_per_w;
    for (int e_slot = 0; e_slot < n_eval_e; ++e_slot) {
      const double e_w = eval_eweight[b * static_cast<std::size_t>(n_eval_e) + static_cast<std::size_t>(e_slot)];
      if (e_w == 0.0) continue;
      double integral = 0.0;
      const std::size_t q_e = q_base + static_cast<std::size_t>(e_slot) * static_cast<std::size_t>(n_pts);
      for (int p = 0; p < n_pts; ++p) {
        const std::size_t qi = q_e + static_cast<std::size_t>(p);
        const double ns = static_cast<double>(num_sign[qi]);
        const double nla = static_cast<double>(num_log_abs[qi]);
        if (!isfinite(ns) || !isfinite(nla)) continue;
        const double s_rat = ns * den_s;
        if (s_rat == 0.0 || !isfinite(s_rat)) continue;
        double dlog = nla - den_la;
        if (log_ratio_clip > 0.0) {
          dlog = fmin(dlog, log_ratio_clip);
        }
        const double rat = (s_rat > 0.0 ? 1.0 : -1.0) * exp(dlog);
        integral = fma(point_wchi[qi], rat, integral);
      }
      n_l = fma(e_w, integral, n_l);
    }
  }

  if (n_local_f64_out != nullptr) n_local_f64_out[b] = n_l;
  if (n_local_t_out != nullptr) n_local_t_out[b] = static_cast<T>(n_l);
  if (add_to_energy_inout != nullptr && lam != 0.0) {
    add_to_energy_inout[b] = static_cast<T>(static_cast<double>(add_to_energy_inout[b]) + lam * n_l);
  }
}

// =============================================================================
// Kernel 4: Two-Pass IEEE FP64 Summary Reduction (Zero Cancellation, 40 B D2H)
// =============================================================================

template <typename T>
__global__ void core_hole_reduce_summary_kernel(std::size_t B,
                                                const T* __restrict__ d_e_h,
                                                const double* __restrict__ d_n_chi,
                                                const double* __restrict__ d_max_excl,
                                                double* __restrict__ out5) {
  __shared__ double s_e[256];
  __shared__ double s_n[256];
  __shared__ double s_ex[256];
  __shared__ double s_means[2];

  const unsigned int tid = threadIdx.x;
  double acc_e = 0.0;
  double acc_n = 0.0;
  double max_ex = 0.0;
  for (std::size_t b = tid; b < B; b += blockDim.x) {
    if (d_e_h != nullptr) acc_e += static_cast<double>(d_e_h[b]);
    if (d_n_chi != nullptr) acc_n += d_n_chi[b];
    if (d_max_excl != nullptr) max_ex = fmax(max_ex, d_max_excl[b]);
  }
  s_e[tid] = acc_e;
  s_n[tid] = acc_n;
  s_ex[tid] = max_ex;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      s_e[tid] += s_e[tid + s];
      s_n[tid] += s_n[tid + s];
      s_ex[tid] = fmax(s_ex[tid], s_ex[tid + s]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    const double inv_b = (B > 0) ? (1.0 / static_cast<double>(B)) : 0.0;
    s_means[0] = s_e[0] * inv_b;
    s_means[1] = s_n[0] * inv_b;
    out5[0] = s_means[0];
    out5[2] = s_means[1];
    out5[4] = s_ex[0];
  }
  __syncthreads();

  const double mean_e = s_means[0];
  const double mean_n = s_means[1];
  double var_e = 0.0;
  double var_n = 0.0;
  for (std::size_t b = tid; b < B; b += blockDim.x) {
    if (d_e_h != nullptr) {
      const double de = static_cast<double>(d_e_h[b]) - mean_e;
      var_e = fma(de, de, var_e);
    }
    if (d_n_chi != nullptr) {
      const double dn = d_n_chi[b] - mean_n;
      var_n = fma(dn, dn, var_n);
    }
  }
  s_e[tid] = var_e;
  s_n[tid] = var_n;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      s_e[tid] += s_e[tid + s];
      s_n[tid] += s_n[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double inv_b = (B > 0) ? (1.0 / static_cast<double>(B)) : 0.0;
    out5[1] = s_e[0] * inv_b;
    out5[3] = s_n[0] * inv_b;
  }
}

}  // namespace

// =============================================================================
// `GpuCoreHoleProjector<T>` Implementation
// =============================================================================

template <typename T>
struct GpuCoreHoleProjector<T>::Impl {
  ham::CoreHoleProjector cpu_proj;

  int ne = 0;
  int spin_offset = 0;
  int n_spin = 0;
  int k = 0;
  int n_eval_e = 0;
  int n_pts = 0;
  int estimator_kind = 0;
  int n_rad = 0;
  int n_ang = 0;
  int sample_electrons = 0;
  bool antithetic = true;
  double ht_eps = 0.01;
  double log_ratio_clip = 50.0;
  double center[3]{0.0, 0.0, 0.0};

  int n_shells = 0;
  DeviceBuffer<DevChiShell> d_shells;
  DeviceBuffer<double> d_exps;
  DeviceBuffer<double> d_norm_coeffs;
  DeviceBuffer<double> d_c2s_pool;
  DeviceBuffer<double> d_chi_coeffs;

  DeviceBuffer<double> d_rad_r;
  DeviceBuffer<double> d_rad_w;
  DeviceBuffer<double> d_ang_pts;

  int n_prop_comp = 0;
  double prop_max_sig = 0.0;
  DeviceBuffer<double> d_prop_w;
  DeviceBuffer<double> d_prop_cdf;
  DeviceBuffer<double> d_prop_sig;
  DeviceBuffer<double> d_prop_log_w_norm;
  DeviceBuffer<double> d_prop_inv_2sig2;

  Impl(const SystemSpec& sys, ham::CoreOrbitalSpec orbital, ham::CoreHoleOptions opts)
      : cpu_proj(sys, std::move(orbital), opts) {}
};

template <typename T>
GpuCoreHoleProjector<T>::GpuCoreHoleProjector(const SystemSpec& sys,
                                              ham::CoreOrbitalSpec orbital,
                                              ham::CoreHoleOptions opts,
                                              std::size_t max_quad_batch)
    : impl_(std::make_unique<Impl>(sys, std::move(orbital), opts)),
      max_quad_batch_(max_quad_batch > 0 ? max_quad_batch : 131072) {
  upload_tables();
}

template <typename T>
GpuCoreHoleProjector<T>::~GpuCoreHoleProjector() = default;

template <typename T>
GpuCoreHoleProjector<T>::GpuCoreHoleProjector(GpuCoreHoleProjector&&) noexcept = default;

template <typename T>
GpuCoreHoleProjector<T>& GpuCoreHoleProjector<T>::operator=(GpuCoreHoleProjector&&) noexcept = default;

template <typename T>
const SystemSpec& GpuCoreHoleProjector<T>::system() const noexcept {
  return impl_->cpu_proj.system();
}

template <typename T>
const ham::CoreHoleProjector& GpuCoreHoleProjector<T>::cpu_projector() const noexcept {
  return impl_->cpu_proj;
}

template <typename T>
const ham::CoreHoleOptions& GpuCoreHoleProjector<T>::options() const noexcept {
  return impl_->cpu_proj.options();
}

template <typename T>
int GpuCoreHoleProjector<T>::k_electrons() const noexcept {
  return impl_->k;
}

template <typename T>
int GpuCoreHoleProjector<T>::n_eval_electrons() const noexcept {
  return impl_->n_eval_e;
}

template <typename T>
int GpuCoreHoleProjector<T>::n_points_per_electron() const noexcept {
  return impl_->n_pts;
}

template <typename T>
void GpuCoreHoleProjector<T>::upload_tables() {
  const auto& cp = impl_->cpu_proj;
  const auto& opts = cp.options();
  const auto& orb = cp.orbital();

  impl_->ne = static_cast<int>(cp.system().num_electrons());
  impl_->spin_offset = cp.spin_offset();
  impl_->n_spin = cp.n_spin();
  impl_->k = cp.k_electrons();
  if (impl_->k > kMaxFastK) {
    throw std::invalid_argument(
        "GpuCoreHoleProjector: num_electrons k exceeds kernel register cap (32)");
  }
  impl_->n_eval_e = cp.n_eval_electrons();
  impl_->n_pts = cp.n_points_per_electron();
  impl_->estimator_kind = static_cast<int>(opts.estimator);
  impl_->n_rad = opts.num_radial;
  impl_->n_ang = opts.num_angular;
  impl_->sample_electrons = opts.sample_electrons;
  impl_->antithetic = opts.antithetic;
  impl_->ht_eps = opts.ht_eps;
  impl_->log_ratio_clip = opts.log_ratio_clip;
  impl_->center[0] = orb.center[0];
  impl_->center[1] = orb.center[1];
  impl_->center[2] = orb.center[2];

  // Upload active GTO shells & packed chi AO coefficients (skipping identically zero shells):
  const bool is_cart = orb.basis.is_cartesian();
  std::vector<DevChiShell> h_shells;
  std::vector<double> h_exps;
  std::vector<double> h_coeffs;
  std::vector<double> h_c2s;
  std::vector<double> h_chi;
  std::array<int, kMaxGtoL + 1> c2s_offsets;
  c2s_offsets.fill(-1);

  if (!is_cart) {
    for (int l = 0; l <= kMaxGtoL; ++l) {
      std::size_t nc = 0, ns = 0;
      const double* ptr = ham::detail::raw_cart2sph_sp(l, nc, ns);
      c2s_offsets[static_cast<std::size_t>(l)] = static_cast<int>(h_c2s.size());
      h_c2s.insert(h_c2s.end(), ptr, ptr + nc * ns);
    }
  }

  std::size_t ao_cursor = 0;
  for (const auto& sh : orb.basis.shells()) {
    const int n_cart = (sh.l + 1) * (sh.l + 2) / 2;
    const int n_ang = is_cart ? n_cart : (2 * sh.l + 1);
    const std::size_t n_ao_sh = sh.n_ctr * static_cast<std::size_t>(n_ang);

    bool any_nonzero = false;
    for (std::size_t j = 0; j < n_ao_sh && ao_cursor + j < orb.coeff.size(); ++j) {
      if (orb.coeff[ao_cursor + j] != 0.0) {
        any_nonzero = true;
        break;
      }
    }
    if (any_nonzero) {
      DevChiShell ds{};
      ds.center[0] = sh.center[0];
      ds.center[1] = sh.center[1];
      ds.center[2] = sh.center[2];
      ds.l = sh.l;
      ds.n_prim = static_cast<int>(sh.n_prim);
      ds.n_ctr = static_cast<int>(sh.n_ctr);
      ds.n_cart = n_cart;
      ds.n_ang = n_ang;
      ds.exp_offset = static_cast<int>(h_exps.size());
      ds.coeff_offset = static_cast<int>(h_coeffs.size());
      ds.c2s_offset = is_cart ? -1 : c2s_offsets[static_cast<std::size_t>(sh.l)];
      ds.chi_offset = static_cast<int>(h_chi.size());
      h_exps.insert(h_exps.end(), sh.exponents.begin(), sh.exponents.end());
      h_coeffs.insert(h_coeffs.end(), sh.norm_coeffs.begin(), sh.norm_coeffs.end());
      h_chi.insert(h_chi.end(), orb.coeff.begin() + static_cast<std::ptrdiff_t>(ao_cursor),
                   orb.coeff.begin() + static_cast<std::ptrdiff_t>(ao_cursor + n_ao_sh));
      h_shells.push_back(ds);
    }
    ao_cursor += n_ao_sh;
  }

  impl_->n_shells = static_cast<int>(h_shells.size());
  if (!h_shells.empty()) impl_->d_shells.upload(h_shells.data(), h_shells.size());
  if (!h_exps.empty()) impl_->d_exps.upload(h_exps.data(), h_exps.size());
  if (!h_coeffs.empty()) impl_->d_norm_coeffs.upload(h_coeffs.data(), h_coeffs.size());
  if (!h_c2s.empty()) impl_->d_c2s_pool.upload(h_c2s.data(), h_c2s.size());
  if (!h_chi.empty()) impl_->d_chi_coeffs.upload(h_chi.data(), h_chi.size());

  // Quadrature / spherical design tables:
  if (!cp.rad_r().empty()) impl_->d_rad_r.upload(cp.rad_r().data(), cp.rad_r().size());
  if (!cp.rad_w().empty()) impl_->d_rad_w.upload(cp.rad_w().data(), cp.rad_w().size());
  if (!cp.ang_pts().empty()) impl_->d_ang_pts.upload(cp.ang_pts().data(), cp.ang_pts().size());

  // Gaussian mixture proposal tables (for importance & stratified):
  if (!cp.proposal().empty()) {
    const auto& prop = cp.proposal();
    const std::size_t K = prop.num_components();
    impl_->n_prop_comp = static_cast<int>(K);
    std::vector<double> h_cdf(K, 0.0);
    std::vector<double> h_log_wn(K, 0.0);
    std::vector<double> h_inv2s2(K, 0.0);
    double acc = 0.0;
    double max_s = 0.0;
    for (std::size_t i = 0; i < K; ++i) {
      acc += prop.weights[i];
      h_cdf[i] = acc;
      const double s2 = prop.sigmas[i] * prop.sigmas[i];
      h_log_wn[i] = std::log(prop.weights[i]) - 1.5 * std::log(kTwoPi * s2);
      h_inv2s2[i] = 1.0 / (2.0 * s2);
      if (prop.sigmas[i] > max_s) max_s = prop.sigmas[i];
    }
    h_cdf.back() = 1.0;
    impl_->prop_max_sig = max_s;
    impl_->d_prop_w.upload(prop.weights.data(), K);
    impl_->d_prop_cdf.upload(h_cdf.data(), K);
    impl_->d_prop_sig.upload(prop.sigmas.data(), K);
    impl_->d_prop_log_w_norm.upload(h_log_wn.data(), K);
    impl_->d_prop_inv_2sig2.upload(h_inv2s2.data(), K);
  }
}

template <typename T>
void GpuCoreHoleProjector<T>::eval_batch(CudaContext& ctx,
                                         std::size_t batch_size,
                                         const T* d_R_b_x_d,
                                         const T* d_denom_sign,
                                         const T* d_denom_log_abs,
                                         const GpuLogPsiBatchFn<T>& log_psi_fn,
                                         std::uint64_t base_seed,
                                         std::uint64_t step,
                                         double lam,
                                         double* d_n_local_f64_out,
                                         T* d_n_local_t_out,
                                         double* d_max_excl_f64_out,
                                         T* d_add_to_energy,
                                         const double* d_fixed_so3_rotations_f64,
                                         const GpuSingleElectronBatchFn<T>& se_fn) const {
  if (batch_size == 0) return;
  if (!log_psi_fn) {
    throw std::invalid_argument("GpuCoreHoleProjector::eval_batch: log_psi_fn is empty");
  }
  ctx.bind_device();

  const std::size_t D = static_cast<std::size_t>(3 * impl_->ne);
  const std::size_t pts_per_w =
      static_cast<std::size_t>(impl_->n_eval_e) * static_cast<std::size_t>(impl_->n_pts);

  DeviceArenaScope scope(ctx.arena());

  // 0. Ensure denominator `(d_sign, d_log_abs)` exists (zero extra pass if already cached!):
  const T* den_s_ptr = d_denom_sign;
  const T* den_la_ptr = d_denom_log_abs;
  if (den_s_ptr == nullptr || den_la_ptr == nullptr) {
    T* tmp_s = ctx.arena().alloc<T>(batch_size);
    T* tmp_la = ctx.arena().alloc<T>(batch_size);
    log_psi_fn(ctx, batch_size, d_R_b_x_d, tmp_s, tmp_la);
    den_s_ptr = tmp_s;
    den_la_ptr = tmp_la;
  }

  // 1. Select top-k electrons (or HT sample 1 electron), evaluate `\chi(r_j)` and `max_chi_excl`:
  int* d_eval_eidx = ctx.arena().alloc<int>(batch_size * static_cast<std::size_t>(impl_->n_eval_e));
  double* d_eval_eweight =
      ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->n_eval_e));
  double* d_max_excl =
      (d_max_excl_f64_out != nullptr) ? d_max_excl_f64_out : ctx.arena().alloc<double>(batch_size);

  constexpr unsigned int kThreads = 256;
  const unsigned int w_blocks = static_cast<unsigned int>((batch_size + kThreads - 1) / kThreads);
  core_hole_select_electrons_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, impl_->ne, impl_->spin_offset, impl_->n_spin, impl_->k,
      impl_->sample_electrons, impl_->ht_eps,
      impl_->center[0], impl_->center[1], impl_->center[2],
      impl_->n_shells, impl_->d_shells.data(), impl_->d_exps.data(),
      impl_->d_norm_coeffs.data(), impl_->d_c2s_pool.data(), impl_->d_chi_coeffs.data(),
      base_seed, step, d_R_b_x_d, d_eval_eidx, d_eval_eweight, d_max_excl);

  // 2. Chunk walkers so `bc * pts_per_w <= max_quad_batch_` — ZERO host sync between chunks!
  const bool use_se = static_cast<bool>(se_fn);
  const std::size_t bc_max = std::max<std::size_t>(1, max_quad_batch_ / std::max<std::size_t>(1, pts_per_w));
  for (std::size_t b0 = 0; b0 < batch_size; b0 += bc_max) {
    const std::size_t bc = std::min(bc_max, batch_size - b0);
    const std::size_t chunk_evals = bc * pts_per_w;

    DeviceArenaScope chunk_scope(ctx.arena());
    T* d_R_disp = use_se ? nullptr : ctx.arena().alloc<T>(chunk_evals * D);
    T* d_move_pos_3 = use_se ? ctx.arena().alloc<T>(chunk_evals * 3) : nullptr;
    int* d_move_group = use_se ? ctx.arena().alloc<int>(chunk_evals) : nullptr;
    T* d_num_sign = ctx.arena().alloc<T>(chunk_evals);
    T* d_num_log_abs = ctx.arena().alloc<T>(chunk_evals);
    double* d_point_wchi = ctx.arena().alloc<double>(chunk_evals);

    const unsigned int q_blocks = static_cast<unsigned int>((chunk_evals + kThreads - 1) / kThreads);
    core_hole_build_points_kernel<T><<<q_blocks, kThreads, 0, ctx.stream()>>>(
        b0, bc, impl_->ne, impl_->n_eval_e, impl_->n_pts,
        impl_->estimator_kind, impl_->n_rad, impl_->n_ang, impl_->antithetic,
        impl_->center[0], impl_->center[1], impl_->center[2],
        impl_->d_rad_r.data(), impl_->d_rad_w.data(), impl_->d_ang_pts.data(),
        impl_->n_prop_comp, impl_->prop_max_sig,
        impl_->d_prop_w.data(), impl_->d_prop_cdf.data(), impl_->d_prop_sig.data(),
        impl_->d_prop_log_w_norm.data(), impl_->d_prop_inv_2sig2.data(),
        impl_->n_shells, impl_->d_shells.data(), impl_->d_exps.data(),
        impl_->d_norm_coeffs.data(), impl_->d_c2s_pool.data(), impl_->d_chi_coeffs.data(),
        d_R_b_x_d, d_eval_eidx, d_fixed_so3_rotations_f64, base_seed, step,
        d_R_disp, d_move_pos_3, d_move_group, d_point_wchi);

    // Batched wavefunction forward evaluation across all displaced walkers in this chunk:
    if (use_se) {
      const std::size_t num_groups = bc * static_cast<std::size_t>(impl_->n_eval_e);
      int* d_group_walker = ctx.arena().alloc<int>(num_groups);
      int* d_group_elec = ctx.arena().alloc<int>(num_groups);
      int* d_group_q_offsets = ctx.arena().alloc<int>(num_groups + 1);
      const unsigned int g_blocks = static_cast<unsigned int>((num_groups + 1 + kThreads - 1) / kThreads);
      core_hole_build_se_groups_kernel<<<g_blocks, kThreads, 0, ctx.stream()>>>(
          b0, bc, impl_->n_eval_e, impl_->n_pts, d_eval_eidx,
          d_group_walker, d_group_elec, d_group_q_offsets);
      se_fn(ctx, bc, d_R_b_x_d + b0 * D, num_groups, chunk_evals,
            d_group_walker, d_group_elec, d_group_q_offsets, d_move_group,
            d_move_pos_3, d_num_sign, d_num_log_abs);
    } else {
      log_psi_fn(ctx, chunk_evals, d_R_disp, d_num_sign, d_num_log_abs);
    }

    // Reduce displaced evaluations into per-walker `N_L(R_b)` and optionally add `lam * N_L`:
    const unsigned int c_blocks = static_cast<unsigned int>((bc + kThreads - 1) / kThreads);
    core_hole_reduce_walkers_kernel<T><<<c_blocks, kThreads, 0, ctx.stream()>>>(
        b0, bc, impl_->n_eval_e, impl_->n_pts, impl_->log_ratio_clip, lam,
        den_s_ptr, den_la_ptr, d_num_sign, d_num_log_abs,
        d_eval_eweight, d_point_wchi,
        d_n_local_f64_out, d_n_local_t_out, d_add_to_energy);
  }
}

template <typename T>
ham::CoreHoleBatchSummary GpuCoreHoleProjector<T>::summarize_batch_device(
    CudaContext& ctx,
    std::size_t batch_size,
    const T* d_e_h,
    const double* d_n_chi_f64,
    const double* d_max_excl_f64,
    double lam) {
  ham::CoreHoleBatchSummary out;
  out.lam = lam;
  if (batch_size == 0) return out;
  ctx.bind_device();

  DeviceArenaScope scope(ctx.arena());
  double* d_out5 = ctx.arena().alloc<double>(5);
  core_hole_reduce_summary_kernel<T><<<1, 256, 0, ctx.stream()>>>(
      batch_size, d_e_h, d_n_chi_f64, d_max_excl_f64, d_out5);

  double* h_out5 = ctx.staging_ptr<double>(5);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_out5, d_out5, 5 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  out.e_h = h_out5[0];
  out.var_e_h = h_out5[1];
  out.n_chi = h_out5[2];
  out.var_lam_n = lam * lam * h_out5[3];
  out.max_chi_excl = h_out5[4];
  return out;
}

template class GpuCoreHoleProjector<float>;
template class GpuCoreHoleProjector<double>;

}  // namespace ferminet::cuda
