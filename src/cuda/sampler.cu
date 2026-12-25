#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/core/rng.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace {

constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr double kMaxSafeAbsLpDev = 1.0e30;
constexpr double kMaxSafeAbsForceDev = 1.0e15;

__device__ __forceinline__ bool lp_is_safe_dev(double lp) {
  return isfinite(lp) && (fabs(lp) < kMaxSafeAbsLpDev);
}

__device__ __forceinline__ bool force_elem_is_safe_dev(double f) {
  return isfinite(f) && (fabs(f) < kMaxSafeAbsForceDev);
}
__device__ __forceinline__ double warp_sum_f64_smp(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullWarpMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ std::uint64_t warp_sum_u64_smp(std::uint64_t val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullWarpMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ uint4 philox4x32_10_smp(uint4 ctr, uint2 key) {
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

__device__ __forceinline__ double u32_pair_open01_smp(std::uint32_t lo, std::uint32_t hi) {
  const std::uint64_t u53 = ((static_cast<std::uint64_t>(hi) << 32) | lo) >> 11;
  return (static_cast<double>(u53) + 0.5) * 0x1.0p-53;
}

struct DevPhiloxStream {
  uint2 key;
  std::uint64_t walker_id;
  std::uint64_t step_tag;
  std::uint32_t draw_idx;
  bool has_cached_norm;
  double cached_norm;

  __device__ __forceinline__ DevPhiloxStream(std::uint64_t seed, std::uint64_t step_t, std::uint64_t wid)
      : key(make_uint2(static_cast<std::uint32_t>(seed ^ 0x9E3779B9u),
                       static_cast<std::uint32_t>((seed >> 32) ^ 0x7F4A7C15u))),
        walker_id(wid),
        step_tag(step_t),
        draw_idx(0),
        has_cached_norm(false),
        cached_norm(0.0) {}

  __device__ __forceinline__ void next_u01_pair(double& u1, double& u2) {
    const uint4 ctr = make_uint4(
        static_cast<std::uint32_t>(walker_id), static_cast<std::uint32_t>(walker_id >> 32),
        static_cast<std::uint32_t>(step_tag ^ (static_cast<std::uint64_t>(draw_idx) * 0xBF58476D1CE4E5B9ULL)),
        static_cast<std::uint32_t>((step_tag >> 32) + draw_idx));
    ++draw_idx;
    const uint4 r = philox4x32_10_smp(ctr, key);
    u1 = u32_pair_open01_smp(r.x, r.y);
    u2 = u32_pair_open01_smp(r.z, r.w);
  }

  __device__ __forceinline__ double uniform_01() {
    double u1 = 0.0, u2 = 0.0;
    next_u01_pair(u1, u2);
    return u1;
  }

  __device__ __forceinline__ double u01_at(std::uint32_t d_idx) const {
    const uint4 ctr =
        make_uint4(static_cast<std::uint32_t>(walker_id), static_cast<std::uint32_t>(walker_id >> 32),
                   static_cast<std::uint32_t>(step_tag ^ (static_cast<std::uint64_t>(d_idx) * 0xBF58476D1CE4E5B9ULL)),
                   static_cast<std::uint32_t>((step_tag >> 32) + d_idx));
    const uint4 r = philox4x32_10_smp(ctr, key);
    return u32_pair_open01_smp(r.x, r.y);
  }

  __device__ __forceinline__ void normal_pair_at(std::uint32_t d_idx, double& z0, double& z1) const {
    const uint4 ctr =
        make_uint4(static_cast<std::uint32_t>(walker_id), static_cast<std::uint32_t>(walker_id >> 32),
                   static_cast<std::uint32_t>(step_tag ^ (static_cast<std::uint64_t>(d_idx) * 0xBF58476D1CE4E5B9ULL)),
                   static_cast<std::uint32_t>((step_tag >> 32) + d_idx));
    const uint4 r = philox4x32_10_smp(ctr, key);
    const double u1 = u32_pair_open01_smp(r.x, r.y);
    const double u2 = u32_pair_open01_smp(r.z, r.w);
    const double mag = sqrt(-2.0 * log(u1));
    double s = 0.0, c = 0.0;
    sincos(6.283185307179586476925286766559 * u2, &s, &c);
    z0 = mag * c;
    z1 = mag * s;
  }

  __device__ __forceinline__ double normal() {
    if (has_cached_norm) {
      has_cached_norm = false;
      return cached_norm;
    }
    double u1 = 0.0, u2 = 0.0;
    next_u01_pair(u1, u2);
    const double mag = sqrt(-2.0 * log(u1));
    double s = 0.0, c = 0.0;
    sincos(6.283185307179586476925286766559 * u2, &s, &c);
    cached_norm = mag * s;
    has_cached_norm = true;
    return mag * c;
  }
};

__device__ __forceinline__ double softplus_stable_dev(double x) {
  if (x > 30.0)
    return x;
  if (x < -30.0)
    return exp(x);
  return log1p(exp(x));
}

__device__ __forceinline__ double sigmoid_stable_dev(double x) {
  if (x >= 0.0) {
    const double z = exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = exp(x);
  return z / (1.0 + z);
}

// =============================================================================
// Device PBC Wrapping, Minimum-Image, Local Length Scales & UNR Drift
// =============================================================================

__device__ __forceinline__ void wrap_point_to_cell_dev(double r[3], const double lat[9], const double inv[9]) {
  const double rx = r[0], ry = r[1], rz = r[2];
  double sx = inv[0] * rx + inv[1] * ry + inv[2] * rz;
  double sy = inv[3] * rx + inv[4] * ry + inv[5] * rz;
  double sz = inv[6] * rx + inv[7] * ry + inv[8] * rz;
  sx -= floor(sx);
  sy -= floor(sy);
  sz -= floor(sz);
  r[0] = lat[0] * sx + lat[1] * sy + lat[2] * sz;
  r[1] = lat[3] * sx + lat[4] * sy + lat[5] * sz;
  r[2] = lat[6] * sx + lat[7] * sy + lat[8] * sz;
}

__device__ __forceinline__ void mic_disp_dev(double disp[3],
                                             bool pbc_enabled,
                                             const double lat[9],
                                             const double inv[9]) {
  if (!pbc_enabled)
    return;
  const double dx = disp[0], dy = disp[1], dz = disp[2];
  double sx = inv[0] * dx + inv[1] * dy + inv[2] * dz;
  double sy = inv[3] * dx + inv[4] * dy + inv[5] * dz;
  double sz = inv[6] * dx + inv[7] * dy + inv[8] * dz;
  sx -= round(sx);
  sy -= round(sy);
  sz -= round(sz);
  disp[0] = lat[0] * sx + lat[1] * sy + lat[2] * sz;
  disp[1] = lat[3] * sx + lat[4] * sy + lat[5] * sz;
  disp[2] = lat[6] * sx + lat[7] * sy + lat[8] * sz;
}

__device__ __forceinline__ double legacy_harmonic_scale_1e_dev(const double r_e[3],
                                                               int natoms,
                                                               const double* atom_coords_3a) {
  if (natoms <= 0)
    return 1.0;
  double inv_sum = 0.0;
  for (int a = 0; a < natoms; ++a) {
    const double dx = r_e[0] - atom_coords_3a[3 * a + 0];
    const double dy = r_e[1] - atom_coords_3a[3 * a + 1];
    const double dz = r_e[2] - atom_coords_3a[3 * a + 2];
    const double d2 = dx * dx + dy * dy + dz * dz;
    inv_sum += rsqrt(fmax(d2, 1.0e-30));
  }
  return static_cast<double>(natoms) / fmax(inv_sum, 1.0e-30);
}

constexpr int kMaxSmemAtoms = 256;

inline std::size_t atom_smem_bytes_smp(int natoms) noexcept {
  return (natoms > 0 && natoms <= kMaxSmemAtoms) ? (static_cast<std::size_t>(natoms) * 4ULL * sizeof(double)) : 0ULL;
}

__device__ __forceinline__ void load_atom_scale_smem_dev(int natoms,
                                                         double c_core,
                                                         const double* atom_coords_3a,
                                                         const double* atom_inv_z,
                                                         double* s_atom_buf) {
  if (natoms <= 0 || natoms > kMaxSmemAtoms)
    return;
  constexpr double kEpsSq = 1.0e-12;
  double* s_coords = s_atom_buf;
  double* s_core_r2 = s_atom_buf + 3 * natoms;
  for (int idx = static_cast<int>(threadIdx.x); idx < 3 * natoms; idx += static_cast<int>(blockDim.x)) {
    s_coords[idx] = atom_coords_3a[idx];
  }
  for (int a = static_cast<int>(threadIdx.x); a < natoms; a += static_cast<int>(blockDim.x)) {
    const double cr = c_core * atom_inv_z[a];
    s_core_r2[a] = cr * cr + kEpsSq;
  }
}

__device__ __forceinline__ double local_scale_1e_dev(const double r_e[3],
                                                     int natoms,
                                                     const double* atom_coords_3a,
                                                     const double* atom_extra,
                                                     bool extra_is_core_r2,
                                                     bool use_nuclear_scale,
                                                     int scale_mode,
                                                     double c_core,
                                                     double s_min,
                                                     double s_max,
                                                     double softmin_beta,
                                                     bool pbc_enabled,
                                                     const double lat[9],
                                                     const double inv[9]) {
  if (!use_nuclear_scale || natoms <= 0)
    return 1.0;
  constexpr double kEpsSq = 1.0e-12;

  auto get_core_r2 = [&](int a) -> double {
    if (extra_is_core_r2)
      return atom_extra[a];
    const double cr = c_core * atom_extra[a];
    return cr * cr + kEpsSq;
  };

  if (scale_mode == static_cast<int>(vmc::ScaleMode::kMin)) {
    double min_r2 = 1.0e300;
    for (int a = 0; a < natoms; ++a) {
      double disp[3] = {
          r_e[0] - atom_coords_3a[3 * a + 0],
          r_e[1] - atom_coords_3a[3 * a + 1],
          r_e[2] - atom_coords_3a[3 * a + 2],
      };
      mic_disp_dev(disp, pbc_enabled, lat, inv);
      const double r_sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
      min_r2 = fmin(min_r2, r_sq + get_core_r2(a));
    }
    return fmin(fmax(sqrt(min_r2), s_min), s_max);
  }

  if (scale_mode == static_cast<int>(vmc::ScaleMode::kHarmonic)) {
    double inv_sum = 0.0;
    for (int a = 0; a < natoms; ++a) {
      double disp[3] = {
          r_e[0] - atom_coords_3a[3 * a + 0],
          r_e[1] - atom_coords_3a[3 * a + 1],
          r_e[2] - atom_coords_3a[3 * a + 2],
      };
      mic_disp_dev(disp, pbc_enabled, lat, inv);
      const double r_sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
      inv_sum += rsqrt(r_sq + get_core_r2(a));
    }
    const double raw = static_cast<double>(natoms) / fmax(inv_sum, 1.0e-30);
    return fmin(fmax(raw, s_min), s_max);
  }

  // `kSoftmin` via exact single-pass online max-logit stabilization (2x fewer atom loops!)
  double max_logit = -1.0e300;
  double w_sum = 0.0;
  double wr_sum = 0.0;
  for (int a = 0; a < natoms; ++a) {
    double disp[3] = {
        r_e[0] - atom_coords_3a[3 * a + 0],
        r_e[1] - atom_coords_3a[3 * a + 1],
        r_e[2] - atom_coords_3a[3 * a + 2],
    };
    mic_disp_dev(disp, pbc_enabled, lat, inv);
    const double r_sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
    const double r_eff = sqrt(r_sq + get_core_r2(a));
    const double logit = -softmin_beta * r_eff;
    if (logit > max_logit) {
      const double sc = (w_sum > 0.0) ? exp(max_logit - logit) : 0.0;
      w_sum = w_sum * sc + 1.0;
      wr_sum = wr_sum * sc + r_eff;
      max_logit = logit;
    } else {
      const double w = exp(logit - max_logit);
      w_sum += w;
      wr_sum += w * r_eff;
    }
  }
  return fmin(fmax(wr_sum / fmax(w_sum, 1.0e-30), s_min), s_max);
}

__device__ __forceinline__ double local_scale_and_log_grad_1e_dev(const double r_e[3],
                                                                  int natoms,
                                                                  const double* atom_coords_3a,
                                                                  const double* atom_extra,
                                                                  bool extra_is_core_r2,
                                                                  bool use_nuclear_scale,
                                                                  int scale_mode,
                                                                  double c_core,
                                                                  double s_min,
                                                                  double s_max,
                                                                  double softmin_beta,
                                                                  bool pbc_enabled,
                                                                  const double lat[9],
                                                                  const double inv[9],
                                                                  bool with_grad,
                                                                  double g_log_s_out[3]) {
  g_log_s_out[0] = g_log_s_out[1] = g_log_s_out[2] = 0.0;
  if (!use_nuclear_scale || natoms <= 0)
    return 1.0;
  if (!with_grad) {
    return local_scale_1e_dev(r_e, natoms, atom_coords_3a, atom_extra, extra_is_core_r2, true, scale_mode, c_core,
                              s_min, s_max, softmin_beta, pbc_enabled, lat, inv);
  }
  constexpr double kEpsSq = 1.0e-12;
  auto get_core_r2 = [&](int a) -> double {
    if (extra_is_core_r2)
      return atom_extra[a];
    const double cr = c_core * atom_extra[a];
    return cr * cr + kEpsSq;
  };

  double raw = 1.0;
  double grad_raw[3] = {0.0, 0.0, 0.0};

  if (scale_mode == static_cast<int>(vmc::ScaleMode::kMin)) {
    double min_r2 = 1.0e300;
    double best_d[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < natoms; ++a) {
      double disp[3] = {
          r_e[0] - atom_coords_3a[3 * a + 0],
          r_e[1] - atom_coords_3a[3 * a + 1],
          r_e[2] - atom_coords_3a[3 * a + 2],
      };
      mic_disp_dev(disp, pbc_enabled, lat, inv);
      const double r_sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
      const double r2_eff = r_sq + get_core_r2(a);
      if (r2_eff < min_r2) {
        min_r2 = r2_eff;
        best_d[0] = disp[0];
        best_d[1] = disp[1];
        best_d[2] = disp[2];
      }
    }
    raw = sqrt(min_r2);
    const double inv_r = 1.0 / fmax(raw, 1.0e-30);
    grad_raw[0] = best_d[0] * inv_r;
    grad_raw[1] = best_d[1] * inv_r;
    grad_raw[2] = best_d[2] * inv_r;
  } else if (scale_mode == static_cast<int>(vmc::ScaleMode::kHarmonic)) {
    // Exact single-pass harmonic scale + gradient (2x fewer atom loops!)
    double inv_sum = 0.0;
    double g_acc[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < natoms; ++a) {
      double disp[3] = {
          r_e[0] - atom_coords_3a[3 * a + 0],
          r_e[1] - atom_coords_3a[3 * a + 1],
          r_e[2] - atom_coords_3a[3 * a + 2],
      };
      mic_disp_dev(disp, pbc_enabled, lat, inv);
      const double r_sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
      const double inv_r = rsqrt(r_sq + get_core_r2(a));
      inv_sum += inv_r;
      const double inv_r3 = inv_r * inv_r * inv_r;
      g_acc[0] += inv_r3 * disp[0];
      g_acc[1] += inv_r3 * disp[1];
      g_acc[2] += inv_r3 * disp[2];
    }
    raw = static_cast<double>(natoms) / fmax(inv_sum, 1.0e-30);
    const double fac = (raw * raw) / static_cast<double>(natoms);
    grad_raw[0] = fac * g_acc[0];
    grad_raw[1] = fac * g_acc[1];
    grad_raw[2] = fac * g_acc[2];
  } else {
    // Exact single-pass r_ref-shifted online softmin + gradient (3x fewer atom loops, ZERO cancellation!)
    double max_logit = -1.0e300;
    double r_ref = 0.0;
    double w_sum = 0.0;
    double wd_sum = 0.0;
    double g0[3] = {0.0, 0.0, 0.0};
    double gd[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < natoms; ++a) {
      double disp[3] = {
          r_e[0] - atom_coords_3a[3 * a + 0],
          r_e[1] - atom_coords_3a[3 * a + 1],
          r_e[2] - atom_coords_3a[3 * a + 2],
      };
      mic_disp_dev(disp, pbc_enabled, lat, inv);
      const double r_sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
      const double r_eff = sqrt(r_sq + get_core_r2(a));
      const double inv_r = 1.0 / r_eff;
      const double logit = -softmin_beta * r_eff;
      if (logit > max_logit) {
        if (w_sum > 0.0) {
          const double sc = exp(max_logit - logit);
          const double dr = r_eff - r_ref;
          wd_sum = (wd_sum - dr * w_sum) * sc;
          w_sum = w_sum * sc + 1.0;
          gd[0] = (gd[0] - dr * g0[0]) * sc;
          gd[1] = (gd[1] - dr * g0[1]) * sc;
          gd[2] = (gd[2] - dr * g0[2]) * sc;
          g0[0] = g0[0] * sc + inv_r * disp[0];
          g0[1] = g0[1] * sc + inv_r * disp[1];
          g0[2] = g0[2] * sc + inv_r * disp[2];
        } else {
          w_sum = 1.0;
          wd_sum = 0.0;
          g0[0] = inv_r * disp[0];
          g0[1] = inv_r * disp[1];
          g0[2] = inv_r * disp[2];
          gd[0] = gd[1] = gd[2] = 0.0;
        }
        max_logit = logit;
        r_ref = r_eff;
      } else {
        const double w = exp(logit - max_logit);
        const double delta = r_eff - r_ref;
        w_sum += w;
        wd_sum += w * delta;
        const double w_inv_r = w * inv_r;
        const double wd_inv_r = w_inv_r * delta;
        g0[0] += w_inv_r * disp[0];
        g0[1] += w_inv_r * disp[1];
        g0[2] += w_inv_r * disp[2];
        gd[0] += wd_inv_r * disp[0];
        gd[1] += wd_inv_r * disp[1];
        gd[2] += wd_inv_r * disp[2];
      }
    }
    const double inv_ws = 1.0 / fmax(w_sum, 1.0e-30);
    const double mean_d = wd_sum * inv_ws;
    raw = r_ref + mean_d;
    const double c0 = (1.0 + softmin_beta * mean_d) * inv_ws;
    const double c1 = softmin_beta * inv_ws;
    grad_raw[0] = c0 * g0[0] - c1 * gd[0];
    grad_raw[1] = c0 * g0[1] - c1 * gd[1];
    grad_raw[2] = c0 * g0[2] - c1 * gd[2];
  }

  const double s_clip = fmin(fmax(raw, s_min), s_max);
  if (raw > s_min && raw < s_max) {
    const double inv_s = 1.0 / s_clip;
    g_log_s_out[0] = grad_raw[0] * inv_s;
    g_log_s_out[1] = grad_raw[1] * inv_s;
    g_log_s_out[2] = grad_raw[2] * inv_s;
  }
  return s_clip;
}

/// Computes per-electron UNR damped drift (`is_barker == false`) or velocity (`is_barker == true`).
__device__ __forceinline__ void unr_damp_1e_dev(const double f[3],
                                                double sig_i,
                                                double unr_a,
                                                bool is_barker,
                                                double d[3]) {
  const double tau = fmax(0.5 * sig_i * sig_i, 0.0);
  if (unr_a <= 0.0) {
    const double mult = is_barker ? 1.0 : tau;
    d[0] = mult * f[0];
    d[1] = mult * f[1];
    d[2] = mult * f[2];
    return;
  }
  const double f_max = fmax(fabs(f[0]), fmax(fabs(f[1]), fabs(f[2])));
  if (!(f_max > 0.0)) {
    d[0] = d[1] = d[2] = 0.0;
    return;
  }
  const double sx = f[0] / f_max;
  const double sy = f[1] / f_max;
  const double sz = f[2] / f_max;
  const double scaled_norm = sqrt(sx * sx + sy * sy + sz * sz);
  const double f_norm = f_max * scaled_norm;
  const double r = sqrt(2.0 * unr_a * tau) * f_norm;
  if (r < 1.0e4) {
    const double scale = (is_barker ? 2.0 : (2.0 * tau)) / (hypot(1.0, r) + 1.0);
    d[0] = scale * f[0];
    d[1] = scale * f[1];
    d[2] = scale * f[2];
  } else {
    const double inv_r = (isfinite(r) && r > 1.0) ? (1.0 / r) : 0.0;
    const double sat_ratio = 1.0 / (hypot(inv_r, 1.0) + inv_r);
    const double mag = is_barker ? (sqrt(2.0 / (unr_a * fmax(tau, 1.0e-30))) * sat_ratio / scaled_norm)
                                 : (sqrt(2.0 * tau / unr_a) * sat_ratio / scaled_norm);
    d[0] = mag * sx;
    d[1] = mag * sy;
    d[2] = mag * sz;
  }
}

// =============================================================================
// VRAM-Resident MCMC Substep Kernels (ZERO Per-Step Host Synchronization!)
// =============================================================================

template <typename T>
__global__ void wrap_walkers_to_cell_kernel(std::size_t total_elecs,
                                            T* walkers_b_x_d,
                                            const double* lat_9,
                                            const double* inv_9) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elecs)
    return;
  double lat[9], inv[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    lat[k] = lat_9[k];
    inv[k] = inv_9[k];
  }
  double r[3] = {
      static_cast<double>(walkers_b_x_d[3 * idx + 0]),
      static_cast<double>(walkers_b_x_d[3 * idx + 1]),
      static_cast<double>(walkers_b_x_d[3 * idx + 2]),
  };
  wrap_point_to_cell_dev(r, lat, inv);
  walkers_b_x_d[3 * idx + 0] = static_cast<T>(r[0]);
  walkers_b_x_d[3 * idx + 1] = static_cast<T>(r[1]);
  walkers_b_x_d[3 * idx + 2] = static_cast<T>(r[2]);
}

__device__ __forceinline__ double walker_alpha_dev(const double* d_alpha_per_walker,
                                                   std::size_t b,
                                                   double default_alpha) {
  if (d_alpha_per_walker == nullptr)
    return default_alpha;
  const double a = d_alpha_per_walker[b];
  return (isfinite(a) && a > 0.0) ? a : default_alpha;
}

__device__ __forceinline__ double walker_width_dev(double base_width, const double* d_alpha_per_walker, std::size_t b) {
  if (d_alpha_per_walker == nullptr)
    return base_width;
  const double a = d_alpha_per_walker[b];
  return (isfinite(a) && a > 0.0) ? (base_width * sqrt(2.0 / a)) : base_width;
}

template <typename T>
__global__ void init_lp_from_psi_kernel(std::size_t B,
                                        double sampling_alpha,
                                        const double* d_alpha_per_walker,
                                        const T* sign_in,
                                        const T* log_abs_in,
                                        double* lp_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const double alpha_b = walker_alpha_dev(d_alpha_per_walker, b, sampling_alpha);
  const double s = static_cast<double>(sign_in[b]);
  const double la = static_cast<double>(log_abs_in[b]);
  lp_out[b] = (s == 0.0 || !isfinite(la)) ? (-1.0 / 0.0) : (alpha_b * la);
}

template <typename T>
__global__ void propose_rwmh_padded_blocks_kernel(std::size_t B,
                                                  int ne,
                                                  double width,
                                                  const double* d_alpha_per_walker,
                                                  int legacy_blocks,
                                                  int sub_idx,
                                                  bool pbc_enabled,
                                                  const double* lat_9,
                                                  const double* inv_9,
                                                  std::uint64_t seed,
                                                  std::uint64_t step_tag,
                                                  const T* R_curr,
                                                  T* R_prop_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const double w_b = walker_width_dev(width, d_alpha_per_walker, b);

  double lat[9] = {0.0}, inv[9] = {0.0};
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      lat[k] = lat_9[k];
      inv[k] = inv_9[k];
    }
  }

  const int D = 3 * ne;
  const T* x1 = R_curr + b * static_cast<std::size_t>(D);
  T* x2 = R_prop_out + b * static_cast<std::size_t>(D);
  DevPhiloxStream rng(seed, step_tag, b);

  for (int d = 0; d < D; ++d)
    x2[d] = x1[d];
  const int pad_e = (legacy_blocks - (ne % legacy_blocks)) % legacy_blocks;
  const int blk_elems = ((ne + pad_e) / legacy_blocks) * 3;
  const int start_d = (sub_idx % legacy_blocks) * blk_elems;
  for (int j = 0; j < blk_elems; ++j) {
    const double z = rng.normal();
    if (start_d + j < D) {
      x2[start_d + j] = static_cast<T>(static_cast<double>(x1[start_d + j]) + w_b * z);
    }
  }
  if (pbc_enabled) {
    for (int i = 0; i < ne; ++i) {
      double r[3] = {
          static_cast<double>(x2[3 * i + 0]),
          static_cast<double>(x2[3 * i + 1]),
          static_cast<double>(x2[3 * i + 2]),
      };
      wrap_point_to_cell_dev(r, lat, inv);
      x2[3 * i + 0] = static_cast<T>(r[0]);
      x2[3 * i + 1] = static_cast<T>(r[1]);
      x2[3 * i + 2] = static_cast<T>(r[2]);
    }
  }
}

// High-occupancy per-electron RWMH proposal kernel (1 thread per (b, i), SMEM atom cache,
// cached `sig1` reuse across substeps, bit-for-bit identical Philox RNG).
template <typename T>
__global__ void propose_rwmh_substep_1e_kernel(std::size_t B,
                                               int ne,
                                               int natoms,
                                               double width,
                                               const double* d_alpha_per_walker,
                                               bool legacy_harmonic,
                                               bool sig1_cached,
                                               const std::uint8_t* active_mask_ne,
                                               bool use_nuclear_scale,
                                               int scale_mode,
                                               double c_core,
                                               double s_min,
                                               double s_max,
                                               double softmin_beta,
                                               bool pbc_enabled,
                                               const double* lat_9,
                                               const double* inv_9,
                                               const double* atom_coords_3a,
                                               const double* atom_inv_z,
                                               std::uint64_t seed,
                                               std::uint64_t step_tag,
                                               const T* R_curr,
                                               T* R_prop_out,
                                               double* sig1_b_x_ne_out) {
  extern __shared__ double s_atom_buf[];
  const bool need_scale = (!sig1_cached) && ((legacy_harmonic || use_nuclear_scale) && natoms > 0);
  const bool use_smem = need_scale && (natoms <= kMaxSmemAtoms);
  if (use_smem) {
    load_atom_scale_smem_dev(natoms, c_core, atom_coords_3a, atom_inv_z, s_atom_buf);
    __syncthreads();
  }
  const double* coords_ptr = use_smem ? s_atom_buf : atom_coords_3a;
  const double* extra_ptr = use_smem ? (s_atom_buf + 3 * natoms) : atom_inv_z;

  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t ne_sz = static_cast<std::size_t>(ne);
  if (idx >= B * ne_sz)
    return;
  const std::size_t b = idx / ne_sz;
  const int i = static_cast<int>(idx % ne_sz);

  double lat[9] = {0.0}, inv[9] = {0.0};
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      lat[k] = lat_9[k];
      inv[k] = inv_9[k];
    }
  }

  const std::size_t off = (b * ne_sz + static_cast<std::size_t>(i)) * 3;
  const double r1[3] = {
      static_cast<double>(R_curr[off + 0]),
      static_cast<double>(R_curr[off + 1]),
      static_cast<double>(R_curr[off + 2]),
  };
  const bool active = (active_mask_ne == nullptr) || (active_mask_ne[i] != 0);

  const double w_b = walker_width_dev(width, d_alpha_per_walker, b);
  double sigma = w_b;
  if (sig1_cached && sig1_b_x_ne_out != nullptr) {
    sigma = sig1_b_x_ne_out[idx];
  } else {
    double s_i = 1.0;
    if (legacy_harmonic && natoms > 0) {
      s_i = legacy_harmonic_scale_1e_dev(r1, natoms, coords_ptr);
    } else if (use_nuclear_scale && natoms > 0) {
      s_i = local_scale_1e_dev(r1, natoms, coords_ptr, extra_ptr, use_smem, true, scale_mode, c_core, s_min, s_max,
                               softmin_beta, pbc_enabled, lat, inv);
    }
    sigma = w_b * s_i;
    if (sig1_b_x_ne_out != nullptr)
      sig1_b_x_ne_out[idx] = sigma;
  }

  double r2[3] = {r1[0], r1[1], r1[2]};
  if (active) {
    DevPhiloxStream rng(seed, step_tag, b);
    const std::uint32_t m = static_cast<std::uint32_t>(i >> 1);
    double ex = 0.0, ey = 0.0, ez = 0.0, unused = 0.0;
    if ((i & 1) == 0) {
      rng.normal_pair_at(3u * m, ex, ey);
      rng.normal_pair_at(3u * m + 1u, ez, unused);
    } else {
      rng.normal_pair_at(3u * m + 1u, unused, ex);
      rng.normal_pair_at(3u * m + 2u, ey, ez);
    }
    r2[0] += sigma * ex;
    r2[1] += sigma * ey;
    r2[2] += sigma * ez;
  }
  if (pbc_enabled) {
    wrap_point_to_cell_dev(r2, lat, inv);
  }
  R_prop_out[off + 0] = static_cast<T>(r2[0]);
  R_prop_out[off + 1] = static_cast<T>(r2[1]);
  R_prop_out[off + 2] = static_cast<T>(r2[2]);
}

// High-occupancy 1-warp-per-walker RWMH/Multiscale accept kernel (4 warps = 128 threads/block,
// SMEM atom cache, 1-pass softmin, updates `sig1` in-place on accept for zero redundant proposal scales!).
template <typename T>
__global__ __launch_bounds__(128) void accept_rwmh_substep_warp_kernel(std::size_t B,
                                                                       int ne,
                                                                       int natoms,
                                                                       double width,
                                                                       double sampling_alpha,
                                                                       const double* d_alpha_per_walker,
                                                                       bool legacy_harmonic,
                                                                       bool asymmetric,
                                                                       const std::uint8_t* active_mask_ne,
                                                                       int scale_mode,
                                                                       double c_core,
                                                                       double s_min,
                                                                       double s_max,
                                                                       double softmin_beta,
                                                                       bool pbc_enabled,
                                                                       const double* lat_9,
                                                                       const double* inv_9,
                                                                       const double* atom_coords_3a,
                                                                       const double* atom_inv_z,
                                                                       std::uint64_t seed,
                                                                       std::uint64_t step_tag,
                                                                       T* R_curr,
                                                                       T* sign_curr,
                                                                       T* log_abs_curr,
                                                                       double* lp_curr,
                                                                       const T* R_prop,
                                                                       const T* sign_prop,
                                                                       const T* log_abs_prop,
                                                                       double* sig1_b_x_ne,
                                                                       double* sig2_scr_opt,
                                                                       std::uint64_t* accept_counter) {
  extern __shared__ double s_atom_buf[];
  __shared__ std::uint64_t s_acc[4];
  const bool use_smem = asymmetric && (natoms > 0 && natoms <= kMaxSmemAtoms);
  if (use_smem) {
    load_atom_scale_smem_dev(natoms, c_core, atom_coords_3a, atom_inv_z, s_atom_buf);
  }

  const unsigned int wid = static_cast<unsigned int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) << 2) + wid;
  if (lane == 0)
    s_acc[wid] = 0ULL;
  if (use_smem)
    __syncthreads();

  const double* coords_ptr = use_smem ? s_atom_buf : atom_coords_3a;
  const double* extra_ptr = use_smem ? (s_atom_buf + 3 * natoms) : atom_inv_z;

  if (b < B) {
    double lat[9] = {0.0}, inv[9] = {0.0};
    if (pbc_enabled) {
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        lat[k] = lat_9[k];
        inv[k] = inv_9[k];
      }
    }

    const int D = 3 * ne;
    T* x1 = R_curr + b * static_cast<std::size_t>(D);
    const T* x2 = R_prop + b * static_cast<std::size_t>(D);
    double* sig1 = (sig1_b_x_ne != nullptr) ? (sig1_b_x_ne + b * static_cast<std::size_t>(ne)) : nullptr;
    double* sig2 = (sig2_scr_opt != nullptr) ? (sig2_scr_opt + b * static_cast<std::size_t>(ne)) : nullptr;

    const double alpha_b = walker_alpha_dev(d_alpha_per_walker, b, sampling_alpha);
    const double w_b = walker_width_dev(width, d_alpha_per_walker, b);

    double lp_1 = 0.0;
    double lp_2 = 0.0;
    int s1_ok_i = 0;
    int s2_ok_i = 0;
    if (lane == 0) {
      lp_1 = lp_curr[b];
      const double s2_sign = static_cast<double>(sign_prop[b]);
      const double la_2 = static_cast<double>(log_abs_prop[b]);
      lp_2 = (s2_sign == 0.0 || !isfinite(la_2)) ? (-1.0 / 0.0) : (alpha_b * la_2);
      s1_ok_i = lp_is_safe_dev(lp_1) ? 1 : 0;
      s2_ok_i = lp_is_safe_dev(lp_2) ? 1 : 0;
    }
    const bool state_1_ok = (__shfl_sync(kFullWarpMask, s1_ok_i, 0) != 0);
    const bool state_2_ok = (__shfl_sync(kFullWarpMask, s2_ok_i, 0) != 0);

    double lq_fwd_loc = 0.0;
    double lq_rev_loc = 0.0;
    double sig_rev_reg[4] = {0.0, 0.0, 0.0, 0.0};

    if (asymmetric && state_2_ok) {
      int iter = 0;
      for (int i = lane; i < ne; i += 32, ++iter) {
        if (active_mask_ne != nullptr && active_mask_ne[i] == 0)
          continue;
        const double r1[3] = {
            static_cast<double>(x1[3 * i + 0]),
            static_cast<double>(x1[3 * i + 1]),
            static_cast<double>(x1[3 * i + 2]),
        };
        const double r2[3] = {
            static_cast<double>(x2[3 * i + 0]),
            static_cast<double>(x2[3 * i + 1]),
            static_cast<double>(x2[3 * i + 2]),
        };
        const double s_rev = legacy_harmonic
                                 ? legacy_harmonic_scale_1e_dev(r2, natoms, coords_ptr)
                                 : local_scale_1e_dev(r2, natoms, coords_ptr, extra_ptr, use_smem, true, scale_mode,
                                                      c_core, s_min, s_max, softmin_beta, pbc_enabled, lat, inv);
        const double sig_fwd = sig1[i];
        const double sig_rev = w_b * s_rev;
        if (iter < 4)
          sig_rev_reg[iter] = sig_rev;
        else if (sig2 != nullptr)
          sig2[i] = sig_rev;

        double diff[3] = {r2[0] - r1[0], r2[1] - r1[1], r2[2] - r1[2]};
        if (!legacy_harmonic) {
          mic_disp_dev(diff, pbc_enabled, lat, inv);
        }
        const double sq = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
        lq_fwd_loc += -0.5 * sq / (sig_fwd * sig_fwd) - 3.0 * log(sig_fwd);
        lq_rev_loc += -0.5 * sq / (sig_rev * sig_rev) - 3.0 * log(sig_rev);
      }
    }

    const double lq_fwd = asymmetric && state_2_ok ? warp_sum_f64_smp(lq_fwd_loc) : 0.0;
    const double lq_rev = asymmetric && state_2_ok ? warp_sum_f64_smp(lq_rev_loc) : 0.0;

    int acc_int = 0;
    if (lane == 0) {
      double log_ratio = lp_2 - lp_1;
      bool q_valid = true;
      bool q_rev_finite = true;
      if (asymmetric && state_2_ok) {
        log_ratio = lp_2 + lq_rev - lp_1 - lq_fwd;
        q_valid = isfinite(lq_fwd) && !isnan(lq_rev);
        q_rev_finite = isfinite(lq_rev);
      }
      DevPhiloxStream rng_acc(seed ^ 0xABCDEF0123456789ULL, step_tag, b);
      const double log_u = log(rng_acc.uniform_01());
      const bool valid_2 = state_2_ok && q_valid;
      const bool cond = state_1_ok ? (valid_2 && !isnan(log_ratio) && (log_ratio > log_u)) : (valid_2 && q_rev_finite);
      if (cond) {
        sign_curr[b] = sign_prop[b];
        log_abs_curr[b] = log_abs_prop[b];
        lp_curr[b] = lp_2;
        s_acc[wid] = 1ULL;
        acc_int = 1;
      }
    }
    const bool accepted = (__shfl_sync(kFullWarpMask, acc_int, 0) != 0);
    if (accepted) {
      for (int d = lane; d < D; d += 32)
        x1[d] = x2[d];
      if (asymmetric && sig1 != nullptr) {
        int iter = 0;
        for (int i = lane; i < ne; i += 32, ++iter) {
          if (active_mask_ne != nullptr && active_mask_ne[i] == 0)
            continue;
          sig1[i] = (iter < 4) ? sig_rev_reg[iter] : sig2[i];
        }
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    const std::uint64_t tot = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3];
    if (tot > 0ULL) {
      atomicAdd(reinterpret_cast<unsigned long long*>(accept_counter), static_cast<unsigned long long>(tot));
    }
  }
}

// High-occupancy `(b, pair)` GHMC momentum initializer (bit-exact with sequential `rng.normal()`).
__global__ void init_ghmc_momentum_kernel(std::size_t B,
                                          int D,
                                          std::uint64_t seed,
                                          std::uint64_t step_tag,
                                          double* mom_b_x_d) {
  const int half_d = (D + 1) >> 1;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * static_cast<std::size_t>(half_d);
  if (idx >= total)
    return;
  const std::size_t b = idx / static_cast<std::size_t>(half_d);
  const int p = static_cast<int>(idx % static_cast<std::size_t>(half_d));
  DevPhiloxStream rng(seed ^ 0x47484D43504F4D01ULL, step_tag, b);
  double z0 = 0.0, z1 = 0.0;
  rng.normal_pair_at(static_cast<std::uint32_t>(p), z0, z1);
  double* m = mom_b_x_d + b * static_cast<std::size_t>(D);
  m[2 * p] = z0;
  if (2 * p + 1 < D)
    m[2 * p + 1] = z1;
}

template <typename T>
__global__ void ghmc_shock_mean_dlp_kernel(std::size_t B,
                                           const T* sign_curr,
                                           const T* log_abs_curr,
                                           const double* log_psi_prev,
                                           double* sum_and_cnt_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double v = 0.0;
  double cnt = 0.0;
  if (b < B) {
    const double s = static_cast<double>(sign_curr[b]);
    const double la = static_cast<double>(log_abs_curr[b]);
    const double lp_c = (s == 0.0 || !isfinite(la)) ? (-1.0 / 0.0) : la;
    const double raw = lp_c - log_psi_prev[b];
    if (isfinite(raw)) {
      v = raw;
      cnt = 1.0;
    }
  }
  const double w = warp_sum_f64_smp(v);
  const double wc = warp_sum_f64_smp(cnt);
  if ((threadIdx.x & 31) == 0 && wc > 0.0) {
    atomicAdd(sum_and_cnt_out + 0, w);
    atomicAdd(sum_and_cnt_out + 1, wc);
  }
}

template <typename T>
__global__ __launch_bounds__(128) void ghmc_shock_apply_warp_kernel(std::size_t B,
                                                                    int D,
                                                                    bool has_prev_log_psi,
                                                                    const T* sign_curr,
                                                                    const T* log_abs_curr,
                                                                    const double* log_psi_prev,
                                                                    const double* sum_and_cnt_in,
                                                                    std::uint64_t seed,
                                                                    std::uint64_t step_tag,
                                                                    double* mom_b_x_d) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) << 2) + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (b >= B)
    return;

  double c_w = 0.0;
  if (lane == 0 && has_prev_log_psi) {
    const double valid_cnt = sum_and_cnt_in[1];
    const double mean_dlp = (valid_cnt > 0.0) ? (sum_and_cnt_in[0] / valid_cnt) : 0.0;
    const double s = static_cast<double>(sign_curr[b]);
    const double la = static_cast<double>(log_abs_curr[b]);
    const double lp_c = (s == 0.0 || !isfinite(la)) ? (-1.0 / 0.0) : la;
    const double raw = lp_c - log_psi_prev[b];
    if (isfinite(raw)) {
      const double z = (raw - mean_dlp) * 4.0;  // 1 / 0.25
      c_w = exp(-0.5 * z * z);
    }
  }
  c_w = __shfl_sync(kFullWarpMask, c_w, 0);
  if (c_w == 1.0)
    return;  // Bit-identical on fixed params!

  const double noise = sqrt(fmax(1.0 - c_w * c_w, 0.0));
  DevPhiloxStream rng(seed, step_tag, b);
  double* m = mom_b_x_d + b * static_cast<std::size_t>(D);
  const int half_d = (D + 1) >> 1;
  for (int p = lane; p < half_d; p += 32) {
    double z0 = 0.0, z1 = 0.0;
    rng.normal_pair_at(static_cast<std::uint32_t>(p), z0, z1);
    const double m0 = m[2 * p];
    m[2 * p] = (c_w == 0.0 || !isfinite(m0)) ? (noise * z0) : (c_w * m0 + noise * z0);
    if (2 * p + 1 < D) {
      const double m1 = m[2 * p + 1];
      m[2 * p + 1] = (c_w == 0.0 || !isfinite(m1)) ? (noise * z1) : (c_w * m1 + noise * z1);
    }
  }
}

__global__ void save_log_psi_prev_from_lp_kernel(std::size_t B,
                                                 double inv_sampling_alpha,
                                                 const double* d_alpha_per_walker,
                                                 const double* lp_curr,
                                                 double* log_psi_prev_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const double lp = lp_curr[b];
  double inv_a = inv_sampling_alpha;
  if (d_alpha_per_walker != nullptr) {
    const double a = d_alpha_per_walker[b];
    if (isfinite(a) && a > 0.0)
      inv_a = 1.0 / a;
  }
  log_psi_prev_out[b] = lp_is_safe_dev(lp) ? (inv_a * lp) : (0.0 / 0.0);
}

// =============================================================================
// High-Occupancy 1-Warp-Per-Walker UNR-MALA / UNR-GHMC / Barker & Diagnostics Kernels
// (`4 warps = 128 threads/block`, SMEM atom cache, 1-pass softmin, bit-exact RNG!)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128) void init_mala_state_warp_kernel(std::size_t B,
                                                                   int ne,
                                                                   int natoms,
                                                                   double width,
                                                                   double sampling_alpha,
                                                                   const double* d_alpha_per_walker,
                                                                   bool use_nuclear_scale,
                                                                   int scale_mode,
                                                                   double c_core,
                                                                   double s_min,
                                                                   double s_max,
                                                                   double softmin_beta,
                                                                   double unr_a,
                                                                   double max_global_drift_norm,
                                                                   bool is_barker,
                                                                   bool unr_metric_drift,
                                                                   bool pbc_enabled,
                                                                   const double* lat_9,
                                                                   const double* inv_9,
                                                                   const double* atom_coords_3a,
                                                                   const double* atom_inv_z,
                                                                   const T* R_curr,
                                                                   const T* sign_curr,
                                                                   const T* log_abs_curr,
                                                                   const T* grad_r_curr,
                                                                   double* lp_out,
                                                                   std::uint8_t* state_ok_out,
                                                                   double* s1_out,
                                                                   double* sig1_out,
                                                                   double* ds1_out) {
  extern __shared__ double s_atom_buf[];
  const bool use_smem = use_nuclear_scale && (natoms > 0 && natoms <= kMaxSmemAtoms);
  if (use_smem) {
    load_atom_scale_smem_dev(natoms, c_core, atom_coords_3a, atom_inv_z, s_atom_buf);
    __syncthreads();
  }
  const double* coords_ptr = use_smem ? s_atom_buf : atom_coords_3a;
  const double* extra_ptr = use_smem ? (s_atom_buf + 3 * natoms) : atom_inv_z;

  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) << 2) + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (b >= B)
    return;

  double lat[9] = {0.0}, inv[9] = {0.0};
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      lat[k] = lat_9[k];
      inv[k] = inv_9[k];
    }
  }

  const int D = 3 * ne;
  const T* x1 = R_curr + b * static_cast<std::size_t>(D);
  const T* g1 = grad_r_curr + b * static_cast<std::size_t>(D);
  double* s1_b = s1_out + b * static_cast<std::size_t>(ne);
  double* sig1 = sig1_out + b * static_cast<std::size_t>(ne);
  double* ds1 = ds1_out + b * static_cast<std::size_t>(D);

  const double alpha_b = walker_alpha_dev(d_alpha_per_walker, b, sampling_alpha);
  const double w_b = walker_width_dev(width, d_alpha_per_walker, b);
  const bool use_fp = use_nuclear_scale && natoms > 0 && unr_metric_drift && (!is_barker);
  bool f1_ok_lane = true;
  double u2_loc = 0.0;

  for (int i = lane; i < ne; i += 32) {
    const double r_e[3] = {
        static_cast<double>(x1[3 * i + 0]),
        static_cast<double>(x1[3 * i + 1]),
        static_cast<double>(x1[3 * i + 2]),
    };
    double g_log_s[3] = {0.0, 0.0, 0.0};
    const double s_i =
        local_scale_and_log_grad_1e_dev(r_e, natoms, coords_ptr, extra_ptr, use_smem, use_nuclear_scale, scale_mode,
                                        c_core, s_min, s_max, softmin_beta, pbc_enabled, lat, inv, use_fp, g_log_s);
    const double sig_i = w_b * s_i;
    s1_b[i] = s_i;
    sig1[i] = sig_i;

    double raw_f[3];
    for (int k = 0; k < 3; ++k) {
      const double fv = alpha_b * static_cast<double>(g1[3 * i + k]);
      double f_safe = 0.0;
      if (force_elem_is_safe_dev(fv)) {
        f_safe = fv;
      } else {
        f1_ok_lane = false;
      }
      raw_f[k] = use_fp ? (f_safe + 2.0 * g_log_s[k]) : f_safe;
    }

    double d_i[3];
    unr_damp_1e_dev(raw_f, sig_i, unr_a, is_barker, d_i);
    ds1[3 * i + 0] = d_i[0];
    ds1[3 * i + 1] = d_i[1];
    ds1[3 * i + 2] = d_i[2];

    if (max_global_drift_norm > 0.0) {
      const double sq = d_i[0] * d_i[0] + d_i[1] * d_i[1] + d_i[2] * d_i[2];
      const double two_tau = sig_i * sig_i;
      if (is_barker) {
        u2_loc += fmax(0.25 * two_tau, 0.0) * sq;
      } else {
        u2_loc += sq / fmax(two_tau, 1.0e-30);
      }
    }
  }

  const bool f1_ok = (__all_sync(kFullWarpMask, f1_ok_lane) != 0);
  if (max_global_drift_norm > 0.0) {
    const double u_norm = sqrt(warp_sum_f64_smp(u2_loc));
    if (u_norm > max_global_drift_norm) {
      const double cap_scale = max_global_drift_norm / fmax(u_norm, 1.0e-30);
      for (int k = lane; k < D; k += 32)
        ds1[k] *= cap_scale;
    }
  }

  if (lane == 0) {
    const double s_sign = static_cast<double>(sign_curr[b]);
    const double la = static_cast<double>(log_abs_curr[b]);
    const double lp = (s_sign == 0.0 || !isfinite(la)) ? (-1.0 / 0.0) : (alpha_b * la);
    lp_out[b] = lp;
    state_ok_out[b] = (lp_is_safe_dev(lp) && f1_ok) ? 1 : 0;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void propose_barker_substep_warp_kernel(std::size_t B,
                                                                          int ne,
                                                                          const std::uint8_t* active_mask_ne,
                                                                          bool pbc_enabled,
                                                                          const double* lat_9,
                                                                          const double* inv_9,
                                                                          std::uint64_t seed,
                                                                          std::uint64_t step_tag,
                                                                          const T* R_curr,
                                                                          const double* sig1_b_x_ne,
                                                                          const double* ds1_b_x_d,
                                                                          T* R_prop_out,
                                                                          double* lq_fwd_out) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) << 2) + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (b >= B)
    return;

  double lat[9] = {0.0}, inv[9] = {0.0};
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      lat[k] = lat_9[k];
      inv[k] = inv_9[k];
    }
  }

  const int D = 3 * ne;
  const T* x1 = R_curr + b * static_cast<std::size_t>(D);
  const double* sig1 = sig1_b_x_ne + b * static_cast<std::size_t>(ne);
  const double* ds1 = ds1_b_x_d + b * static_cast<std::size_t>(D);
  T* x2 = R_prop_out + b * static_cast<std::size_t>(D);

  DevPhiloxStream rng(seed, step_tag, b);
  double lq_fwd_loc = 0.0;

  for (int i = lane; i < ne; i += 32) {
    const bool active = (active_mask_ne == nullptr) || (active_mask_ne[i] != 0);
    const double sig = sig1[i];
    const double r1[3] = {
        static_cast<double>(x1[3 * i + 0]),
        static_cast<double>(x1[3 * i + 1]),
        static_cast<double>(x1[3 * i + 2]),
    };
    double r2[3] = {r1[0], r1[1], r1[2]};

    if (active) {
      // Bit-for-bit identical Philox draw indices as sequential alternating normal() / uniform_01()!
      const std::uint32_t m_pair = static_cast<std::uint32_t>(i >> 1);
      const std::uint32_t base_draw = 9u * m_pair;
      double zn[3], uf[3], unused = 0.0;
      if ((i & 1) == 0) {
        rng.normal_pair_at(base_draw + 0u, zn[0], zn[1]);
        uf[0] = rng.u01_at(base_draw + 1u);
        uf[1] = rng.u01_at(base_draw + 2u);
        rng.normal_pair_at(base_draw + 3u, zn[2], unused);
        uf[2] = rng.u01_at(base_draw + 4u);
      } else {
        rng.normal_pair_at(base_draw + 3u, unused, zn[0]);
        uf[0] = rng.u01_at(base_draw + 5u);
        rng.normal_pair_at(base_draw + 6u, zn[1], zn[2]);
        uf[1] = rng.u01_at(base_draw + 7u);
        uf[2] = rng.u01_at(base_draw + 8u);
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const double z = sig * zn[k];
        const double p_pos = sigmoid_stable_dev(ds1[3 * i + k] * z);
        const double sgn = (uf[k] < p_pos) ? 1.0 : -1.0;
        r2[k] = r1[k] + sgn * z;
      }
    }
    if (pbc_enabled)
      wrap_point_to_cell_dev(r2, lat, inv);
    if (active) {
      double diff[3] = {r2[0] - r1[0], r2[1] - r1[1], r2[2] - r1[2]};
      mic_disp_dev(diff, pbc_enabled, lat, inv);
      double sq = 0.0, skew = 0.0;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        sq += diff[k] * diff[k];
        skew -= softplus_stable_dev(-ds1[3 * i + k] * diff[k]);
      }
      lq_fwd_loc += -0.5 * sq / (sig * sig) - 3.0 * log(sig) + skew;
    }

    x2[3 * i + 0] = static_cast<T>(r2[0]);
    x2[3 * i + 1] = static_cast<T>(r2[1]);
    x2[3 * i + 2] = static_cast<T>(r2[2]);
  }

  const double lq_fwd = warp_sum_f64_smp(lq_fwd_loc);
  if (lane == 0)
    lq_fwd_out[b] = lq_fwd;
}

template <typename T>
__global__ __launch_bounds__(128) void propose_mala_substep_warp_kernel(std::size_t B,
                                                                        int ne,
                                                                        bool use_ghmc,
                                                                        double gamma,
                                                                        double noise_scale,
                                                                        const std::uint8_t* active_mask_ne,
                                                                        bool pbc_enabled,
                                                                        const double* lat_9,
                                                                        const double* inv_9,
                                                                        std::uint64_t seed,
                                                                        std::uint64_t step_tag,
                                                                        const T* R_curr,
                                                                        const double* sig1_b_x_ne,
                                                                        const double* ds1_b_x_d,
                                                                        const double* mom_curr_b_x_d,
                                                                        T* R_prop_out,
                                                                        double* p_in_b_x_d_out,
                                                                        double* p_half_b_x_d_out,
                                                                        double* lq_fwd_out) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) << 2) + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (b >= B)
    return;

  double lat[9] = {0.0}, inv[9] = {0.0};
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      lat[k] = lat_9[k];
      inv[k] = inv_9[k];
    }
  }

  const int D = 3 * ne;
  const T* x1 = R_curr + b * static_cast<std::size_t>(D);
  const double* sig1 = sig1_b_x_ne + b * static_cast<std::size_t>(ne);
  const double* ds1 = ds1_b_x_d + b * static_cast<std::size_t>(D);
  const double* mom = use_ghmc ? (mom_curr_b_x_d + b * static_cast<std::size_t>(D)) : nullptr;
  T* x2 = R_prop_out + b * static_cast<std::size_t>(D);
  // Plain MALA never reads the incoming momentum.  Avoid both the global
  // writes and the scratch allocation unless GHMC needs them for the
  // momentum refresh/acceptance update.
  double* pin_b = use_ghmc ? (p_in_b_x_d_out + b * static_cast<std::size_t>(D)) : nullptr;
  double* phalf_b = p_half_b_x_d_out + b * static_cast<std::size_t>(D);

  DevPhiloxStream rng(seed, step_tag, b);
  double lq_fwd_loc = 0.0;

  for (int i = lane; i < ne; i += 32) {
    const bool active = (active_mask_ne == nullptr) || (active_mask_ne[i] != 0);
    const double sig = sig1[i];
    const double inv_sig = 1.0 / fmax(sig, 1.0e-30);
    const std::uint32_t d0 = static_cast<std::uint32_t>(3 * i);
    double za0 = 0.0, za1 = 0.0, zb0 = 0.0, zb1 = 0.0;
    rng.normal_pair_at(d0 >> 1, za0, za1);
    rng.normal_pair_at((d0 >> 1) + 1u, zb0, zb1);
    double eps[3];
    if ((d0 & 1u) == 0u) {
      eps[0] = za0;
      eps[1] = za1;
      eps[2] = zb0;
    } else {
      eps[0] = za1;
      eps[1] = zb0;
      eps[2] = zb1;
    }

    double r2[3] = {
        static_cast<double>(x1[3 * i + 0]),
        static_cast<double>(x1[3 * i + 1]),
        static_cast<double>(x1[3 * i + 2]),
    };
    double pin_sq = 0.0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const double pin = use_ghmc ? (gamma * mom[3 * i + k] + noise_scale * eps[k]) : eps[k];
      const double u1 = ds1[3 * i + k] * inv_sig;
      const double phalf = pin + u1;
      if (pin_b != nullptr)
        pin_b[3 * i + k] = pin;
      phalf_b[3 * i + k] = phalf;
      if (active)
        r2[k] += sig * phalf;
      pin_sq += pin * pin;
    }
    if (pbc_enabled)
      wrap_point_to_cell_dev(r2, lat, inv);
    if (active)
      lq_fwd_loc += -0.5 * pin_sq - 3.0 * log(sig);

    x2[3 * i + 0] = static_cast<T>(r2[0]);
    x2[3 * i + 1] = static_cast<T>(r2[1]);
    x2[3 * i + 2] = static_cast<T>(r2[2]);
  }

  const double lq_fwd = warp_sum_f64_smp(lq_fwd_loc);
  if (lane == 0)
    lq_fwd_out[b] = lq_fwd;
}

template <typename T, bool kIsBarker>
__global__ __launch_bounds__(128) void accept_mala_substep_warp_kernel(std::size_t B,
                                                                       int ne,
                                                                       int natoms,
                                                                       double width,
                                                                       double sampling_alpha,
                                                                       const double* d_alpha_per_walker,
                                                                       bool use_nuclear_scale,
                                                                       int scale_mode,
                                                                       double c_core,
                                                                       double s_min,
                                                                       double s_max,
                                                                       double softmin_beta,
                                                                       double unr_a,
                                                                       double max_global_drift_norm,
                                                                       bool unr_metric_drift,
                                                                       bool use_ghmc,
                                                                       const std::uint8_t* active_mask_ne,
                                                                       bool pbc_enabled,
                                                                       const double* lat_9,
                                                                       const double* inv_9,
                                                                       const double* atom_coords_3a,
                                                                       const double* atom_inv_z,
                                                                       std::uint64_t seed,
                                                                       std::uint64_t step_tag,
                                                                       T* R_curr,
                                                                       T* sign_curr,
                                                                       T* log_abs_curr,
                                                                       T* grad_r_curr,
                                                                       double* lp_curr,
                                                                       std::uint8_t* state_ok_curr,
                                                                       double* s1_b_x_ne,
                                                                       double* sig1_b_x_ne,
                                                                       double* ds1_b_x_d,
                                                                       double* mom_curr_b_x_d,
                                                                       const T* R_prop,
                                                                       const T* sign_prop,
                                                                       const T* log_abs_prop,
                                                                       const T* grad_r_prop,
                                                                       const double* p_in_b_x_d,
                                                                       const double* p_half_b_x_d,
                                                                       const double* lq_fwd_in,
                                                                       double* s2_b_x_ne_scr,
                                                                       double* sig2_b_x_ne_scr,
                                                                       double* ds2_b_x_d_scr,
                                                                       double* p_out_b_x_d_scr,
                                                                       std::uint64_t* accept_counter) {
  extern __shared__ double s_atom_buf[];
  __shared__ std::uint64_t s_acc[4];
  const bool use_smem = use_nuclear_scale && (natoms > 0 && natoms <= kMaxSmemAtoms);
  if (use_smem) {
    load_atom_scale_smem_dev(natoms, c_core, atom_coords_3a, atom_inv_z, s_atom_buf);
  }

  const unsigned int wid = static_cast<unsigned int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) << 2) + wid;
  if (lane == 0)
    s_acc[wid] = 0ULL;
  if (use_smem)
    __syncthreads();

  const double* coords_ptr = use_smem ? s_atom_buf : atom_coords_3a;
  const double* extra_ptr = use_smem ? (s_atom_buf + 3 * natoms) : atom_inv_z;

  if (b < B) {
    double lat[9] = {0.0}, inv[9] = {0.0};
    if (pbc_enabled) {
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        lat[k] = lat_9[k];
        inv[k] = inv_9[k];
      }
    }

    const int D = 3 * ne;
    T* x1 = R_curr + b * static_cast<std::size_t>(D);
    const T* x2 = R_prop + b * static_cast<std::size_t>(D);
    const T* g2 = grad_r_prop + b * static_cast<std::size_t>(D);
    double* s1 = s1_b_x_ne + b * static_cast<std::size_t>(ne);
    double* sig1 = sig1_b_x_ne + b * static_cast<std::size_t>(ne);
    double* ds1 = ds1_b_x_d + b * static_cast<std::size_t>(D);
    double* mom = use_ghmc ? (mom_curr_b_x_d + b * static_cast<std::size_t>(D)) : nullptr;
    const double* pin_b = (!kIsBarker && use_ghmc) ? (p_in_b_x_d + b * static_cast<std::size_t>(D)) : nullptr;
    const double* phalf_b = (!kIsBarker) ? (p_half_b_x_d + b * static_cast<std::size_t>(D)) : nullptr;
    double* s2 = s2_b_x_ne_scr + b * static_cast<std::size_t>(ne);
    double* sig2 = sig2_b_x_ne_scr + b * static_cast<std::size_t>(ne);
    double* ds2 = ds2_b_x_d_scr + b * static_cast<std::size_t>(D);
    double* p_out = (!kIsBarker && use_ghmc) ? (p_out_b_x_d_scr + b * static_cast<std::size_t>(D)) : nullptr;

    const double alpha_b = walker_alpha_dev(d_alpha_per_walker, b, sampling_alpha);
    const double w_b = walker_width_dev(width, d_alpha_per_walker, b);
    const bool use_fp = (!kIsBarker) && use_nuclear_scale && natoms > 0 && unr_metric_drift;
    bool force2_finite_lane = true;
    double u2_loc = 0.0;

    for (int i = lane; i < ne; i += 32) {
      const double r2[3] = {
          static_cast<double>(x2[3 * i + 0]),
          static_cast<double>(x2[3 * i + 1]),
          static_cast<double>(x2[3 * i + 2]),
      };
      double g_log_s[3] = {0.0, 0.0, 0.0};
      const double s_i =
          (use_nuclear_scale && natoms > 0)
              ? local_scale_and_log_grad_1e_dev(r2, natoms, coords_ptr, extra_ptr, use_smem, true, scale_mode, c_core,
                                                s_min, s_max, softmin_beta, pbc_enabled, lat, inv, use_fp, g_log_s)
              : 1.0;
      const double sig_i = w_b * s_i;
      s2[i] = s_i;
      sig2[i] = sig_i;

      double raw_f[3];
      for (int k = 0; k < 3; ++k) {
        const double fv = alpha_b * static_cast<double>(g2[3 * i + k]);
        if (!force_elem_is_safe_dev(fv)) {
          force2_finite_lane = false;
          raw_f[k] = 0.0;
        } else {
          raw_f[k] = use_fp ? (fv + 2.0 * g_log_s[k]) : fv;
        }
      }

      double d_i[3];
      unr_damp_1e_dev(raw_f, sig_i, unr_a, kIsBarker, d_i);
      ds2[3 * i + 0] = d_i[0];
      ds2[3 * i + 1] = d_i[1];
      ds2[3 * i + 2] = d_i[2];

      if (max_global_drift_norm > 0.0) {
        const double sq = d_i[0] * d_i[0] + d_i[1] * d_i[1] + d_i[2] * d_i[2];
        const double two_tau = sig_i * sig_i;
        if constexpr (kIsBarker) {
          u2_loc += fmax(0.25 * two_tau, 0.0) * sq;
        } else {
          u2_loc += sq / fmax(two_tau, 1.0e-30);
        }
      }
    }

    const bool force2_finite = (__all_sync(kFullWarpMask, force2_finite_lane) != 0);
    if (max_global_drift_norm > 0.0) {
      const double u_norm = sqrt(warp_sum_f64_smp(u2_loc));
      if (u_norm > max_global_drift_norm) {
        const double cap_scale = max_global_drift_norm / fmax(u_norm, 1.0e-30);
        for (int k = lane; k < D; k += 32)
          ds2[k] *= cap_scale;
        __syncwarp();
      }
    }

    double lq_rev_loc = 0.0;
    for (int i = lane; i < ne; i += 32) {
      const bool active = (active_mask_ne == nullptr) || (active_mask_ne[i] != 0);
      const double sig = sig2[i];
      if constexpr (kIsBarker) {
        if (!active)
          continue;
        const double r1[3] = {
            static_cast<double>(x1[3 * i + 0]),
            static_cast<double>(x1[3 * i + 1]),
            static_cast<double>(x1[3 * i + 2]),
        };
        const double r2[3] = {
            static_cast<double>(x2[3 * i + 0]),
            static_cast<double>(x2[3 * i + 1]),
            static_cast<double>(x2[3 * i + 2]),
        };
        double diff[3] = {r1[0] - r2[0], r1[1] - r2[1], r1[2] - r2[2]};
        mic_disp_dev(diff, pbc_enabled, lat, inv);
        double sq = 0.0, skew = 0.0;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          sq += diff[k] * diff[k];
          skew -= softplus_stable_dev(-ds2[3 * i + k] * diff[k]);
        }
        lq_rev_loc += -0.5 * sq / (sig * sig) - 3.0 * log(sig) + skew;
      } else {
        const double inv_sig2 = 1.0 / fmax(sig, 1.0e-30);
        const double s_ratio = s1[i] / fmax(s2[i], 1.0e-30);
        double pout_sq = 0.0;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const double u2 = ds2[3 * i + k] * inv_sig2;
          const double po = s_ratio * phalf_b[3 * i + k] + u2;
          if (p_out != nullptr)
            p_out[3 * i + k] = po;
          pout_sq += po * po;
        }
        if (active)
          lq_rev_loc += -0.5 * pout_sq - 3.0 * log(sig);
      }
    }
    const double lq_rev = warp_sum_f64_smp(lq_rev_loc);

    int acc_int = 0;
    int s1_ok_int = 0;
    if (lane == 0) {
      const double lp_1 = lp_curr[b];
      const bool state_1_ok = (state_ok_curr[b] != 0);
      const double s2_sign = static_cast<double>(sign_prop[b]);
      const double la_2 = static_cast<double>(log_abs_prop[b]);
      const double lp_2 = (s2_sign == 0.0 || !isfinite(la_2)) ? (-1.0 / 0.0) : (alpha_b * la_2);
      const bool state_2_ok = lp_is_safe_dev(lp_2) && force2_finite;

      const double lq_fwd = lq_fwd_in[b];
      const double log_ratio = lp_2 + lq_rev - lp_1 - lq_fwd;
      DevPhiloxStream rng_acc(seed ^ 0xABCDEF0123456789ULL, step_tag, b);
      const double log_u = log(rng_acc.uniform_01());

      const bool valid_2 = state_2_ok && isfinite(lq_fwd) && !isnan(lq_rev);
      const bool accepted =
          state_1_ok ? (valid_2 && !isnan(log_ratio) && (log_ratio > log_u)) : (valid_2 && isfinite(lq_rev));
      acc_int = accepted ? 1 : 0;
      s1_ok_int = state_1_ok ? 1 : 0;
      if (accepted) {
        sign_curr[b] = sign_prop[b];
        log_abs_curr[b] = log_abs_prop[b];
        lp_curr[b] = lp_2;
        state_ok_curr[b] = state_2_ok ? 1 : 0;
        s_acc[wid] = 1ULL;
      }
    }
    const bool accepted = (__shfl_sync(kFullWarpMask, acc_int, 0) != 0);
    const bool state_1_ok = (__shfl_sync(kFullWarpMask, s1_ok_int, 0) != 0);

    if constexpr (!kIsBarker) {
      if (use_ghmc) {
        for (int i = lane; i < ne; i += 32) {
          if (active_mask_ne != nullptr && active_mask_ne[i] == 0)
            continue;
          for (int k = 0; k < 3; ++k) {
            mom[3 * i + k] = accepted ? (state_1_ok ? p_out[3 * i + k] : pin_b[3 * i + k]) : (-pin_b[3 * i + k]);
          }
        }
      }
    }
    if (accepted) {
      T* g1 = grad_r_curr + b * static_cast<std::size_t>(D);
      for (int d = lane; d < D; d += 32) {
        x1[d] = x2[d];
        g1[d] = g2[d];
        ds1[d] = ds2[d];
      }
      for (int i = lane; i < ne; i += 32) {
        s1[i] = s2[i];
        sig1[i] = sig2[i];
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    const std::uint64_t tot = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3];
    if (tot > 0ULL) {
      atomicAdd(reinterpret_cast<unsigned long long*>(accept_counter), static_cast<unsigned long long>(tot));
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void sampler_diagnostics_reduce_warp_kernel(std::size_t B,
                                                                              int ne,
                                                                              int natoms,
                                                                              bool has_heavy,
                                                                              bool pbc_enabled,
                                                                              const double* lat_9,
                                                                              const double* inv_9,
                                                                              const double* atom_coords_3a,
                                                                              const double* atom_charges,
                                                                              const T* pos_before,
                                                                              const T* pos_after,
                                                                              const double* lp_before,
                                                                              const double* lp_after,
                                                                              double* stats_12_out) {
  extern __shared__ double s_atom_buf[];
  __shared__ double s_vals[4][11];
  const bool use_smem = (natoms > 0 && natoms <= kMaxSmemAtoms);
  if (use_smem) {
    double* s_coords = s_atom_buf;
    double* s_cut_sq = s_atom_buf + 3 * natoms;
    for (int idx = static_cast<int>(threadIdx.x); idx < 3 * natoms; idx += 128) {
      s_coords[idx] = atom_coords_3a[idx];
    }
    for (int a = static_cast<int>(threadIdx.x); a < natoms; a += 128) {
      const double z = atom_charges[a];
      const double z_safe = fmax(z, 1.0);
      const double cutoff = has_heavy ? ((z >= 3.0) ? (2.0 / z_safe) : -1.0) : (1.0 / z_safe);
      s_cut_sq[a] = (cutoff > 0.0) ? (cutoff * cutoff - 1.0e-12) : -1.0;
    }
    __syncthreads();
  }
  const double* coords_ptr = use_smem ? s_atom_buf : atom_coords_3a;
  const double* cut_sq_ptr = use_smem ? (s_atom_buf + 3 * natoms) : nullptr;

  const unsigned int wid = static_cast<unsigned int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) << 2) + wid;

  double tot_sq = 0.0, core_sq = 0.0, val_sq = 0.0;
  double core_cnt = 0.0, val_cnt = 0.0;

  if (b < B) {
    double lat[9] = {0.0}, inv[9] = {0.0};
    if (pbc_enabled) {
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        lat[k] = lat_9[k];
        inv[k] = inv_9[k];
      }
    }
    const int D = 3 * ne;
    const T* bef = pos_before + b * static_cast<std::size_t>(D);
    const T* aft = pos_after + b * static_cast<std::size_t>(D);

    for (int i = lane; i < ne; i += 32) {
      const double rb[3] = {
          static_cast<double>(bef[3 * i + 0]),
          static_cast<double>(bef[3 * i + 1]),
          static_cast<double>(bef[3 * i + 2]),
      };
      bool is_core = false;
      for (int a = 0; a < natoms; ++a) {
        double c_sq = 0.0;
        if (use_smem) {
          c_sq = cut_sq_ptr[a];
          if (c_sq <= 0.0)
            continue;
        } else {
          const double z = atom_charges[a];
          const double z_safe = fmax(z, 1.0);
          const double cutoff = has_heavy ? ((z >= 3.0) ? (2.0 / z_safe) : -1.0) : (1.0 / z_safe);
          if (cutoff <= 0.0)
            continue;
          c_sq = cutoff * cutoff - 1.0e-12;
        }
        double da[3] = {
            rb[0] - coords_ptr[3 * a + 0],
            rb[1] - coords_ptr[3 * a + 1],
            rb[2] - coords_ptr[3 * a + 2],
        };
        mic_disp_dev(da, pbc_enabled, lat, inv);
        if (da[0] * da[0] + da[1] * da[1] + da[2] * da[2] < c_sq) {
          is_core = true;
          break;
        }
      }
      double disp[3] = {
          static_cast<double>(aft[3 * i + 0]) - rb[0],
          static_cast<double>(aft[3 * i + 1]) - rb[1],
          static_cast<double>(aft[3 * i + 2]) - rb[2],
      };
      mic_disp_dev(disp, pbc_enabled, lat, inv);
      const double sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
      tot_sq += sq;
      if (is_core) {
        core_sq += sq;
        core_cnt += 1.0;
      } else {
        val_sq += sq;
        val_cnt += 1.0;
      }
    }
  }

  tot_sq = warp_sum_f64_smp(tot_sq);
  core_sq = warp_sum_f64_smp(core_sq);
  val_sq = warp_sum_f64_smp(val_sq);
  core_cnt = warp_sum_f64_smp(core_cnt);
  val_cnt = warp_sum_f64_smp(val_cnt);

  if (lane == 0) {
    s_vals[wid][0] = tot_sq;
    s_vals[wid][1] = core_sq;
    s_vals[wid][2] = val_sq;
    s_vals[wid][3] = core_cnt;
    s_vals[wid][4] = val_cnt;
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0, f_cnt = 0.0;
    if (b < B) {
      const double x = lp_before[b];
      const double y = lp_after[b];
      if (isfinite(x) && isfinite(y)) {
        sx = x;
        sy = y;
        sxx = x * x;
        syy = y * y;
        sxy = x * y;
        f_cnt = 1.0;
      }
    }
    s_vals[wid][5] = sx;
    s_vals[wid][6] = sy;
    s_vals[wid][7] = sxx;
    s_vals[wid][8] = syy;
    s_vals[wid][9] = sxy;
    s_vals[wid][10] = f_cnt;
  }
  __syncthreads();

  if (threadIdx.x < 11) {
    const int k = static_cast<int>(threadIdx.x);
    const double sum = s_vals[0][k] + s_vals[1][k] + s_vals[2][k] + s_vals[3][k];
    if (sum != 0.0)
      atomicAdd(stats_12_out + k, sum);
  }
}

// =============================================================================
// Batched VRAM-Resident Single-Electron MH (`K == 1`) & MTM (`K >= 2`) Kernels
// =============================================================================

__global__ void
se_init_group_meta_kernel(std::size_t B, int K, int* d_gw, int* d_gq, int* d_mg, int* d_gq_rev, int* d_mg_rev) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < B) {
    d_gw[idx] = static_cast<int>(idx);
    d_gq[idx] = static_cast<int>(idx) * K;
    if (d_gq_rev != nullptr)
      d_gq_rev[idx] = static_cast<int>(idx) * (K - 1);
  }
  if (idx == B) {
    d_gq[B] = static_cast<int>(B) * K;
    if (d_gq_rev != nullptr)
      d_gq_rev[B] = static_cast<int>(B) * (K - 1);
  }
  const std::size_t bk = B * static_cast<std::size_t>(K);
  if (idx < bk) {
    d_mg[idx] = static_cast<int>(idx / static_cast<std::size_t>(K));
  }
  if (d_mg_rev != nullptr && K > 1) {
    const std::size_t bkm1 = B * static_cast<std::size_t>(K - 1);
    if (idx < bkm1) {
      d_mg_rev[idx] = static_cast<int>(idx / static_cast<std::size_t>(K - 1));
    }
  }
}

template <typename T>
__global__ void propose_se_1e_kernel(std::size_t B,
                                     int ne,
                                     int e,
                                     int K,
                                     int natoms,
                                     double width,
                                     const double* d_alpha_per_walker,
                                     bool legacy_harmonic,
                                     bool compute_sig_y,
                                     bool use_nuclear_scale,
                                     int scale_mode,
                                     double c_core,
                                     double s_min,
                                     double s_max,
                                     double softmin_beta,
                                     bool pbc_enabled,
                                     const double* lat_9,
                                     const double* inv_9,
                                     const double* atom_coords_3a,
                                     const double* atom_inv_z,
                                     std::uint64_t seed,
                                     std::uint64_t step_tag,
                                     const T* R_curr,
                                     int* d_ge_out,
                                     T* d_y_cand_out,
                                     double* d_sig_x_out,
                                     double* d_sig_y_out) {
  extern __shared__ double s_atom_buf[];
  const bool need_atoms = (legacy_harmonic || use_nuclear_scale) && natoms > 0;
  const bool use_smem = need_atoms && (natoms <= kMaxSmemAtoms);
  if (use_smem) {
    load_atom_scale_smem_dev(natoms, c_core, atom_coords_3a, atom_inv_z, s_atom_buf);
    __syncthreads();
  }
  const double* coords_ptr = use_smem ? s_atom_buf : atom_coords_3a;
  const double* extra_ptr = use_smem ? (s_atom_buf + 3 * natoms) : atom_inv_z;

  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t k_sz = static_cast<std::size_t>(K);
  if (idx >= B * k_sz)
    return;
  const std::size_t b = idx / k_sz;
  const int j = static_cast<int>(idx % k_sz);
  if (j == 0)
    d_ge_out[b] = e;

  double lat[9] = {0.0}, inv[9] = {0.0};
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      lat[k] = lat_9[k];
      inv[k] = inv_9[k];
    }
  }

  const std::size_t off_e = (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(e)) * 3;
  const double r_x[3] = {
      static_cast<double>(R_curr[off_e + 0]),
      static_cast<double>(R_curr[off_e + 1]),
      static_cast<double>(R_curr[off_e + 2]),
  };
  const double w_b = walker_width_dev(width, d_alpha_per_walker, b);
  double s_x = 1.0;
  if (legacy_harmonic && natoms > 0) {
    s_x = legacy_harmonic_scale_1e_dev(r_x, natoms, coords_ptr);
  } else if (use_nuclear_scale && natoms > 0) {
    s_x = local_scale_1e_dev(r_x, natoms, coords_ptr, extra_ptr, use_smem, true, scale_mode, c_core, s_min, s_max,
                             softmin_beta, pbc_enabled, lat, inv);
  }
  const double sig_x = w_b * s_x;
  if (j == 0)
    d_sig_x_out[b] = sig_x;

  DevPhiloxStream rng(seed, step_tag, b);
  const std::uint32_t m = static_cast<std::uint32_t>(j >> 1);
  double ex = 0.0, ey = 0.0, ez = 0.0, unused = 0.0;
  if ((j & 1) == 0) {
    rng.normal_pair_at(3u * m, ex, ey);
    rng.normal_pair_at(3u * m + 1u, ez, unused);
  } else {
    rng.normal_pair_at(3u * m + 1u, unused, ex);
    rng.normal_pair_at(3u * m + 2u, ey, ez);
  }
  double r_y[3] = {r_x[0] + sig_x * ex, r_x[1] + sig_x * ey, r_x[2] + sig_x * ez};
  if (pbc_enabled)
    wrap_point_to_cell_dev(r_y, lat, inv);

  d_y_cand_out[idx * 3 + 0] = static_cast<T>(r_y[0]);
  d_y_cand_out[idx * 3 + 1] = static_cast<T>(r_y[1]);
  d_y_cand_out[idx * 3 + 2] = static_cast<T>(r_y[2]);

  if (compute_sig_y) {
    double s_y = 1.0;
    if (legacy_harmonic && natoms > 0) {
      s_y = legacy_harmonic_scale_1e_dev(r_y, natoms, coords_ptr);
    } else if (use_nuclear_scale && natoms > 0) {
      s_y = local_scale_1e_dev(r_y, natoms, coords_ptr, extra_ptr, use_smem, true, scale_mode, c_core, s_min, s_max,
                               softmin_beta, pbc_enabled, lat, inv);
    }
    d_sig_y_out[idx] = w_b * s_y;
  }
}

template <typename T>
__global__ void accept_se_mh_kernel(std::size_t B,
                                    int ne,
                                    int e,
                                    double sampling_alpha,
                                    const double* d_alpha_per_walker,
                                    bool legacy_harmonic,
                                    bool asymmetric,
                                    bool pbc_enabled,
                                    const double* lat_9,
                                    const double* inv_9,
                                    std::uint64_t seed,
                                    std::uint64_t step_tag,
                                    T* R_curr,
                                    T* sign_curr,
                                    T* log_abs_curr,
                                    double* lp_curr,
                                    const T* d_y_cand,
                                    const T* d_sign_cand,
                                    const T* d_log_abs_cand,
                                    const double* d_sig_x,
                                    const double* d_sig_y,
                                    std::uint64_t* accept_counter) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  std::uint64_t acc_flag = 0ULL;

  if (b < B) {
    const double alpha_b = walker_alpha_dev(d_alpha_per_walker, b, sampling_alpha);
    const double lp_1 = lp_curr[b];
    const double s2_sign = static_cast<double>(d_sign_cand[b]);
    const double la_2 = static_cast<double>(d_log_abs_cand[b]);
    const double lp_2 = (s2_sign == 0.0 || !isfinite(la_2)) ? (-1.0 / 0.0) : (alpha_b * la_2);
    const bool state_1_ok = lp_is_safe_dev(lp_1);
    const bool state_2_ok = lp_is_safe_dev(lp_2);

    const std::size_t off_e = (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(e)) * 3;
    double log_ratio = lp_2 - lp_1;
    bool q_valid = true;
    bool q_rev_finite = true;
    if (asymmetric && state_2_ok) {
      double lat[9] = {0.0}, inv[9] = {0.0};
      if (pbc_enabled && !legacy_harmonic) {
#pragma unroll
        for (int k = 0; k < 9; ++k) {
          lat[k] = lat_9[k];
          inv[k] = inv_9[k];
        }
      }
      double diff[3] = {
          static_cast<double>(d_y_cand[3 * b + 0]) - static_cast<double>(R_curr[off_e + 0]),
          static_cast<double>(d_y_cand[3 * b + 1]) - static_cast<double>(R_curr[off_e + 1]),
          static_cast<double>(d_y_cand[3 * b + 2]) - static_cast<double>(R_curr[off_e + 2]),
      };
      if (pbc_enabled && !legacy_harmonic)
        mic_disp_dev(diff, true, lat, inv);
      const double sq = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
      const double sig_fwd = d_sig_x[b];
      const double sig_rev = d_sig_y[b];
      const double lq_fwd = -0.5 * sq / (sig_fwd * sig_fwd) - 3.0 * log(sig_fwd);
      const double lq_rev = -0.5 * sq / (sig_rev * sig_rev) - 3.0 * log(sig_rev);
      log_ratio = lp_2 + lq_rev - lp_1 - lq_fwd;
      q_valid = isfinite(lq_fwd) && !isnan(lq_rev);
      q_rev_finite = isfinite(lq_rev);
    }

    DevPhiloxStream rng_acc(seed ^ 0xABCDEF0123456789ULL, step_tag, b);
    const double log_u = log(rng_acc.uniform_01());
    const bool valid_2 = state_2_ok && q_valid;
    const bool cond = state_1_ok ? (valid_2 && !isnan(log_ratio) && (log_ratio > log_u)) : (valid_2 && q_rev_finite);
    if (cond) {
      R_curr[off_e + 0] = d_y_cand[3 * b + 0];
      R_curr[off_e + 1] = d_y_cand[3 * b + 1];
      R_curr[off_e + 2] = d_y_cand[3 * b + 2];
      sign_curr[b] = d_sign_cand[b];
      log_abs_curr[b] = d_log_abs_cand[b];
      lp_curr[b] = lp_2;
      acc_flag = 1ULL;
    }
  }

  const std::uint64_t warp_acc = warp_sum_u64_smp(acc_flag);
  if ((threadIdx.x & 31) == 0 && warp_acc > 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(accept_counter), static_cast<unsigned long long>(warp_acc));
  }
}

template <typename T>
__global__ void se_mtm_select_and_propose_rev_kernel(std::size_t B,
                                                     int ne,
                                                     int e,
                                                     int K,
                                                     int natoms,
                                                     double width,
                                                     double sampling_alpha,
                                                     const double* d_alpha_per_walker,
                                                     bool legacy_harmonic,
                                                     bool use_nuclear_scale,
                                                     int scale_mode,
                                                     double c_core,
                                                     double s_min,
                                                     double s_max,
                                                     double softmin_beta,
                                                     bool pbc_enabled,
                                                     const double* lat_9,
                                                     const double* inv_9,
                                                     const double* atom_coords_3a,
                                                     const double* atom_inv_z,
                                                     std::uint64_t seed,
                                                     std::uint64_t step_tag,
                                                     const T* R_curr,
                                                     const T* d_y_cand,
                                                     const T* d_sign_cand,
                                                     const T* d_log_abs_cand,
                                                     const double* d_sig_y,
                                                     T* d_y_sel_out,
                                                     T* d_sign_sel_out,
                                                     T* d_log_abs_sel_out,
                                                     double* d_log_num_out,
                                                     std::uint8_t* d_sel_ok_out,
                                                     T* d_x_star_out,
                                                     double* d_sig_xstar_out) {
  extern __shared__ double s_atom_buf[];
  const bool need_atoms = (legacy_harmonic || use_nuclear_scale) && natoms > 0;
  const bool use_smem = need_atoms && (natoms <= kMaxSmemAtoms);
  if (use_smem) {
    load_atom_scale_smem_dev(natoms, c_core, atom_coords_3a, atom_inv_z, s_atom_buf);
    __syncthreads();
  }
  const double* coords_ptr = use_smem ? s_atom_buf : atom_coords_3a;
  const double* extra_ptr = use_smem ? (s_atom_buf + 3 * natoms) : atom_inv_z;

  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;

  double lat[9] = {0.0}, inv[9] = {0.0};
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      lat[k] = lat_9[k];
      inv[k] = inv_9[k];
    }
  }

  const std::size_t off_e = (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(e)) * 3;
  const double r_x[3] = {
      static_cast<double>(R_curr[off_e + 0]),
      static_cast<double>(R_curr[off_e + 1]),
      static_cast<double>(R_curr[off_e + 2]),
  };

  const double alpha_b = walker_alpha_dev(d_alpha_per_walker, b, sampling_alpha);
  const double w_b = walker_width_dev(width, d_alpha_per_walker, b);
  const std::size_t bk0 = b * static_cast<std::size_t>(K);
  auto eval_lw_y = [&](int j) -> double {
    const std::size_t idx = bk0 + static_cast<std::size_t>(j);
    const double s_j = static_cast<double>(d_sign_cand[idx]);
    const double la_j = static_cast<double>(d_log_abs_cand[idx]);
    const double lp_j = (s_j == 0.0 || !isfinite(la_j)) ? (-1.0 / 0.0) : (alpha_b * la_j);
    if (!lp_is_safe_dev(lp_j))
      return -1.0 / 0.0;
    double diff[3] = {
        r_x[0] - static_cast<double>(d_y_cand[idx * 3 + 0]),
        r_x[1] - static_cast<double>(d_y_cand[idx * 3 + 1]),
        r_x[2] - static_cast<double>(d_y_cand[idx * 3 + 2]),
    };
    if (pbc_enabled && !legacy_harmonic)
      mic_disp_dev(diff, true, lat, inv);
    const double sq = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
    const double sy = d_sig_y[idx];
    const double lq = -0.5 * sq / (sy * sy) - 3.0 * log(sy);
    const double lw = lp_j + lq;
    return isfinite(lw) ? lw : (-1.0 / 0.0);
  };

  double lw_reg[16];
  double max_lw = -1.0 / 0.0;
  int last_valid = -1;
  for (int j = 0; j < K; ++j) {
    const double lw = eval_lw_y(j);
    if (j < 16)
      lw_reg[j] = lw;
    if (isfinite(lw)) {
      if (lw > max_lw)
        max_lw = lw;
      last_valid = j;
    }
  }

  const std::size_t bkm1 = b * static_cast<std::size_t>(K - 1);
  if (last_valid < 0) {
    d_sel_ok_out[b] = 0;
    d_log_num_out[b] = -1.0 / 0.0;
    d_y_sel_out[3 * b + 0] = R_curr[off_e + 0];
    d_y_sel_out[3 * b + 1] = R_curr[off_e + 1];
    d_y_sel_out[3 * b + 2] = R_curr[off_e + 2];
    d_sign_sel_out[b] = static_cast<T>(0);
    d_log_abs_sel_out[b] = static_cast<T>(-1.0 / 0.0);
    for (int j = 0; j < K - 1; ++j) {
      d_x_star_out[(bkm1 + static_cast<std::size_t>(j)) * 3 + 0] = R_curr[off_e + 0];
      d_x_star_out[(bkm1 + static_cast<std::size_t>(j)) * 3 + 1] = R_curr[off_e + 1];
      d_x_star_out[(bkm1 + static_cast<std::size_t>(j)) * 3 + 2] = R_curr[off_e + 2];
      d_sig_xstar_out[bkm1 + static_cast<std::size_t>(j)] = w_b;
    }
    return;
  }

  double sum_exp = 0.0;
  for (int j = 0; j < K; ++j) {
    const double lw = (j < 16) ? lw_reg[j] : eval_lw_y(j);
    if (isfinite(lw))
      sum_exp += exp(lw - max_lw);
  }
  const double log_num = max_lw + log(sum_exp);
  DevPhiloxStream rng(seed ^ 0x4D544D53454C0001ULL, step_tag, b);
  const double target = rng.uniform_01() * sum_exp;
  double cdf = 0.0;
  int chosen = last_valid;
  for (int j = 0; j < K; ++j) {
    const double lw = (j < 16) ? lw_reg[j] : eval_lw_y(j);
    if (isfinite(lw)) {
      cdf += exp(lw - max_lw);
      if (target <= cdf) {
        chosen = j;
        break;
      }
    }
  }

  const std::size_t sel_idx = bk0 + static_cast<std::size_t>(chosen);
  const double y_sel[3] = {
      static_cast<double>(d_y_cand[sel_idx * 3 + 0]),
      static_cast<double>(d_y_cand[sel_idx * 3 + 1]),
      static_cast<double>(d_y_cand[sel_idx * 3 + 2]),
  };
  const double sig_ysel = d_sig_y[sel_idx];

  d_sel_ok_out[b] = 1;
  d_log_num_out[b] = log_num;
  d_y_sel_out[3 * b + 0] = d_y_cand[sel_idx * 3 + 0];
  d_y_sel_out[3 * b + 1] = d_y_cand[sel_idx * 3 + 1];
  d_y_sel_out[3 * b + 2] = d_y_cand[sel_idx * 3 + 2];
  d_sign_sel_out[b] = d_sign_cand[sel_idx];
  d_log_abs_sel_out[b] = d_log_abs_cand[sel_idx];

  for (int j = 0; j < K - 1; ++j) {
    double xs[3] = {
        y_sel[0] + sig_ysel * rng.normal(),
        y_sel[1] + sig_ysel * rng.normal(),
        y_sel[2] + sig_ysel * rng.normal(),
    };
    if (pbc_enabled)
      wrap_point_to_cell_dev(xs, lat, inv);
    const std::size_t xidx = bkm1 + static_cast<std::size_t>(j);
    d_x_star_out[xidx * 3 + 0] = static_cast<T>(xs[0]);
    d_x_star_out[xidx * 3 + 1] = static_cast<T>(xs[1]);
    d_x_star_out[xidx * 3 + 2] = static_cast<T>(xs[2]);
    double s_xs = 1.0;
    if (legacy_harmonic && natoms > 0) {
      s_xs = legacy_harmonic_scale_1e_dev(xs, natoms, coords_ptr);
    } else if (use_nuclear_scale && natoms > 0) {
      s_xs = local_scale_1e_dev(xs, natoms, coords_ptr, extra_ptr, use_smem, true, scale_mode, c_core, s_min, s_max,
                                softmin_beta, pbc_enabled, lat, inv);
    }
    d_sig_xstar_out[xidx] = w_b * s_xs;
  }
}

template <typename T>
__global__ void accept_se_mtm_kernel(std::size_t B,
                                     int ne,
                                     int e,
                                     int K,
                                     double sampling_alpha,
                                     const double* d_alpha_per_walker,
                                     bool legacy_harmonic,
                                     bool pbc_enabled,
                                     const double* lat_9,
                                     const double* inv_9,
                                     std::uint64_t seed,
                                     std::uint64_t step_tag,
                                     T* R_curr,
                                     T* sign_curr,
                                     T* log_abs_curr,
                                     double* lp_curr,
                                     const double* d_sig_x,
                                     const T* d_y_sel,
                                     const T* d_sign_sel,
                                     const T* d_log_abs_sel,
                                     const double* d_log_num,
                                     const std::uint8_t* d_sel_ok,
                                     const T* d_x_star,
                                     const T* d_sign_star,
                                     const T* d_log_abs_star,
                                     const double* d_sig_xstar,
                                     std::uint64_t* accept_counter) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  std::uint64_t acc_flag = 0ULL;

  if (b < B && d_sel_ok[b] != 0) {
    double lat[9] = {0.0}, inv[9] = {0.0};
    if (pbc_enabled && !legacy_harmonic) {
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        lat[k] = lat_9[k];
        inv[k] = inv_9[k];
      }
    }

    const std::size_t off_e = (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(e)) * 3;
    const double r_x[3] = {
        static_cast<double>(R_curr[off_e + 0]),
        static_cast<double>(R_curr[off_e + 1]),
        static_cast<double>(R_curr[off_e + 2]),
    };
    const double y_sel[3] = {
        static_cast<double>(d_y_sel[3 * b + 0]),
        static_cast<double>(d_y_sel[3 * b + 1]),
        static_cast<double>(d_y_sel[3 * b + 2]),
    };

    const double alpha_b = walker_alpha_dev(d_alpha_per_walker, b, sampling_alpha);
    const double lp_1 = lp_curr[b];
    const bool state_1_ok = lp_is_safe_dev(lp_1);
    const double s_sel = static_cast<double>(d_sign_sel[b]);
    const double la_sel = static_cast<double>(d_log_abs_sel[b]);
    const double lp_ysel = (s_sel == 0.0 || !isfinite(la_sel)) ? (-1.0 / 0.0) : (alpha_b * la_sel);
    const bool sel_safe = lp_is_safe_dev(lp_ysel);

    const std::size_t bkm1 = b * static_cast<std::size_t>(K - 1);
    auto eval_lw_rev = [&](int j) -> double {
      if (j < K - 1) {
        const std::size_t idx = bkm1 + static_cast<std::size_t>(j);
        const double s_j = static_cast<double>(d_sign_star[idx]);
        const double la_j = static_cast<double>(d_log_abs_star[idx]);
        const double lp_j = (s_j == 0.0 || !isfinite(la_j)) ? (-1.0 / 0.0) : (alpha_b * la_j);
        if (!lp_is_safe_dev(lp_j))
          return -1.0 / 0.0;
        double diff[3] = {
            y_sel[0] - static_cast<double>(d_x_star[idx * 3 + 0]),
            y_sel[1] - static_cast<double>(d_x_star[idx * 3 + 1]),
            y_sel[2] - static_cast<double>(d_x_star[idx * 3 + 2]),
        };
        if (pbc_enabled && !legacy_harmonic)
          mic_disp_dev(diff, true, lat, inv);
        const double sq = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
        const double sxs = d_sig_xstar[idx];
        const double lq = -0.5 * sq / (sxs * sxs) - 3.0 * log(sxs);
        const double lw = lp_j + lq;
        return isfinite(lw) ? lw : (-1.0 / 0.0);
      } else {
        if (!state_1_ok)
          return -1.0 / 0.0;
        double diff[3] = {y_sel[0] - r_x[0], y_sel[1] - r_x[1], y_sel[2] - r_x[2]};
        if (pbc_enabled && !legacy_harmonic)
          mic_disp_dev(diff, true, lat, inv);
        const double sq = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
        const double sx = d_sig_x[b];
        const double lq = -0.5 * sq / (sx * sx) - 3.0 * log(sx);
        const double lw = lp_1 + lq;
        return isfinite(lw) ? lw : (-1.0 / 0.0);
      }
    };

    double max_rev = -1.0 / 0.0;
    double lw_rev_reg[16];
    for (int j = 0; j < K; ++j) {
      const double lw = eval_lw_rev(j);
      if (j < 16)
        lw_rev_reg[j] = lw;
      if (isfinite(lw) && lw > max_rev)
        max_rev = lw;
    }
    double sum_rev = 0.0;
    if (isfinite(max_rev)) {
      for (int j = 0; j < K; ++j) {
        const double lw = (j < 16) ? lw_rev_reg[j] : eval_lw_rev(j);
        if (isfinite(lw))
          sum_rev += exp(lw - max_rev);
      }
    }
    const double log_den = (sum_rev > 0.0) ? (max_rev + log(sum_rev)) : (-1.0 / 0.0);
    const double log_alpha = d_log_num[b] - log_den;

    DevPhiloxStream rng_acc(seed ^ 0xABCDEF0123456789ULL, step_tag, b);
    const double log_u = log(rng_acc.uniform_01());
    const bool cond = state_1_ok ? (sel_safe && isfinite(log_alpha) && (log_alpha > log_u)) : sel_safe;
    if (cond) {
      R_curr[off_e + 0] = d_y_sel[3 * b + 0];
      R_curr[off_e + 1] = d_y_sel[3 * b + 1];
      R_curr[off_e + 2] = d_y_sel[3 * b + 2];
      sign_curr[b] = d_sign_sel[b];
      log_abs_curr[b] = d_log_abs_sel[b];
      lp_curr[b] = lp_ysel;
      acc_flag = 1ULL;
    }
  }

  const std::uint64_t warp_acc = warp_sum_u64_smp(acc_flag);
  if ((threadIdx.x & 31) == 0 && warp_acc > 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(accept_counter), static_cast<unsigned long long>(warp_acc));
  }
}

}  // namespace

// =============================================================================
// `GpuSampler<T>` Implementation
// =============================================================================

template <typename T>
struct GpuSampler<T>::Impl {
  int ne = 0;
  int natoms = 0;
  bool pbc_enabled = false;
  bool has_heavy = false;
  int eff_blocks = 1;

  DeviceBuffer<double> d_lat;
  DeviceBuffer<double> d_inv_lat;
  DeviceBuffer<double> d_atom_coords;
  DeviceBuffer<double> d_atom_charges;
  DeviceBuffer<double> d_atom_inv_z;
  DeviceBuffer<std::uint8_t> d_block_masks;  // `[eff_blocks * ne]`
};

template <typename T>
GpuSampler<T>::GpuSampler(const SystemSpec& sys, const GpuSamplerOptions& opts)
    : sys_(sys), opts_(opts), impl_(std::make_unique<Impl>()) {
  eff_scale_ = opts_.sampler.scale;
  if (opts_.sampler.kernel == vmc::SamplerKernel::kRwmh) {
    eff_scale_.use_nuclear_scale = false;
  }

  const bool uses_grad = (opts_.sampler.kernel == vmc::SamplerKernel::kUnrMala) ||
                         (opts_.sampler.kernel == vmc::SamplerKernel::kUnrGhmc) ||
                         (opts_.sampler.kernel == vmc::SamplerKernel::kHybrid);
  if (opts_.sampler.unr_use_barker || !uses_grad) {
    eff_persistence_ = 0.0;
  } else if (opts_.sampler.unr_momentum_persistence > 0.0) {
    eff_persistence_ = std::min(opts_.sampler.unr_momentum_persistence, 0.999);
  } else if (opts_.sampler.kernel == vmc::SamplerKernel::kUnrGhmc) {
    eff_persistence_ = 0.70;
  } else {
    eff_persistence_ = 0.0;
  }
  eff_metric_drift_ = opts_.sampler.unr_metric_drift.has_value()
                          ? *opts_.sampler.unr_metric_drift
                          : (opts_.sampler.kernel == vmc::SamplerKernel::kUnrGhmc);

  if (opts_.sampler.target_pmove > 0.0) {
    eff_target_pmove_ = opts_.sampler.target_pmove;
  } else if (eff_persistence_ > 0.0) {
    eff_target_pmove_ = 0.68;
  } else if (opts_.sampler.kernel == vmc::SamplerKernel::kUnrMala ||
             opts_.sampler.kernel == vmc::SamplerKernel::kHybrid) {
    eff_target_pmove_ = 0.574;
  } else if (opts_.sampler.kernel == vmc::SamplerKernel::kMultiscaleRwmh) {
    eff_target_pmove_ = 0.42;
  } else {
    eff_target_pmove_ = 0.50;
  }
  upload_geometry();
}

template <typename T>
GpuSampler<T>::GpuSampler(const SystemSpec& sys, const vmc::SamplerConfig& cfg)
    : GpuSampler(sys, [&]() {
        GpuSamplerOptions o;
        o.sampler = cfg;
        return o;
      }()) {}

template <typename T>
GpuSampler<T>::~GpuSampler() = default;

template <typename T>
GpuSampler<T>::GpuSampler(GpuSampler&&) noexcept = default;

template <typename T>
GpuSampler<T>& GpuSampler<T>::operator=(GpuSampler&&) noexcept = default;

template <typename T>
void GpuSampler<T>::upload_geometry() {
  if (sys_.ndim != 3) {
    throw std::invalid_argument("GpuSampler requires 3D spatial coordinates (ndim == 3)");
  }
  impl_->ne = static_cast<int>(sys_.num_electrons());
  impl_->natoms = static_cast<int>(sys_.num_atoms());
  impl_->pbc_enabled = sys_.pbc.enabled;

  if (impl_->pbc_enabled) {
    impl_->d_lat.upload(sys_.pbc.lattice.data(), 9);
    impl_->d_inv_lat.upload(sys_.pbc.inv_lattice.data(), 9);
  }

  std::vector<double> h_coords(static_cast<std::size_t>(3 * impl_->natoms), 0.0);
  std::vector<double> h_charges(static_cast<std::size_t>(impl_->natoms), 0.0);
  std::vector<double> h_inv_z(static_cast<std::size_t>(impl_->natoms), 1.0);
  impl_->has_heavy = false;
  for (int a = 0; a < impl_->natoms; ++a) {
    h_coords[3 * a + 0] = sys_.atoms[a].coords[0];
    h_coords[3 * a + 1] = sys_.atoms[a].coords[1];
    h_coords[3 * a + 2] = sys_.atoms[a].coords[2];
    h_charges[a] = sys_.atoms[a].charge;
    h_inv_z[a] = 1.0 / std::max(sys_.atoms[a].charge, 1.0);
    if (sys_.atoms[a].charge >= 3.0)
      impl_->has_heavy = true;
  }
  if (!h_coords.empty())
    impl_->d_atom_coords.upload(h_coords.data(), h_coords.size());
  if (!h_charges.empty())
    impl_->d_atom_charges.upload(h_charges.data(), h_charges.size());
  if (!h_inv_z.empty())
    impl_->d_atom_inv_z.upload(h_inv_z.data(), h_inv_z.size());

  if (impl_->ne > 0) {
    const int req_blocks =
        (opts_.sampler.kernel == vmc::SamplerKernel::kSingleElectron) ? impl_->ne : std::max(opts_.sampler.blocks, 1);
    const auto masks = vmc::make_block_masks(static_cast<std::size_t>(impl_->ne), req_blocks);
    impl_->eff_blocks = static_cast<int>(masks.size());
    std::vector<std::uint8_t> flat_masks(masks.size() * static_cast<std::size_t>(impl_->ne), 0);
    for (std::size_t mb = 0; mb < masks.size(); ++mb) {
      for (int i = 0; i < impl_->ne; ++i) {
        flat_masks[mb * static_cast<std::size_t>(impl_->ne) + static_cast<std::size_t>(i)] =
            masks[mb][static_cast<std::size_t>(i)] ? 1 : 0;
      }
    }
    impl_->d_block_masks.upload(flat_masks.data(), flat_masks.size());
  }
}

template <typename T>
void GpuSampler<T>::wrap_to_cell_batch(CudaContext& ctx, std::size_t batch_size, T* d_walkers_b_x_d) const {
  if (!impl_->pbc_enabled || batch_size == 0 || impl_->ne == 0)
    return;
  const std::size_t total_elecs = batch_size * static_cast<std::size_t>(impl_->ne);
  const unsigned int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total_elecs + threads - 1) / threads);
  wrap_walkers_to_cell_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(total_elecs, d_walkers_b_x_d,
                                                                       impl_->d_lat.data(), impl_->d_inv_lat.data());
  FERMINET_CUDA_LAUNCH_CHECK();
}

namespace {

struct alignas(16) DevSortItem {
  double val;
  double w;
};

constexpr std::size_t kBitonicSmemTile = 2048;

__global__ void bitonic_sort_block_init_kernel(DevSortItem* data, unsigned int len) {
  __shared__ DevSortItem s[kBitonicSmemTile];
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
      const DevSortItem a = s[lo];
      const DevSortItem b = s[hi];
      if (ascending ? (b.val < a.val) : (a.val < b.val)) {
        s[lo] = b;
        s[hi] = a;
      }
      __syncthreads();
    }
  }

  data[base + tid] = s[tid];
  data[base + tid + half] = s[tid + half];
}

__global__ void bitonic_merge_block_kernel(DevSortItem* data, std::size_t k) {
  __shared__ DevSortItem s[kBitonicSmemTile];
  const unsigned int tid = threadIdx.x;
  constexpr unsigned int half = static_cast<unsigned int>(kBitonicSmemTile >> 1);
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * kBitonicSmemTile;
  const bool ascending = ((base & k) == 0);

  s[tid] = data[base + tid];
  s[tid + half] = data[base + tid + half];
  __syncthreads();

  for (unsigned int j = half; j > 0u; j >>= 1) {
    const unsigned int low_mask = j - 1u;
    const unsigned int lo = ((tid & ~low_mask) << 1) | (tid & low_mask);
    const unsigned int hi = lo | j;
    const DevSortItem a = s[lo];
    const DevSortItem b = s[hi];
    if (ascending ? (b.val < a.val) : (a.val < b.val)) {
      s[lo] = b;
      s[hi] = a;
    }
    __syncthreads();
  }

  data[base + tid] = s[tid];
  data[base + tid + half] = s[tid + half];
}

__global__ void bitonic_sort_step_kernel(DevSortItem* data, std::size_t N_pow2, std::size_t j, std::size_t k) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= (N_pow2 >> 1))
    return;
  const std::size_t low_mask = j - 1;
  const std::size_t lo = ((tid & ~low_mask) << 1) | (tid & low_mask);
  const std::size_t hi = lo | j;
  const bool ascending = ((lo & k) == 0);
  const DevSortItem a = data[lo];
  const DevSortItem b = data[hi];
  if (ascending ? (b.val < a.val) : (a.val < b.val)) {
    data[lo] = b;
    data[hi] = a;
  }
}

void run_device_bitonic_sort(CudaContext& ctx, DevSortItem* d_buf, std::size_t N_pow2) {
  if (N_pow2 <= 1)
    return;
  const std::size_t len = std::min(N_pow2, kBitonicSmemTile);
  const unsigned int tile_threads = static_cast<unsigned int>(len >> 1);
  const unsigned int tile_blocks = static_cast<unsigned int>(N_pow2 / len);
  bitonic_sort_block_init_kernel<<<tile_blocks, tile_threads, 0, ctx.stream()>>>(d_buf, static_cast<unsigned int>(len));
  FERMINET_CUDA_LAUNCH_CHECK();

  if (N_pow2 <= kBitonicSmemTile)
    return;

  constexpr unsigned int kStepThreads = 256;
  const unsigned int step_blocks = static_cast<unsigned int>(((N_pow2 >> 1) + kStepThreads - 1) / kStepThreads);
  for (std::size_t k = kBitonicSmemTile << 1; k <= N_pow2; k <<= 1) {
    for (std::size_t j = k >> 1; j >= kBitonicSmemTile; j >>= 1) {
      bitonic_sort_step_kernel<<<step_blocks, kStepThreads, 0, ctx.stream()>>>(d_buf, N_pow2, j, k);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    bitonic_merge_block_kernel<<<tile_blocks, tile_threads, 0, ctx.stream()>>>(d_buf, k);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
__global__ void smc_prep_logw_kernel(std::size_t B,
                                     std::size_t N_pow2,
                                     const T* sign_curr,
                                     const T* log_abs_curr,
                                     const double* log_psi_prev,
                                     double* raw_log_w_out,
                                     std::uint8_t* valid_out,
                                     unsigned int* valid_cnt_out,
                                     DevSortItem* sort_buf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < B) {
    const double s = static_cast<double>(sign_curr[idx]);
    const double la = static_cast<double>(log_abs_curr[idx]);
    const double lp_c = (s == 0.0 || !isfinite(la)) ? (-1.0 / 0.0) : la;
    const double lp_p = log_psi_prev[idx];
    if (isfinite(lp_c) && isfinite(lp_p)) {
      const double rw = 2.0 * (lp_c - lp_p);
      raw_log_w_out[idx] = rw;
      valid_out[idx] = 1;
      sort_buf[idx] = DevSortItem{rw, 1.0};
      atomicAdd(valid_cnt_out, 1u);
    } else {
      raw_log_w_out[idx] = 0.0;
      valid_out[idx] = 0;
      sort_buf[idx] = DevSortItem{1.0 / 0.0, 0.0};
    }
  } else if (idx < N_pow2) {
    sort_buf[idx] = DevSortItem{1.0 / 0.0, 0.0};
  }
}

__global__ void smc_extract_median_kernel(const DevSortItem* sorted_vals,
                                          const unsigned int* valid_cnt_in,
                                          double* med_out) {
  const unsigned int nf = *valid_cnt_in;
  if (nf == 0u) {
    *med_out = 0.0;
    return;
  }
  const unsigned int mid = nf / 2u;
  if ((nf & 1u) != 0u) {
    *med_out = sorted_vals[mid].val;
  } else {
    *med_out = 0.5 * (sorted_vals[mid - 1u].val + sorted_vals[mid].val);
  }
}

__global__ void smc_softmax_ess_kernel(std::size_t B,
                                       const double* raw_log_w,
                                       const std::uint8_t* valid,
                                       const double* med_in,
                                       double log_weight_clip,
                                       double* unnorm_u_out,
                                       double* stats2_out) {
  __shared__ double smem[8];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int num_warps = static_cast<int>(blockDim.x >> 5);
  const double center = (med_in != nullptr) ? *med_in : 0.0;

  double local_max = -1.0 / 0.0;
  for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
    if (valid[b] != 0) {
      const double lw = (log_weight_clip > 0.0) ? fmin(raw_log_w[b] - center, log_weight_clip) : raw_log_w[b];
      unnorm_u_out[b] = lw;
      if (lw > local_max)
        local_max = lw;
    } else {
      unnorm_u_out[b] = -1.0 / 0.0;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double other = __shfl_xor_sync(kFullWarpMask, local_max, off);
    if (other > local_max)
      local_max = other;
  }
  if (lane == 0)
    smem[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    double m = (threadIdx.x < static_cast<unsigned int>(num_warps)) ? smem[threadIdx.x] : (-1.0 / 0.0);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const double other = __shfl_xor_sync(kFullWarpMask, m, off);
      if (other > m)
        m = other;
    }
    if (threadIdx.x == 0)
      smem[0] = m;
  }
  __syncthreads();
  const double max_lw = smem[0];

  if (!isfinite(max_lw)) {
    for (std::size_t b = threadIdx.x; b < B; b += blockDim.x)
      unnorm_u_out[b] = 1.0;
    if (threadIdx.x == 0) {
      stats2_out[0] = 1.0;
      stats2_out[1] = 0.0;
    }
    return;
  }

  double s1_loc = 0.0;
  double s2_loc = 0.0;
  for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
    const double u = (valid[b] != 0) ? exp(unnorm_u_out[b] - max_lw) : 0.0;
    unnorm_u_out[b] = u;
    s1_loc += u;
    s2_loc += u * u;
  }
  double w_s1 = warp_sum_f64_smp(s1_loc);
  double w_s2 = warp_sum_f64_smp(s2_loc);
  __shared__ double smem2[8];
  if (lane == 0) {
    smem[wid] = w_s1;
    smem2[wid] = w_s2;
  }
  __syncthreads();
  if (wid == 0) {
    double ts1 = (threadIdx.x < static_cast<unsigned int>(num_warps)) ? smem[threadIdx.x] : 0.0;
    double ts2 = (threadIdx.x < static_cast<unsigned int>(num_warps)) ? smem2[threadIdx.x] : 0.0;
    ts1 = warp_sum_f64_smp(ts1);
    ts2 = warp_sum_f64_smp(ts2);
    if (threadIdx.x == 0) {
      const double b_f = static_cast<double>(B);
      if (!(ts1 > 0.0) || !(ts2 > 0.0)) {
        smem[0] = 0.0;
        stats2_out[0] = 1.0;
        stats2_out[1] = 0.0;
      } else {
        smem[0] = 1.0;
        const double ess_r = (ts1 * ts1) / (b_f * ts2);
        stats2_out[0] = fmin(fmax(ess_r, 1.0 / b_f), 1.0);
        stats2_out[1] = 1.0;
      }
    }
  }
  __syncthreads();
  if (smem[0] == 0.0) {
    for (std::size_t b = threadIdx.x; b < B; b += blockDim.x)
      unnorm_u_out[b] = 1.0;
  }
}

__global__ void smc_build_cdf_kernel(std::size_t B, const double* unnorm_u, double* cdf_out) {
  if (threadIdx.x != 0 || B == 0)
    return;
  double w_sum = 0.0;
  for (std::size_t i = 0; i < B; ++i)
    w_sum += unnorm_u[i];
  if (w_sum > 0.0) {
    double acc = 0.0;
    const double inv = 1.0 / fmax(w_sum, 1.0e-30);
    for (std::size_t i = 0; i < B; ++i) {
      acc += unnorm_u[i] * inv;
      cdf_out[i] = acc;
    }
  } else {
    for (std::size_t i = 0; i < B; ++i) {
      cdf_out[i] = static_cast<double>(i + 1) / static_cast<double>(B);
    }
  }
  cdf_out[B - 1] = 1.0;
}

__global__ void smc_systematic_search_kernel(std::size_t B, const double* cdf, double u0, std::size_t* anc_idx_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= B)
    return;
  const double target = (u0 + static_cast<double>(m)) / static_cast<double>(B);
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
  anc_idx_out[m] = lo;
}

template <typename T>
__global__ void smc_gather_resampled_kernel(std::size_t B,
                                            std::size_t D,
                                            const std::size_t* anc_idx,
                                            bool has_grad,
                                            const T* R_old,
                                            const T* sign_old,
                                            const T* log_abs_old,
                                            const T* grad_old,
                                            const double* lp_old,
                                            T* R_out,
                                            T* sign_out,
                                            T* log_abs_out,
                                            T* grad_out,
                                            double* lp_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const std::size_t src = anc_idx[b];
  sign_out[b] = sign_old[src];
  log_abs_out[b] = log_abs_old[src];
  lp_out[b] = lp_old[src];
  const T* rs = R_old + src * D;
  T* rd = R_out + b * D;
  for (std::size_t d = 0; d < D; ++d)
    rd[d] = rs[d];
  if (has_grad) {
    const T* gs = grad_old + src * D;
    T* gd = grad_out + b * D;
    for (std::size_t d = 0; d < D; ++d)
      gd[d] = gs[d];
  }
}

__global__ void check_lp_all_finite_kernel(std::size_t B, const double* lp_curr, unsigned int* nonfinite_cnt_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b < B && !lp_is_safe_dev(lp_curr[b])) {
    atomicAdd(nonfinite_cnt_out, 1u);
  }
}

}  // namespace

template <typename T>
vmc::SamplerDiagnostics GpuSampler<T>::step(CudaContext& ctx,
                                            std::size_t batch_size,
                                            T* d_walkers_b_x_d,
                                            GpuSamplerState<T>& state,
                                            const GpuLogPsiBatchFn<T>& log_psi_fn,
                                            const GpuJetBatchFn<T>& jet_fn,
                                            std::uint64_t base_seed,
                                            std::uint64_t step_idx,
                                            bool should_adapt,
                                            bool reuse_cached_psi,
                                            const GpuValGradBatchFn<T>& custom_val_grad_fn,
                                            const GpuSingleElectronBatchFn<T>& se_fn,
                                            double sampling_alpha,
                                            const double* d_alpha_per_walker) const {
  vmc::SamplerDiagnostics diag{};
  if (batch_size == 0 || impl_->ne == 0)
    return diag;
  const double alpha = (std::isfinite(sampling_alpha) && sampling_alpha > 0.0) ? sampling_alpha : 2.0;
  const double inv_alpha = (alpha == 2.0) ? 0.5 : (1.0 / alpha);

  const std::size_t D = static_cast<std::size_t>(3 * impl_->ne);
  if (state.d_sign.size() < batch_size || state.d_log_abs.size() < batch_size ||
      state.d_grad_r.size() < batch_size * D || state.d_log_psi_prev.size() < batch_size) {
    state.init(batch_size, D, state.host.width, state.host.secondary_width, eff_target_pmove_);
  }

  const auto& scfg = opts_.sampler;
  const bool need_grad_init = (scfg.kernel == vmc::SamplerKernel::kUnrMala) ||
                              (scfg.kernel == vmc::SamplerKernel::kUnrGhmc) ||
                              (scfg.kernel == vmc::SamplerKernel::kHybrid);
  const bool use_ghmc = (eff_persistence_ > 0.0);
  if (use_ghmc && state.d_momentum.size() < batch_size * D) {
    state.d_momentum.resize(batch_size * D, true, ctx.stream());
    state.momentum_valid = false;
  }

  GpuValGradBatchFn<T> vg_fn = custom_val_grad_fn;
  if (!vg_fn && need_grad_init) {
    if (!jet_fn) {
      throw std::invalid_argument("GpuSampler::step: UNR-MALA/Barker/Hybrid requires jet_fn or custom_val_grad_fn");
    }
    vg_fn = [&jet_fn](CudaContext& c, std::size_t B_sub, const T* d_R, T* d_s, T* d_la, T* d_g) {
      DeviceArenaScope sub_s(c.arena());
      T* d_lap_dummy = c.arena().alloc<T>(B_sub);
      jet_fn(c, B_sub, d_R, d_s, d_la, d_g, d_lap_dummy, nullptr);
    };
  }

  // Ensure initial `(d_sign, d_log_abs [, d_grad_r])` are valid in VRAM
  if (!reuse_cached_psi || !state.cache_valid || (need_grad_init && !state.grad_cache_valid)) {
    if (need_grad_init) {
      vg_fn(ctx, batch_size, d_walkers_b_x_d, state.d_sign.data(), state.d_log_abs.data(), state.d_grad_r.data());
      state.cache_valid = true;
      state.grad_cache_valid = true;
    } else {
      if (!log_psi_fn) {
        throw std::invalid_argument("GpuSampler::step: RWMH/Multiscale requires log_psi_fn");
      }
      log_psi_fn(ctx, batch_size, d_walkers_b_x_d, state.d_sign.data(), state.d_log_abs.data());
      state.cache_valid = true;
      state.grad_cache_valid = false;
    }
  }

  DeviceArenaScope scope(ctx.arena());
  double* d_lp_curr = ctx.arena().alloc<double>(batch_size);
  constexpr unsigned int kThreads = 256;
  const unsigned int w_blocks = static_cast<unsigned int>((batch_size + kThreads - 1) / kThreads);
  const unsigned int warp_blocks = static_cast<unsigned int>((batch_size + 3) / 4);
  const std::size_t smem_atoms = atom_smem_bytes_smp(impl_->natoms);

  init_lp_from_psi_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, alpha, d_alpha_per_walker, state.d_sign.data(), state.d_log_abs.data(), d_lp_curr);
  FERMINET_CUDA_LAUNCH_CHECK();

  // Moving-node cross-step GHMC momentum shock absorber (zero host sync!)
  if (use_ghmc && state.momentum_valid && !reuse_cached_psi) {
    double* d_sum_dlp = ctx.arena().alloc_zero<double>(2, ctx.stream());
    ghmc_shock_mean_dlp_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
        batch_size, state.d_sign.data(), state.d_log_abs.data(), state.d_log_psi_prev.data(), d_sum_dlp);
    FERMINET_CUDA_LAUNCH_CHECK();
    ghmc_shock_apply_warp_kernel<T><<<warp_blocks, 128, 0, ctx.stream()>>>(
        batch_size, static_cast<int>(D), state.has_prev_log_psi, state.d_sign.data(), state.d_log_abs.data(),
        state.d_log_psi_prev.data(), d_sum_dlp, base_seed ^ 0x51C0FFEEULL, step_idx, state.d_momentum.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 2. Optional GPU SMC importance reweighting & ESS-triggered systematic resampling:
  double ess_ratio = 1.0;
  bool resampled = false;
  if ((scfg.smc_enabled || scfg.smc_adaptive_steps) && state.has_prev_log_psi) {
    std::size_t n_pow2 = 1;
    while (n_pow2 < batch_size)
      n_pow2 <<= 1;
    DeviceArenaScope smc_scope(ctx.arena());
    double* d_raw_log_w = ctx.arena().alloc<double>(batch_size);
    std::uint8_t* d_valid = ctx.arena().alloc<std::uint8_t>(batch_size);
    unsigned int* d_valid_cnt = ctx.arena().alloc_zero<unsigned int>(1, ctx.stream());
    DevSortItem* d_sort = ctx.arena().alloc<DevSortItem>(n_pow2);
    double* d_med = (scfg.smc_log_weight_clip > 0.0) ? ctx.arena().alloc_zero<double>(1, ctx.stream()) : nullptr;
    double* d_unnorm_u = ctx.arena().alloc<double>(batch_size);
    double* d_smc_stats = ctx.arena().alloc<double>(2);

    const unsigned int p2_blocks = static_cast<unsigned int>((n_pow2 + kThreads - 1) / kThreads);
    smc_prep_logw_kernel<T><<<p2_blocks, kThreads, 0, ctx.stream()>>>(
        batch_size, n_pow2, state.d_sign.data(), state.d_log_abs.data(), state.d_log_psi_prev.data(), d_raw_log_w,
        d_valid, d_valid_cnt, d_sort);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (scfg.smc_log_weight_clip > 0.0) {
      run_device_bitonic_sort(ctx, d_sort, n_pow2);
      smc_extract_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_sort, d_valid_cnt, d_med);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    smc_softmax_ess_kernel<<<1, kThreads, 0, ctx.stream()>>>(batch_size, d_raw_log_w, d_valid, d_med,
                                                             scfg.smc_log_weight_clip, d_unnorm_u, d_smc_stats);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* h_smc_stats = ctx.staging_ptr<double>(2);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_smc_stats, d_smc_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    ess_ratio = h_smc_stats[0];

    if (scfg.smc_enabled && ess_ratio < scfg.smc_ess_threshold) {
      resampled = true;
      core::PCG64 smc_rng = core::PCG64::for_walker(base_seed, step_idx * 4ULL + 1ULL, 0ULL);
      const double u0 = smc_rng.uniform_01();

      double* d_cdf = ctx.arena().alloc<double>(batch_size);
      std::size_t* d_anc_idx = ctx.arena().alloc<std::size_t>(batch_size);
      smc_build_cdf_kernel<<<1, kThreads, 0, ctx.stream()>>>(batch_size, d_unnorm_u, d_cdf);
      FERMINET_CUDA_LAUNCH_CHECK();
      smc_systematic_search_kernel<<<w_blocks, kThreads, 0, ctx.stream()>>>(batch_size, d_cdf, u0, d_anc_idx);
      FERMINET_CUDA_LAUNCH_CHECK();

      T* d_R_old = ctx.arena().alloc<T>(batch_size * D);
      T* d_sign_old = ctx.arena().alloc<T>(batch_size);
      T* d_la_old = ctx.arena().alloc<T>(batch_size);
      T* d_grad_old = state.grad_cache_valid ? ctx.arena().alloc<T>(batch_size * D) : nullptr;
      double* d_lp_old = ctx.arena().alloc<double>(batch_size);

      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_R_old, d_walkers_b_x_d, batch_size * D * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_old, state.d_sign.data(), batch_size * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_la_old, state.d_log_abs.data(), batch_size * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      if (state.grad_cache_valid) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_grad_old, state.d_grad_r.data(), batch_size * D * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_lp_old, d_lp_curr, batch_size * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));

      smc_gather_resampled_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
          batch_size, D, d_anc_idx, state.grad_cache_valid, d_R_old, d_sign_old, d_la_old, d_grad_old, d_lp_old,
          d_walkers_b_x_d, state.d_sign.data(), state.d_log_abs.data(), state.d_grad_r.data(), d_lp_curr);
      FERMINET_CUDA_LAUNCH_CHECK();

      if (use_ghmc) {
        const std::size_t half_d = (D + 1) >> 1;
        const unsigned int mom_blocks = static_cast<unsigned int>((batch_size * half_d + kThreads - 1) / kThreads);
        init_ghmc_momentum_kernel<<<mom_blocks, kThreads, 0, ctx.stream()>>>(
            batch_size, static_cast<int>(D), base_seed ^ 0x5AC12345ULL, step_idx * 4ULL + 1ULL,
            state.d_momentum.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        state.momentum_valid = true;
      }
    }
  }

  T* d_pos_before = nullptr;
  double* d_lp_before = nullptr;

  if (scfg.compute_diagnostics) {
    d_pos_before = ctx.arena().alloc<T>(batch_size * D);
    d_lp_before = ctx.arena().alloc<double>(batch_size);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_pos_before, d_walkers_b_x_d, batch_size * D * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_lp_before, d_lp_curr, batch_size * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  // Allocate `[2]` uint64_t accept counters (`primary`, `secondary`) + `[12]` diagnostics doubles
  std::uint64_t* d_acc_counts = ctx.arena().alloc_zero<std::uint64_t>(2, ctx.stream());
  double* d_diag_stats = scfg.compute_diagnostics ? ctx.arena().alloc_zero<double>(12, ctx.stream()) : nullptr;

  auto run_rwmh_subchain = [&](int num_sweeps, double width, const vmc::LocalScaleConfig& scale_cfg,
                               bool use_legacy_harmonic, std::uint64_t chain_tag, std::uint64_t* d_counter_dst) -> int {
    if (num_sweeps <= 0)
      return 0;
    DeviceArenaScope sub_scope(ctx.arena());
    T* d_R_prop = ctx.arena().alloc<T>(batch_size * D);
    T* d_sign_prop = ctx.arena().alloc<T>(batch_size);
    T* d_log_abs_prop = ctx.arena().alloc<T>(batch_size);

    const int n_blk = (opts_.legacy_padded_blocks && scfg.blocks > 1) ? scfg.blocks : impl_->eff_blocks;
    const int total_sub = num_sweeps * n_blk;
    const bool asym =
        (!opts_.legacy_padded_blocks || scfg.blocks <= 1) &&
        ((use_legacy_harmonic && impl_->natoms > 0) || (scale_cfg.use_nuclear_scale && impl_->natoms > 0));
    double* d_sig1 = asym ? ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->ne)) : nullptr;
    double* d_sig2_scr = (asym && impl_->ne > 128)
                             ? ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->ne))
                             : nullptr;
    const std::size_t smem_a = asym ? smem_atoms : 0ULL;
    const unsigned int e_blocks =
        static_cast<unsigned int>((batch_size * static_cast<std::size_t>(impl_->ne) + kThreads - 1) / kThreads);
    const bool can_reuse_sig1 = asym && !(use_legacy_harmonic && impl_->pbc_enabled);

    for (int sub = 0; sub < total_sub; ++sub) {
      const std::uint8_t* d_mask = (!opts_.legacy_padded_blocks && impl_->eff_blocks > 1)
                                       ? (impl_->d_block_masks.data() + (sub % impl_->eff_blocks) * impl_->ne)
                                       : nullptr;
      const std::uint64_t sub_tag = chain_tag * 1048576ULL + static_cast<std::uint64_t>(sub);

      if (opts_.legacy_padded_blocks && scfg.blocks > 1) {
        propose_rwmh_padded_blocks_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
            batch_size, impl_->ne, width, d_alpha_per_walker, std::max(scfg.blocks, 1), sub, impl_->pbc_enabled,
            impl_->d_lat.data(), impl_->d_inv_lat.data(), base_seed, sub_tag, d_walkers_b_x_d, d_R_prop);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        const bool sig1_cached = can_reuse_sig1 && (sub > 0);
        const std::size_t smem_prop = sig1_cached ? 0ULL : smem_a;
        propose_rwmh_substep_1e_kernel<T><<<e_blocks, kThreads, smem_prop, ctx.stream()>>>(
            batch_size, impl_->ne, impl_->natoms, width, d_alpha_per_walker, use_legacy_harmonic, sig1_cached, d_mask,
            scale_cfg.use_nuclear_scale, static_cast<int>(scale_cfg.scale_mode), scale_cfg.c_core, scale_cfg.s_min,
            scale_cfg.s_max, scale_cfg.softmin_beta, impl_->pbc_enabled, impl_->d_lat.data(), impl_->d_inv_lat.data(),
            impl_->d_atom_coords.data(), impl_->d_atom_inv_z.data(), base_seed, sub_tag, d_walkers_b_x_d, d_R_prop,
            d_sig1);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      log_psi_fn(ctx, batch_size, d_R_prop, d_sign_prop, d_log_abs_prop);

      accept_rwmh_substep_warp_kernel<T><<<warp_blocks, 128, smem_a, ctx.stream()>>>(
          batch_size, impl_->ne, impl_->natoms, width, alpha, d_alpha_per_walker, use_legacy_harmonic, asym, d_mask,
          static_cast<int>(scale_cfg.scale_mode), scale_cfg.c_core, scale_cfg.s_min, scale_cfg.s_max,
          scale_cfg.softmin_beta, impl_->pbc_enabled, impl_->d_lat.data(), impl_->d_inv_lat.data(),
          impl_->d_atom_coords.data(), impl_->d_atom_inv_z.data(), base_seed, sub_tag, d_walkers_b_x_d,
          state.d_sign.data(), state.d_log_abs.data(), d_lp_curr, d_R_prop, d_sign_prop, d_log_abs_prop, d_sig1,
          d_sig2_scr, d_counter_dst);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    state.grad_cache_valid = false;
    return total_sub;
  };

  auto run_single_electron_subchain = [&](int num_sweeps, double width, const vmc::LocalScaleConfig& scale_cfg,
                                          bool use_legacy_harmonic, std::uint64_t chain_tag,
                                          std::uint64_t* d_counter_dst) -> int {
    if (num_sweeps <= 0)
      return 0;
    DeviceArenaScope se_scope(ctx.arena());
    const int K_try = std::max(scfg.single_electron_trials, 1);
    const std::size_t bk = batch_size * static_cast<std::size_t>(K_try);
    const bool asym = (use_legacy_harmonic && impl_->natoms > 0) || (scale_cfg.use_nuclear_scale && impl_->natoms > 0);
    const std::size_t smem_a = asym ? smem_atoms : 0ULL;

    int* d_gw = ctx.arena().alloc<int>(batch_size);
    int* d_ge = ctx.arena().alloc<int>(batch_size);
    int* d_gq = ctx.arena().alloc<int>(batch_size + 1);
    int* d_mg = ctx.arena().alloc<int>(bk);
    int* d_gq_rev = (K_try > 1) ? ctx.arena().alloc<int>(batch_size + 1) : nullptr;
    int* d_mg_rev = (K_try > 1) ? ctx.arena().alloc<int>(batch_size * static_cast<std::size_t>(K_try - 1)) : nullptr;

    const std::size_t meta_n = std::max(batch_size + 1, bk);
    se_init_group_meta_kernel<<<static_cast<unsigned int>((meta_n + kThreads - 1) / kThreads), kThreads, 0,
                                ctx.stream()>>>(batch_size, K_try, d_gw, d_gq, d_mg, d_gq_rev, d_mg_rev);
    FERMINET_CUDA_LAUNCH_CHECK();

    T* d_y_cand = ctx.arena().alloc<T>(bk * 3);
    T* d_sign_cand = ctx.arena().alloc<T>(bk);
    T* d_log_abs_cand = ctx.arena().alloc<T>(bk);
    double* d_sig_x = ctx.arena().alloc<double>(batch_size);
    double* d_sig_y = (asym || K_try > 1) ? ctx.arena().alloc<double>(bk) : nullptr;

    T* d_y_sel = nullptr;
    T* d_sign_sel = nullptr;
    T* d_log_abs_sel = nullptr;
    double* d_log_num = nullptr;
    std::uint8_t* d_sel_ok = nullptr;
    T* d_x_star = nullptr;
    T* d_sign_star = nullptr;
    T* d_log_abs_star = nullptr;
    double* d_sig_xstar = nullptr;
    const std::size_t bkm1 = (K_try > 1) ? (batch_size * static_cast<std::size_t>(K_try - 1)) : 0;
    if (K_try > 1) {
      d_y_sel = ctx.arena().alloc<T>(batch_size * 3);
      d_sign_sel = ctx.arena().alloc<T>(batch_size);
      d_log_abs_sel = ctx.arena().alloc<T>(batch_size);
      d_log_num = ctx.arena().alloc<double>(batch_size);
      d_sel_ok = ctx.arena().alloc<std::uint8_t>(batch_size);
      d_x_star = ctx.arena().alloc<T>(bkm1 * 3);
      d_sign_star = ctx.arena().alloc<T>(bkm1);
      d_log_abs_star = ctx.arena().alloc<T>(bkm1);
      d_sig_xstar = ctx.arena().alloc<double>(bkm1);
    }

    const unsigned int bk_blocks = static_cast<unsigned int>((bk + kThreads - 1) / kThreads);
    const int total_sub = num_sweeps * impl_->ne;

    for (int sub = 0; sub < total_sub; ++sub) {
      const int e = sub % impl_->ne;
      const std::uint64_t sub_tag = chain_tag * 1048576ULL + static_cast<std::uint64_t>(sub);

      propose_se_1e_kernel<T><<<bk_blocks, kThreads, smem_a, ctx.stream()>>>(
          batch_size, impl_->ne, e, K_try, impl_->natoms, width, d_alpha_per_walker, use_legacy_harmonic,
          (asym || K_try > 1), scale_cfg.use_nuclear_scale, static_cast<int>(scale_cfg.scale_mode), scale_cfg.c_core,
          scale_cfg.s_min, scale_cfg.s_max, scale_cfg.softmin_beta, impl_->pbc_enabled, impl_->d_lat.data(),
          impl_->d_inv_lat.data(), impl_->d_atom_coords.data(), impl_->d_atom_inv_z.data(), base_seed, sub_tag,
          d_walkers_b_x_d, d_ge, d_y_cand, d_sig_x, d_sig_y);
      FERMINET_CUDA_LAUNCH_CHECK();

      se_fn(ctx, batch_size, d_walkers_b_x_d, batch_size, bk, d_gw, d_ge, d_gq, d_mg, d_y_cand, d_sign_cand,
            d_log_abs_cand);

      if (K_try == 1) {
        accept_se_mh_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
            batch_size, impl_->ne, e, alpha, d_alpha_per_walker, use_legacy_harmonic, asym, impl_->pbc_enabled,
            impl_->d_lat.data(), impl_->d_inv_lat.data(), base_seed, sub_tag, d_walkers_b_x_d, state.d_sign.data(),
            state.d_log_abs.data(), d_lp_curr, d_y_cand, d_sign_cand, d_log_abs_cand, d_sig_x, d_sig_y, d_counter_dst);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        se_mtm_select_and_propose_rev_kernel<T><<<w_blocks, kThreads, smem_a, ctx.stream()>>>(
            batch_size, impl_->ne, e, K_try, impl_->natoms, width, alpha, d_alpha_per_walker, use_legacy_harmonic,
            scale_cfg.use_nuclear_scale, static_cast<int>(scale_cfg.scale_mode), scale_cfg.c_core, scale_cfg.s_min,
            scale_cfg.s_max, scale_cfg.softmin_beta, impl_->pbc_enabled, impl_->d_lat.data(), impl_->d_inv_lat.data(),
            impl_->d_atom_coords.data(), impl_->d_atom_inv_z.data(), base_seed, sub_tag, d_walkers_b_x_d, d_y_cand,
            d_sign_cand, d_log_abs_cand, d_sig_y, d_y_sel, d_sign_sel, d_log_abs_sel, d_log_num, d_sel_ok, d_x_star,
            d_sig_xstar);
        FERMINET_CUDA_LAUNCH_CHECK();

        // Exact MTM reverse evaluation on UNMODIFIED `d_walkers_b_x_d` (100% Stage A cache hit!)
        se_fn(ctx, batch_size, d_walkers_b_x_d, batch_size, bkm1, d_gw, d_ge, d_gq_rev, d_mg_rev, d_x_star, d_sign_star,
              d_log_abs_star);

        accept_se_mtm_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
            batch_size, impl_->ne, e, K_try, alpha, d_alpha_per_walker, use_legacy_harmonic, impl_->pbc_enabled,
            impl_->d_lat.data(), impl_->d_inv_lat.data(), base_seed, sub_tag, d_walkers_b_x_d, state.d_sign.data(),
            state.d_log_abs.data(), d_lp_curr, d_sig_x, d_y_sel, d_sign_sel, d_log_abs_sel, d_log_num, d_sel_ok,
            d_x_star, d_sign_star, d_log_abs_star, d_sig_xstar, d_counter_dst);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    state.grad_cache_valid = false;
    return total_sub;
  };

  auto run_mala_subchain = [&](int num_sweeps, double width, std::uint64_t chain_tag,
                               std::uint64_t* d_counter_dst) -> int {
    const std::size_t half_d = (D + 1) >> 1;
    const unsigned int mom_blocks = static_cast<unsigned int>((batch_size * half_d + kThreads - 1) / kThreads);
    if (num_sweeps <= 0) {
      if (use_ghmc && !state.momentum_valid) {
        init_ghmc_momentum_kernel<<<mom_blocks, kThreads, 0, ctx.stream()>>>(batch_size, static_cast<int>(D), base_seed,
                                                                             chain_tag, state.d_momentum.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        state.momentum_valid = true;
      }
      return 0;
    }
    DeviceArenaScope sub_scope(ctx.arena());
    const int total_sub = num_sweeps * impl_->eff_blocks;
    T* d_R_prop = ctx.arena().alloc<T>(batch_size * D);
    T* d_sign_prop = ctx.arena().alloc<T>(batch_size);
    T* d_log_abs_prop = ctx.arena().alloc<T>(batch_size);
    T* d_grad_prop = ctx.arena().alloc<T>(batch_size * D);
    std::uint8_t* d_state_ok = ctx.arena().alloc<std::uint8_t>(batch_size);
    double* d_s1 = ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->ne));
    double* d_sig1 = ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->ne));
    double* d_ds1 = ctx.arena().alloc<double>(batch_size * D);
    double* d_s2 = ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->ne));
    double* d_sig2 = ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->ne));
    double* d_ds2 = ctx.arena().alloc<double>(batch_size * D);
    double* d_p_in = (!scfg.unr_use_barker && use_ghmc) ? ctx.arena().alloc<double>(batch_size * D) : nullptr;
    double* d_p_half = (!scfg.unr_use_barker) ? ctx.arena().alloc<double>(batch_size * D) : nullptr;
    double* d_p_out = (!scfg.unr_use_barker && use_ghmc) ? ctx.arena().alloc<double>(batch_size * D) : nullptr;
    double* d_lq_fwd = ctx.arena().alloc<double>(batch_size);

    const double gamma = use_ghmc ? eff_persistence_ : 0.0;
    const double noise_scale = std::sqrt(std::max(1.0 - gamma * gamma, 0.0));
    if (use_ghmc && !state.momentum_valid) {
      init_ghmc_momentum_kernel<<<mom_blocks, kThreads, 0, ctx.stream()>>>(batch_size, static_cast<int>(D), base_seed,
                                                                           chain_tag, state.d_momentum.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      state.momentum_valid = true;
    }

    const std::size_t smem_a = eff_scale_.use_nuclear_scale ? smem_atoms : 0ULL;
    init_mala_state_warp_kernel<T><<<warp_blocks, 128, smem_a, ctx.stream()>>>(
        batch_size, impl_->ne, impl_->natoms, width, alpha, d_alpha_per_walker, eff_scale_.use_nuclear_scale,
        static_cast<int>(eff_scale_.scale_mode), eff_scale_.c_core, eff_scale_.s_min, eff_scale_.s_max,
        eff_scale_.softmin_beta, scfg.unr_a, scfg.unr_max_global_drift_norm, scfg.unr_use_barker, eff_metric_drift_,
        impl_->pbc_enabled, impl_->d_lat.data(), impl_->d_inv_lat.data(), impl_->d_atom_coords.data(),
        impl_->d_atom_inv_z.data(), d_walkers_b_x_d, state.d_sign.data(), state.d_log_abs.data(), state.d_grad_r.data(),
        d_lp_curr, d_state_ok, d_s1, d_sig1, d_ds1);
    FERMINET_CUDA_LAUNCH_CHECK();

    for (int sub = 0; sub < total_sub; ++sub) {
      const std::uint8_t* d_mask =
          (impl_->eff_blocks > 1) ? (impl_->d_block_masks.data() + (sub % impl_->eff_blocks) * impl_->ne) : nullptr;
      const std::uint64_t sub_tag = chain_tag * 1048576ULL + static_cast<std::uint64_t>(sub);

      if (!scfg.unr_use_barker) {
        propose_mala_substep_warp_kernel<T><<<warp_blocks, 128, 0, ctx.stream()>>>(
            batch_size, impl_->ne, use_ghmc, gamma, noise_scale, d_mask, impl_->pbc_enabled, impl_->d_lat.data(),
            impl_->d_inv_lat.data(), base_seed, sub_tag, d_walkers_b_x_d, d_sig1, d_ds1,
            use_ghmc ? state.d_momentum.data() : nullptr, d_R_prop, d_p_in, d_p_half, d_lq_fwd);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        propose_barker_substep_warp_kernel<T><<<warp_blocks, 128, 0, ctx.stream()>>>(
            batch_size, impl_->ne, d_mask, impl_->pbc_enabled, impl_->d_lat.data(), impl_->d_inv_lat.data(), base_seed,
            sub_tag, d_walkers_b_x_d, d_sig1, d_ds1, d_R_prop, d_lq_fwd);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      vg_fn(ctx, batch_size, d_R_prop, d_sign_prop, d_log_abs_prop, d_grad_prop);

      if (!scfg.unr_use_barker) {
        accept_mala_substep_warp_kernel<T, false><<<warp_blocks, 128, smem_a, ctx.stream()>>>(
            batch_size, impl_->ne, impl_->natoms, width, alpha, d_alpha_per_walker, eff_scale_.use_nuclear_scale,
            static_cast<int>(eff_scale_.scale_mode), eff_scale_.c_core, eff_scale_.s_min, eff_scale_.s_max,
            eff_scale_.softmin_beta, scfg.unr_a, scfg.unr_max_global_drift_norm, eff_metric_drift_, use_ghmc, d_mask,
            impl_->pbc_enabled, impl_->d_lat.data(), impl_->d_inv_lat.data(), impl_->d_atom_coords.data(),
            impl_->d_atom_inv_z.data(), base_seed, sub_tag, d_walkers_b_x_d, state.d_sign.data(),
            state.d_log_abs.data(), state.d_grad_r.data(), d_lp_curr, d_state_ok, d_s1, d_sig1, d_ds1,
            use_ghmc ? state.d_momentum.data() : nullptr, d_R_prop, d_sign_prop, d_log_abs_prop, d_grad_prop, d_p_in,
            d_p_half, d_lq_fwd, d_s2, d_sig2, d_ds2, d_p_out, d_counter_dst);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        accept_mala_substep_warp_kernel<T, true><<<warp_blocks, 128, smem_a, ctx.stream()>>>(
            batch_size, impl_->ne, impl_->natoms, width, alpha, d_alpha_per_walker, eff_scale_.use_nuclear_scale,
            static_cast<int>(eff_scale_.scale_mode), eff_scale_.c_core, eff_scale_.s_min, eff_scale_.s_max,
            eff_scale_.softmin_beta, scfg.unr_a, scfg.unr_max_global_drift_norm, eff_metric_drift_, false, d_mask,
            impl_->pbc_enabled, impl_->d_lat.data(), impl_->d_inv_lat.data(), impl_->d_atom_coords.data(),
            impl_->d_atom_inv_z.data(), base_seed, sub_tag, d_walkers_b_x_d, state.d_sign.data(),
            state.d_log_abs.data(), state.d_grad_r.data(), d_lp_curr, d_state_ok, d_s1, d_sig1, d_ds1, nullptr,
            d_R_prop, d_sign_prop, d_log_abs_prop, d_grad_prop, nullptr, nullptr, d_lq_fwd, d_s2, d_sig2, d_ds2,
            nullptr, d_counter_dst);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    state.grad_cache_valid = true;
    return total_sub;
  };

  int primary_substeps = 0;
  int secondary_substeps = 0;
  int steps_taken = 0;
  const bool do_adapt_steps = scfg.smc_adaptive_steps;
  const double cur_width = (opts_.legacy_adapt_frequency > 0 && scfg.adapt_mode == vmc::AdaptMode::kLegacy)
                               ? state.legacy_width
                               : state.host.width;

  if (scfg.kernel == vmc::SamplerKernel::kSingleElectron && static_cast<bool>(se_fn)) {
    const int n_sweeps =
        vmc::compute_adaptive_steps(ess_ratio, resampled, scfg.steps, do_adapt_steps, scfg.smc_min_steps,
                                    scfg.smc_max_steps, scfg.smc_ess_threshold, scfg.smc_high_ess_threshold);
    primary_substeps = run_single_electron_subchain(n_sweeps, cur_width, eff_scale_, opts_.legacy_harmonic_scale,
                                                    step_idx * 4ULL + 2ULL, d_acc_counts + 0);
    steps_taken = n_sweeps;
  } else if (scfg.kernel == vmc::SamplerKernel::kRwmh || scfg.kernel == vmc::SamplerKernel::kMultiscaleRwmh ||
             scfg.kernel == vmc::SamplerKernel::kSingleElectron) {
    const int n_steps =
        vmc::compute_adaptive_steps(ess_ratio, resampled, scfg.steps, do_adapt_steps, scfg.smc_min_steps,
                                    scfg.smc_max_steps, scfg.smc_ess_threshold, scfg.smc_high_ess_threshold);
    primary_substeps = run_rwmh_subchain(n_steps, cur_width, eff_scale_, opts_.legacy_harmonic_scale,
                                         step_idx * 4ULL + 2ULL, d_acc_counts + 0);
    steps_taken = n_steps;
  } else if (scfg.kernel == vmc::SamplerKernel::kUnrMala || scfg.kernel == vmc::SamplerKernel::kUnrGhmc) {
    const int n_steps =
        vmc::compute_adaptive_steps(ess_ratio, resampled, scfg.steps, do_adapt_steps, scfg.smc_min_steps,
                                    scfg.smc_max_steps, scfg.smc_ess_threshold, scfg.smc_high_ess_threshold);
    primary_substeps = run_mala_subchain(n_steps, cur_width, step_idx * 4ULL + 2ULL, d_acc_counts + 0);
    steps_taken = n_steps;
  } else if (scfg.kernel == vmc::SamplerKernel::kHybrid) {
    int n_mala = scfg.hybrid_mala_steps;
    int n_sec = scfg.hybrid_secondary_steps;
    if (do_adapt_steps) {
      const int base_tot = std::max(scfg.hybrid_mala_steps + scfg.hybrid_secondary_steps, 1);
      const int tot_adapt =
          vmc::compute_adaptive_steps(ess_ratio, resampled, base_tot, true, scfg.smc_min_steps, scfg.smc_max_steps,
                                      scfg.smc_ess_threshold, scfg.smc_high_ess_threshold);
      const double mala_frac = static_cast<double>(scfg.hybrid_mala_steps) / static_cast<double>(base_tot);
      n_mala = std::clamp(static_cast<int>(std::llround(tot_adapt * mala_frac)), 0, tot_adapt);
      n_sec = tot_adapt - n_mala;
    }
    primary_substeps = run_mala_subchain(n_mala, cur_width, step_idx * 4ULL + 2ULL, d_acc_counts + 0);
    if (n_sec > 0) {
      if (scfg.hybrid_secondary_kernel == vmc::SamplerKernel::kSingleElectron && static_cast<bool>(se_fn)) {
        secondary_substeps = run_single_electron_subchain(n_sec, state.host.secondary_width, eff_scale_, false,
                                                          step_idx * 4ULL + 3ULL, d_acc_counts + 1);
      } else if (log_psi_fn) {
        secondary_substeps = run_rwmh_subchain(n_sec, state.host.secondary_width, eff_scale_, false,
                                               step_idx * 4ULL + 3ULL, d_acc_counts + 1);
      }
    }
    steps_taken = n_mala + n_sec;
  }

  const bool keep_prev = (steps_taken == 0) && (!resampled) && state.has_prev_log_psi;
  const bool update_prev_lp = (use_ghmc || scfg.smc_enabled || scfg.smc_adaptive_steps) && !keep_prev;
  unsigned int* d_nonfinite_prev = update_prev_lp ? ctx.arena().alloc_zero<unsigned int>(1, ctx.stream()) : nullptr;
  if (update_prev_lp) {
    save_log_psi_prev_from_lp_kernel<<<w_blocks, kThreads, 0, ctx.stream()>>>(batch_size, inv_alpha, d_alpha_per_walker,
                                                                              d_lp_curr, state.d_log_psi_prev.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    check_lp_all_finite_kernel<<<w_blocks, kThreads, 0, ctx.stream()>>>(batch_size, d_lp_curr, d_nonfinite_prev);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (scfg.compute_diagnostics) {
    sampler_diagnostics_reduce_warp_kernel<T><<<warp_blocks, 128, smem_atoms, ctx.stream()>>>(
        batch_size, impl_->ne, impl_->natoms, impl_->has_heavy, impl_->pbc_enabled, impl_->d_lat.data(),
        impl_->d_inv_lat.data(), impl_->d_atom_coords.data(), impl_->d_atom_charges.data(), d_pos_before,
        d_walkers_b_x_d, d_lp_before, d_lp_curr, d_diag_stats);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // Single end-of-sweep host synchronization (`16` + `4` + optional `96` bytes!)
  std::uint8_t* h_stage = ctx.staging_ptr<std::uint8_t>(24 + 12 * sizeof(double));
  auto* h_acc = reinterpret_cast<std::uint64_t*>(h_stage);
  auto* h_nonfinite_prev = reinterpret_cast<unsigned int*>(h_stage + 16);
  auto* h_diag = reinterpret_cast<double*>(h_stage + 24);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_acc, d_acc_counts, 2 * sizeof(std::uint64_t), cudaMemcpyDeviceToHost, ctx.stream()));
  if (update_prev_lp) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_nonfinite_prev, d_nonfinite_prev, sizeof(unsigned int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
  }

  if (scfg.compute_diagnostics) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_diag, d_diag_stats, 12 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  }
  ctx.synchronize();
  if (update_prev_lp) {
    state.has_prev_log_psi = (*h_nonfinite_prev == 0u);
  }

  const double pmove_pri =
      (primary_substeps > 0)
          ? (static_cast<double>(h_acc[0]) / (static_cast<double>(primary_substeps) * static_cast<double>(batch_size)))
          : 0.0;
  const double pmove_sec = (secondary_substeps > 0)
                               ? (static_cast<double>(h_acc[1]) /
                                  (static_cast<double>(secondary_substeps) * static_cast<double>(batch_size)))
                               : 0.0;

  const int adapt_step_before = state.host.adapt_step;
  if (opts_.legacy_adapt_frequency > 0 && scfg.adapt_mode == vmc::AdaptMode::kLegacy) {
    if (should_adapt) {
      vmc::update_mcmc_width(static_cast<int>(step_idx), state.legacy_width, opts_.legacy_adapt_frequency, pmove_pri,
                             state.legacy_pmoves, opts_.legacy_pmove_max, opts_.legacy_pmove_min);
      state.host.width = state.legacy_width;
    }
  } else {
    vmc::adapt_primary_width(state.host.width, state.host.log_width_avg, state.host.adapt_h, state.host.adapt_step,
                             pmove_pri, should_adapt && (primary_substeps > 0), scfg.adapt_mode, eff_target_pmove_,
                             scfg.adapt_rate, scfg.min_width, scfg.max_width);
    if (secondary_substeps > 0) {
      state.host.secondary_width =
          vmc::adapt_secondary_width(state.host.secondary_width, adapt_step_before, pmove_sec, should_adapt,
                                     scfg.adapt_mode, 0.50, scfg.adapt_rate, scfg.min_width, scfg.max_width);
    }
    state.legacy_width = state.host.width;
  }

  if (steps_taken > 0) {
    state.host.pmove_ema = 0.9 * state.host.pmove_ema + 0.1 * pmove_pri;
  }
  state.host.ess_ema = 0.9 * state.host.ess_ema + 0.1 * ess_ratio;

  diag.pmove = (primary_substeps + secondary_substeps > 0)
                   ? (static_cast<double>(h_acc[0] + h_acc[1]) /
                      (static_cast<double>(primary_substeps + secondary_substeps) * static_cast<double>(batch_size)))
                   : 0.0;
  diag.width = state.host.width;
  diag.ess_ratio = ess_ratio;
  diag.smc_resampled = resampled ? 1.0 : 0.0;
  diag.steps_taken = static_cast<double>(steps_taken);

  if (scfg.compute_diagnostics) {
    const double tot_sq = h_diag[0];
    const double core_sq = h_diag[1];
    const double val_sq = h_diag[2];
    const double core_cnt = h_diag[3];
    const double val_cnt = h_diag[4];
    const double sx = h_diag[5];
    const double sy = h_diag[6];
    const double sxx = h_diag[7];
    const double syy = h_diag[8];
    const double sxy = h_diag[9];
    const double f_cnt = h_diag[10];

    diag.msjd = tot_sq / static_cast<double>(batch_size * static_cast<std::size_t>(impl_->ne));
    diag.msjd_core = (core_cnt > 0.5) ? (core_sq / core_cnt) : 0.0;
    diag.msjd_valence = (val_cnt > 0.5) ? (val_sq / val_cnt) : 0.0;
    if (f_cnt >= 2.0) {
      const double inv_n = 1.0 / f_cnt;
      const double mx = sx * inv_n;
      const double my = sy * inv_n;
      const double cov = sxy * inv_n - mx * my;
      const double vx = fmax(sxx * inv_n - mx * mx, 0.0);
      const double vy = fmax(syy * inv_n - my * my, 0.0);
      const double den = sqrt(vx * vy);
      diag.lag1_autocorr = (den > 1.0e-12) ? std::clamp(cov / den, -1.0, 1.0) : 0.0;
    }
  }

  return diag;
}

// =============================================================================
// `GpuLossClipper<T>` Implementation (100% On-Device Bitonic Sort + FP64 TV Clip)
// =============================================================================

namespace {

template <typename T>
__global__ void loss_prepare_weights_and_sort_items_kernel(std::size_t B,
                                                           std::size_t N_pow2,
                                                           const T* E_L,
                                                           const T* smc_weights,
                                                           double* e_f64_out,
                                                           double* w_raw_out,
                                                           double* w_sum_out,
                                                           DevSortItem* sort_buf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double w_val = 0.0;
  if (idx < B) {
    const double ev = static_cast<double>(E_L[idx]);
    e_f64_out[idx] = ev;
    if (smc_weights == nullptr) {
      w_val = 1.0;
    } else {
      const double rw = static_cast<double>(smc_weights[idx]);
      w_val = (isfinite(rw) && rw > 0.0) ? rw : 0.0;
    }
    w_raw_out[idx] = w_val;
    sort_buf[idx] = DevSortItem{isfinite(ev) ? ev : (1.0 / 0.0), w_val};
  } else if (idx < N_pow2) {
    sort_buf[idx] = DevSortItem{1.0 / 0.0, 0.0};
  }

  const double w_warp = warp_sum_f64_smp(w_val);
  if ((threadIdx.x & 31) == 0 && w_warp > 0.0) {
    atomicAdd(w_sum_out, w_warp);
  }
}

__global__ void normalize_weights_and_mean_kernel(std::size_t B,
                                                  const double* e_f64,
                                                  double* w_norm_in_out,
                                                  const double* w_sum_in,
                                                  double* mean_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double contrib = 0.0;
  if (b < B) {
    const double ws = *w_sum_in;
    const double p = (ws > 0.0 && isfinite(ws)) ? (w_norm_in_out[b] / ws) : (1.0 / static_cast<double>(B));
    w_norm_in_out[b] = p;
    contrib = p * e_f64[b];
  }
  const double m_warp = warp_sum_f64_smp(contrib);
  if ((threadIdx.x & 31) == 0 && m_warp != 0.0) {
    atomicAdd(mean_out, m_warp);
  }
}

// 1-block parallel tiled weighted median (replaces O(B)-per-thread loop in compute_clip_center_and_tv_kernel).
__global__ void compute_clip_center_kernel(std::size_t B,
                                           bool clip_from_median,
                                           bool has_smc_weights,
                                           const double* w_sum_in,
                                           const double* mean_in,
                                           const DevSortItem* sorted_e,
                                           double* clip_center_out) {
  if (!clip_from_median) {
    if (threadIdx.x == 0)
      *clip_center_out = *mean_in;
    return;
  }
  const double ws = *w_sum_in;
  if (!has_smc_weights || !(ws > 0.0) || !isfinite(ws)) {
    if (threadIdx.x == 0) {
      const double pos = 0.5 * static_cast<double>(B - 1);
      const std::size_t lo = static_cast<std::size_t>(floor(pos));
      const std::size_t hi = static_cast<std::size_t>(ceil(pos));
      const double frac = pos - static_cast<double>(lo);
      *clip_center_out = (1.0 - frac) * sorted_e[lo].val + frac * sorted_e[hi].val;
    }
    return;
  }

  __shared__ double s_warp_tot[8];
  __shared__ double s_warp_off[8];
  __shared__ int s_found_idx;

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int wid = tid >> 5;
  const double inv_ws = 1.0 / ws;
  double running_cdf = 0.0;

  for (std::size_t base = 0; base < B; base += 256) {
    const std::size_t idx = base + tid;
    double v = (idx < B) ? (sorted_e[idx].w * inv_ws) : 0.0;

#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const double up = __shfl_up_sync(kFullWarpMask, v, off);
      if (lane >= static_cast<unsigned int>(off))
        v += up;
    }
    if (lane == 31u)
      s_warp_tot[wid] = v;
    if (tid == 0)
      s_found_idx = 256;
    __syncthreads();

    if (tid == 0) {
      double acc = 0.0;
      for (int w = 0; w < 8; ++w) {
        s_warp_off[w] = acc;
        acc += s_warp_tot[w];
      }
    }
    __syncthreads();

    const double cdf_i = running_cdf + s_warp_off[wid] + v;
    const double tile_total = s_warp_off[7] + s_warp_tot[7];

    const bool hit = (idx < B) && (cdf_i >= 0.5);
    const unsigned int hit_mask = __ballot_sync(kFullWarpMask, hit);
    if (hit_mask != 0u && lane == 0u) {
      const int first_in_warp = static_cast<int>(wid * 32u) + (__ffs(static_cast<int>(hit_mask)) - 1);
      atomicMin(&s_found_idx, first_in_warp);
    }
    __syncthreads();

    if (s_found_idx < 256) {
      if (tid == 0) {
        *clip_center_out = sorted_e[base + static_cast<std::size_t>(s_found_idx)].val;
      }
      return;
    }
    running_cdf += tile_total;
    __syncthreads();
  }

  if (tid == 0) {
    *clip_center_out = sorted_e[B - 1].val;
  }
}

__global__ void compute_clip_center_and_tv_kernel(std::size_t B,
                                                  std::size_t N_pow2,
                                                  const double* e_f64,
                                                  const double* w_norm,
                                                  const double* mean_in,
                                                  const double* clip_center_in,
                                                  double* var_out,
                                                  double* tv_out,
                                                  DevSortItem* abs_dev_sort_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const double mean_v = *mean_in;
  const double center = *clip_center_in;

  double var_c = 0.0;
  double tv_c = 0.0;
  if (idx < B) {
    const double p = w_norm[idx];
    const double d_mean = e_f64[idx] - mean_v;
    const double d_abs = fabs(e_f64[idx] - center);
    var_c = p * d_mean * d_mean;
    tv_c = p * d_abs;
    if (abs_dev_sort_out != nullptr) {
      abs_dev_sort_out[idx] = DevSortItem{isfinite(d_abs) ? d_abs : (1.0 / 0.0), 1.0};
    }
  } else if (idx < N_pow2 && abs_dev_sort_out != nullptr) {
    abs_dev_sort_out[idx] = DevSortItem{1.0 / 0.0, 0.0};
  }

  const double v_warp = warp_sum_f64_smp(var_c);
  const double t_warp = warp_sum_f64_smp(tv_c);
  if ((threadIdx.x & 31) == 0) {
    if (v_warp != 0.0)
      atomicAdd(var_out, v_warp);
    if (t_warp != 0.0)
      atomicAdd(tv_out, t_warp);
  }
}

__global__ void apply_clip_and_clipped_mean_kernel(std::size_t B,
                                                   double clip_scale,
                                                   bool use_p95_cap,
                                                   const double* e_f64,
                                                   const double* w_norm,
                                                   const double* clip_center_in,
                                                   const double* tv_in,
                                                   const DevSortItem* sorted_abs_dev,
                                                   double* e_clipped_f64_out,
                                                   double* clipped_mean_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double contrib = 0.0;
  if (b < B) {
    double c_val = e_f64[b];
    if (clip_scale > 0.0) {
      double width = *tv_in;
      if (use_p95_cap && sorted_abs_dev != nullptr) {
        const double pos = 0.95 * static_cast<double>(B - 1);
        const std::size_t lo = static_cast<std::size_t>(floor(pos));
        const std::size_t hi = static_cast<std::size_t>(ceil(pos));
        const double frac = pos - static_cast<double>(lo);
        const double p95 = (1.0 - frac) * sorted_abs_dev[lo].val + frac * sorted_abs_dev[hi].val;
        if (p95 > 0.0)
          width = fmin(width, 2.0 * p95);
      }
      const double cc = *clip_center_in;
      const double lo = cc - clip_scale * width;
      const double hi = cc + clip_scale * width;
      c_val = fmin(fmax(c_val, lo), hi);
    }
    e_clipped_f64_out[b] = c_val;
    contrib = w_norm[b] * c_val;
  }
  const double cm_warp = warp_sum_f64_smp(contrib);
  if ((threadIdx.x & 31) == 0 && cm_warp != 0.0) {
    atomicAdd(clipped_mean_out, cm_warp);
  }
}

template <typename T>
__global__ void finalize_loss_weights_kernel(std::size_t B,
                                             bool center_at_clipped,
                                             const double* e_clipped_f64,
                                             const double* w_norm,
                                             const double* mean_in,
                                             const double* var_in,
                                             const double* clipped_mean_in,
                                             T* grad_weights_out,
                                             T* spring_eps_bar_out,
                                             T* e_clipped_t_out,
                                             double* stats_6_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const double clipped_mean_v = *clipped_mean_in;
  const double diff_center = center_at_clipped ? clipped_mean_v : (*mean_in);

  if (b == 0) {
    const double var_v = fmax(*var_in, 0.0);
    stats_6_out[0] = *mean_in;
    stats_6_out[1] = var_v;
    stats_6_out[2] = sqrt(var_v);
    stats_6_out[3] = clipped_mean_v;
    stats_6_out[4] = diff_center;
  }

  double clip_var_c = 0.0;
  if (b < B) {
    const double ec = e_clipped_f64[b];
    const double diff = ec - diff_center;
    const double dc = ec - clipped_mean_v;
    const double p = w_norm[b];
    clip_var_c = p * dc * dc;

    if (grad_weights_out != nullptr) {
      grad_weights_out[b] = static_cast<T>(p * diff);
    }
    if (spring_eps_bar_out != nullptr) {
      spring_eps_bar_out[b] = static_cast<T>(sqrt(p) * diff);
    }
    if (e_clipped_t_out != nullptr) {
      e_clipped_t_out[b] = static_cast<T>(ec);
    }
  }
  const double cv_warp = warp_sum_f64_smp(clip_var_c);
  if ((threadIdx.x & 31) == 0 && cv_warp != 0.0) {
    atomicAdd(stats_6_out + 5, cv_warp);
  }
}

}  // namespace

template <typename T>
GpuLossStats GpuLossClipper<T>::clip_and_weight(CudaContext& ctx,
                                                std::size_t batch_size,
                                                const T* d_E_L,
                                                T* d_grad_weights_out,
                                                T* d_spring_eps_bar_out,
                                                T* d_E_clipped_out,
                                                const T* d_smc_weights) const {
  GpuLossStats out{};
  if (batch_size == 0)
    return out;

  std::size_t n_pow2 = 1;
  while (n_pow2 < batch_size)
    n_pow2 <<= 1;

  DeviceArenaScope scope(ctx.arena());
  double* d_e_f64 = ctx.arena().alloc<double>(batch_size);
  double* d_w_norm = ctx.arena().alloc<double>(batch_size);
  double* d_e_clip_f64 = ctx.arena().alloc<double>(batch_size);
  DevSortItem* d_sort = ctx.arena().alloc<DevSortItem>(n_pow2);
  DevSortItem* d_abs_sort = cfg_.use_p95_cap ? ctx.arena().alloc<DevSortItem>(n_pow2) : nullptr;

  // `[w_sum, mean, var, tv, clip_center, clipped_mean, stats0..5]` = 12 scalars
  double* d_scalars = ctx.arena().alloc_zero<double>(12, ctx.stream());
  double* d_w_sum = d_scalars + 0;
  double* d_mean = d_scalars + 1;
  double* d_var = d_scalars + 2;
  double* d_tv = d_scalars + 3;
  double* d_clip_center = d_scalars + 4;
  double* d_clipped_mean = d_scalars + 5;
  double* d_stats6 = d_scalars + 6;

  constexpr unsigned int kThreads = 256;
  const unsigned int p2_blocks = static_cast<unsigned int>((n_pow2 + kThreads - 1) / kThreads);
  const unsigned int b_blocks = static_cast<unsigned int>((batch_size + kThreads - 1) / kThreads);

  loss_prepare_weights_and_sort_items_kernel<T><<<p2_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, n_pow2, d_E_L, d_smc_weights, d_e_f64, d_w_norm, d_w_sum, d_sort);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (cfg_.clip_local_energy > 0.0 && cfg_.clip_from_median) {
    run_device_bitonic_sort(ctx, d_sort, n_pow2);
  }

  normalize_weights_and_mean_kernel<<<b_blocks, kThreads, 0, ctx.stream()>>>(batch_size, d_e_f64, d_w_norm, d_w_sum,
                                                                             d_mean);
  FERMINET_CUDA_LAUNCH_CHECK();

  compute_clip_center_kernel<<<1, kThreads, 0, ctx.stream()>>>(
      batch_size, cfg_.clip_from_median, d_smc_weights != nullptr, d_w_sum, d_mean, d_sort, d_clip_center);
  FERMINET_CUDA_LAUNCH_CHECK();

  compute_clip_center_and_tv_kernel<<<p2_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, n_pow2, d_e_f64, d_w_norm, d_mean, d_clip_center, d_var, d_tv, d_abs_sort);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (cfg_.clip_local_energy > 0.0 && cfg_.use_p95_cap && d_abs_sort != nullptr) {
    run_device_bitonic_sort(ctx, d_abs_sort, n_pow2);
  }

  apply_clip_and_clipped_mean_kernel<<<b_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, cfg_.clip_local_energy, cfg_.use_p95_cap, d_e_f64, d_w_norm, d_clip_center, d_tv, d_abs_sort,
      d_e_clip_f64, d_clipped_mean);
  FERMINET_CUDA_LAUNCH_CHECK();

  finalize_loss_weights_kernel<T><<<b_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, cfg_.center_at_clipped_energy, d_e_clip_f64, d_w_norm, d_mean, d_var, d_clipped_mean,
      d_grad_weights_out, d_spring_eps_bar_out, d_E_clipped_out, d_stats6);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* h_stats = ctx.staging_ptr<double>(6);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_stats, d_stats6, 6 * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  out.energy_mean = h_stats[0];
  out.energy_var = h_stats[1];
  out.energy_std = h_stats[2];
  out.clipped_energy_mean = h_stats[3];
  out.diff_center = h_stats[4];
  out.clipped_energy_var = std::max(h_stats[5], 0.0);
  return out;
}

// Explicit template instantiations (`float` & `double`)
template class GpuSampler<float>;
template class GpuSampler<double>;
template class GpuLossClipper<float>;
template class GpuLossClipper<double>;

}  // namespace ferminet::cuda
