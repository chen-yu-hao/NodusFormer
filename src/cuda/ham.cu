#include "ferminet/cuda/ham_vmc.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_HAM_CU_UNDEF_EXT 1
#define __extension__
#endif
#include "../ham/tables_internal.hpp"
#if defined(FERMINET_CUDA_HAM_CU_UNDEF_EXT)
#undef __extension__
#undef FERMINET_CUDA_HAM_CU_UNDEF_EXT
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace {

constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;
constexpr int kMaxGtoL = 6;
constexpr int kMaxCart = (kMaxGtoL + 1) * (kMaxGtoL + 2) / 2;  // 28
constexpr int kMaxEcpChannels = 8;

// =============================================================================
// Device Math, Warp Reduction & Stateless Philox4x32-10 Helpers (IEEE FP64 internal)
// =============================================================================

__device__ __forceinline__ double warp_sum_f64(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullWarpMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ uint4 philox4x32_10_ham(uint4 ctr, uint2 key) {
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

__device__ __forceinline__ double u32_pair_open01_ham(std::uint32_t lo, std::uint32_t hi) {
  const std::uint64_t u53 = ((static_cast<std::uint64_t>(hi) << 32) | lo) >> 11;
  return (static_cast<double>(u53) + 0.5) * 0x1.0p-53;
}

__device__ __forceinline__ void sample_so3_philox_dev(std::uint64_t seed,
                                                      std::uint64_t step,
                                                      std::uint64_t pair_uid,
                                                      double R_out[9]) {
  const uint2 key = make_uint2(static_cast<std::uint32_t>(seed ^ 0x517CC1B7u),
                               static_cast<std::uint32_t>((seed >> 32) ^ 0x27220A95u));
  const uint4 c0 = make_uint4(static_cast<std::uint32_t>(pair_uid * 2ULL + 0ULL),
                              static_cast<std::uint32_t>((pair_uid * 2ULL + 0ULL) >> 32),
                              static_cast<std::uint32_t>(step),
                              static_cast<std::uint32_t>(step >> 32));
  const uint4 c1 = make_uint4(static_cast<std::uint32_t>(pair_uid * 2ULL + 1ULL),
                              static_cast<std::uint32_t>((pair_uid * 2ULL + 1ULL) >> 32),
                              static_cast<std::uint32_t>(step),
                              static_cast<std::uint32_t>(step >> 32));
  const uint4 r0 = philox4x32_10_ham(c0, key);
  const uint4 r1 = philox4x32_10_ham(c1, key);

  const double u0 = u32_pair_open01_ham(r0.x, r0.y);
  const double u1 = u32_pair_open01_ham(r0.z, r0.w);
  const double u2 = u32_pair_open01_ham(r1.x, r1.y);
  const double u3 = u32_pair_open01_ham(r1.z, r1.w);

  const double m0 = sqrt(-2.0 * log(u0));
  const double m1 = sqrt(-2.0 * log(u2));
  double s0 = 0.0, cs0 = 0.0, s1 = 0.0, cs1 = 0.0;
  sincos(6.283185307179586476925286766559 * u1, &s0, &cs0);
  sincos(6.283185307179586476925286766559 * u3, &s1, &cs1);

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

__device__ __forceinline__ void reduce_to_centered_cell_dev(const double d_in[3],
                                                            const double A_lll[9],
                                                            const double inv_A_lll[9],
                                                            double d_out[3]) {
  const double s0 = inv_A_lll[0] * d_in[0] + inv_A_lll[1] * d_in[1] + inv_A_lll[2] * d_in[2];
  const double s1 = inv_A_lll[3] * d_in[0] + inv_A_lll[4] * d_in[1] + inv_A_lll[5] * d_in[2];
  const double s2 = inv_A_lll[6] * d_in[0] + inv_A_lll[7] * d_in[1] + inv_A_lll[8] * d_in[2];
  const double n0 = rint(s0);
  const double n1 = rint(s1);
  const double n2 = rint(s2);
  d_out[0] = d_in[0] - (A_lll[0] * n0 + A_lll[1] * n1 + A_lll[2] * n2);
  d_out[1] = d_in[1] - (A_lll[3] * n0 + A_lll[4] * n1 + A_lll[5] * n2);
  d_out[2] = d_in[2] - (A_lll[6] * n0 + A_lll[7] * n1 + A_lll[8] * n2);
}

__device__ __forceinline__ double int_pow_pos_dev(double r, double r2, int p) {
  if (p <= 0) return 1.0;
  if (p == 1) return r;
  if (p == 2) return r2;
  if (p == 3) return r2 * r;
  if (p == 4) return r2 * r2;
  double acc = 1.0;
  double base = r;
  int e = p;
  while (e > 0) {
    if (e & 1) acc *= base;
    base *= base;
    e >>= 1;
  }
  return acc;
}

__device__ __forceinline__ double erf_over_r_exact_dev(double r, double r2, double gamma) {
  const double u = (gamma * gamma) * r2;
  if (u < 0.25) {
    constexpr double c[12] = {
        1.0,
        -1.0 / 3.0,
        1.0 / 10.0,
        -1.0 / 42.0,
        1.0 / 216.0,
        -1.0 / 1320.0,
        1.0 / 9360.0,
        -1.0 / 75600.0,
        1.0 / 685440.0,
        -1.0 / 6894720.0,
        1.0 / 76204800.0,
        -1.0 / 918086400.0,
    };
    double poly = c[11];
#pragma unroll
    for (int k = 10; k >= 0; --k) {
      poly = fma(poly, u, c[k]);
    }
    return (2.0 * gamma * kInvSqrtPi) * poly;
  }
  return erf(gamma * r) / r;
}

__device__ __forceinline__ double psi1_over_r_with_e_dev(double r, double r2, double b, double e) {
  const double x = b * r2;
  if (x < 0.25) {
    constexpr double c[12] = {
        1.0 / 2.0,
        -1.0 / 6.0,
        1.0 / 24.0,
        -1.0 / 120.0,
        1.0 / 720.0,
        -1.0 / 5040.0,
        1.0 / 40320.0,
        -1.0 / 362880.0,
        1.0 / 3628800.0,
        -1.0 / 39916800.0,
        1.0 / 479001600.0,
        -1.0 / 6227020800.0,
    };
    double poly = c[11];
#pragma unroll
    for (int k = 10; k >= 0; --k) {
      poly = fma(poly, x, c[k]);
    }
    return (b * b) * (r2 * r) * poly;
  }
  return (e - 1.0 + x) / r;
}

__device__ __forceinline__ double r_expm1_negx_with_e_dev(double r, double r2, double b, double e) {
  const double x = b * r2;
  if (x < 0.25) {
    constexpr double c[12] = {
        1.0,
        -1.0 / 2.0,
        1.0 / 6.0,
        -1.0 / 24.0,
        1.0 / 120.0,
        -1.0 / 720.0,
        1.0 / 5040.0,
        -1.0 / 40320.0,
        1.0 / 362880.0,
        -1.0 / 3628800.0,
        1.0 / 39916800.0,
        -1.0 / 479001600.0,
    };
    double poly = c[11];
#pragma unroll
    for (int k = 10; k >= 0; --k) {
      poly = fma(poly, x, c[k]);
    }
    return -b * (r2 * r) * poly;
  }
  return r * (e - 1.0);
}

__device__ __forceinline__ double catmull_rom_eval_1d_dev(const double* pad_row,
                                                          double r,
                                                          double inv_dr,
                                                          int n_grid) {
  const double max_u = static_cast<double>(n_grid - 1) - 1e-6;
  const double u = fmin(fmax(r * inv_dr, 0.0), max_u);
  const double i_f = floor(u);
  const int i = static_cast<int>(i_f);
  const double t = u - i_f;

  const double p0 = pad_row[i];
  const double p1 = pad_row[i + 1];
  const double p2 = pad_row[i + 2];
  const double p3 = pad_row[i + 3];

  const double c0 = p1;
  const double c1 = 0.5 * (p2 - p0);
  const double c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
  const double c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
  return fma(fma(fma(c3, t, c2), t, c1), t, c0);
}

// =============================================================================
// Flattened POD Device Structs for LocalECP, PH, GenECP, Ewald & NonlocalECP
// =============================================================================

struct DevExpGroup {
  double alpha;
  double c0;
  double c1;
  double c2;
  double c3;
  int higher_offset;
  int higher_count;
};

struct DevHigherPower {
  int n_power;
  double coeff;
};

struct DevLocalECPAtom {
  int atom_idx;
  double z_eff;
  double z_res;
  double delta_lin;
  double r_cut;
  int group_offset;
  int group_count;
};

struct DevPHAtom {
  int atom_idx;
  int species_id;
  double z_val;
  double r_cut_loc;
  double r_cut_l2;
};

struct DevGenSharedExp {
  double alpha;
  int a_offset;
  int a_count;
  int g_offset;
  int g_count;
};

struct DevGenMassAtom {
  int atom_idx;
  double r_cut_mass;
  int group_offset;
  int group_count;
};

struct DevGenErfTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct DevGenErfAtom {
  int atom_idx;
  double z_eff;
  double erf_alpha;
  double r_cut;
  int term_offset;
  int term_count;
};

enum class DevHookKind : int {
  kNone = 0,
  kLocalEcp = 1,
  kPh = 2,
  kGenErf = 3,
};

struct DevEwaldAtomHook {
  int hook_kind;        // DevHookKind
  int local_entry_idx;  // index in DevLocalECPAtom / DevPHAtom / DevGenErfAtom
  int common_offset;
  int common_count;
  int ew_only_offset;
  int ew_only_count;
  int loc_only_offset;
  int loc_only_count;
};

struct DevNlGaussianTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct DevNlAtom {
  int atom_idx;
  int l_max;
  int n_channels;
  double r_cut;
  int core_rule_idx;
  int ch_term_offset[kMaxEcpChannels];
  int ch_term_count[kMaxEcpChannels];
};

struct DevQuadRule {
  int n_points;
  int degree;
  int pts_offset;      // offset in double [3 * total_pts]
  int weights_offset;  // offset in double [total_pts]
};

struct DevActiveNlPair {
  int walker_idx;
  int elec_idx;
  int nl_atom_idx;
  int orig_pair_id;
  int rule_idx;
  int nq;
  double dx;
  double dy;
  double dz;
  double r;
  double v_ch[kMaxEcpChannels];
};

// =============================================================================
// Device Evaluators for LocalECP, PH, GenErf
// =============================================================================

__device__ __forceinline__ double eval_local_ecp_u_loc_dev(const DevLocalECPAtom& ae,
                                                           const DevExpGroup* groups,
                                                           const DevHigherPower* higher,
                                                           double r,
                                                           double r2) {
  const double r_safe = fmax(r, 1e-12);
  double acc = 0.0;
  for (int g_i = 0; g_i < ae.group_count; ++g_i) {
    const DevExpGroup& g = groups[ae.group_offset + g_i];
    const double e = exp(-g.alpha * r2);
    if (g.c2 != 0.0) acc += g.c2 * e;
    if (g.c1 != 0.0) acc += g.c1 * e / r_safe;
    if (g.c3 != 0.0) acc += g.c3 * r * e;
    if (g.c0 != 0.0) acc += g.c0 * e / (r_safe * r_safe);
    for (int h_i = 0; h_i < g.higher_count; ++h_i) {
      const DevHigherPower& hp = higher[g.higher_offset + h_i];
      acc += hp.coeff * int_pow_pos_dev(r, r2, hp.n_power - 2) * e;
    }
  }
  return acc;
}

__device__ __forceinline__ double eval_local_ecp_coulomb_plus_loc_dev(
    const DevLocalECPAtom& ae,
    const DevExpGroup* groups,
    const DevHigherPower* higher,
    double r,
    double r2) {
  const double r_safe = fmax(r, 1e-12);
  double acc = 0.0;
  if (ae.z_res != 0.0) acc -= ae.z_res / r_safe;
  if (ae.delta_lin != 0.0) acc += ae.delta_lin * r;
  for (int g_i = 0; g_i < ae.group_count; ++g_i) {
    const DevExpGroup& g = groups[ae.group_offset + g_i];
    const double e = exp(-g.alpha * r2);
    if (g.c1 != 0.0) acc += g.c1 * psi1_over_r_with_e_dev(r, r2, g.alpha, e);
    if (g.c2 != 0.0) acc += g.c2 * e;
    if (g.c3 != 0.0) acc += g.c3 * r_expm1_negx_with_e_dev(r, r2, g.alpha, e);
    if (g.c0 != 0.0) acc += g.c0 * e / (r_safe * r_safe);
    for (int h_i = 0; h_i < g.higher_count; ++h_i) {
      const DevHigherPower& hp = higher[g.higher_offset + h_i];
      acc += hp.coeff * int_pow_pos_dev(r, r2, hp.n_power - 2) * e;
    }
  }
  return acc;
}

__device__ __forceinline__ double eval_ph_v_loc_dev(const DevPHAtom& pa,
                                                    const double* v_loc_padded,
                                                    int pad_cols,
                                                    int n_grid,
                                                    double inv_dr,
                                                    double r) {
  if (r >= pa.r_cut_loc) {
    return -pa.z_val / fmax(r, 1e-12);
  }
  return catmull_rom_eval_1d_dev(v_loc_padded + pa.species_id * pad_cols, r, inv_dr, n_grid);
}

__device__ __forceinline__ double eval_ph_v_l2_dev(const DevPHAtom& pa,
                                                   const double* v_l2_padded,
                                                   int pad_cols,
                                                   int n_grid,
                                                   double inv_dr,
                                                   double r) {
  if (r >= pa.r_cut_l2) return 0.0;
  return catmull_rom_eval_1d_dev(v_l2_padded + pa.species_id * pad_cols, r, inv_dr, n_grid);
}

__device__ __forceinline__ double eval_gen_erf_sr_dev(const DevGenErfAtom& ge,
                                                      const DevGenErfTerm* terms,
                                                      double r,
                                                      double r2) {
  const double r_safe = fmax(r, 1e-12);
  double v = 0.0;
  for (int k = 0; k < ge.term_count; ++k) {
    const DevGenErfTerm& t = terms[ge.term_offset + k];
    if (t.coeff == 0.0) continue;
    const double e = exp(-t.alpha * r2);
    switch (t.n_power) {
      case 0: v += t.coeff * e / (r_safe * r_safe); break;
      case 1: v += t.coeff * e / r_safe; break;
      case 2: v += t.coeff * e; break;
      case 3: v += t.coeff * r * e; break;
      default: v += t.coeff * int_pow_pos_dev(r, r2, t.n_power - 2) * e; break;
    }
  }
  return v;
}

__device__ __forceinline__ double eval_gen_erf_obc_dev(const DevGenErfAtom& ge,
                                                       const DevGenErfTerm* terms,
                                                       double r,
                                                       double r2) {
  return -ge.z_eff * erf_over_r_exact_dev(r, r2, ge.erf_alpha) +
         eval_gen_erf_sr_dev(ge, terms, r, r2);
}

// =============================================================================
// 1. OBC & 3D PBC Ewald Local Potential Kernels (Warp-Cooperative, FP64 Accum)
// =============================================================================

template <typename T>
__global__ void obc_local_potentials_kernel(std::size_t B,
                                            int ne,
                                            int na,
                                            const T* R_b_x_d,
                                            const double* atom_coords_3a,
                                            const double* atom_charges,
                                            const int* atom_replaces_coulomb,
                                            const int* atom_to_local_ecp,
                                            const DevLocalECPAtom* loc_ecp_atoms,
                                            const DevExpGroup* loc_ecp_groups,
                                            const DevHigherPower* loc_ecp_higher,
                                            int n_ph_atoms,
                                            const DevPHAtom* ph_atoms,
                                            const double* ph_v_loc_padded,
                                            int ph_pad_cols,
                                            int ph_n_grid,
                                            double ph_inv_dr,
                                            int n_gen_erf_atoms,
                                            const DevGenErfAtom* gen_erf_atoms,
                                            const DevGenErfTerm* gen_erf_terms,
                                            double v_ii_obc,
                                            double vee_scale,
                                            double vee_soft_eps2,
                                            double* v_tot_f64_out,
                                            T* v_tot_t_out,
                                            T* v_ee_t_out,
                                            T* v_ei_t_out) {
  const std::size_t global_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t warp_id = global_tid >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (warp_id >= B) return;

  const T* Rw = R_b_x_d + warp_id * static_cast<std::size_t>(3 * ne);

  // 1. Electron-electron upper triangle `0 <= i < j < ne`
  double v_ee_lane = 0.0;
  const int total_ee = (ne * (ne - 1)) / 2;
  for (int pair_idx = lane; pair_idx < total_ee; pair_idx += 32) {
    // Invert upper-triangular index cleanly
    const int i = ne - 2 -
                  static_cast<int>(floor(sqrt(static_cast<double>(-8 * pair_idx + 4 * ne * (ne - 1) - 7)) * 0.5 - 0.5));
    const int j = pair_idx + i + 1 - (ne * (ne - 1)) / 2 + ((ne - i) * ((ne - i) - 1)) / 2;
    const double dx = static_cast<double>(Rw[3 * i + 0]) - static_cast<double>(Rw[3 * j + 0]);
    const double dy = static_cast<double>(Rw[3 * i + 1]) - static_cast<double>(Rw[3 * j + 1]);
    const double dz = static_cast<double>(Rw[3 * i + 2]) - static_cast<double>(Rw[3 * j + 2]);
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = (vee_soft_eps2 > 0.0) ? fmax(1e-12, sqrt(r2 + vee_soft_eps2)) : fmax(1e-12, sqrt(r2));
    v_ee_lane += 1.0 / r;
  }
  const double v_ee_raw = warp_sum_f64(v_ee_lane);
  const double v_ee = (vee_scale == 1.0) ? v_ee_raw : (vee_scale * v_ee_raw);

  // 2. Electron-nuclear + LocalECP + PH_loc + GenErf
  double v_ei_lane = 0.0;
  const int total_ea = ne * na;
  for (int ea = lane; ea < total_ea; ea += 32) {
    const int ia = ea / ne;
    const int ie = ea % ne;
    if (atom_replaces_coulomb != nullptr && atom_replaces_coulomb[ia] != 0) {
      continue;
    }
    const double dx = static_cast<double>(Rw[3 * ie + 0]) - atom_coords_3a[3 * ia + 0];
    const double dy = static_cast<double>(Rw[3 * ie + 1]) - atom_coords_3a[3 * ia + 1];
    const double dz = static_cast<double>(Rw[3 * ie + 2]) - atom_coords_3a[3 * ia + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    const int le_idx = (atom_to_local_ecp != nullptr) ? atom_to_local_ecp[ia] : -1;
    if (le_idx >= 0) {
      v_ei_lane += eval_local_ecp_coulomb_plus_loc_dev(
          loc_ecp_atoms[le_idx], loc_ecp_groups, loc_ecp_higher, r, r2);
    } else {
      const double z_i = atom_charges[ia];
      if (z_i != 0.0) {
        v_ei_lane -= z_i / fmax(1e-12, r);
      }
    }
  }

  for (int idx = lane; idx < ne * n_ph_atoms; idx += 32) {
    const int ph_i = idx / ne;
    const int ie = idx % ne;
    const DevPHAtom& pa = ph_atoms[ph_i];
    const int ia = pa.atom_idx;
    const double dx = static_cast<double>(Rw[3 * ie + 0]) - atom_coords_3a[3 * ia + 0];
    const double dy = static_cast<double>(Rw[3 * ie + 1]) - atom_coords_3a[3 * ia + 1];
    const double dz = static_cast<double>(Rw[3 * ie + 2]) - atom_coords_3a[3 * ia + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    v_ei_lane += eval_ph_v_loc_dev(pa, ph_v_loc_padded, ph_pad_cols, ph_n_grid, ph_inv_dr, r);
  }

  for (int idx = lane; idx < ne * n_gen_erf_atoms; idx += 32) {
    const int ge_i = idx / ne;
    const int ie = idx % ne;
    const DevGenErfAtom& ge = gen_erf_atoms[ge_i];
    const int ia = ge.atom_idx;
    const double dx = static_cast<double>(Rw[3 * ie + 0]) - atom_coords_3a[3 * ia + 0];
    const double dy = static_cast<double>(Rw[3 * ie + 1]) - atom_coords_3a[3 * ia + 1];
    const double dz = static_cast<double>(Rw[3 * ie + 2]) - atom_coords_3a[3 * ia + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    v_ei_lane += eval_gen_erf_obc_dev(ge, gen_erf_terms, r, r2);
  }

  const double v_ei = warp_sum_f64(v_ei_lane);
  if (lane == 0) {
    const double v_tot = v_ee + v_ei + v_ii_obc;
    if (v_tot_f64_out != nullptr) v_tot_f64_out[warp_id] = v_tot;
    if (v_tot_t_out != nullptr) v_tot_t_out[warp_id] = static_cast<T>(v_tot);
    if (v_ee_t_out != nullptr) v_ee_t_out[warp_id] = static_cast<T>(v_ee);
    if (v_ei_t_out != nullptr) v_ei_t_out[warp_id] = static_cast<T>(v_ei);
  }
}

/// High-occupancy 1-CTA-per-walker (`256` threads = 8 warps) shared-memory coordinate-cached
/// OBC local potential kernel for `ne >= 64`:
///   - Caches `R_b[0..3*ne-1]` and nuclear `atom_coords_3a` / `atom_charges` in shared memory
///     (zero global coordinate re-reads across `O(ne^2 + ne*na)` interactions).
///   - Maps `0 <= i < j < ne` via an exact folded-rectangle bijection (zero FP64 `sqrt` pair-index unpacking).
template <typename T>
__global__ void obc_local_potentials_cta_smem_kernel(std::size_t B,
                                                     int ne,
                                                     int na,
                                                     const T* __restrict__ R_b_x_d,
                                                     const double* __restrict__ atom_coords_3a,
                                                     const double* __restrict__ atom_charges,
                                                     const int* __restrict__ atom_replaces_coulomb,
                                                     const int* __restrict__ atom_to_local_ecp,
                                                     const DevLocalECPAtom* __restrict__ loc_ecp_atoms,
                                                     const DevExpGroup* __restrict__ loc_ecp_groups,
                                                     const DevHigherPower* __restrict__ loc_ecp_higher,
                                                     int n_ph_atoms,
                                                     const DevPHAtom* __restrict__ ph_atoms,
                                                     const double* __restrict__ ph_v_loc_padded,
                                                     int ph_pad_cols,
                                                     int ph_n_grid,
                                                     double ph_inv_dr,
                                                     int n_gen_erf_atoms,
                                                     const DevGenErfAtom* __restrict__ gen_erf_atoms,
                                                     const DevGenErfTerm* __restrict__ gen_erf_terms,
                                                     double v_ii_obc,
                                                     double vee_scale,
                                                     double vee_soft_eps2,
                                                     double* __restrict__ v_tot_f64_out,
                                                     T* __restrict__ v_tot_t_out,
                                                     T* __restrict__ v_ee_t_out,
                                                     T* __restrict__ v_ei_t_out) {
  __shared__ double s_warp_ee[8];
  __shared__ double s_warp_ei[8];
  extern __shared__ __align__(8) unsigned char smem_raw[];

  double* s_atom_xyz = reinterpret_cast<double*>(smem_raw);
  double* s_atom_z = s_atom_xyz + 3 * static_cast<std::size_t>(na);
  T* s_R = reinterpret_cast<T*>(s_atom_z + static_cast<std::size_t>(na));

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;

  if (na > 0) {
    if (atom_coords_3a != nullptr) {
      for (int idx = tid; idx < 3 * na; idx += 256) {
        s_atom_xyz[idx] = atom_coords_3a[idx];
      }
    }
    for (int ia = tid; ia < na; ia += 256) {
      s_atom_z[ia] = (atom_charges != nullptr) ? atom_charges[ia] : 0.0;
    }
  }

  for (std::size_t walker_id = static_cast<std::size_t>(blockIdx.x);
       walker_id < B;
       walker_id += static_cast<std::size_t>(gridDim.x)) {
    const T* Rw = R_b_x_d + walker_id * static_cast<std::size_t>(3 * ne);
    for (int idx = tid; idx < 3 * ne; idx += 256) {
      s_R[idx] = Rw[idx];
    }
    __syncthreads();

    // 1. Electron-electron upper triangle `0 <= i < j < ne` via exact folded-rectangle bijection:
    double v_ee_thr = 0.0;
    if (ne >= 2) {
      const int half_n = ne >> 1;
      if ((ne & 1) == 0) {
        const int cols = ne - 1;
        const int total_ee = half_n * cols;
        for (int p = tid; p < total_ee; p += 256) {
          const int r = p / cols;
          const int c = p - r * cols;
          const int i = (c >= r) ? r : (ne - 1 - r);
          const int j = (c >= r) ? (c + 1) : (ne - 1 - c);
          const double dx = static_cast<double>(s_R[3 * i + 0]) - static_cast<double>(s_R[3 * j + 0]);
          const double dy = static_cast<double>(s_R[3 * i + 1]) - static_cast<double>(s_R[3 * j + 1]);
          const double dz = static_cast<double>(s_R[3 * i + 2]) - static_cast<double>(s_R[3 * j + 2]);
          const double r2 = dx * dx + dy * dy + dz * dz;
          const double r2_eff = (vee_soft_eps2 > 0.0) ? (r2 + vee_soft_eps2) : r2;
          v_ee_thr += (r2_eff > 1.0e-24) ? rsqrt(r2_eff) : 1.0e12;
        }
      } else {
        const int cols = ne;
        const int total_ee = half_n * cols;
        for (int p = tid; p < total_ee; p += 256) {
          const int r = p / cols;
          const int c = p - r * cols;
          int i, j;
          if (c > r) {
            i = r;
            j = c;
          } else if (c == r) {
            i = half_n;
            j = half_n + 1 + r;
          } else {
            i = ne - 1 - r;
            j = ne - 1 - c;
          }
          const double dx = static_cast<double>(s_R[3 * i + 0]) - static_cast<double>(s_R[3 * j + 0]);
          const double dy = static_cast<double>(s_R[3 * i + 1]) - static_cast<double>(s_R[3 * j + 1]);
          const double dz = static_cast<double>(s_R[3 * i + 2]) - static_cast<double>(s_R[3 * j + 2]);
          const double r2 = dx * dx + dy * dy + dz * dz;
          const double r2_eff = (vee_soft_eps2 > 0.0) ? (r2 + vee_soft_eps2) : r2;
          v_ee_thr += (r2_eff > 1.0e-24) ? rsqrt(r2_eff) : 1.0e12;
        }
      }
    }

    // 2. Electron-nuclear + LocalECP + PH_loc + GenErf from shared memory:
    double v_ei_thr = 0.0;
    const int total_ea = ne * na;
    for (int ea = tid; ea < total_ea; ea += 256) {
      const int ia = ea / ne;
      const int ie = ea - ia * ne;
      if (atom_replaces_coulomb != nullptr && atom_replaces_coulomb[ia] != 0) {
        continue;
      }
      const double dx = static_cast<double>(s_R[3 * ie + 0]) - s_atom_xyz[3 * ia + 0];
      const double dy = static_cast<double>(s_R[3 * ie + 1]) - s_atom_xyz[3 * ia + 1];
      const double dz = static_cast<double>(s_R[3 * ie + 2]) - s_atom_xyz[3 * ia + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const int le_idx = (atom_to_local_ecp != nullptr) ? atom_to_local_ecp[ia] : -1;
      if (le_idx >= 0) {
        const double r = sqrt(r2);
        v_ei_thr += eval_local_ecp_coulomb_plus_loc_dev(
            loc_ecp_atoms[le_idx], loc_ecp_groups, loc_ecp_higher, r, r2);
      } else {
        const double z_i = s_atom_z[ia];
        if (z_i != 0.0) {
          v_ei_thr -= z_i * ((r2 > 1.0e-24) ? rsqrt(r2) : 1.0e12);
        }
      }
    }

    for (int idx = tid; idx < ne * n_ph_atoms; idx += 256) {
      const int ph_i = idx / ne;
      const int ie = idx - ph_i * ne;
      const DevPHAtom& pa = ph_atoms[ph_i];
      const int ia = pa.atom_idx;
      const double dx = static_cast<double>(s_R[3 * ie + 0]) - s_atom_xyz[3 * ia + 0];
      const double dy = static_cast<double>(s_R[3 * ie + 1]) - s_atom_xyz[3 * ia + 1];
      const double dz = static_cast<double>(s_R[3 * ie + 2]) - s_atom_xyz[3 * ia + 2];
      const double r = sqrt(dx * dx + dy * dy + dz * dz);
      v_ei_thr += eval_ph_v_loc_dev(pa, ph_v_loc_padded, ph_pad_cols, ph_n_grid, ph_inv_dr, r);
    }

    for (int idx = tid; idx < ne * n_gen_erf_atoms; idx += 256) {
      const int ge_i = idx / ne;
      const int ie = idx - ge_i * ne;
      const DevGenErfAtom& ge = gen_erf_atoms[ge_i];
      const int ia = ge.atom_idx;
      const double dx = static_cast<double>(s_R[3 * ie + 0]) - s_atom_xyz[3 * ia + 0];
      const double dy = static_cast<double>(s_R[3 * ie + 1]) - s_atom_xyz[3 * ia + 1];
      const double dz = static_cast<double>(s_R[3 * ie + 2]) - s_atom_xyz[3 * ia + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = sqrt(r2);
      v_ei_thr += eval_gen_erf_obc_dev(ge, gen_erf_terms, r, r2);
    }

    const double w_ee = warp_sum_f64(v_ee_thr);
    const double w_ei = warp_sum_f64(v_ei_thr);
    if (lane == 0) {
      s_warp_ee[wid] = w_ee;
      s_warp_ei[wid] = w_ei;
    }
    __syncthreads();

    if (wid == 0) {
      double v_ee = (lane < 8) ? s_warp_ee[lane] : 0.0;
      double v_ei = (lane < 8) ? s_warp_ei[lane] : 0.0;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        v_ee += __shfl_down_sync(kFullWarpMask, v_ee, offset);
        v_ei += __shfl_down_sync(kFullWarpMask, v_ei, offset);
      }
      if (lane == 0) {
        if (vee_scale != 1.0) v_ee *= vee_scale;
        const double v_tot = v_ee + v_ei + v_ii_obc;
        if (v_tot_f64_out != nullptr) v_tot_f64_out[walker_id] = v_tot;
        if (v_tot_t_out != nullptr) v_tot_t_out[walker_id] = static_cast<T>(v_tot);
        if (v_ee_t_out != nullptr) v_ee_t_out[walker_id] = static_cast<T>(v_ee);
        if (v_ei_t_out != nullptr) v_ei_t_out[walker_id] = static_cast<T>(v_ei);
      }
    }
    if (walker_id + static_cast<std::size_t>(gridDim.x) < B) {
      __syncthreads();
    }
  }
}

template <typename G>
struct DevFDESmoothParams {
  int n_alpha;
  int nx, ny, nz;
  double ox, oy, oz;
  double inv_sx, inv_sy, inv_sz;
  G inv_tap_x, inv_tap_y, inv_tap_z;
  bool has_taper;
  const G* __restrict__ bspline_alpha;
  const G* __restrict__ bspline_beta;

  int n_near_B;
  G omega;
  const G* __restrict__ near_rq4;
  const G* __restrict__ near_zrc4;
  const G* __restrict__ near_mu4;
  int u_sr_knots;
  const G* __restrict__ u_sr_padded;

  int mx, my, mz;
  double m_ox, m_oy, m_oz;
  double m_inv_sx, m_inv_sy, m_inv_sz;
  const G* __restrict__ macro_v;

  double const_energy;
};

struct DevFDEPolParams {
  int n_pol;
  double thole_a;
  double cp_factor;
  double self_energy;
  const double* __restrict__ coords;
  const double* __restrict__ alpha;
  const double* __restrict__ mu_ind;
  const double* __restrict__ E_mean;
  const double* __restrict__ E_nuc;
};

template <typename G>
__device__ __forceinline__ G quintic_s5_dev(G s) {
  if constexpr (std::is_same_v<G, float>) {
    s = fminf(fmaxf(s, 0.0f), 1.0f);
    return (s * s * s) * fmaf(s, fmaf(s, 6.0f, -15.0f), 10.0f);
  } else {
    s = fmin(fmax(s, 0.0), 1.0);
    return (s * s * s) * fma(s, fma(s, 6.0, -15.0), 10.0);
  }
}

template <typename G>
__device__ __forceinline__ void load_vec4_fde_dev(
    const G* __restrict__ base, int idx, G& x, G& y, G& z, G& w) {
  if constexpr (std::is_same_v<G, float>) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(base) + idx);
    x = v.x;
    y = v.y;
    z = v.z;
    w = v.w;
  } else {
    const double2 v0 = __ldg(reinterpret_cast<const double2*>(base) + 2 * idx + 0);
    const double2 v1 = __ldg(reinterpret_cast<const double2*>(base) + 2 * idx + 1);
    x = v0.x;
    y = v0.y;
    z = v1.x;
    w = v1.y;
  }
}

template <typename T>
__device__ __forceinline__ void write_or_accum_fde_dev(
    std::size_t warp_id,
    double v_fde,
    bool accumulate,
    double* __restrict__ v_f64_inout,
    T* __restrict__ v_t_inout,
    T* __restrict__ v_ei_t_inout) {
  if (accumulate) {
    double tot_after = v_fde;
    if (v_f64_inout != nullptr) {
      tot_after = v_f64_inout[warp_id] + v_fde;
      v_f64_inout[warp_id] = tot_after;
    }
    if (v_t_inout != nullptr) {
      if (v_f64_inout != nullptr) {
        v_t_inout[warp_id] = static_cast<T>(tot_after);
      } else {
        v_t_inout[warp_id] = static_cast<T>(static_cast<double>(v_t_inout[warp_id]) + v_fde);
      }
    }
    if (v_ei_t_inout != nullptr) {
      v_ei_t_inout[warp_id] = static_cast<T>(static_cast<double>(v_ei_t_inout[warp_id]) + v_fde);
    }
  } else {
    if (v_f64_inout != nullptr) v_f64_inout[warp_id] = v_fde;
    if (v_t_inout != nullptr) v_t_inout[warp_id] = static_cast<T>(v_fde);
    if (v_ei_t_inout != nullptr) v_ei_t_inout[warp_id] = static_cast<T>(v_fde);
  }
}

template <typename T>
__global__ void fde_const_only_kernel(std::size_t B,
                                      double const_energy,
                                      bool accumulate,
                                      double* __restrict__ v_f64_inout,
                                      T* __restrict__ v_t_inout,
                                      T* __restrict__ v_ei_t_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  write_or_accum_fde_dev(b, const_energy, accumulate, v_f64_inout, v_t_inout, v_ei_t_inout);
}

template <typename T>
__global__ __launch_bounds__(256, 4) void fde_local_potential_kernel(
    std::size_t B,
    int ne,
    int n_alpha,
    const T* __restrict__ R_b_x_d,
    int nx,
    int ny,
    int nz,
    double ox,
    double oy,
    double oz,
    double sx,
    double sy,
    double sz,
    const double* __restrict__ v_emb_3d,
    const double* __restrict__ v_emb_beta_3d,
    int n_atoms_B,
    const double* __restrict__ r_atoms_B,
    const double* __restrict__ q_eff_B,
    double const_energy,
    bool accumulate,
    double* __restrict__ v_f64_inout,
    T* __restrict__ v_t_inout,
    T* __restrict__ v_ei_t_inout) {
  const std::size_t global_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t warp_id = global_tid >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (warp_id >= B) return;

  const T* Rw = R_b_x_d + warp_id * static_cast<std::size_t>(3 * ne);
  const std::size_t stride_y = static_cast<std::size_t>(nz);
  const std::size_t stride_x = static_cast<std::size_t>(ny) * stride_y;
  const double up_x = static_cast<double>(nx - 2);
  const double up_y = static_cast<double>(ny - 2);
  const double up_z = static_cast<double>(nz - 2);

  double v_lane = 0.0;
  for (int ie = lane; ie < ne; ie += 32) {
    const double rx = static_cast<double>(Rw[3 * ie + 0]);
    const double ry = static_cast<double>(Rw[3 * ie + 1]);
    const double rz = static_cast<double>(Rw[3 * ie + 2]);

    const double ix_f = (rx - ox) / sx;
    const double iy_f = (ry - oy) / sy;
    const double iz_f = (rz - oz) / sz;

    const bool in_box = (ix_f >= 1.0 && ix_f <= up_x) &&
                        (iy_f >= 1.0 && iy_f <= up_y) &&
                        (iz_f >= 1.0 && iz_f <= up_z);

    if (in_box) {
      int i0 = static_cast<int>(floor(ix_f));
      int j0 = static_cast<int>(floor(iy_f));
      int k0 = static_cast<int>(floor(iz_f));
      if (i0 < 0) i0 = 0;
      if (i0 > nx - 2) i0 = nx - 2;
      if (j0 < 0) j0 = 0;
      if (j0 > ny - 2) j0 = ny - 2;
      if (k0 < 0) k0 = 0;
      if (k0 > nz - 2) k0 = nz - 2;

      const double tx = ix_f - static_cast<double>(i0);
      const double ty = iy_f - static_cast<double>(j0);
      const double tz = iz_f - static_cast<double>(k0);

      const double* grid_ptr =
          (v_emb_beta_3d != nullptr && ie >= n_alpha) ? v_emb_beta_3d : v_emb_3d;
      const std::size_t off00 = static_cast<std::size_t>(i0) * stride_x +
                                static_cast<std::size_t>(j0) * stride_y +
                                static_cast<std::size_t>(k0);
      const std::size_t off01 = off00 + stride_y;
      const std::size_t off10 = off00 + stride_x;
      const std::size_t off11 = off10 + stride_y;

      const double c00 = (1.0 - tz) * __ldg(grid_ptr + off00) + tz * __ldg(grid_ptr + off00 + 1);
      const double c01 = (1.0 - tz) * __ldg(grid_ptr + off01) + tz * __ldg(grid_ptr + off01 + 1);
      const double c10 = (1.0 - tz) * __ldg(grid_ptr + off10) + tz * __ldg(grid_ptr + off10 + 1);
      const double c11 = (1.0 - tz) * __ldg(grid_ptr + off11) + tz * __ldg(grid_ptr + off11 + 1);

      const double y0 = (1.0 - ty) * c00 + ty * c01;
      const double y1 = (1.0 - ty) * c10 + ty * c11;
      v_lane += (1.0 - tx) * y0 + tx * y1;
    } else if (n_atoms_B > 0) {
      double v_far = 0.0;
      for (int ib = 0; ib < n_atoms_B; ++ib) {
        const double dx = rx - __ldg(r_atoms_B + 3 * ib + 0);
        const double dy = ry - __ldg(r_atoms_B + 3 * ib + 1);
        const double dz = rz - __ldg(r_atoms_B + 3 * ib + 2);
        const double dist = fmax(sqrt(dx * dx + dy * dy + dz * dz + 1e-16), 1e-6);
        v_far -= __ldg(q_eff_B + ib) / dist;
      }
      v_lane += v_far;
    }
  }

  const double v_elec = warp_sum_f64(v_lane);
  if (lane == 0) {
    write_or_accum_fde_dev(warp_id, v_elec + const_energy, accumulate,
                           v_f64_inout, v_t_inout, v_ei_t_inout);
  }
}

template <typename T>
__global__ __launch_bounds__(256, 4) void fde_smooth_bspline_kernel(
    std::size_t B,
    int ne,
    bool use_smem,
    const T* __restrict__ R_b_x_d,
    DevFDESmoothParams<T> p,
    bool accumulate,
    double* __restrict__ v_f64_inout,
    T* __restrict__ v_t_inout,
    T* __restrict__ v_ei_t_inout) {
  extern __shared__ char fde_smem_raw[];
  const std::size_t global_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t warp_id = global_tid >> 5;
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (warp_id >= B) return;

  const T* Rw = R_b_x_d + warp_id * static_cast<std::size_t>(3 * ne);
  const T* s_R = Rw;
  if (use_smem) {
    T* sm_w = reinterpret_cast<T*>(fde_smem_raw) + warp_in_block * (3 * ne);
    for (int k = lane; k < 3 * ne; k += 32) {
      sm_w[k] = Rw[k];
    }
    __syncwarp();
    s_R = sm_w;
  }

  constexpr T kInvSqrtPiG = static_cast<T>(0.564189583547756286948079451560772586);
  double v_lane = 0.0;

  // 1. All 32 warp lanes cooperatively evaluate (ne * n_near_B) near-atom pairs:
  const int total_pairs = ne * p.n_near_B;
  for (int idx = lane; idx < total_pairs; idx += 32) {
    const int ib = idx / ne;
    const int ie = idx % ne;

    T rbx, rby, rbz, q_b;
    T z_b, r_cut, inv_dr, row_off_a;
    load_vec4_fde_dev(p.near_rq4, ib, rbx, rby, rbz, q_b);
    load_vec4_fde_dev(p.near_zrc4, ib, z_b, r_cut, inv_dr, row_off_a);

    const T dx = s_R[3 * ie + 0] - rbx;
    const T dy = s_R[3 * ie + 1] - rby;
    const T dz = s_R[3 * ie + 2] - rbz;
    const T r2 = dx * dx + dy * dy + dz * dz;

    T dist, x, ec_val = T(1);
    if constexpr (std::is_same_v<T, float>) {
      dist = sqrtf(r2);
      x = p.omega * dist;
      if (x >= 0.05f) {
        ec_val = erfcf(x);
      }
    } else {
      dist = sqrt(r2);
      x = p.omega * dist;
      if (x >= 0.05) {
        ec_val = erfc(x);
      }
    }

    T v_pair = T(0);
    if (x >= T(0.05)) {
      v_pair = -(q_b + (z_b - q_b) * ec_val) / dist;
    } else {
      const T u = x * x;
      if (z_b != T(0)) {
        const T r_min = std::is_same_v<T, float> ? T(1e-12f) : T(1e-12);
        v_pair -= z_b / (dist > r_min ? dist : r_min);
      }
      if constexpr (std::is_same_v<T, float>) {
        float poly = fmaf(u, -1.0f / 42.0f, 1.0f / 10.0f);
        poly = fmaf(u, poly, -1.0f / 3.0f);
        poly = fmaf(u, poly, 1.0f);
        v_pair += (z_b - q_b) * (2.0f * p.omega * kInvSqrtPiG) * poly;
      } else {
        double poly = fma(u, -1.0 / 1320.0, 1.0 / 216.0);
        poly = fma(u, poly, -1.0 / 42.0);
        poly = fma(u, poly, 1.0 / 10.0);
        poly = fma(u, poly, -1.0 / 3.0);
        poly = fma(u, poly, 1.0);
        v_pair += (z_b - q_b) * (2.0 * p.omega * kInvSqrtPiG) * poly;
      }
    }

    int usr_base_off = static_cast<int>(row_off_a);
    if (p.near_mu4 != nullptr) {
      T mux, muy, muz, row_off_b;
      load_vec4_fde_dev(p.near_mu4, ib, mux, muy, muz, row_off_b);
      if (ie >= p.n_alpha && static_cast<int>(row_off_b) >= 0) {
        usr_base_off = static_cast<int>(row_off_b);
      }
      const T dot = dx * mux + dy * muy + dz * muz;
      if (dot != T(0)) {
        const T u = x * x;
        T gdip;
        if (u < T(0.36)) {
          if constexpr (std::is_same_v<T, float>) {
            float poly = fmaf(u, 1.0f / 10800.0f, -1.0f / 1560.0f);
            poly = fmaf(u, poly, 1.0f / 264.0f);
            poly = fmaf(u, poly, -1.0f / 54.0f);
            poly = fmaf(u, poly, 1.0f / 14.0f);
            poly = fmaf(u, poly, -1.0f / 5.0f);
            poly = fmaf(u, poly, 1.0f / 3.0f);
            gdip = (4.0f * p.omega * p.omega * p.omega * kInvSqrtPiG) * poly;
          } else {
            constexpr double c[11] = {
                1.0 / 3.0, -1.0 / 5.0, 1.0 / 14.0, -1.0 / 54.0, 1.0 / 264.0,
                -1.0 / 1560.0, 1.0 / 10800.0, -1.0 / 85680.0, 1.0 / 766080.0,
                -1.0 / 7620480.0, 1.0 / 83160000.0};
            double poly = c[10];
#pragma unroll
            for (int k = 9; k >= 0; --k) poly = fma(poly, u, c[k]);
            gdip = (4.0 * p.omega * p.omega * p.omega * kInvSqrtPiG) * poly;
          }
        } else {
          if constexpr (std::is_same_v<T, float>) {
            gdip = ((1.0f - ec_val) - 2.0f * kInvSqrtPiG * x * expf(-u)) / (dist * r2);
          } else {
            gdip = ((1.0 - ec_val) - 2.0 * kInvSqrtPiG * x * exp(-u)) / (dist * r2);
          }
        }
        v_pair -= dot * gdip;
      }
    }

    if (p.u_sr_padded != nullptr && usr_base_off >= 0 && dist < r_cut) {
      const T max_u = static_cast<T>(p.u_sr_knots - 1) -
                      (std::is_same_v<T, float> ? T(1e-5f) : T(1e-9));
      T u = dist * inv_dr;
      if (u < T(0)) u = T(0);
      if (u > max_u) u = max_u;
      const int ir = static_cast<int>(u);
      const T t = u - static_cast<T>(ir);
      const T* row = p.u_sr_padded + usr_base_off + ir;
      const T p0 = __ldg(row + 0);
      const T p1 = __ldg(row + 1);
      const T p2 = __ldg(row + 2);
      const T p3 = __ldg(row + 3);
      const T c1 = T(0.5) * (p2 - p0);
      const T c2 = p0 - T(2.5) * p1 + T(2.0) * p2 - T(0.5) * p3;
      const T c3 = T(0.5) * (p3 - p0) + T(1.5) * (p1 - p2);
      v_pair += ((c3 * t + c2) * t + c1) * t + p1;
    }

    v_lane += static_cast<double>(v_pair);
  }

  // 2. Outer O(1) far-environment macro-grid (trilinear):
  if (p.macro_v != nullptr) {
    const int m_sy = p.mz;
    const int m_sx = p.my * p.mz;
    const double hi_mx = static_cast<double>(p.mx - 1);
    const double hi_my = static_cast<double>(p.my - 1);
    const double hi_mz = static_cast<double>(p.mz - 1);
    for (int ie = lane; ie < ne; ie += 32) {
      double uxd = (static_cast<double>(s_R[3 * ie + 0]) - p.m_ox) * p.m_inv_sx;
      double uyd = (static_cast<double>(s_R[3 * ie + 1]) - p.m_oy) * p.m_inv_sy;
      double uzd = (static_cast<double>(s_R[3 * ie + 2]) - p.m_oz) * p.m_inv_sz;
      uxd = uxd < 0.0 ? 0.0 : (uxd > hi_mx ? hi_mx : uxd);
      uyd = uyd < 0.0 ? 0.0 : (uyd > hi_my ? hi_my : uyd);
      uzd = uzd < 0.0 ? 0.0 : (uzd > hi_mz ? hi_mz : uzd);
      int i0 = static_cast<int>(uxd);
      int j0 = static_cast<int>(uyd);
      int k0 = static_cast<int>(uzd);
      if (i0 > p.mx - 2) i0 = p.mx - 2;
      if (j0 > p.my - 2) j0 = p.my - 2;
      if (k0 > p.mz - 2) k0 = p.mz - 2;
      const T tx = static_cast<T>(uxd - static_cast<double>(i0));
      const T ty = static_cast<T>(uyd - static_cast<double>(j0));
      const T tz = static_cast<T>(uzd - static_cast<double>(k0));
      const int off = i0 * m_sx + j0 * m_sy + k0;
      const T v000 = __ldg(p.macro_v + off);
      const T v001 = __ldg(p.macro_v + off + 1);
      const T v010 = __ldg(p.macro_v + off + m_sy);
      const T v011 = __ldg(p.macro_v + off + m_sy + 1);
      const T v100 = __ldg(p.macro_v + off + m_sx);
      const T v101 = __ldg(p.macro_v + off + m_sx + 1);
      const T v110 = __ldg(p.macro_v + off + m_sx + m_sy);
      const T v111 = __ldg(p.macro_v + off + m_sx + m_sy + 1);
      const T c00 = v000 + tz * (v001 - v000);
      const T c01 = v010 + tz * (v011 - v010);
      const T c10 = v100 + tz * (v101 - v100);
      const T c11 = v110 + tz * (v111 - v110);
      const T y0 = c00 + ty * (c01 - c00);
      const T y1 = c10 + ty * (c11 - c10);
      v_lane += static_cast<double>(y0 + tx * (y1 - y0));
    }
  }

  // 3. C^2 quintic box taper * 64-tap Tricubic B-spline residual:
  if (p.bspline_alpha != nullptr) {
    const int sy = p.nz;
    const int sx = p.ny * p.nz;
    const double up_x = static_cast<double>(p.nx - 2);
    const double up_y = static_cast<double>(p.ny - 2);
    const double up_z = static_cast<double>(p.nz - 2);

    for (int ie = lane; ie < ne; ie += 32) {
      const double uxd = (static_cast<double>(s_R[3 * ie + 0]) - p.ox) * p.inv_sx;
      const double uyd = (static_cast<double>(s_R[3 * ie + 1]) - p.oy) * p.inv_sy;
      const double uzd = (static_cast<double>(s_R[3 * ie + 2]) - p.oz) * p.inv_sz;

      T w_box = T(0);
      if (p.has_taper) {
        const T dx_m = static_cast<T>((uxd - 1.0 < up_x - uxd) ? (uxd - 1.0) : (up_x - uxd));
        const T dy_m = static_cast<T>((uyd - 1.0 < up_y - uyd) ? (uyd - 1.0) : (up_y - uyd));
        const T dz_m = static_cast<T>((uzd - 1.0 < up_z - uzd) ? (uzd - 1.0) : (up_z - uzd));
        w_box = quintic_s5_dev(dx_m * p.inv_tap_x) *
                quintic_s5_dev(dy_m * p.inv_tap_y) *
                quintic_s5_dev(dz_m * p.inv_tap_z);
      } else if (uxd >= 1.0 && uxd <= up_x && uyd >= 1.0 && uyd <= up_y && uzd >= 1.0 &&
                 uzd <= up_z) {
        w_box = T(1);
      }

      if (w_box > T(0)) {
        int ix = static_cast<int>(floor(uxd));
        int iy = static_cast<int>(floor(uyd));
        int iz = static_cast<int>(floor(uzd));
        if (ix < 1) ix = 1;
        if (ix > p.nx - 3) ix = p.nx - 3;
        if (iy < 1) iy = 1;
        if (iy > p.ny - 3) iy = p.ny - 3;
        if (iz < 1) iz = 1;
        if (iz > p.nz - 3) iz = p.nz - 3;

        auto bw = [](T t, T w[4]) {
          if (t < T(0)) t = T(0);
          if (t > T(1)) t = T(1);
          const T om = T(1) - t;
          constexpr T kSixth = static_cast<T>(1.0 / 6.0);
          if constexpr (std::is_same_v<T, float>) {
            w[0] = (om * om * om) * kSixth;
            w[1] = fmaf(t * t, fmaf(3.0f, t, -6.0f), 4.0f) * kSixth;
            w[2] = fmaf(t, fmaf(t, fmaf(-3.0f, t, 3.0f), 3.0f), 1.0f) * kSixth;
            w[3] = (t * t * t) * kSixth;
          } else {
            const T t2 = t * t;
            const T t3 = t2 * t;
            w[0] = (om * om * om) * kSixth;
            w[1] = (T(3) * t3 - T(6) * t2 + T(4)) * kSixth;
            w[2] = (T(-3) * t3 + T(3) * t2 + T(3) * t + T(1)) * kSixth;
            w[3] = t3 * kSixth;
          }
        };

        T bx[4], by[4], bz[4];
        bw(static_cast<T>(uxd - static_cast<double>(ix)), bx);
        bw(static_cast<T>(uyd - static_cast<double>(iy)), by);
        bw(static_cast<T>(uzd - static_cast<double>(iz)), bz);

        const T* coeffs =
            (p.bspline_beta != nullptr && ie >= p.n_alpha) ? p.bspline_beta : p.bspline_alpha;

        T dv = T(0);
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          T acc_y = T(0);
          const int base_x = (ix - 1 + a) * sx;
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const T* ptr = coeffs + base_x + (iy - 1 + b) * sy + (iz - 1);
            if constexpr (std::is_same_v<T, float>) {
              const float acc_z =
                  fmaf(bz[3], __ldg(ptr + 3),
                       fmaf(bz[2], __ldg(ptr + 2),
                            fmaf(bz[1], __ldg(ptr + 1), bz[0] * __ldg(ptr + 0))));
              acc_y = fmaf(by[b], acc_z, acc_y);
            } else {
              const T acc_z = bz[0] * __ldg(ptr + 0) + bz[1] * __ldg(ptr + 1) +
                              bz[2] * __ldg(ptr + 2) + bz[3] * __ldg(ptr + 3);
              acc_y += by[b] * acc_z;
            }
          }
          if constexpr (std::is_same_v<T, float>) {
            dv = fmaf(bx[a], acc_y, dv);
          } else {
            dv += bx[a] * acc_y;
          }
        }
        v_lane += static_cast<double>(w_box * dv);
      }
    }
  }

  const double v_elec = warp_sum_f64(v_lane);
  if (lane == 0) {
    write_or_accum_fde_dev(warp_id, v_elec + p.const_energy, accumulate,
                           v_f64_inout, v_t_inout, v_ei_t_inout);
  }
}

__device__ __forceinline__ double damped_field_scale_f64_dev(double r2, double a_damp) {
  if (a_damp <= 0.0) {
    const double r = fmax(sqrt(r2), 1e-4);
    return 1.0 / (r * r * r);
  }
  const double r = sqrt(r2);
  const double u = a_damp * r;
  if (u < 0.5) {
    constexpr double c[13] = {
        1.0 / 6.0, -1.0 / 8.0, 1.0 / 20.0, -1.0 / 72.0, 1.0 / 336.0,
        -1.0 / 1920.0, 1.0 / 12960.0, -1.0 / 100800.0, 1.0 / 887040.0,
        -1.0 / 8709120.0, 1.0 / 94348800.0, -1.0 / 1117670400.0, 1.0 / 14370048000.0};
    double poly = c[12];
#pragma unroll
    for (int k = 11; k >= 0; --k) poly = fma(poly, u, c[k]);
    return (a_damp * a_damp * a_damp) * poly;
  }
  const double fd = 1.0 - exp(-u) * (1.0 + u + 0.5 * u * u);
  return fd / (r * r2);
}

template <typename T>
__global__ __launch_bounds__(256, 4) void fde_polarizable_potential_kernel(
    std::size_t B,
    int ne,
    bool use_smem,
    const T* __restrict__ R_b_x_d,
    DevFDEPolParams p,
    bool accumulate,
    double* __restrict__ v_f64_inout,
    T* __restrict__ v_t_inout,
    T* __restrict__ v_ei_t_inout) {
  extern __shared__ char fde_smem_raw[];
  const std::size_t global_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t warp_id = global_tid >> 5;
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (warp_id >= B) return;

  const T* Rw = R_b_x_d + warp_id * static_cast<std::size_t>(3 * ne);
  const T* s_R = Rw;
  if (use_smem) {
    T* sm_w = reinterpret_cast<T*>(fde_smem_raw) + warp_in_block * (3 * ne);
    for (int k = lane; k < 3 * ne; k += 32) sm_w[k] = Rw[k];
    __syncwarp();
    s_R = sm_w;
  }

  double v_lane = 0.0;
  for (int b = lane; b < p.n_pol; b += 32) {
    const double rbx = __ldg(p.coords + 3 * b + 0);
    const double rby = __ldg(p.coords + 3 * b + 1);
    const double rbz = __ldg(p.coords + 3 * b + 2);
    double ex = (p.E_nuc != nullptr) ? __ldg(p.E_nuc + 3 * b + 0) : 0.0;
    double ey = (p.E_nuc != nullptr) ? __ldg(p.E_nuc + 3 * b + 1) : 0.0;
    double ez = (p.E_nuc != nullptr) ? __ldg(p.E_nuc + 3 * b + 2) : 0.0;

    for (int ie = 0; ie < ne; ++ie) {
      const double dx = rbx - static_cast<double>(s_R[3 * ie + 0]);
      const double dy = rby - static_cast<double>(s_R[3 * ie + 1]);
      const double dz = rbz - static_cast<double>(s_R[3 * ie + 2]);
      const double sc = damped_field_scale_f64_dev(dx * dx + dy * dy + dz * dz, p.thole_a);
      ex -= dx * sc;
      ey -= dy * sc;
      ez -= dz * sc;
    }

    const double mux = __ldg(p.mu_ind + 3 * b + 0);
    const double muy = __ldg(p.mu_ind + 3 * b + 1);
    const double muz = __ldg(p.mu_ind + 3 * b + 2);
    v_lane -= (mux * ex + muy * ey + muz * ez);

    if (p.cp_factor != 0.0) {
      const double emx = (p.E_mean != nullptr) ? __ldg(p.E_mean + 3 * b + 0) : 0.0;
      const double emy = (p.E_mean != nullptr) ? __ldg(p.E_mean + 3 * b + 1) : 0.0;
      const double emz = (p.E_mean != nullptr) ? __ldg(p.E_mean + 3 * b + 2) : 0.0;
      const double dex = ex - emx;
      const double dey = ey - emy;
      const double dez = ez - emz;
      v_lane -= 0.5 * p.cp_factor * __ldg(p.alpha + b) * (dex * dex + dey * dey + dez * dez);
    }
  }

  const double v_pol = warp_sum_f64(v_lane) + p.self_energy;
  if (lane == 0) {
    write_or_accum_fde_dev(warp_id, v_pol, accumulate, v_f64_inout, v_t_inout, v_ei_t_inout);
  }
}

template <typename T>
__global__ void pbc_ewald_local_potentials_kernel(std::size_t B,
                                                  int ne,
                                                  int na,
                                                  const T* R_b_x_d,
                                                  const double* atom_coords_3a,
                                                  const double* atom_charges,
                                                  const double* A_lll_9,
                                                  const double* inv_A_lll_9,
                                                  double gamma,
                                                  double v_ii,
                                                  double v_ei_const,
                                                  double v_ee_const,
                                                  int n_ew_shifts,
                                                  const double* ew_shifts_3s,
                                                  int num_g,
                                                  const double* g_vecs_3g,
                                                  const double* g_weights,
                                                  const double* s_ion_re,
                                                  const double* s_ion_im,
                                                  const DevEwaldAtomHook* atom_hooks,
                                                  const double* hook_shifts_3s,
                                                  const DevLocalECPAtom* loc_ecp_atoms,
                                                  const DevExpGroup* loc_ecp_groups,
                                                  const DevHigherPower* loc_ecp_higher,
                                                  const DevPHAtom* ph_atoms,
                                                  const double* ph_v_loc_padded,
                                                  int ph_pad_cols,
                                                  int ph_n_grid,
                                                  double ph_inv_dr,
                                                  const DevGenErfAtom* gen_erf_atoms,
                                                  const DevGenErfTerm* gen_erf_terms,
                                                  double vee_scale,
                                                  double vee_soft_eps2,
                                                  double* v_tot_f64_out,
                                                  T* v_tot_t_out,
                                                  T* v_ee_t_out,
                                                  T* v_ei_t_out) {
  // 1 warp (32 lanes) per walker `warp_id`
  const std::size_t global_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t warp_id = global_tid >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (warp_id >= B) return;

  double A_lll[9], inv_A_lll[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    A_lll[k] = A_lll_9[k];
    inv_A_lll[k] = inv_A_lll_9[k];
  }

  const T* Rw = R_b_x_d + warp_id * static_cast<std::size_t>(3 * ne);

  // 1. Reciprocal-space structure factor sum across `m in [0, num_g)`
  double v_ee_rec_lane = 0.0;
  double v_ei_rec_lane = 0.0;
  for (int m = lane; m < num_g; m += 32) {
    const double gx = g_vecs_3g[3 * m + 0];
    const double gy = g_vecs_3g[3 * m + 1];
    const double gz = g_vecs_3g[3 * m + 2];
    double se_re = 0.0;
    double se_im = 0.0;
    for (int ie = 0; ie < ne; ++ie) {
      const double rx = static_cast<double>(Rw[3 * ie + 0]);
      const double ry = static_cast<double>(Rw[3 * ie + 1]);
      const double rz = static_cast<double>(Rw[3 * ie + 2]);
      double s = 0.0, c = 0.0;
      sincos(gx * rx + gy * ry + gz * rz, &s, &c);
      se_re += c;
      se_im += s;
    }
    const double w = g_weights[m];
    v_ee_rec_lane += w * (se_re * se_re + se_im * se_im);
    v_ei_rec_lane -= 2.0 * w * (s_ion_re[m] * se_re + s_ion_im[m] * se_im);
  }

  // 2. Real-space e-e upper triangle `0 <= i < j < ne`
  double v_ee_real_lane = 0.0;
  const int total_ee = (ne * (ne - 1)) / 2;
  for (int pair_idx = lane; pair_idx < total_ee; pair_idx += 32) {
    const int i = ne - 2 -
                  static_cast<int>(floor(sqrt(static_cast<double>(-8 * pair_idx + 4 * ne * (ne - 1) - 7)) * 0.5 - 0.5));
    const int j = pair_idx + i + 1 - (ne * (ne - 1)) / 2 + ((ne - i) * ((ne - i) - 1)) / 2;
    const double d_raw[3] = {
        static_cast<double>(Rw[3 * i + 0]) - static_cast<double>(Rw[3 * j + 0]),
        static_cast<double>(Rw[3 * i + 1]) - static_cast<double>(Rw[3 * j + 1]),
        static_cast<double>(Rw[3 * i + 2]) - static_cast<double>(Rw[3 * j + 2]),
    };
    double dw[3];
    reduce_to_centered_cell_dev(d_raw, A_lll, inv_A_lll, dw);
    for (int s = 0; s < n_ew_shifts; ++s) {
      const double dx = dw[0] + ew_shifts_3s[3 * s + 0];
      const double dy = dw[1] + ew_shifts_3s[3 * s + 1];
      const double dz = dw[2] + ew_shifts_3s[3 * s + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = (vee_soft_eps2 > 0.0) ? fmax(1e-12, sqrt(r2 + vee_soft_eps2)) : fmax(1e-12, sqrt(r2));
      v_ee_real_lane += erfc(gamma * r) / r;
    }
  }

  // 3. Real-space e-I + disjoint 3-set core local hooks (`LocalECP`, `PH`, `GenErf`)
  double v_ei_real_lane = 0.0;
  const int total_ea = ne * na;
  for (int ea = lane; ea < total_ea; ea += 32) {
    const int ia = ea / ne;
    const int ie = ea % ne;
    const double z_i = atom_charges[ia];
    const double d_raw[3] = {
        static_cast<double>(Rw[3 * ie + 0]) - atom_coords_3a[3 * ia + 0],
        static_cast<double>(Rw[3 * ie + 1]) - atom_coords_3a[3 * ia + 1],
        static_cast<double>(Rw[3 * ie + 2]) - atom_coords_3a[3 * ia + 2],
    };
    double dw[3];
    reduce_to_centered_cell_dev(d_raw, A_lll, inv_A_lll, dw);

    const DevEwaldAtomHook hk = atom_hooks[ia];
    if (hk.hook_kind == static_cast<int>(DevHookKind::kNone)) {
      if (z_i == 0.0) continue;
      double pair_acc = 0.0;
      for (int s = 0; s < n_ew_shifts; ++s) {
        const double dx = dw[0] + ew_shifts_3s[3 * s + 0];
        const double dy = dw[1] + ew_shifts_3s[3 * s + 1];
        const double dz = dw[2] + ew_shifts_3s[3 * s + 2];
        const double r = fmax(1e-12, sqrt(dx * dx + dy * dy + dz * dz));
        pair_acc += erfc(gamma * r) / r;
      }
      v_ei_real_lane -= z_i * pair_acc;
    } else {
      // (a) Common shifts (`S_ew cap S_loc`) — cancellation-free!
      for (int s = 0; s < hk.common_count; ++s) {
        const double* sh = hook_shifts_3s + 3 * (hk.common_offset + s);
        const double dx = dw[0] + sh[0];
        const double dy = dw[1] + sh[1];
        const double dz = dw[2] + sh[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = sqrt(r2);
        if (hk.hook_kind == static_cast<int>(DevHookKind::kLocalEcp)) {
          const DevLocalECPAtom& ae = loc_ecp_atoms[hk.local_entry_idx];
          v_ei_real_lane += eval_local_ecp_coulomb_plus_loc_dev(ae, loc_ecp_groups, loc_ecp_higher, r, r2) +
                            ae.z_eff * erf_over_r_exact_dev(r, r2, gamma);
        } else if (hk.hook_kind == static_cast<int>(DevHookKind::kPh)) {
          const DevPHAtom& pa = ph_atoms[hk.local_entry_idx];
          v_ei_real_lane += eval_ph_v_loc_dev(pa, ph_v_loc_padded, ph_pad_cols, ph_n_grid, ph_inv_dr, r) +
                            pa.z_val * erf_over_r_exact_dev(r, r2, gamma);
        } else {
          const DevGenErfAtom& ge = gen_erf_atoms[hk.local_entry_idx];
          v_ei_real_lane += ge.z_eff * (erf_over_r_exact_dev(r, r2, gamma) -
                                        erf_over_r_exact_dev(r, r2, ge.erf_alpha)) +
                            eval_gen_erf_sr_dev(ge, gen_erf_terms, r, r2);
        }
      }
      // (b) Ewald-only shifts (`S_ew \ S_loc`)
      for (int s = 0; s < hk.ew_only_count; ++s) {
        const double* sh = hook_shifts_3s + 3 * (hk.ew_only_offset + s);
        const double dx = dw[0] + sh[0];
        const double dy = dw[1] + sh[1];
        const double dz = dw[2] + sh[2];
        const double r = fmax(1e-12, sqrt(dx * dx + dy * dy + dz * dz));
        v_ei_real_lane -= z_i * (erfc(gamma * r) / r);
      }
      // (c) Local-only shifts (`S_loc \ S_ew`)
      for (int s = 0; s < hk.loc_only_count; ++s) {
        const double* sh = hook_shifts_3s + 3 * (hk.loc_only_offset + s);
        const double dx = dw[0] + sh[0];
        const double dy = dw[1] + sh[1];
        const double dz = dw[2] + sh[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = sqrt(r2);
        if (hk.hook_kind == static_cast<int>(DevHookKind::kLocalEcp)) {
          const DevLocalECPAtom& ae = loc_ecp_atoms[hk.local_entry_idx];
          v_ei_real_lane += eval_local_ecp_u_loc_dev(ae, loc_ecp_groups, loc_ecp_higher, r, r2);
        } else if (hk.hook_kind == static_cast<int>(DevHookKind::kPh)) {
          const DevPHAtom& pa = ph_atoms[hk.local_entry_idx];
          v_ei_real_lane += eval_ph_v_loc_dev(pa, ph_v_loc_padded, ph_pad_cols, ph_n_grid, ph_inv_dr, r) +
                            pa.z_val / fmax(r, 1e-12);
        } else {
          const DevGenErfAtom& ge = gen_erf_atoms[hk.local_entry_idx];
          const double r_safe = fmax(r, 1e-12);
          v_ei_real_lane += ge.z_eff * (erfc(ge.erf_alpha * r_safe) / r_safe) +
                            eval_gen_erf_sr_dev(ge, gen_erf_terms, r, r2);
        }
      }
    }
  }

  const double v_ee_raw = v_ee_const + warp_sum_f64(v_ee_rec_lane + v_ee_real_lane);
  const double v_ee = (vee_scale == 1.0) ? v_ee_raw : (vee_scale * v_ee_raw);
  const double v_ei = v_ei_const + warp_sum_f64(v_ei_rec_lane + v_ei_real_lane);
  if (lane == 0) {
    const double v_tot = v_ii + v_ei + v_ee;
    if (v_tot_f64_out != nullptr) v_tot_f64_out[warp_id] = v_tot;
    if (v_tot_t_out != nullptr) v_tot_t_out[warp_id] = static_cast<T>(v_tot);
    if (v_ee_t_out != nullptr) v_ee_t_out[warp_id] = static_cast<T>(v_ee);
    if (v_ei_t_out != nullptr) v_ei_t_out[warp_id] = static_cast<T>(v_ei);
  }
}

// =============================================================================
// 2. PH, GenECP & ZORA Cholesky Metric `L_i` + Drift `b_i` + Kinetic Kernels
// =============================================================================

__device__ __forceinline__ void eval_zora_electron_k_gk_w_dev(int na,
                                                              const double re[3],
                                                              const double* atom_coords_3a,
                                                              const double* atom_charges,
                                                              int pot_kind,
                                                              int so_screening,
                                                              double c_light,
                                                              double mapa_p,
                                                              const double* yukawa_amps_3a,
                                                              const double* yukawa_alphas_3a,
                                                              double& k_out,
                                                              double gk_out[3],
                                                              double w_so_out[3]) {
  constexpr double kTfLen = 0.88534;
  constexpr double kMolA[3] = {0.35, 0.55, 0.10};
  constexpr double kMolB[3] = {0.3, 1.2, 6.0};

  double u_max = 0.0;
  if (pot_kind == 2 && na > 1 && mapa_p > 1.0) {
    for (int a = 0; a < na; ++a) {
      const double dx = re[0] - atom_coords_3a[3 * a + 0];
      const double dy = re[1] - atom_coords_3a[3 * a + 1];
      const double dz = re[2] - atom_coords_3a[3 * a + 2];
      const double r = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-30);
      const double z = atom_charges[a];
      double phi = 0.0;
      for (int k = 0; k < 3; ++k) {
        phi += yukawa_amps_3a[3 * a + k] * exp(-yukawa_alphas_3a[3 * a + k] * r);
      }
      const double u_a = fmax(z * phi / r, 0.0);
      if (u_a > u_max) u_max = u_a;
    }
  }

  double mapa_denom = 1.0;
  if (pot_kind == 2 && na > 1 && mapa_p > 1.0 && u_max > 0.0) {
    double s_pow = 0.0;
    for (int a = 0; a < na; ++a) {
      const double dx = re[0] - atom_coords_3a[3 * a + 0];
      const double dy = re[1] - atom_coords_3a[3 * a + 1];
      const double dz = re[2] - atom_coords_3a[3 * a + 2];
      const double r = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-30);
      const double z = atom_charges[a];
      double phi = 0.0;
      for (int k = 0; k < 3; ++k) {
        phi += yukawa_amps_3a[3 * a + k] * exp(-yukawa_alphas_3a[3 * a + k] * r);
      }
      const double sc = fmax(z * phi / r, 0.0) / u_max;
      s_pow += pow(sc, mapa_p);
    }
    mapa_denom = pow(s_pow, 1.0 - 1.0 / mapa_p);
  }

  double v_sum = 0.0;
  double gv[3] = {0.0, 0.0, 0.0};
  double gw[3] = {0.0, 0.0, 0.0};

  for (int a = 0; a < na; ++a) {
    const double dx = re[0] - atom_coords_3a[3 * a + 0];
    const double dy = re[1] - atom_coords_3a[3 * a + 1];
    const double dz = re[2] - atom_coords_3a[3 * a + 2];
    const double r = fmax(sqrt(dx * dx + dy * dy + dz * dz), 1e-30);
    const double z = atom_charges[a];
    double v_a = 0.0;
    double dv_a = 0.0;

    if (pot_kind == 0) {
      v_a = -z / r;
      dv_a = z / (r * r);
    } else if (pot_kind == 1) {
      const double z_safe = fmax(z, 1.0);
      const double b_len = kTfLen * pow(z_safe, -1.0 / 3.0);
      double phi = 0.0, dphi = 0.0;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const double al = kMolB[k] / b_len;
        const double e = exp(-al * r);
        phi += kMolA[k] * e;
        dphi -= kMolA[k] * al * e;
      }
      v_a = -z * phi / r;
      dv_a = z * phi / (r * r) - z * dphi / r;
    } else {
      double phi = 0.0, dphi = 0.0;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const double am = yukawa_amps_3a[3 * a + k];
        const double al = yukawa_alphas_3a[3 * a + k];
        const double e = exp(-al * r);
        phi += am * e;
        dphi -= am * al * e;
      }
      v_a = -z * phi / r;
      dv_a = z * phi / (r * r) - z * dphi / r;
      if (pot_kind == 2 && na > 1 && mapa_p > 1.0) {
        if (u_max > 0.0 && mapa_denom > 0.0) {
          const double sc = fmax(-v_a, 0.0) / u_max;
          const double w_eul = pow(sc, mapa_p - 1.0) / mapa_denom;
          v_a *= w_eul;
          dv_a *= w_eul;
        } else {
          v_a = 0.0;
          dv_a = 0.0;
        }
      }
    }

    v_sum += v_a;
    const double fac = dv_a / r;
    gv[0] += fac * dx;
    gv[1] += fac * dy;
    gv[2] += fac * dz;

    double lam = 1.0;
    if (so_screening == 1 && z > 2.0) {
      const double qp = fmin(2.34, 0.8 * z);
      const double r0 = 0.20 / fmax(z, 1.0);
      const double u = r / r0;
      lam = 1.0 - (qp / z) * (1.0 - exp(-u * u));
    }
    const double fac_w = lam * fac;
    gw[0] += fac_w * dx;
    gw[1] += fac_w * dy;
    gw[2] += fac_w * dz;
  }

  const double c2 = c_light * c_light;
  const double k_i = c2 / (2.0 * c2 - v_sum);
  const double k2_c2 = (k_i * k_i) / c2;
  k_out = k_i;
  gk_out[0] = k2_c2 * gv[0];
  gk_out[1] = k2_c2 * gv[1];
  gk_out[2] = k2_c2 * gv[2];
  w_so_out[0] = k2_c2 * gw[0];
  w_so_out[1] = k2_c2 * gw[1];
  w_so_out[2] = k2_c2 * gw[2];
}

template <typename T>
__global__ void compute_zora_fields_kernel(std::size_t B,
                                           int ne,
                                           int na,
                                           const T* R_b_x_d,
                                           const double* atom_coords_3a,
                                           const double* atom_charges,
                                           int pot_kind,
                                           int so_screening,
                                           double c_light,
                                           double mapa_p,
                                           const double* yukawa_amps_3a,
                                           const double* yukawa_alphas_3a,
                                           T* chol_LT_out,
                                           T* drift_b_out,
                                           double* u_vec_f64_out,
                                           double* k_ne_f64_out,
                                           double* gk_3ne_f64_out,
                                           double* w_so_3ne_f64_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * static_cast<std::size_t>(ne);
  if (idx >= total) return;

  const T* re_t = R_b_x_d + idx * 3;
  const double re[3] = {static_cast<double>(re_t[0]),
                        static_cast<double>(re_t[1]),
                        static_cast<double>(re_t[2])};
  double k_i = 0.5;
  double gk[3]{0.0, 0.0, 0.0};
  double w_so[3]{0.0, 0.0, 0.0};
  eval_zora_electron_k_gk_w_dev(na, re, atom_coords_3a, atom_charges, pot_kind, so_screening,
                                c_light, mapa_p, yukawa_amps_3a, yukawa_alphas_3a, k_i, gk, w_so);

  const double sq = sqrt(fmax(k_i, 1e-300));
  if (chol_LT_out != nullptr) {
    T* L = chol_LT_out + idx * 9;
    L[0] = static_cast<T>(sq); L[1] = T(0);               L[2] = T(0);
    L[3] = T(0);               L[4] = static_cast<T>(sq); L[5] = T(0);
    L[6] = T(0);               L[7] = T(0);               L[8] = static_cast<T>(sq);
  }
  if (drift_b_out != nullptr) {
    drift_b_out[idx * 3 + 0] = static_cast<T>(-gk[0]);
    drift_b_out[idx * 3 + 1] = static_cast<T>(-gk[1]);
    drift_b_out[idx * 3 + 2] = static_cast<T>(-gk[2]);
  }
  if (u_vec_f64_out != nullptr) {
    u_vec_f64_out[idx * 3 + 0] = -gk[0] / sq;
    u_vec_f64_out[idx * 3 + 1] = -gk[1] / sq;
    u_vec_f64_out[idx * 3 + 2] = -gk[2] / sq;
  }
  if (k_ne_f64_out != nullptr) k_ne_f64_out[idx] = k_i;
  if (gk_3ne_f64_out != nullptr) {
    gk_3ne_f64_out[idx * 3 + 0] = gk[0];
    gk_3ne_f64_out[idx * 3 + 1] = gk[1];
    gk_3ne_f64_out[idx * 3 + 2] = gk[2];
  }
  if (w_so_3ne_f64_out != nullptr) {
    w_so_3ne_f64_out[idx * 3 + 0] = w_so[0];
    w_so_3ne_f64_out[idx * 3 + 1] = w_so[1];
    w_so_3ne_f64_out[idx * 3 + 2] = w_so[2];
  }
}

template <typename T>
__global__ void compute_scaled_zora_d_ibp_kernel(std::size_t B,
                                                 int ne,
                                                 double c_light,
                                                 const double* k_ne_f64,
                                                 const T* grad_re_b_x_d,
                                                 const T* grad_im_b_x_d,
                                                 T* d_ibp_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double inv_c2 = 1.0 / (c_light * c_light);
  double acc = 0.0;
  for (int i = 0; i < ne; ++i) {
    const std::size_t ei = b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(i);
    const double ki = k_ne_f64[ei];
    const double wi = (ki * ki) * inv_c2;
    double g2 = 0.0;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const double gr = static_cast<double>(grad_re_b_x_d[3 * ei + d]);
      const double gi = (grad_im_b_x_d != nullptr) ? static_cast<double>(grad_im_b_x_d[3 * ei + d]) : 0.0;
      g2 += gr * gr + gi * gi;
    }
    acc += wi * g2;
  }
  d_ibp_out[b] = static_cast<T>(acc);
}

template <typename T>
__global__ void build_scaled_zora_d_chol_u_kernel(std::size_t total_elecs,
                                                  double c_light,
                                                  const double* k_ne_f64,
                                                  const double* gk_3ne_f64,
                                                  T* chol_D_out,
                                                  double* u_D_f64_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elecs) return;
  const double ld = fmax(k_ne_f64[idx] / c_light, 1e-300);
  T* L = chol_D_out + idx * 9;
  L[0] = static_cast<T>(ld); L[1] = T(0);               L[2] = T(0);
  L[3] = T(0);               L[4] = static_cast<T>(ld); L[5] = T(0);
  L[6] = T(0);               L[7] = T(0);               L[8] = static_cast<T>(ld);
  u_D_f64_out[idx * 3 + 0] = -(2.0 / c_light) * gk_3ne_f64[idx * 3 + 0];
  u_D_f64_out[idx * 3 + 1] = -(2.0 / c_light) * gk_3ne_f64[idx * 3 + 1];
  u_D_f64_out[idx * 3 + 2] = -(2.0 / c_light) * gk_3ne_f64[idx * 3 + 2];
}

__device__ __forceinline__ void horner_val_and_deriv_dev(double s,
                                                         const double* coeffs,
                                                         int count,
                                                         double& val_out,
                                                         double& deriv_out) {
  if (count <= 0) {
    val_out = 0.0;
    deriv_out = 0.0;
    return;
  }
  const int deg = count - 1;
  double v = coeffs[deg];
  double d = 0.0;
  for (int k = deg; k > 0; --k) {
    d = fma(d, s, v);
    v = fma(v, s, coeffs[k - 1]);
  }
  val_out = v;
  deriv_out = d;
}

template <typename T>
__global__ void compute_metric_chol_and_u_kernel(std::size_t B,
                                                 int ne,
                                                 const T* R_b_x_d,
                                                 const double* atom_coords_3a,
                                                 bool pbc_enabled,
                                                 const double* A_lll_9,
                                                 const double* inv_A_lll_9,
                                                 int n_gen_mass_atoms,
                                                 const DevGenMassAtom* gen_mass_atoms,
                                                 const DevGenSharedExp* gen_groups,
                                                 const double* gen_poly_coeffs,
                                                 int n_gen_shifts,
                                                 const double* gen_shifts_3s,
                                                 int n_ph_atoms,
                                                 const DevPHAtom* ph_atoms,
                                                 const double* ph_v_l2_padded,
                                                 int ph_pad_cols,
                                                 int ph_n_grid,
                                                 double ph_inv_dr,
                                                 int n_ph_shifts,
                                                 const double* ph_shifts_3s,
                                                 T* chol_LT_out,
                                                 T* drift_b_out,
                                                 double* u_vec_f64_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * static_cast<std::size_t>(ne);
  if (idx >= total) return;

  const std::size_t b = idx / static_cast<std::size_t>(ne);
  const int ie = static_cast<int>(idx % static_cast<std::size_t>(ne));
  const T* re_t = R_b_x_d + (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(ie)) * 3;
  const double rx = static_cast<double>(re_t[0]);
  const double ry = static_cast<double>(re_t[1]);
  const double rz = static_cast<double>(re_t[2]);

  double M[9] = {0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
  double b_vec[3] = {0.0, 0.0, 0.0};

  double A_lll[9], inv_A_lll[9];
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      A_lll[k] = A_lll_9[k];
      inv_A_lll[k] = inv_A_lll_9[k];
    }
  }

  // 1. GenECP analytic polynomial-Gaussian mass perturbation
  for (int gm_i = 0; gm_i < n_gen_mass_atoms; ++gm_i) {
    const DevGenMassAtom& entry = gen_mass_atoms[gm_i];
    const int ia = entry.atom_idx;
    const double rc2 = entry.r_cut_mass * entry.r_cut_mass;
    double d0[3] = {
        rx - atom_coords_3a[3 * ia + 0],
        ry - atom_coords_3a[3 * ia + 1],
        rz - atom_coords_3a[3 * ia + 2],
    };
    if (pbc_enabled) {
      reduce_to_centered_cell_dev(d0, A_lll, inv_A_lll, d0);
    }
    for (int sh_i = 0; sh_i < n_gen_shifts; ++sh_i) {
      const double dx = d0[0] + gen_shifts_3s[3 * sh_i + 0];
      const double dy = d0[1] + gen_shifts_3s[3 * sh_i + 1];
      const double dz = d0[2] + gen_shifts_3s[3 * sh_i + 2];
      const double s = dx * dx + dy * dy + dz * dz;
      if (entry.r_cut_mass > 0.0 && s >= rc2) continue;

      double a_tot = 0.0;
      double g_tot = 0.0;
      double beta_tot = 0.0;
      for (int g_k = 0; g_k < entry.group_count; ++g_k) {
        const DevGenSharedExp& eg = gen_groups[entry.group_offset + g_k];
        const double e = exp(-eg.alpha * s);
        if (eg.a_count > 0) {
          double pa = 0.0, pap = 0.0;
          horner_val_and_deriv_dev(s, gen_poly_coeffs + eg.a_offset, eg.a_count, pa, pap);
          a_tot += pa * e;
          beta_tot -= 2.0 * (pap - eg.alpha * pa) * e;
        }
        if (eg.g_count > 0) {
          double pg = 0.0, pgp = 0.0;
          horner_val_and_deriv_dev(s, gen_poly_coeffs + eg.g_offset, eg.g_count, pg, pgp);
          const double g_e = pg * e;
          const double g_deriv = (pgp - eg.alpha * pg) * e;
          g_tot += g_e;
          beta_tot -= (4.0 * g_e + 2.0 * s * g_deriv);
        }
      }

      M[0] += a_tot + g_tot * dx * dx;
      M[1] += g_tot * dx * dy;
      M[2] += g_tot * dx * dz;
      M[3] += g_tot * dy * dx;
      M[4] += a_tot + g_tot * dy * dy;
      M[5] += g_tot * dy * dz;
      M[6] += g_tot * dz * dx;
      M[7] += g_tot * dz * dy;
      M[8] += a_tot + g_tot * dz * dz;

      b_vec[0] += beta_tot * dx;
      b_vec[1] += beta_tot * dy;
      b_vec[2] += beta_tot * dz;
    }
  }

  // 2. Tabulated Ne-core PH angular mass perturbation
  for (int ph_i = 0; ph_i < n_ph_atoms; ++ph_i) {
    const DevPHAtom& pa = ph_atoms[ph_i];
    const int ia = pa.atom_idx;
    const double rc2 = pa.r_cut_l2 * pa.r_cut_l2;
    double d0[3] = {
        rx - atom_coords_3a[3 * ia + 0],
        ry - atom_coords_3a[3 * ia + 1],
        rz - atom_coords_3a[3 * ia + 2],
    };
    if (pbc_enabled) {
      reduce_to_centered_cell_dev(d0, A_lll, inv_A_lll, d0);
    }
    for (int sh_i = 0; sh_i < n_ph_shifts; ++sh_i) {
      const double dx = d0[0] + ph_shifts_3s[3 * sh_i + 0];
      const double dy = d0[1] + ph_shifts_3s[3 * sh_i + 1];
      const double dz = d0[2] + ph_shifts_3s[3 * sh_i + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= rc2) continue;
      const double r = sqrt(r2);
      const double vl2 = eval_ph_v_l2_dev(pa, ph_v_l2_padded, ph_pad_cols, ph_n_grid, ph_inv_dr, r);
      if (vl2 == 0.0) continue;

      M[0] += vl2 * (r2 - dx * dx);
      M[1] -= vl2 * (dx * dy);
      M[2] -= vl2 * (dx * dz);
      M[3] -= vl2 * (dy * dx);
      M[4] += vl2 * (r2 - dy * dy);
      M[5] -= vl2 * (dy * dz);
      M[6] -= vl2 * (dz * dx);
      M[7] -= vl2 * (dz * dy);
      M[8] += vl2 * (r2 - dz * dz);

      b_vec[0] += 2.0 * vl2 * dx;
      b_vec[1] += 2.0 * vl2 * dy;
      b_vec[2] += 2.0 * vl2 * dz;
    }
  }

  // Exact 3x3 Cholesky M = L * L^T + forward solve L * u = b_vec in IEEE FP64!
  constexpr double kMinDiag = 1e-12;
  const double l00 = sqrt(fmax(M[0], kMinDiag));
  const double l10 = M[3] / l00;
  const double l20 = M[6] / l00;
  const double l11 = sqrt(fmax(M[4] - l10 * l10, kMinDiag));
  const double l21 = (M[7] - l20 * l10) / l11;
  const double l22 = sqrt(fmax(M[8] - l20 * l20 - l21 * l21, kMinDiag));

  if (chol_LT_out != nullptr) {
    T* L = chol_LT_out + idx * 9;
    L[0] = static_cast<T>(l00); L[1] = T(0);                L[2] = T(0);
    L[3] = static_cast<T>(l10); L[4] = static_cast<T>(l11); L[5] = T(0);
    L[6] = static_cast<T>(l20); L[7] = static_cast<T>(l21); L[8] = static_cast<T>(l22);
  }
  if (drift_b_out != nullptr) {
    T* bo = drift_b_out + idx * 3;
    bo[0] = static_cast<T>(b_vec[0]);
    bo[1] = static_cast<T>(b_vec[1]);
    bo[2] = static_cast<T>(b_vec[2]);
  }
  if (u_vec_f64_out != nullptr) {
    const double u0 = b_vec[0] / l00;
    const double u1 = (b_vec[1] - l10 * u0) / l11;
    const double u2 = (b_vec[2] - l20 * u0 - l21 * u1) / l22;
    double* uo = u_vec_f64_out + idx * 3;
    uo[0] = u0;
    uo[1] = u1;
    uo[2] = u2;
  }
}

template <typename T>
__global__ void recover_euclidean_grad_kernel(std::size_t total_elecs,
                                              const T* chol_LT,
                                              const T* g_tilde,
                                              T* g_euclid_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elecs) return;
  const T* L = chol_LT + idx * 9;
  const double l00 = static_cast<double>(L[0]);
  const double l10 = static_cast<double>(L[3]);
  const double l11 = static_cast<double>(L[4]);
  const double l20 = static_cast<double>(L[6]);
  const double l21 = static_cast<double>(L[7]);
  const double l22 = static_cast<double>(L[8]);

  const double gt0 = static_cast<double>(g_tilde[3 * idx + 0]);
  const double gt1 = static_cast<double>(g_tilde[3 * idx + 1]);
  const double gt2 = static_cast<double>(g_tilde[3 * idx + 2]);

  const double g2 = gt2 / l22;
  const double g1 = (gt1 - l21 * g2) / l11;
  const double g0 = (gt0 - l10 * g1 - l20 * g2) / l00;

  g_euclid_out[3 * idx + 0] = static_cast<T>(g0);
  g_euclid_out[3 * idx + 1] = static_cast<T>(g1);
  g_euclid_out[3 * idx + 2] = static_cast<T>(g2);
}

template <typename T>
__global__ void assemble_kinetic_and_local_kernel(std::size_t B,
                                                  int D,
                                                  bool has_metric,
                                                  const T* grad_r,
                                                  const T* lap_r,
                                                  const double* u_vec_f64,
                                                  const double* v_loc_f64,
                                                  const double* v_nl_f64,
                                                  T* E_L_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  const T* g = grad_r + b * static_cast<std::size_t>(D);
  double g2 = 0.0;
  double u_dot = 0.0;
  for (int d = 0; d < D; ++d) {
    const double gd = static_cast<double>(g[d]);
    g2 = fma(gd, gd, g2);
    if (has_metric && u_vec_f64 != nullptr) {
      u_dot = fma(u_vec_f64[b * static_cast<std::size_t>(D) + static_cast<std::size_t>(d)], gd, u_dot);
    }
  }

  const double lap = static_cast<double>(lap_r[b]);
  const double e_kin = has_metric ? (-(lap + g2) + u_dot) : (-0.5 * (lap + g2));
  const double v_loc = (v_loc_f64 != nullptr) ? v_loc_f64[b] : 0.0;
  const double v_nl = (v_nl_f64 != nullptr) ? v_nl_f64[b] : 0.0;
  E_L_out[b] = static_cast<T>(e_kin + v_loc + v_nl);
}

// =============================================================================
// 3. Deterministic 2-Level Exclusive Prefix Sum (`std::size_t`) + Nonlocal ECP Kernels
// =============================================================================

constexpr int kScanBlockThreads = 256;

__global__ void scan_block_exclusive_kernel(const int* counts,
                                            std::size_t* prefix_out,
                                            std::size_t* block_totals,
                                            std::size_t n) {
  __shared__ std::size_t warp_sums[kScanBlockThreads / 32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * kScanBlockThreads + tid;

  const std::size_t val = (gid < n) ? static_cast<std::size_t>(counts[gid]) : 0ULL;
  std::size_t incl = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const std::size_t other = __shfl_up_sync(kFullWarpMask, incl, off);
    if (lane >= off) incl += other;
  }
  if (lane == 31) {
    warp_sums[wid] = incl;
  }
  __syncthreads();

  if (wid == 0) {
    std::size_t wv = (lane < (kScanBlockThreads / 32)) ? warp_sums[lane] : 0ULL;
#pragma unroll
    for (int off = 1; off < (kScanBlockThreads / 32); off <<= 1) {
      const std::size_t other = __shfl_up_sync(kFullWarpMask, wv, off);
      if (lane >= off) wv += other;
    }
    if (lane < (kScanBlockThreads / 32)) {
      warp_sums[lane] = wv;
    }
  }
  __syncthreads();

  const std::size_t warp_base = (wid > 0) ? warp_sums[wid - 1] : 0ULL;
  const std::size_t excl = warp_base + incl - val;
  if (gid < n) {
    prefix_out[gid] = excl;
  }
  if (tid == kScanBlockThreads - 1) {
    const std::size_t blk_tot = warp_sums[(kScanBlockThreads / 32) - 1];
    if (block_totals != nullptr) {
      block_totals[blockIdx.x] = blk_tot;
    } else if (n <= kScanBlockThreads) {
      prefix_out[n] = blk_tot;
    }
  }
}

__global__ void scan_blocks_inplace_kernel(std::size_t* block_totals, std::size_t num_blocks) {
  // Single-block parallel warp scan up to `1024 * 32` blocks, or sequential loop if larger
  if (threadIdx.x == 0) {
    std::size_t acc = 0;
    for (std::size_t i = 0; i < num_blocks; ++i) {
      const std::size_t v = block_totals[i];
      block_totals[i] = acc;
      acc += v;
    }
    block_totals[num_blocks] = acc;
  }
}

__global__ void scan_add_block_offsets_kernel(std::size_t* prefix_out,
                                              const std::size_t* block_offsets,
                                              std::size_t n,
                                              std::size_t num_blocks) {
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * kScanBlockThreads + threadIdx.x;
  if (gid < n) {
    prefix_out[gid] += block_offsets[blockIdx.x];
  }
  if (gid == 0) {
    prefix_out[n] = block_offsets[num_blocks];
  }
}

void exclusive_scan_int_to_size_t(CudaContext& ctx,
                                  const int* d_counts,
                                  std::size_t* d_prefix_out,
                                  std::size_t n) {
  if (n == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_prefix_out, 0, sizeof(std::size_t), ctx.stream()));
    return;
  }
  const std::size_t num_blocks = (n + kScanBlockThreads - 1) / kScanBlockThreads;
  if (num_blocks == 1) {
    scan_block_exclusive_kernel<<<1, kScanBlockThreads, 0, ctx.stream()>>>(
        d_counts, d_prefix_out, nullptr, n);
    return;
  }
  DeviceArenaScope scope(ctx.arena());
  std::size_t* d_blk = ctx.arena().alloc<std::size_t>(num_blocks + 1);
  scan_block_exclusive_kernel<<<static_cast<unsigned int>(num_blocks), kScanBlockThreads, 0,
                                ctx.stream()>>>(d_counts, d_prefix_out, d_blk, n);
  scan_blocks_inplace_kernel<<<1, 1, 0, ctx.stream()>>>(d_blk, num_blocks);
  scan_add_block_offsets_kernel<<<static_cast<unsigned int>(num_blocks), kScanBlockThreads, 0,
                                  ctx.stream()>>>(d_prefix_out, d_blk, n, num_blocks);
}

template <typename T>
__global__ void prescreen_nonlocal_pairs_kernel(std::size_t B,
                                                int ne,
                                                int n_nl,
                                                int n_img,
                                                const T* R_b_x_d,
                                                const T* denom_sign,
                                                const T* denom_log_abs,
                                                const double* atom_coords_3a,
                                                bool pbc_enabled,
                                                const double* A_lll_9,
                                                const double* inv_A_lll_9,
                                                const double* nl_shifts_3s,
                                                const DevNlAtom* nl_atoms,
                                                const DevNlGaussianTerm* nl_terms,
                                                const DevQuadRule* rules,
                                                double cutoff_tol,
                                                bool adaptive_quad,
                                                int outer_rule_idx,
                                                double adaptive_v_threshold,
                                                double rr_tol,
                                                bool has_fixed_rot,
                                                std::uint64_t seed,
                                                std::uint64_t step,
                                                int* active_flags_out,
                                                DevActiveNlPair* cand_pairs_out) {
  const std::size_t cid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t pairs_per_w = static_cast<std::size_t>(ne * n_nl * n_img);
  const std::size_t total_cand = B * pairs_per_w;
  if (cid >= total_cand) return;

  active_flags_out[cid] = 0;

  const std::size_t b = cid / pairs_per_w;
  const int orig_pair_id = static_cast<int>(cid % pairs_per_w);
  const int im = orig_pair_id % n_img;
  const int tmp = orig_pair_id / n_img;
  const int ia_nl = tmp % n_nl;
  const int ie = tmp / n_nl;

  const double d_la = static_cast<double>(denom_log_abs[b]);
  const double d_sg = static_cast<double>(denom_sign[b]);
  if (!isfinite(d_la) || d_sg == 0.0) return;

  const DevNlAtom& ace = nl_atoms[ia_nl];
  const int ia = ace.atom_idx;
  const T* re = R_b_x_d + (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(ie)) * 3;
  double d0[3] = {
      static_cast<double>(re[0]) - atom_coords_3a[3 * ia + 0],
      static_cast<double>(re[1]) - atom_coords_3a[3 * ia + 1],
      static_cast<double>(re[2]) - atom_coords_3a[3 * ia + 2],
  };
  if (pbc_enabled) {
    double A_lll[9], inv_A_lll[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      A_lll[k] = A_lll_9[k];
      inv_A_lll[k] = inv_A_lll_9[k];
    }
    reduce_to_centered_cell_dev(d0, A_lll, inv_A_lll, d0);
  }

  const double dx = d0[0] + nl_shifts_3s[3 * im + 0];
  const double dy = d0[1] + nl_shifts_3s[3 * im + 1];
  const double dz = d0[2] + nl_shifts_3s[3 * im + 2];
  const double r2 = dx * dx + dy * dy + dz * dz;
  if (cutoff_tol > 0.0 && r2 > ace.r_cut * ace.r_cut) return;

  const double r = sqrt(r2);
  const double r_safe = fmax(r, 1e-12);

  double v_ch[kMaxEcpChannels] = {0.0};
  double w_pair = 0.0;
  for (int l = 0; l < ace.n_channels; ++l) {
    double sum = 0.0;
    const int off = ace.ch_term_offset[l];
    const int cnt = ace.ch_term_count[l];
    for (int k = 0; k < cnt; ++k) {
      const DevNlGaussianTerm& t = nl_terms[off + k];
      const double e = exp(-t.alpha * r2);
      switch (t.n_power) {
        case 0: sum += t.coeff * e / (r_safe * r_safe); break;
        case 1: sum += t.coeff * e / r_safe; break;
        case 2: sum += t.coeff * e; break;
        case 3: sum += t.coeff * r * e; break;
        default: sum += t.coeff * int_pow_pos_dev(r, r2, t.n_power - 2) * e; break;
      }
    }
    v_ch[l] = sum;
    w_pair += static_cast<double>(2 * l + 1) * fabs(sum);
  }
  if (cutoff_tol > 0.0 && !(w_pair > cutoff_tol)) return;

  // Optional unbiased Russian Roulette on weak tail pairs
  if (rr_tol > 0.0 && !has_fixed_rot && w_pair < rr_tol) {
    if (!(w_pair > 0.0)) return;
    const uint2 key = make_uint2(static_cast<std::uint32_t>(seed ^ 0xCAFEBABEu),
                                 static_cast<std::uint32_t>((seed >> 32) ^ 0xDEADBEEFu));
    const uint4 ctr = make_uint4(static_cast<std::uint32_t>(cid),
                                 static_cast<std::uint32_t>(cid >> 32),
                                 static_cast<std::uint32_t>(step),
                                 static_cast<std::uint32_t>(step >> 32));
    const uint4 rv = philox4x32_10_ham(ctr, key);
    const double u_rr = u32_pair_open01_ham(rv.x, rv.y);
    const double p_surv = w_pair / rr_tol;
    if (u_rr >= p_surv) return;
    const double scale_rr = rr_tol / w_pair;
    for (int l = 0; l < ace.n_channels; ++l) v_ch[l] *= scale_rr;
  }

  int rule_idx = ace.core_rule_idx;
  if (adaptive_quad && w_pair <= fmax(adaptive_v_threshold, cutoff_tol)) {
    rule_idx = outer_rule_idx;
  }
  const int nq = rules[rule_idx].n_points;

  DevActiveNlPair ap{};
  ap.walker_idx = static_cast<int>(b);
  ap.elec_idx = ie;
  ap.nl_atom_idx = ia_nl;
  ap.orig_pair_id = orig_pair_id;
  ap.rule_idx = rule_idx;
  ap.nq = nq;
  ap.dx = dx;
  ap.dy = dy;
  ap.dz = dz;
  ap.r = r;
#pragma unroll
  for (int l = 0; l < kMaxEcpChannels; ++l) ap.v_ch[l] = v_ch[l];

  active_flags_out[cid] = 1;
  cand_pairs_out[cid] = ap;
}

__global__ void compact_active_pairs_kernel(std::size_t total_cand,
                                            const int* active_flags,
                                            const std::size_t* active_prefix,
                                            const DevActiveNlPair* cand_pairs,
                                            DevActiveNlPair* compacted_pairs_out,
                                            int* compacted_nq_out) {
  const std::size_t cid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cid >= total_cand) return;
  if (active_flags[cid] != 0) {
    const std::size_t dst = active_prefix[cid];
    const DevActiveNlPair ap = cand_pairs[cid];
    compacted_pairs_out[dst] = ap;
    compacted_nq_out[dst] = ap.nq;
  }
}

template <typename T>
__global__ void build_nonlocal_quad_positions_kernel(std::size_t m_begin,
                                                     std::size_t m_end,
                                                     std::size_t q_chunk_base,
                                                     int ne,
                                                     std::size_t pairs_per_w,
                                                     const T* R_b_x_d,
                                                     const DevActiveNlPair* active_pairs,
                                                     const std::size_t* quad_offsets,
                                                     const DevQuadRule* rules,
                                                     const double* quad_pts_xyz,
                                                     const double* fixed_so3_rots_f64,
                                                     std::uint64_t seed,
                                                     std::uint64_t step,
                                                     T* R_quad_out,
                                                     double* cos_theta_out) {
  const std::size_t m = m_begin + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= m_end) return;

  const DevActiveNlPair ap = active_pairs[m];
  const std::size_t b = static_cast<std::size_t>(ap.walker_idx);
  const int D = 3 * ne;
  const std::size_t pair_uid = b * pairs_per_w + static_cast<std::size_t>(ap.orig_pair_id);

  double rot[9];
  if (fixed_so3_rots_f64 != nullptr) {
    const double* src = fixed_so3_rots_f64 + pair_uid * 9;
#pragma unroll
    for (int k = 0; k < 9; ++k) rot[k] = src[k];
  } else {
    sample_so3_philox_dev(seed, step, pair_uid, rot);
  }

  double r_hat[3] = {0.0, 0.0, 1.0};
  if (ap.r > 1e-12) {
    const double inv_r = 1.0 / ap.r;
    r_hat[0] = ap.dx * inv_r;
    r_hat[1] = ap.dy * inv_r;
    r_hat[2] = ap.dz * inv_r;
  }

  const DevQuadRule& rl = rules[ap.rule_idx];
  const double* u_pts = quad_pts_xyz + rl.pts_offset;
  const T* R_orig = R_b_x_d + b * static_cast<std::size_t>(D);
  const double orig_x = static_cast<double>(R_orig[3 * ap.elec_idx + 0]);
  const double orig_y = static_cast<double>(R_orig[3 * ap.elec_idx + 1]);
  const double orig_z = static_cast<double>(R_orig[3 * ap.elec_idx + 2]);

  const std::size_t q0_local = quad_offsets[m] - q_chunk_base;
  for (int q = 0; q < ap.nq; ++q) {
    const double ux = u_pts[3 * q + 0];
    const double uy = u_pts[3 * q + 1];
    const double uz = u_pts[3 * q + 2];

    const double dir_x = rot[0] * ux + rot[1] * uy + rot[2] * uz;
    const double dir_y = rot[3] * ux + rot[4] * uy + rot[5] * uz;
    const double dir_z = rot[6] * ux + rot[7] * uy + rot[8] * uz;

    const double cth = fmin(fmax(r_hat[0] * dir_x + r_hat[1] * dir_y + r_hat[2] * dir_z, -1.0), 1.0);
    cos_theta_out[q0_local + static_cast<std::size_t>(q)] = cth;

    T* R_dst = R_quad_out + (q0_local + static_cast<std::size_t>(q)) * static_cast<std::size_t>(D);
    for (int d = 0; d < D; ++d) {
      R_dst[d] = R_orig[d];
    }
    R_dst[3 * ap.elec_idx + 0] = static_cast<T>(orig_x + (ap.r * dir_x - ap.dx));
    R_dst[3 * ap.elec_idx + 1] = static_cast<T>(orig_y + (ap.r * dir_y - ap.dy));
    R_dst[3 * ap.elec_idx + 2] = static_cast<T>(orig_z + (ap.r * dir_z - ap.dz));
  }
}

__global__ void mark_se_group_starts_kernel(std::size_t m_active,
                                            const DevActiveNlPair* active_pairs,
                                            int* is_new_group_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= m_active) return;
  if (m == 0) {
    is_new_group_out[0] = 1;
    return;
  }
  const DevActiveNlPair& cur = active_pairs[m];
  const DevActiveNlPair& prev = active_pairs[m - 1];
  is_new_group_out[m] = (cur.walker_idx != prev.walker_idx || cur.elec_idx != prev.elec_idx) ? 1 : 0;
}

template <typename T>
__global__ void build_se_groups_and_moves_kernel(std::size_t m_active,
                                                 std::size_t num_groups,
                                                 int ne,
                                                 std::size_t pairs_per_w,
                                                 const T* R_b_x_d,
                                                 const DevActiveNlPair* active_pairs,
                                                 const std::size_t* quad_offsets,
                                                 const int* is_new_group,
                                                 const std::size_t* group_prefix,
                                                 const DevQuadRule* rules,
                                                 const double* quad_pts_xyz,
                                                 const double* fixed_so3_rots_f64,
                                                 std::uint64_t seed,
                                                 std::uint64_t step,
                                                 int* group_walker_out,
                                                 int* group_elec_out,
                                                 int* group_q_offsets_out,
                                                 int* move_group_out,
                                                 T* move_pos_3_out,
                                                 double* cos_theta_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= m_active) return;

  const DevActiveNlPair ap = active_pairs[m];
  const std::size_t b = static_cast<std::size_t>(ap.walker_idx);
  const int D = 3 * ne;
  const std::size_t pair_uid = b * pairs_per_w + static_cast<std::size_t>(ap.orig_pair_id);
  const std::size_t q0 = quad_offsets[m];
  const std::size_t g = group_prefix[m] + static_cast<std::size_t>(is_new_group[m]) - 1ULL;

  if (is_new_group[m] != 0) {
    group_walker_out[g] = ap.walker_idx;
    group_elec_out[g] = ap.elec_idx;
    group_q_offsets_out[g] = static_cast<int>(q0);
  }
  if (m + 1 == m_active) {
    group_q_offsets_out[num_groups] = static_cast<int>(quad_offsets[m_active]);
  }

  double rot[9];
  if (fixed_so3_rots_f64 != nullptr) {
    const double* src = fixed_so3_rots_f64 + pair_uid * 9;
#pragma unroll
    for (int k = 0; k < 9; ++k) rot[k] = src[k];
  } else {
    sample_so3_philox_dev(seed, step, pair_uid, rot);
  }

  double r_hat[3] = {0.0, 0.0, 1.0};
  if (ap.r > 1e-12) {
    const double inv_r = 1.0 / ap.r;
    r_hat[0] = ap.dx * inv_r;
    r_hat[1] = ap.dy * inv_r;
    r_hat[2] = ap.dz * inv_r;
  }

  const DevQuadRule& rl = rules[ap.rule_idx];
  const double* u_pts = quad_pts_xyz + rl.pts_offset;
  const T* R_orig = R_b_x_d + b * static_cast<std::size_t>(D);
  const double orig_x = static_cast<double>(R_orig[3 * ap.elec_idx + 0]);
  const double orig_y = static_cast<double>(R_orig[3 * ap.elec_idx + 1]);
  const double orig_z = static_cast<double>(R_orig[3 * ap.elec_idx + 2]);

  for (int q = 0; q < ap.nq; ++q) {
    const double ux = u_pts[3 * q + 0];
    const double uy = u_pts[3 * q + 1];
    const double uz = u_pts[3 * q + 2];

    const double dir_x = rot[0] * ux + rot[1] * uy + rot[2] * uz;
    const double dir_y = rot[3] * ux + rot[4] * uy + rot[5] * uz;
    const double dir_z = rot[6] * ux + rot[7] * uy + rot[8] * uz;

    const double cth = fmin(fmax(r_hat[0] * dir_x + r_hat[1] * dir_y + r_hat[2] * dir_z, -1.0), 1.0);
    const std::size_t qi = q0 + static_cast<std::size_t>(q);
    cos_theta_out[qi] = cth;
    move_group_out[qi] = static_cast<int>(g);
    move_pos_3_out[3 * qi + 0] = static_cast<T>(orig_x + (ap.r * dir_x - ap.dx));
    move_pos_3_out[3 * qi + 1] = static_cast<T>(orig_y + (ap.r * dir_y - ap.dy));
    move_pos_3_out[3 * qi + 2] = static_cast<T>(orig_z + (ap.r * dir_z - ap.dz));
  }
}

template <typename T>
__global__ void reduce_nonlocal_pairs_kernel(std::size_t m_begin,
                                             std::size_t m_end,
                                             std::size_t q_chunk_base,
                                             const DevActiveNlPair* active_pairs,
                                             const std::size_t* quad_offsets,
                                             const DevNlAtom* nl_atoms,
                                             const DevQuadRule* rules,
                                             const double* quad_weights,
                                             const T* denom_sign,
                                             const T* denom_log_abs,
                                             const T* quad_sign,
                                             const T* quad_log_abs,
                                             const double* cos_theta,
                                             bool use_expm1_centering,
                                             double log_ratio_clip,
                                             double* pair_vnl_out) {
  const std::size_t m = m_begin + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= m_end) return;

  const DevActiveNlPair ap = active_pairs[m];
  const DevNlAtom& ace = nl_atoms[ap.nl_atom_idx];
  const DevQuadRule& rl = rules[ap.rule_idx];
  const double* w_arr = quad_weights + rl.weights_offset;

  const bool centered = use_expm1_centering && (rl.degree >= ace.n_channels - 1);
  const double den_s = static_cast<double>(denom_sign[ap.walker_idx]);
  const double den_la = static_cast<double>(denom_log_abs[ap.walker_idx]);
  const std::size_t q0_local = quad_offsets[m] - q_chunk_base;

  double sum = 0.0;
  for (int q = 0; q < ap.nq; ++q) {
    const std::size_t qi = q0_local + static_cast<std::size_t>(q);
    const double x = cos_theta[qi];

    // Bonnet Legendre kernel `w_q * sum_{l=0}^{L-1} (2*l + 1) * v_l * P_l(x)`
    double leg = ap.v_ch[0];
    if (ace.n_channels >= 2) {
      double p_prev2 = 1.0;
      double p_prev1 = x;
      leg += 3.0 * ap.v_ch[1] * x;
      for (int l = 2; l < ace.n_channels; ++l) {
        const double p_curr =
            ((2.0 * static_cast<double>(l) - 1.0) * x * p_prev1 -
             (static_cast<double>(l) - 1.0) * p_prev2) /
            static_cast<double>(l);
        leg = fma((2.0 * static_cast<double>(l) + 1.0) * ap.v_ch[l], p_curr, leg);
        p_prev2 = p_prev1;
        p_prev1 = p_curr;
      }
    }
    const double k_cq = w_arr[q] * leg;

    const double num_s = static_cast<double>(quad_sign[qi]);
    const double num_la = static_cast<double>(quad_log_abs[qi]);
    const double s_rat = num_s * den_s;
    double rt = 0.0;
    if (s_rat == 0.0 || !isfinite(num_la)) {
      rt = centered ? -1.0 : 0.0;
    } else {
      const double dlog = fmin(num_la - den_la, log_ratio_clip);
      if (centered) {
        rt = (s_rat > 0.0) ? expm1(dlog) : (-exp(dlog) - 1.0);
      } else {
        rt = (s_rat > 0.0 ? 1.0 : -1.0) * exp(dlog);
      }
    }
    sum = fma(k_cq, rt, sum);
  }
  if (centered) {
    sum += ap.v_ch[0];
  }
  pair_vnl_out[m] = sum;
}

template <typename T>
__global__ void sum_walker_nonlocal_ecp_kernel(std::size_t B,
                                               std::size_t pairs_per_w,
                                               const std::size_t* active_prefix,
                                               const double* pair_vnl,
                                               double* v_nl_f64_out,
                                               T* v_nl_t_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const std::size_t start = active_prefix[b * pairs_per_w];
  const std::size_t end = active_prefix[(b + 1) * pairs_per_w];
  double acc = 0.0;
  for (std::size_t m = start; m < end; ++m) {
    acc += pair_vnl[m];
  }
  if (v_nl_f64_out != nullptr) v_nl_f64_out[b] = acc;
  if (v_nl_t_out != nullptr) v_nl_t_out[b] = static_cast<T>(acc);
}

// =============================================================================
// 4. GPU GTO Basis & Analytical Hessian Kernels for `GpuScfTarget<T>`
// =============================================================================

struct DevGtoShell {
  double center[3];
  int l;
  int n_prim;
  int n_ctr;
  int n_cart;
  int n_ang;
  int ao_offset;
  int exp_offset;
  int coeff_offset;
  int c2s_offset;  // -1 if Cartesian
};

template <typename T>
__global__ void eval_ao_gpu_kernel(std::size_t num_pts,
                                   int num_ao,
                                   int n_shells,
                                   const T* pts_x_3,
                                   const DevGtoShell* shells,
                                   const double* exps,
                                   const double* norm_coeffs,
                                   const double* c2s_pool,
                                   bool pbc_enabled,
                                   const double* A_lll_9,
                                   const double* inv_A_lll_9,
                                   int n_pbc_shifts,
                                   const double* pbc_shifts_3s,
                                   T* ao_out) {
  const std::size_t p_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p_idx >= num_pts) return;

  const double rx = static_cast<double>(pts_x_3[3 * p_idx + 0]);
  const double ry = static_cast<double>(pts_x_3[3 * p_idx + 1]);
  const double rz = static_cast<double>(pts_x_3[3 * p_idx + 2]);
  T* dst_row = ao_out + p_idx * static_cast<std::size_t>(num_ao);

  double A_lll[9], inv_A_lll[9];
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      A_lll[k] = A_lll_9[k];
      inv_A_lll[k] = inv_A_lll_9[k];
    }
  }

  double poly[kMaxCart];
  double ang[kMaxCart];
  double px[kMaxGtoL + 1], py[kMaxGtoL + 1], pz[kMaxGtoL + 1];
  px[0] = py[0] = pz[0] = 1.0;

  for (int s_i = 0; s_i < n_shells; ++s_i) {
    const DevGtoShell& sh = shells[s_i];
    double d0[3] = {rx - sh.center[0], ry - sh.center[1], rz - sh.center[2]};
    if (pbc_enabled) {
      reduce_to_centered_cell_dev(d0, A_lll, inv_A_lll, d0);
    }

    for (int ic0 = 0; ic0 < sh.n_ctr; ic0 += 4) {
      const int nc_blk = (sh.n_ctr - ic0 < 4) ? (sh.n_ctr - ic0) : 4;
      double sh_acc[4 * kMaxCart];
      for (int k = 0; k < nc_blk * sh.n_ang; ++k) sh_acc[k] = 0.0;

      for (int shf = 0; shf < n_pbc_shifts; ++shf) {
        const double x = d0[0] + pbc_shifts_3s[3 * shf + 0];
        const double y = d0[1] + pbc_shifts_3s[3 * shf + 1];
        const double z = d0[2] + pbc_shifts_3s[3 * shf + 2];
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

        double rad_blk[4] = {0.0, 0.0, 0.0, 0.0};
        for (int p = 0; p < sh.n_prim; ++p) {
          const double e = exp(-exps[sh.exp_offset + p] * r2);
          const double* cp = norm_coeffs + sh.coeff_offset + p * sh.n_ctr + ic0;
          for (int b_c = 0; b_c < nc_blk; ++b_c) {
            rad_blk[b_c] = fma(cp[b_c], e, rad_blk[b_c]);
          }
        }
        for (int b_c = 0; b_c < nc_blk; ++b_c) {
          const double rad = rad_blk[b_c];
          for (int m = 0; m < sh.n_ang; ++m) {
            sh_acc[b_c * sh.n_ang + m] = fma(rad, ang[m], sh_acc[b_c * sh.n_ang + m]);
          }
        }
      }

      for (int k = 0; k < nc_blk * sh.n_ang; ++k) {
        dst_row[sh.ao_offset + ic0 * sh.n_ang + k] = static_cast<T>(sh_acc[k]);
      }
    }
  }
}

/// Evaluates `[num_pts, 10, num_ao]` in IEEE `double` (`0=val, 1..3=gx,gy,gz, 4..9=hxx,hxy,hxz,hyy,hyz,hzz`).
template <typename T>
__global__ void eval_ao_val_grad_hess_f64_kernel(std::size_t num_pts,
                                                 int num_ao,
                                                 int n_shells,
                                                 const T* pts_x_3,
                                                 const DevGtoShell* shells,
                                                 const double* exps,
                                                 const double* norm_coeffs,
                                                 const double* c2s_pool,
                                                 bool pbc_enabled,
                                                 const double* A_lll_9,
                                                 const double* inv_A_lll_9,
                                                 int n_pbc_shifts,
                                                 const double* pbc_shifts_3s,
                                                 double* ao_10_out) {
  const std::size_t p_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p_idx >= num_pts) return;

  const double rx = static_cast<double>(pts_x_3[3 * p_idx + 0]);
  const double ry = static_cast<double>(pts_x_3[3 * p_idx + 1]);
  const double rz = static_cast<double>(pts_x_3[3 * p_idx + 2]);
  double* dst_base = ao_10_out + p_idx * static_cast<std::size_t>(10 * num_ao);
  for (int k = 0; k < 10 * num_ao; ++k) dst_base[k] = 0.0;

  double A_lll[9], inv_A_lll[9];
  if (pbc_enabled) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      A_lll[k] = A_lll_9[k];
      inv_A_lll[k] = inv_A_lll_9[k];
    }
  }

  double px[kMaxGtoL + 1], dpx[kMaxGtoL + 1], ddpx[kMaxGtoL + 1];
  double py[kMaxGtoL + 1], dpy[kMaxGtoL + 1], ddpy[kMaxGtoL + 1];
  double pz[kMaxGtoL + 1], dpz[kMaxGtoL + 1], ddpz[kMaxGtoL + 1];
  px[0] = py[0] = pz[0] = 1.0;
  dpx[0] = dpy[0] = dpz[0] = 0.0;
  ddpx[0] = ddpy[0] = ddpz[0] = 0.0;

  double P[kMaxCart], Px[kMaxCart], Py[kMaxCart], Pz[kMaxCart];
  double Pxx[kMaxCart], Pxy[kMaxCart], Pxz[kMaxCart], Pyy[kMaxCart], Pyz[kMaxCart], Pzz[kMaxCart];
  double A0[kMaxCart], Ax[kMaxCart], Ay[kMaxCart], Az[kMaxCart];
  double Axx[kMaxCart], Axy[kMaxCart], Axz[kMaxCart], Ayy[kMaxCart], Ayz[kMaxCart], Azz[kMaxCart];

  for (int s_i = 0; s_i < n_shells; ++s_i) {
    const DevGtoShell& sh = shells[s_i];
    double d0[3] = {rx - sh.center[0], ry - sh.center[1], rz - sh.center[2]};
    if (pbc_enabled) {
      reduce_to_centered_cell_dev(d0, A_lll, inv_A_lll, d0);
    }

    for (int shf = 0; shf < n_pbc_shifts; ++shf) {
      const double x = d0[0] + pbc_shifts_3s[3 * shf + 0];
      const double y = d0[1] + pbc_shifts_3s[3 * shf + 1];
      const double z = d0[2] + pbc_shifts_3s[3 * shf + 2];
      const double r2 = x * x + y * y + z * z;

      for (int k = 1; k <= sh.l; ++k) {
        px[k] = px[k - 1] * x;
        py[k] = py[k - 1] * y;
        pz[k] = pz[k - 1] * z;
        dpx[k] = static_cast<double>(k) * px[k - 1];
        dpy[k] = static_cast<double>(k) * py[k - 1];
        dpz[k] = static_cast<double>(k) * pz[k - 1];
        ddpx[k] = (k >= 2) ? static_cast<double>(k * (k - 1)) * px[k - 2] : 0.0;
        ddpy[k] = (k >= 2) ? static_cast<double>(k * (k - 1)) * py[k - 2] : 0.0;
        ddpz[k] = (k >= 2) ? static_cast<double>(k * (k - 1)) * pz[k - 2] : 0.0;
      }

      int idx = 0;
      for (int lx = sh.l; lx >= 0; --lx) {
        for (int ly = sh.l - lx; ly >= 0; --ly) {
          const int lz = sh.l - lx - ly;
          P[idx] = px[lx] * py[ly] * pz[lz];
          Px[idx] = dpx[lx] * py[ly] * pz[lz];
          Py[idx] = px[lx] * dpy[ly] * pz[lz];
          Pz[idx] = px[lx] * py[ly] * dpz[lz];
          Pxx[idx] = ddpx[lx] * py[ly] * pz[lz];
          Pxy[idx] = dpx[lx] * dpy[ly] * pz[lz];
          Pxz[idx] = dpx[lx] * py[ly] * dpz[lz];
          Pyy[idx] = px[lx] * ddpy[ly] * pz[lz];
          Pyz[idx] = px[lx] * dpy[ly] * dpz[lz];
          Pzz[idx] = px[lx] * py[ly] * ddpz[lz];
          ++idx;
        }
      }

      if (sh.c2s_offset < 0) {
        for (int m = 0; m < sh.n_ang; ++m) {
          A0[m] = P[m];   Ax[m] = Px[m];   Ay[m] = Py[m];   Az[m] = Pz[m];
          Axx[m] = Pxx[m]; Axy[m] = Pxy[m]; Axz[m] = Pxz[m];
          Ayy[m] = Pyy[m]; Ayz[m] = Pyz[m]; Azz[m] = Pzz[m];
        }
      } else {
        const double* c2s = c2s_pool + sh.c2s_offset;
        for (int m = 0; m < sh.n_ang; ++m) {
          double s0 = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
          double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
          for (int c = 0; c < sh.n_cart; ++c) {
            const double t = c2s[c * sh.n_ang + m];
            s0 += P[c] * t;   sx += Px[c] * t;   sy += Py[c] * t;   sz += Pz[c] * t;
            sxx += Pxx[c] * t; sxy += Pxy[c] * t; sxz += Pxz[c] * t;
            syy += Pyy[c] * t; syz += Pyz[c] * t; szz += Pzz[c] * t;
          }
          A0[m] = s0;   Ax[m] = sx;   Ay[m] = sy;   Az[m] = sz;
          Axx[m] = sxx; Axy[m] = sxy; Axz[m] = sxz;
          Ayy[m] = syy; Ayz[m] = syz; Azz[m] = szz;
        }
      }

      for (int ic = 0; ic < sh.n_ctr; ++ic) {
        double R0 = 0.0, R1 = 0.0, R2 = 0.0;
        for (int p = 0; p < sh.n_prim; ++p) {
          const double alpha = exps[sh.exp_offset + p];
          const double ce = norm_coeffs[sh.coeff_offset + p * sh.n_ctr + ic] * exp(-alpha * r2);
          R0 += ce;
          R1 -= 2.0 * alpha * ce;
          R2 += 4.0 * alpha * alpha * ce;
        }
        const double xR1 = x * R1;
        const double yR1 = y * R1;
        const double zR1 = z * R1;
        const double R1_xxR2 = R1 + x * x * R2;
        const double R1_yyR2 = R1 + y * y * R2;
        const double R1_zzR2 = R1 + z * z * R2;
        const double xyR2 = x * y * R2;
        const double xzR2 = x * z * R2;
        const double yzR2 = y * z * R2;

        const int off = sh.ao_offset + ic * sh.n_ang;
        for (int m = 0; m < sh.n_ang; ++m) {
          const double a0 = A0[m], ax = Ax[m], ay = Ay[m], az = Az[m];
          dst_base[0 * num_ao + off + m] += R0 * a0;
          dst_base[1 * num_ao + off + m] += R0 * ax + xR1 * a0;
          dst_base[2 * num_ao + off + m] += R0 * ay + yR1 * a0;
          dst_base[3 * num_ao + off + m] += R0 * az + zR1 * a0;
          dst_base[4 * num_ao + off + m] += R0 * Axx[m] + 2.0 * xR1 * ax + R1_xxR2 * a0;
          dst_base[5 * num_ao + off + m] += R0 * Axy[m] + xR1 * ay + yR1 * ax + xyR2 * a0;
          dst_base[6 * num_ao + off + m] += R0 * Axz[m] + xR1 * az + zR1 * ax + xzR2 * a0;
          dst_base[7 * num_ao + off + m] += R0 * Ayy[m] + 2.0 * yR1 * ay + R1_yyR2 * a0;
          dst_base[8 * num_ao + off + m] += R0 * Ayz[m] + yR1 * az + zR1 * ay + yzR2 * a0;
          dst_base[9 * num_ao + off + m] += R0 * Azz[m] + 2.0 * zR1 * az + R1_zzR2 * a0;
        }
      }
    }
  }
}

template <typename T>
__global__ void slice_spin_coords_kernel(std::size_t B,
                                         int ne,
                                         int e_offset,
                                         int n_spin,
                                         const T* R_b_x_d,
                                         T* pts_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * static_cast<std::size_t>(n_spin) * 3ULL;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % 3);
  const std::size_t tmp = idx / 3;
  const int i_s = static_cast<int>(tmp % static_cast<std::size_t>(n_spin));
  const std::size_t b = tmp / static_cast<std::size_t>(n_spin);
  pts_out[idx] = R_b_x_d[(b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(e_offset + i_s)) * 3 + c];
}

/// Permutes `[B, n_spin, K_det, n_spin]` -> `[B, K_det, n_spin, n_spin]`.
template <typename T>
__global__ void permute_bnkn_to_bknn_kernel(std::size_t B,
                                            int K_det,
                                            int n_spin,
                                            const T* src_bnkn,
                                            T* dst_bknn) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nn = static_cast<std::size_t>(n_spin * n_spin);
  const std::size_t total = B * static_cast<std::size_t>(K_det) * nn;
  if (idx >= total) return;
  const int j = static_cast<int>(idx % static_cast<std::size_t>(n_spin));
  std::size_t tmp = idx / static_cast<std::size_t>(n_spin);
  const int i = static_cast<int>(tmp % static_cast<std::size_t>(n_spin));
  tmp /= static_cast<std::size_t>(n_spin);
  const int k = static_cast<int>(tmp % static_cast<std::size_t>(K_det));
  const std::size_t b = tmp / static_cast<std::size_t>(K_det);

  dst_bknn[idx] = src_bnkn[((b * static_cast<std::size_t>(n_spin) + static_cast<std::size_t>(i)) *
                                static_cast<std::size_t>(K_det) +
                            static_cast<std::size_t>(k)) *
                               static_cast<std::size_t>(n_spin) +
                           static_cast<std::size_t>(j)];
}

template <typename T>
__global__ void scatter_block_diag_full_det_kernel(std::size_t B,
                                                   int K_det,
                                                   int n_alpha,
                                                   int n_beta,
                                                   const T* alpha_bknn,
                                                   const T* beta_bknn,
                                                   T* full_out) {
  const int ne = n_alpha + n_beta;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * static_cast<std::size_t>(K_det * ne * ne);
  if (idx >= total) return;

  const int col = static_cast<int>(idx % static_cast<std::size_t>(ne));
  std::size_t tmp = idx / static_cast<std::size_t>(ne);
  const int row = static_cast<int>(tmp % static_cast<std::size_t>(ne));
  const std::size_t bk = tmp / static_cast<std::size_t>(ne);

  T val = T(0);
  if (row < n_alpha && col < n_alpha && alpha_bknn != nullptr) {
    val = alpha_bknn[bk * static_cast<std::size_t>(n_alpha * n_alpha) +
                     static_cast<std::size_t>(row * n_alpha + col)];
  } else if (row >= n_alpha && col >= n_alpha && beta_bknn != nullptr) {
    const int rb = row - n_alpha;
    const int cb = col - n_alpha;
    val = beta_bknn[bk * static_cast<std::size_t>(n_beta * n_beta) +
                    static_cast<std::size_t>(rb * n_beta + cb)];
  }
  full_out[idx] = val;
}

/// Packs contracted MO derivatives `[B * n_spin * 10, K_det * n_spin]` (`double`) into
/// `DeviceJetView<double>` (`[B, D + 2, K_det, n_spin * n_spin]`) for full-precision Slater VJP.
template <typename T>
__global__ void pack_mo_hess_to_slater_jet_kernel(std::size_t B,
                                                  int ne,
                                                  int e_offset,
                                                  int n_spin,
                                                  int K_det,
                                                  const double* mo_10_f64,
                                                  const T* metric_chol_LT,
                                                  DeviceJetView<double> slater_jet) {
  // Zero-initialized `slater_jet`; 1 thread per `(b, i_s, k, j)`!
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * static_cast<std::size_t>(n_spin * K_det * n_spin);
  if (idx >= total) return;

  const int j = static_cast<int>(idx % static_cast<std::size_t>(n_spin));
  std::size_t tmp = idx / static_cast<std::size_t>(n_spin);
  const int k = static_cast<int>(tmp % static_cast<std::size_t>(K_det));
  tmp /= static_cast<std::size_t>(K_det);
  const int i_s = static_cast<int>(tmp % static_cast<std::size_t>(n_spin));
  const std::size_t b = tmp / static_cast<std::size_t>(n_spin);

  const int cols = K_det * n_spin;
  const int col = k * n_spin + j;
  const std::size_t base_row = (b * static_cast<std::size_t>(n_spin) + static_cast<std::size_t>(i_s)) * 10ULL;
  const double v0  = mo_10_f64[(base_row + 0) * static_cast<std::size_t>(cols) + col];
  const double gx  = mo_10_f64[(base_row + 1) * static_cast<std::size_t>(cols) + col];
  const double gy  = mo_10_f64[(base_row + 2) * static_cast<std::size_t>(cols) + col];
  const double gz  = mo_10_f64[(base_row + 3) * static_cast<std::size_t>(cols) + col];
  const double hxx = mo_10_f64[(base_row + 4) * static_cast<std::size_t>(cols) + col];
  const double hxy = mo_10_f64[(base_row + 5) * static_cast<std::size_t>(cols) + col];
  const double hxz = mo_10_f64[(base_row + 6) * static_cast<std::size_t>(cols) + col];
  const double hyy = mo_10_f64[(base_row + 7) * static_cast<std::size_t>(cols) + col];
  const double hyz = mo_10_f64[(base_row + 8) * static_cast<std::size_t>(cols) + col];
  const double hzz = mo_10_f64[(base_row + 9) * static_cast<std::size_t>(cols) + col];

  const int ie = e_offset + i_s;
  const std::size_t entry_off =
      static_cast<std::size_t>(k * n_spin * n_spin + i_s * n_spin + j);

  slater_jet.val_ptr(b)[entry_off] = v0;

  if (metric_chol_LT == nullptr) {
    slater_jet.grad_ptr(b, static_cast<std::size_t>(3 * ie + 0))[entry_off] = gx;
    slater_jet.grad_ptr(b, static_cast<std::size_t>(3 * ie + 1))[entry_off] = gy;
    slater_jet.grad_ptr(b, static_cast<std::size_t>(3 * ie + 2))[entry_off] = gz;
    slater_jet.lap_ptr(b)[entry_off] = hxx + hyy + hzz;
  } else {
    const T* L = metric_chol_LT + (b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(ie)) * 9;
    const double l00 = static_cast<double>(L[0]);
    const double l10 = static_cast<double>(L[3]);
    const double l11 = static_cast<double>(L[4]);
    const double l20 = static_cast<double>(L[6]);
    const double l21 = static_cast<double>(L[7]);
    const double l22 = static_cast<double>(L[8]);

    // L^T * g:
    const double gt0 = l00 * gx + l10 * gy + l20 * gz;
    const double gt1 = l11 * gy + l21 * gz;
    const double gt2 = l22 * gz;

    // M = L * L^T:
    const double m00 = l00 * l00;
    const double m01 = l00 * l10;
    const double m02 = l00 * l20;
    const double m11 = l10 * l10 + l11 * l11;
    const double m12 = l10 * l20 + l11 * l21;
    const double m22 = l20 * l20 + l21 * l21 + l22 * l22;

    slater_jet.grad_ptr(b, static_cast<std::size_t>(3 * ie + 0))[entry_off] = gt0;
    slater_jet.grad_ptr(b, static_cast<std::size_t>(3 * ie + 1))[entry_off] = gt1;
    slater_jet.grad_ptr(b, static_cast<std::size_t>(3 * ie + 2))[entry_off] = gt2;
    slater_jet.lap_ptr(b)[entry_off] =
        m00 * hxx + m11 * hyy + m22 * hzz + 2.0 * (m01 * hxy + m02 * hxz + m12 * hyz);
  }
}

template <typename T>
__global__ void cast_f64_array_to_t_kernel(std::size_t n, const double* src, T* dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = static_cast<T>(src[i]);
}

}  // namespace

namespace detail {

constexpr int kBridgeMaxEcpChannels = 8;

struct BridgeExpGroup {
  double alpha;
  double c0;
  double c1;
  double c2;
  double c3;
  int higher_offset;
  int higher_count;
};

struct BridgeHigherPower {
  int n_power;
  double coeff;
};

struct BridgeLocalECPAtom {
  int atom_idx;
  double z_eff;
  double z_res;
  double delta_lin;
  double r_cut;
  int group_offset;
  int group_count;
};

struct BridgePHAtom {
  int atom_idx;
  int species_id;
  double z_val;
  double r_cut_loc;
  double r_cut_l2;
};

struct BridgeGenSharedExp {
  double alpha;
  int a_offset;
  int a_count;
  int g_offset;
  int g_count;
};

struct BridgeGenMassAtom {
  int atom_idx;
  double r_cut_mass;
  int group_offset;
  int group_count;
};

struct BridgeGenErfTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct BridgeGenErfAtom {
  int atom_idx;
  double z_eff;
  double erf_alpha;
  double r_cut;
  int term_offset;
  int term_count;
};

struct BridgeEwaldAtomHook {
  int hook_kind;
  int local_entry_idx;
  int common_offset;
  int common_count;
  int ew_only_offset;
  int ew_only_count;
  int loc_only_offset;
  int loc_only_count;
};

struct BridgeNlGaussianTerm {
  int n_power;
  double alpha;
  double coeff;
};

struct BridgeNlAtom {
  int atom_idx;
  int l_max;
  int n_channels;
  double r_cut;
  int core_rule_idx;
  int ch_term_offset[kBridgeMaxEcpChannels];
  int ch_term_count[kBridgeMaxEcpChannels];
};

struct BridgeQuadRule {
  int n_points;
  int degree;
  int pts_offset;
  int weights_offset;
};

struct ExtractedHamTables {
  std::shared_ptr<void> cpu_eval_erased;
  SystemSpec eff_sys{};
  ham::PPOptions nl_pp_opts{};
  bool has_metric_mass = false;
  bool has_nonlocal_ecp = false;
  bool pbc_enabled = false;
  double v_ii_obc = 0.0;

  std::vector<double> atom_coords;
  std::vector<double> atom_charges;
  std::vector<int> atom_replaces_coulomb;
  std::vector<int> atom_to_local_ecp;

  std::vector<BridgeLocalECPAtom> loc_ecp_atoms;
  std::vector<BridgeExpGroup> loc_ecp_groups;
  std::vector<BridgeHigherPower> loc_ecp_higher;

  int n_ph_atoms = 0;
  int ph_pad_cols = 0;
  int ph_n_grid = 1;
  double ph_inv_dr = 1000.0;
  int n_ph_shifts = 0;
  std::vector<BridgePHAtom> ph_atoms;
  std::vector<double> ph_v_loc_padded;
  std::vector<double> ph_v_l2_padded;
  std::vector<double> ph_shifts;

  int n_gen_mass_atoms = 0;
  int n_gen_shifts = 0;
  std::vector<BridgeGenMassAtom> gen_mass_atoms;
  std::vector<BridgeGenSharedExp> gen_groups;
  std::vector<double> gen_poly_coeffs;
  std::vector<double> gen_shifts;

  int n_gen_erf_atoms = 0;
  std::vector<BridgeGenErfAtom> gen_erf_atoms;
  std::vector<BridgeGenErfTerm> gen_erf_terms;

  double ew_gamma = 0.0;
  double ew_v_ii = 0.0;
  double ew_v_ei_const = 0.0;
  double ew_v_ee_const = 0.0;
  int n_ew_shifts = 0;
  int num_g = 0;
  std::array<double, 9> A_lll{};
  std::array<double, 9> inv_A_lll{};
  std::vector<double> ew_shifts;
  std::vector<double> g_vecs;
  std::vector<double> g_weights;
  std::vector<double> s_ion_re;
  std::vector<double> s_ion_im;
  std::vector<BridgeEwaldAtomHook> ewald_atom_hooks;
  std::vector<double> ewald_hook_shifts;

  int n_nl_atoms = 0;
  int n_nl_img = 1;
  int outer_rule_idx = 0;
  int max_rule_nq = 1;
  std::vector<BridgeNlAtom> nl_atoms;
  std::vector<BridgeNlGaussianTerm> nl_terms;
  std::vector<BridgeQuadRule> quad_rules;
  std::vector<double> quad_pts;
  std::vector<double> quad_weights;
  std::vector<double> nl_shifts;

  bool fde_enabled = false;
  ham::FDEPotentialSpec fde_spec{};

  bool zora_active = false;
  int zora_potential_kind = 0;
  int zora_so_screening = 0;
  double zora_c = 137.035999084;
  double zora_mapa_p = 8.0;
  std::vector<double> zora_yukawa_amps;
  std::vector<double> zora_yukawa_alphas;
};

ExtractedHamTables* make_extracted_from_sys(const SystemSpec& sys);
ExtractedHamTables* make_extracted_from_opts(const SystemSpec& sys,
                                             const ham::HamiltonianOptions& opts);
ExtractedHamTables* make_extracted_from_pp(const SystemSpec& sys,
                                           const ham::PPOptions& pp_opts,
                                           const std::string& pp_type,
                                           const std::vector<std::string>& pp_symbols);
ExtractedHamTables* make_extracted_from_eval(const ham::LocalEnergyEvaluator& cpu_eval);
void free_extracted_tables(ExtractedHamTables* p) noexcept;
void update_erased_cpu_eval_fde(std::shared_ptr<void>& cpu_eval_erased,
                                const ham::FDEPotentialSpec& spec);

}  // namespace detail

namespace {

template <typename T>
struct DevFDEState {
  bool enabled = false;
  bool smooth_enabled = false;
  bool has_grid = false;
  bool has_spin = false;
  bool has_macro = false;
  bool has_pol = false;
  int default_n_alpha = -1;
  double const_energy = 0.0;

  std::array<int, 3> grid_shape{0, 0, 0};
  std::array<double, 3> box_origin{0.0, 0.0, 0.0};
  std::array<double, 3> spacings{1.0, 1.0, 1.0};
  double taper_margin_bohr = 0.85;
  double omega_split = 1.2;

  // Legacy trilinear + far-field buffers
  int n_atoms_B = 0;
  DeviceBuffer<double> d_v_emb_alpha;
  DeviceBuffer<double> d_v_emb_beta;
  DeviceBuffer<double> d_r_atoms_B;
  DeviceBuffer<double> d_q_eff_B;

  // Smooth B-spline + near-atom + macro-grid buffers (type T: float in FP32 -> 449 KB L2!)
  DeviceBuffer<T> d_bspline_alpha;
  DeviceBuffer<T> d_bspline_beta;
  int n_near_B = 0;
  bool has_near_mu_or_beta_usr = false;
  DeviceBuffer<T> d_near_rq4;
  DeviceBuffer<T> d_near_zrc4;
  DeviceBuffer<T> d_near_mu4;
  int u_sr_knots = 0;
  DeviceBuffer<T> d_u_sr_padded;

  std::array<int, 3> macro_shape{0, 0, 0};
  std::array<double, 3> macro_origin{0.0, 0.0, 0.0};
  std::array<double, 3> macro_spacings{1.0, 1.0, 1.0};
  DeviceBuffer<T> d_macro_v;

  // Mutual Polarizable Embedding + Casimir-Polder buffers
  int n_pol = 0;
  bool has_pol_e_mean = false;
  double pol_thole_a = 2.10;
  double pol_cp_factor = 0.0;
  double pol_self_energy = 0.0;
  DeviceBuffer<double> d_pol_coords;
  DeviceBuffer<double> d_pol_alpha;
  DeviceBuffer<double> d_pol_mu_ind;
  DeviceBuffer<double> d_pol_E_mean;
  DeviceBuffer<double> d_pol_E_nuc;

  static void upload_vec_as_t(const std::vector<double>& src,
                              DeviceBuffer<T>& dst,
                              cudaStream_t stream) {
    if (src.empty()) return;
    if constexpr (std::is_same_v<T, double>) {
      dst.upload(src.data(), src.size(), stream);
    } else {
      std::vector<float> tmp(src.size());
      for (std::size_t i = 0; i < src.size(); ++i) {
        tmp[i] = static_cast<float>(src[i]);
      }
      dst.upload(tmp.data(), tmp.size(), stream);
    }
  }

  void upload(const ham::FDEPotentialSpec& spec,
              const SystemSpec* sys_A,
              cudaStream_t stream = nullptr) {
    const ham::FDEEvaluator host_eval =
        (sys_A != nullptr) ? ham::FDEEvaluator(spec, *sys_A) : ham::FDEEvaluator(spec);
    if (!host_eval.active()) {
      enabled = false;
      return;
    }

    enabled = true;
    smooth_enabled = spec.smooth_enabled;
    has_spin = spec.has_spin_potential();
    default_n_alpha = (spec.n_alpha >= 0) ? spec.n_alpha : (sys_A != nullptr ? sys_A->nspins[0] : -1);
    const_energy = spec.const_energy;
    grid_shape = spec.grid_shape;
    box_origin = spec.box_origin;
    spacings = spec.spacings;
    taper_margin_bohr = spec.taper_margin_bohr;
    omega_split = spec.omega_split;

    if (smooth_enabled) {
      has_grid = !spec.bspline_coeffs_3d.empty();
      if (has_grid) {
        upload_vec_as_t(spec.bspline_coeffs_3d, d_bspline_alpha, stream);
        if (!spec.bspline_coeffs_beta_3d.empty()) {
          upload_vec_as_t(spec.bspline_coeffs_beta_3d, d_bspline_beta, stream);
        }
      }

      n_near_B = static_cast<int>(spec.near_Z_B.size());
      const auto& pad_a = host_eval.u_sr_padded_alpha();
      const auto& pad_b = host_eval.u_sr_padded_beta();
      const auto& inv_drs = host_eval.u_sr_inv_dr();
      const auto& sp_idx = host_eval.resolved_species_idx();
      u_sr_knots = spec.u_sr_n_knots;
      const int pad_cols = (u_sr_knots >= 2) ? (u_sr_knots + 3) : 0;

      if (!pad_a.empty()) {
        std::vector<double> combined_usr = pad_a;
        if (!pad_b.empty()) {
          combined_usr.insert(combined_usr.end(), pad_b.begin(), pad_b.end());
        }
        upload_vec_as_t(combined_usr, d_u_sr_padded, stream);
      }

      has_near_mu_or_beta_usr = !spec.near_mu_cons.empty() || !pad_b.empty();
      if (n_near_B > 0) {
        std::vector<T> h_rq4(static_cast<std::size_t>(4 * n_near_B), T(0));
        std::vector<T> h_zrc4(static_cast<std::size_t>(4 * n_near_B), T(0));
        std::vector<T> h_mu4;
        if (has_near_mu_or_beta_usr) {
          h_mu4.assign(static_cast<std::size_t>(4 * n_near_B), T(0));
        }

        const int beta_base_off = static_cast<int>(pad_a.size());
        for (int b = 0; b < n_near_B; ++b) {
          h_rq4[4 * b + 0] = static_cast<T>(spec.near_r_B[3 * b + 0]);
          h_rq4[4 * b + 1] = static_cast<T>(spec.near_r_B[3 * b + 1]);
          h_rq4[4 * b + 2] = static_cast<T>(spec.near_r_B[3 * b + 2]);
          h_rq4[4 * b + 3] = static_cast<T>(spec.near_q_cons[b]);

          const int sp = (b < static_cast<int>(sp_idx.size())) ? sp_idx[b] : -1;
          double rc = 0.0;
          double idr = 0.0;
          int off_a = -1;
          int off_b = -1;
          if (sp >= 0 && !pad_a.empty() && pad_cols > 0) {
            rc = spec.u_sr_r_cut[static_cast<std::size_t>(sp)];
            idr = inv_drs[static_cast<std::size_t>(sp)];
            off_a = sp * pad_cols;
            if (!pad_b.empty()) {
              off_b = beta_base_off + sp * pad_cols;
            }
          }
          h_zrc4[4 * b + 0] = static_cast<T>(spec.near_Z_B[b]);
          h_zrc4[4 * b + 1] = static_cast<T>(rc);
          h_zrc4[4 * b + 2] = static_cast<T>(idr);
          h_zrc4[4 * b + 3] = static_cast<T>(off_a);

          if (has_near_mu_or_beta_usr) {
            if (!spec.near_mu_cons.empty()) {
              h_mu4[4 * b + 0] = static_cast<T>(spec.near_mu_cons[3 * b + 0]);
              h_mu4[4 * b + 1] = static_cast<T>(spec.near_mu_cons[3 * b + 1]);
              h_mu4[4 * b + 2] = static_cast<T>(spec.near_mu_cons[3 * b + 2]);
            }
            h_mu4[4 * b + 3] = static_cast<T>(off_b);
          }
        }
        d_near_rq4.upload(h_rq4.data(), h_rq4.size(), stream);
        d_near_zrc4.upload(h_zrc4.data(), h_zrc4.size(), stream);
        if (has_near_mu_or_beta_usr) {
          d_near_mu4.upload(h_mu4.data(), h_mu4.size(), stream);
        }
      }

      has_macro = spec.has_macro_grid();
      macro_shape = spec.macro_grid_shape;
      macro_origin = spec.macro_origin;
      macro_spacings = spec.macro_spacings;
      if (has_macro) {
        upload_vec_as_t(spec.macro_v_3d, d_macro_v, stream);
      }
    } else {
      has_grid = !spec.v_emb_3d.empty();
      n_atoms_B = static_cast<int>(spec.q_eff_B.size());
      if (has_grid) {
        d_v_emb_alpha.upload(spec.v_emb_3d.data(), spec.v_emb_3d.size(), stream);
        if (!spec.v_emb_beta_3d.empty()) {
          d_v_emb_beta.upload(spec.v_emb_beta_3d.data(), spec.v_emb_beta_3d.size(), stream);
        }
      }
      if (n_atoms_B > 0) {
        d_r_atoms_B.upload(spec.r_atoms_B.data(), spec.r_atoms_B.size(), stream);
        d_q_eff_B.upload(spec.q_eff_B.data(), spec.q_eff_B.size(), stream);
      }
    }

    has_pol = spec.has_polarizable();
    if (has_pol) {
      n_pol = static_cast<int>(spec.pol_alpha.size());
      has_pol_e_mean = !spec.pol_E_mean.empty();
      pol_thole_a = spec.pol_thole_a;
      pol_cp_factor = spec.pol_cp_factor;
      pol_self_energy = spec.pol_self_energy;
      d_pol_coords.upload(spec.pol_coords.data(), spec.pol_coords.size(), stream);
      d_pol_alpha.upload(spec.pol_alpha.data(), spec.pol_alpha.size(), stream);
      d_pol_mu_ind.upload(spec.pol_mu_induced_mean.data(), spec.pol_mu_induced_mean.size(), stream);
      if (has_pol_e_mean) {
        d_pol_E_mean.upload(spec.pol_E_mean.data(), spec.pol_E_mean.size(), stream);
      }
      const auto& enuc = host_eval.pol_E_nuc();
      if (!enuc.empty()) {
        d_pol_E_nuc.upload(enuc.data(), enuc.size(), stream);
      }
    } else {
      n_pol = 0;
    }
  }

  void eval(CudaContext& ctx,
            std::size_t B,
            int ne,
            const T* d_R_b_x_d,
            bool include_const_energy,
            bool accumulate,
            double* d_v_f64_inout,
            T* d_v_t_inout,
            T* d_v_ei_t_inout,
            int n_alpha_override = -1) const {
    if (B == 0) return;
    if (!enabled) {
      if (!accumulate) {
        if (d_v_f64_inout != nullptr) {
          FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_f64_inout, 0, B * sizeof(double), ctx.stream()));
        }
        if (d_v_t_inout != nullptr) {
          FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_t_inout, 0, B * sizeof(T), ctx.stream()));
        }
        if (d_v_ei_t_inout != nullptr) {
          FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_ei_t_inout, 0, B * sizeof(T), ctx.stream()));
        }
      }
      return;
    }

    int na_eff = ne;
    if (has_spin) {
      if (n_alpha_override >= 0) {
        na_eff = n_alpha_override;
      } else if (default_n_alpha >= 0) {
        na_eff = default_n_alpha;
      } else {
        na_eff = ne / 2;
      }
    }

    DeviceArenaScope scope(ctx.arena());
    double* v64_ptr = d_v_f64_inout;
    if (has_pol && v64_ptr == nullptr && d_v_t_inout != nullptr && !accumulate) {
      v64_ptr = ctx.arena().alloc<double>(B);
    }

    constexpr unsigned int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((B * 32ULL + kThreads - 1) / kThreads);
    const bool use_smem = (ne > 0 && ne <= 96);
    const std::size_t smem_bytes =
        use_smem ? (8ULL * 3ULL * static_cast<std::size_t>(ne) * sizeof(T)) : 0ULL;
    const double c_e = include_const_energy ? const_energy : 0.0;

    if (smooth_enabled) {
      DevFDESmoothParams<T> p{};
      p.n_alpha = na_eff;
      p.nx = grid_shape[0];
      p.ny = grid_shape[1];
      p.nz = grid_shape[2];
      p.ox = box_origin[0];
      p.oy = box_origin[1];
      p.oz = box_origin[2];
      p.inv_sx = has_grid ? (1.0 / spacings[0]) : 1.0;
      p.inv_sy = has_grid ? (1.0 / spacings[1]) : 1.0;
      p.inv_sz = has_grid ? (1.0 / spacings[2]) : 1.0;
      p.has_taper = (taper_margin_bohr > 0.0);
      p.inv_tap_x = p.has_taper ? static_cast<T>(spacings[0] / taper_margin_bohr) : T(0);
      p.inv_tap_y = p.has_taper ? static_cast<T>(spacings[1] / taper_margin_bohr) : T(0);
      p.inv_tap_z = p.has_taper ? static_cast<T>(spacings[2] / taper_margin_bohr) : T(0);
      p.bspline_alpha = has_grid ? d_bspline_alpha.data() : nullptr;
      p.bspline_beta =
          (has_grid && !spec_empty_buf(d_bspline_beta)) ? d_bspline_beta.data() : nullptr;

      p.n_near_B = n_near_B;
      p.omega = static_cast<T>(omega_split);
      p.near_rq4 = (n_near_B > 0) ? d_near_rq4.data() : nullptr;
      p.near_zrc4 = (n_near_B > 0) ? d_near_zrc4.data() : nullptr;
      p.near_mu4 = (n_near_B > 0 && has_near_mu_or_beta_usr) ? d_near_mu4.data() : nullptr;
      p.u_sr_knots = u_sr_knots;
      p.u_sr_padded = !spec_empty_buf(d_u_sr_padded) ? d_u_sr_padded.data() : nullptr;

      p.mx = macro_shape[0];
      p.my = macro_shape[1];
      p.mz = macro_shape[2];
      p.m_ox = macro_origin[0];
      p.m_oy = macro_origin[1];
      p.m_oz = macro_origin[2];
      p.m_inv_sx = has_macro ? (1.0 / macro_spacings[0]) : 1.0;
      p.m_inv_sy = has_macro ? (1.0 / macro_spacings[1]) : 1.0;
      p.m_inv_sz = has_macro ? (1.0 / macro_spacings[2]) : 1.0;
      p.macro_v = has_macro ? d_macro_v.data() : nullptr;
      p.const_energy = c_e;

      fde_smooth_bspline_kernel<T><<<blocks, kThreads, smem_bytes, ctx.stream()>>>(
          B, ne, use_smem, d_R_b_x_d, p, accumulate, v64_ptr, d_v_t_inout, d_v_ei_t_inout);
    } else if (has_grid || n_atoms_B > 0) {
      const double* beta_ptr = !spec_empty_buf(d_v_emb_beta) ? d_v_emb_beta.data() : nullptr;
      fde_local_potential_kernel<T><<<blocks, kThreads, 0, ctx.stream()>>>(
          B, ne, na_eff, d_R_b_x_d,
          grid_shape[0], grid_shape[1], grid_shape[2],
          box_origin[0], box_origin[1], box_origin[2],
          spacings[0], spacings[1], spacings[2],
          has_grid ? d_v_emb_alpha.data() : nullptr,
          has_grid ? beta_ptr : nullptr,
          n_atoms_B,
          (n_atoms_B > 0) ? d_r_atoms_B.data() : nullptr,
          (n_atoms_B > 0) ? d_q_eff_B.data() : nullptr,
          c_e, accumulate, v64_ptr, d_v_t_inout, d_v_ei_t_inout);
    } else {
      const unsigned int c_blocks = static_cast<unsigned int>((B + kThreads - 1) / kThreads);
      fde_const_only_kernel<T><<<c_blocks, kThreads, 0, ctx.stream()>>>(
          B, c_e, accumulate, v64_ptr, d_v_t_inout, d_v_ei_t_inout);
    }

    if (has_pol && n_pol > 0) {
      DevFDEPolParams pp{};
      pp.n_pol = n_pol;
      pp.thole_a = pol_thole_a;
      pp.cp_factor = pol_cp_factor;
      pp.self_energy = pol_self_energy;
      pp.coords = d_pol_coords.data();
      pp.alpha = d_pol_alpha.data();
      pp.mu_ind = d_pol_mu_ind.data();
      pp.E_mean = has_pol_e_mean ? d_pol_E_mean.data() : nullptr;
      pp.E_nuc = !spec_empty_buf(d_pol_E_nuc) ? d_pol_E_nuc.data() : nullptr;

      fde_polarizable_potential_kernel<T><<<blocks, kThreads, smem_bytes, ctx.stream()>>>(
          B, ne, use_smem, d_R_b_x_d, pp, /*accumulate=*/true,
          v64_ptr, d_v_t_inout, d_v_ei_t_inout);
    }
  }

 private:
  template <typename U>
  static bool spec_empty_buf(const DeviceBuffer<U>& b) noexcept {
    return b.size() == 0;
  }
};

}  // namespace

// =============================================================================
// `GpuLocalEnergy<T>` Implementation
// =============================================================================

template <typename T>
struct GpuLocalEnergy<T>::Impl {
  std::shared_ptr<void> cpu_eval_erased;
  SystemSpec eff_sys{};
  ham::PPOptions nl_pp_opts{};
  bool has_metric_mass = false;
  bool has_nonlocal_ecp = false;

  int ne = 0;
  int na = 0;
  bool pbc_enabled = false;
  double v_ii_obc = 0.0;

  DeviceBuffer<double> d_atom_coords;
  DeviceBuffer<double> d_atom_charges;
  DeviceBuffer<int> d_atom_replaces_coulomb;
  DeviceBuffer<int> d_atom_to_local_ecp;

  // LocalECP
  DeviceBuffer<DevLocalECPAtom> d_loc_ecp_atoms;
  DeviceBuffer<DevExpGroup> d_loc_ecp_groups;
  DeviceBuffer<DevHigherPower> d_loc_ecp_higher;

  // PH
  int n_ph_atoms = 0;
  int ph_pad_cols = 0;
  int ph_n_grid = 1;
  double ph_inv_dr = 1000.0;
  int n_ph_shifts = 0;
  DeviceBuffer<DevPHAtom> d_ph_atoms;
  DeviceBuffer<double> d_ph_v_loc_padded;
  DeviceBuffer<double> d_ph_v_l2_padded;
  DeviceBuffer<double> d_ph_shifts;

  // GenECP Mass & GenErf Local
  int n_gen_mass_atoms = 0;
  int n_gen_shifts = 0;
  DeviceBuffer<DevGenMassAtom> d_gen_mass_atoms;
  DeviceBuffer<DevGenSharedExp> d_gen_groups;
  DeviceBuffer<double> d_gen_poly_coeffs;
  DeviceBuffer<double> d_gen_shifts;

  int n_gen_erf_atoms = 0;
  DeviceBuffer<DevGenErfAtom> d_gen_erf_atoms;
  DeviceBuffer<DevGenErfTerm> d_gen_erf_terms;

  // PBC Ewald
  double ew_gamma = 0.0;
  double ew_v_ii = 0.0;
  double ew_v_ei_const = 0.0;
  double ew_v_ee_const = 0.0;
  int n_ew_shifts = 0;
  int num_g = 0;
  DeviceBuffer<double> d_A_lll;
  DeviceBuffer<double> d_inv_A_lll;
  DeviceBuffer<double> d_ew_shifts;
  DeviceBuffer<double> d_g_vecs;
  DeviceBuffer<double> d_g_weights;
  DeviceBuffer<double> d_s_ion_re;
  DeviceBuffer<double> d_s_ion_im;
  DeviceBuffer<DevEwaldAtomHook> d_ewald_atom_hooks;
  DeviceBuffer<double> d_ewald_hook_shifts;

  // Nonlocal ECP
  int n_nl_atoms = 0;
  int n_nl_img = 1;
  int outer_rule_idx = 0;
  int max_rule_nq = 1;
  DeviceBuffer<DevNlAtom> d_nl_atoms;
  DeviceBuffer<DevNlGaussianTerm> d_nl_terms;
  DeviceBuffer<DevQuadRule> d_quad_rules;
  DeviceBuffer<double> d_quad_pts;
  DeviceBuffer<double> d_quad_weights;
  DeviceBuffer<double> d_nl_shifts;

  // Frozen Density Embedding (FDE)
  DevFDEState<T> fde;

  // Relativistic ZORA
  bool zora_active = false;
  int zora_potential_kind = 0;
  int zora_so_screening = 0;
  double zora_c = 137.035999084;
  double zora_mapa_p = 8.0;
  DeviceBuffer<double> d_zora_yukawa_amps;
  DeviceBuffer<double> d_zora_yukawa_alphas;
};

namespace {
struct ExtractedGuard {
  detail::ExtractedHamTables* p = nullptr;
  ~ExtractedGuard() { detail::free_extracted_tables(p); }
};
}  // namespace

template <typename T>
GpuLocalEnergy<T>::GpuLocalEnergy(const SystemSpec& sys) {
  ExtractedGuard g{detail::make_extracted_from_sys(sys)};
  init_from_extracted(g.p);
}

template <typename T>
GpuLocalEnergy<T>::GpuLocalEnergy(const SystemSpec& sys, const ham::HamiltonianOptions& opts) {
  ExtractedGuard g{detail::make_extracted_from_opts(sys, opts)};
  init_from_extracted(g.p);
}

template <typename T>
GpuLocalEnergy<T>::GpuLocalEnergy(const SystemSpec& sys,
                                  const ham::PPOptions& pp_opts,
                                  const std::string& pp_type,
                                  const std::vector<std::string>& pp_symbols) {
  ExtractedGuard g{detail::make_extracted_from_pp(sys, pp_opts, pp_type, pp_symbols)};
  init_from_extracted(g.p);
}

template <typename T>
GpuLocalEnergy<T>::GpuLocalEnergy(const ham::LocalEnergyEvaluator& cpu_eval) {
  ExtractedGuard g{detail::make_extracted_from_eval(cpu_eval)};
  init_from_extracted(g.p);
}

template <typename T>
GpuLocalEnergy<T>::~GpuLocalEnergy() = default;

template <typename T>
GpuLocalEnergy<T>::GpuLocalEnergy(GpuLocalEnergy&&) noexcept = default;

template <typename T>
GpuLocalEnergy<T>& GpuLocalEnergy<T>::operator=(GpuLocalEnergy&&) noexcept = default;

template <typename T>
const SystemSpec& GpuLocalEnergy<T>::effective_system() const noexcept {
  return impl_->eff_sys;
}

template <typename T>
const ham::LocalEnergyEvaluator& GpuLocalEnergy<T>::cpu_evaluator() const noexcept {
  return *static_cast<const ham::LocalEnergyEvaluator*>(impl_->cpu_eval_erased.get());
}

template <typename T>
std::size_t GpuLocalEnergy<T>::num_electrons() const noexcept {
  return impl_->eff_sys.num_electrons();
}

template <typename T>
std::size_t GpuLocalEnergy<T>::coord_dim() const noexcept {
  return impl_->eff_sys.coord_dim();
}

template <typename T>
bool GpuLocalEnergy<T>::is_pbc() const noexcept {
  return impl_->pbc_enabled;
}

template <typename T>
bool GpuLocalEnergy<T>::has_metric_mass() const noexcept {
  return impl_->has_metric_mass;
}

template <typename T>
bool GpuLocalEnergy<T>::has_zora() const noexcept {
  return impl_->zora_active;
}

template <typename T>
bool GpuLocalEnergy<T>::has_nonlocal_ecp() const noexcept {
  return impl_->has_nonlocal_ecp;
}

template <typename T>
bool GpuLocalEnergy<T>::has_fde() const noexcept {
  return impl_->fde.enabled;
}

template <typename T>
double GpuLocalEnergy<T>::nuclear_repulsion() const noexcept {
  return impl_->v_ii_obc;
}

template <typename T>
void GpuLocalEnergy<T>::init_from_extracted(void* extracted_ptr) {
  static_assert(sizeof(detail::BridgeExpGroup) == sizeof(DevExpGroup));
  static_assert(sizeof(detail::BridgeHigherPower) == sizeof(DevHigherPower));
  static_assert(sizeof(detail::BridgeLocalECPAtom) == sizeof(DevLocalECPAtom));
  static_assert(sizeof(detail::BridgePHAtom) == sizeof(DevPHAtom));
  static_assert(sizeof(detail::BridgeGenSharedExp) == sizeof(DevGenSharedExp));
  static_assert(sizeof(detail::BridgeGenMassAtom) == sizeof(DevGenMassAtom));
  static_assert(sizeof(detail::BridgeGenErfTerm) == sizeof(DevGenErfTerm));
  static_assert(sizeof(detail::BridgeGenErfAtom) == sizeof(DevGenErfAtom));
  static_assert(sizeof(detail::BridgeEwaldAtomHook) == sizeof(DevEwaldAtomHook));
  static_assert(sizeof(detail::BridgeNlGaussianTerm) == sizeof(DevNlGaussianTerm));
  static_assert(sizeof(detail::BridgeNlAtom) == sizeof(DevNlAtom));
  static_assert(sizeof(detail::BridgeQuadRule) == sizeof(DevQuadRule));

  auto& ex = *static_cast<detail::ExtractedHamTables*>(extracted_ptr);
  impl_ = std::make_unique<Impl>();
  impl_->cpu_eval_erased = std::move(ex.cpu_eval_erased);
  impl_->eff_sys = std::move(ex.eff_sys);
  impl_->nl_pp_opts = std::move(ex.nl_pp_opts);
  impl_->has_metric_mass = ex.has_metric_mass;
  impl_->has_nonlocal_ecp = ex.has_nonlocal_ecp;
  impl_->ne = static_cast<int>(impl_->eff_sys.num_electrons());
  impl_->na = static_cast<int>(impl_->eff_sys.atoms.size());
  impl_->pbc_enabled = ex.pbc_enabled;
  impl_->v_ii_obc = ex.v_ii_obc;

  if (!ex.atom_coords.empty()) impl_->d_atom_coords.upload(ex.atom_coords.data(), ex.atom_coords.size());
  if (!ex.atom_charges.empty()) impl_->d_atom_charges.upload(ex.atom_charges.data(), ex.atom_charges.size());
  if (!ex.atom_replaces_coulomb.empty()) {
    impl_->d_atom_replaces_coulomb.upload(ex.atom_replaces_coulomb.data(), ex.atom_replaces_coulomb.size());
  }
  if (!ex.atom_to_local_ecp.empty()) {
    impl_->d_atom_to_local_ecp.upload(ex.atom_to_local_ecp.data(), ex.atom_to_local_ecp.size());
  }

  if (!ex.loc_ecp_atoms.empty()) {
    impl_->d_loc_ecp_atoms.upload(
        reinterpret_cast<const DevLocalECPAtom*>(ex.loc_ecp_atoms.data()), ex.loc_ecp_atoms.size());
  }
  if (!ex.loc_ecp_groups.empty()) {
    impl_->d_loc_ecp_groups.upload(
        reinterpret_cast<const DevExpGroup*>(ex.loc_ecp_groups.data()), ex.loc_ecp_groups.size());
  }
  if (!ex.loc_ecp_higher.empty()) {
    impl_->d_loc_ecp_higher.upload(
        reinterpret_cast<const DevHigherPower*>(ex.loc_ecp_higher.data()), ex.loc_ecp_higher.size());
  }

  impl_->n_ph_atoms = ex.n_ph_atoms;
  impl_->ph_pad_cols = ex.ph_pad_cols;
  impl_->ph_n_grid = ex.ph_n_grid;
  impl_->ph_inv_dr = ex.ph_inv_dr;
  impl_->n_ph_shifts = ex.n_ph_shifts;
  if (!ex.ph_atoms.empty()) {
    impl_->d_ph_atoms.upload(
        reinterpret_cast<const DevPHAtom*>(ex.ph_atoms.data()), ex.ph_atoms.size());
  }
  if (!ex.ph_v_loc_padded.empty()) impl_->d_ph_v_loc_padded.upload(ex.ph_v_loc_padded.data(), ex.ph_v_loc_padded.size());
  if (!ex.ph_v_l2_padded.empty()) impl_->d_ph_v_l2_padded.upload(ex.ph_v_l2_padded.data(), ex.ph_v_l2_padded.size());
  if (!ex.ph_shifts.empty()) impl_->d_ph_shifts.upload(ex.ph_shifts.data(), ex.ph_shifts.size());

  impl_->n_gen_mass_atoms = ex.n_gen_mass_atoms;
  impl_->n_gen_shifts = ex.n_gen_shifts;
  if (!ex.gen_mass_atoms.empty()) {
    impl_->d_gen_mass_atoms.upload(
        reinterpret_cast<const DevGenMassAtom*>(ex.gen_mass_atoms.data()), ex.gen_mass_atoms.size());
  }
  if (!ex.gen_groups.empty()) {
    impl_->d_gen_groups.upload(
        reinterpret_cast<const DevGenSharedExp*>(ex.gen_groups.data()), ex.gen_groups.size());
  }
  if (!ex.gen_poly_coeffs.empty()) impl_->d_gen_poly_coeffs.upload(ex.gen_poly_coeffs.data(), ex.gen_poly_coeffs.size());
  if (!ex.gen_shifts.empty()) impl_->d_gen_shifts.upload(ex.gen_shifts.data(), ex.gen_shifts.size());

  impl_->n_gen_erf_atoms = ex.n_gen_erf_atoms;
  if (!ex.gen_erf_atoms.empty()) {
    impl_->d_gen_erf_atoms.upload(
        reinterpret_cast<const DevGenErfAtom*>(ex.gen_erf_atoms.data()), ex.gen_erf_atoms.size());
  }
  if (!ex.gen_erf_terms.empty()) {
    impl_->d_gen_erf_terms.upload(
        reinterpret_cast<const DevGenErfTerm*>(ex.gen_erf_terms.data()), ex.gen_erf_terms.size());
  }

  if (impl_->pbc_enabled) {
    impl_->ew_gamma = ex.ew_gamma;
    impl_->ew_v_ii = ex.ew_v_ii;
    impl_->ew_v_ei_const = ex.ew_v_ei_const;
    impl_->ew_v_ee_const = ex.ew_v_ee_const;
    impl_->n_ew_shifts = ex.n_ew_shifts;
    impl_->num_g = ex.num_g;
    impl_->d_A_lll.upload(ex.A_lll.data(), 9);
    impl_->d_inv_A_lll.upload(ex.inv_A_lll.data(), 9);
    if (!ex.ew_shifts.empty()) impl_->d_ew_shifts.upload(ex.ew_shifts.data(), ex.ew_shifts.size());
    if (!ex.g_vecs.empty()) {
      impl_->d_g_vecs.upload(ex.g_vecs.data(), ex.g_vecs.size());
      impl_->d_g_weights.upload(ex.g_weights.data(), ex.g_weights.size());
      impl_->d_s_ion_re.upload(ex.s_ion_re.data(), ex.s_ion_re.size());
      impl_->d_s_ion_im.upload(ex.s_ion_im.data(), ex.s_ion_im.size());
    }
    if (!ex.ewald_atom_hooks.empty()) {
      impl_->d_ewald_atom_hooks.upload(
          reinterpret_cast<const DevEwaldAtomHook*>(ex.ewald_atom_hooks.data()), ex.ewald_atom_hooks.size());
    }
    if (!ex.ewald_hook_shifts.empty()) {
      impl_->d_ewald_hook_shifts.upload(ex.ewald_hook_shifts.data(), ex.ewald_hook_shifts.size());
    }
  }

  impl_->n_nl_atoms = ex.n_nl_atoms;
  impl_->n_nl_img = ex.n_nl_img;
  impl_->outer_rule_idx = ex.outer_rule_idx;
  impl_->max_rule_nq = ex.max_rule_nq;
  if (!ex.nl_atoms.empty()) {
    impl_->d_nl_atoms.upload(
        reinterpret_cast<const DevNlAtom*>(ex.nl_atoms.data()), ex.nl_atoms.size());
  }
  if (!ex.nl_terms.empty()) {
    impl_->d_nl_terms.upload(
        reinterpret_cast<const DevNlGaussianTerm*>(ex.nl_terms.data()), ex.nl_terms.size());
  }
  if (!ex.quad_rules.empty()) {
    impl_->d_quad_rules.upload(
        reinterpret_cast<const DevQuadRule*>(ex.quad_rules.data()), ex.quad_rules.size());
  }
  if (!ex.quad_pts.empty()) impl_->d_quad_pts.upload(ex.quad_pts.data(), ex.quad_pts.size());
  if (!ex.quad_weights.empty()) impl_->d_quad_weights.upload(ex.quad_weights.data(), ex.quad_weights.size());
  if (!ex.nl_shifts.empty()) impl_->d_nl_shifts.upload(ex.nl_shifts.data(), ex.nl_shifts.size());

  if (ex.fde_enabled) {
    impl_->fde.upload(ex.fde_spec, &impl_->eff_sys);
  }

  impl_->zora_active = ex.zora_active;
  impl_->zora_potential_kind = ex.zora_potential_kind;
  impl_->zora_so_screening = ex.zora_so_screening;
  impl_->zora_c = ex.zora_c;
  impl_->zora_mapa_p = ex.zora_mapa_p;
  if (!ex.zora_yukawa_amps.empty()) {
    impl_->d_zora_yukawa_amps.upload(ex.zora_yukawa_amps.data(), ex.zora_yukawa_amps.size());
  }
  if (!ex.zora_yukawa_alphas.empty()) {
    impl_->d_zora_yukawa_alphas.upload(ex.zora_yukawa_alphas.data(), ex.zora_yukawa_alphas.size());
  }
}

template <typename T>
void GpuLocalEnergy<T>::update_fde(CudaContext& ctx, const ham::FDEPotentialSpec& spec) {
  if (impl_->pbc_enabled && spec.enabled()) {
    throw std::invalid_argument(
        "GpuLocalEnergy::update_fde: FDE embedding potential is only supported for OBC (!pbc.enabled)");
  }
  detail::update_erased_cpu_eval_fde(impl_->cpu_eval_erased, spec);
  impl_->fde.upload(spec, &impl_->eff_sys, ctx.stream());
}

template <typename T>
void GpuLocalEnergy<T>::update_fde(const ham::FDEPotentialSpec& spec) {
  if (impl_->pbc_enabled && spec.enabled()) {
    throw std::invalid_argument(
        "GpuLocalEnergy::update_fde: FDE embedding potential is only supported for OBC (!pbc.enabled)");
  }
  detail::update_erased_cpu_eval_fde(impl_->cpu_eval_erased, spec);
  impl_->fde.upload(spec, &impl_->eff_sys, nullptr);
}

template <typename T>
void GpuLocalEnergy<T>::eval_local_potentials_batch(CudaContext& ctx,
                                                    std::size_t batch_size,
                                                    const T* d_R_b_x_d,
                                                    T* d_v_local_total_out,
                                                    T* d_v_ee_out,
                                                    T* d_v_ei_out) const {
  if (batch_size == 0) return;
  const unsigned int threads = 256;  // 8 warps (= 8 walkers) per block
  const unsigned int blocks = static_cast<unsigned int>((batch_size * 32ULL + threads - 1) / threads);

  if (!impl_->pbc_enabled) {
    DeviceArenaScope scope(ctx.arena());
    double* d_v_tot_f64 =
        (impl_->fde.enabled && d_v_local_total_out != nullptr) ? ctx.arena().alloc<double>(batch_size) : nullptr;
    const std::size_t smem_need =
        4 * static_cast<std::size_t>(std::max(impl_->na, 0)) * sizeof(double) +
        3 * static_cast<std::size_t>(std::max(impl_->ne, 0)) * sizeof(T);
    constexpr std::size_t kStaticSmemReserve = 256;
    const std::size_t max_optin_smem =
        std::max(ctx.props().shared_mem_per_block, ctx.props().shared_mem_per_block_optin);
    if (impl_->ne >= 64 && smem_need + kStaticSmemReserve <= max_optin_smem) {
      if (smem_need + kStaticSmemReserve > ctx.props().shared_mem_per_block) {
        FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
            obc_local_potentials_cta_smem_kernel<T>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_need)));
      }
      const unsigned int cta_blocks =
          static_cast<unsigned int>(std::min<std::size_t>(batch_size, 1048576ULL));
      obc_local_potentials_cta_smem_kernel<T><<<cta_blocks, threads, smem_need, ctx.stream()>>>(
          batch_size, impl_->ne, impl_->na, d_R_b_x_d,
          impl_->d_atom_coords.data(), impl_->d_atom_charges.data(),
          impl_->d_atom_replaces_coulomb.data(), impl_->d_atom_to_local_ecp.data(),
          impl_->d_loc_ecp_atoms.data(), impl_->d_loc_ecp_groups.data(), impl_->d_loc_ecp_higher.data(),
          impl_->n_ph_atoms, impl_->d_ph_atoms.data(), impl_->d_ph_v_loc_padded.data(),
          impl_->ph_pad_cols, impl_->ph_n_grid, impl_->ph_inv_dr,
          impl_->n_gen_erf_atoms, impl_->d_gen_erf_atoms.data(), impl_->d_gen_erf_terms.data(),
          impl_->v_ii_obc, vee_scale_, vee_soft_eps_ * vee_soft_eps_,
          d_v_tot_f64, d_v_local_total_out, d_v_ee_out, d_v_ei_out);
    } else {
      obc_local_potentials_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
          batch_size, impl_->ne, impl_->na, d_R_b_x_d,
          impl_->d_atom_coords.data(), impl_->d_atom_charges.data(),
          impl_->d_atom_replaces_coulomb.data(), impl_->d_atom_to_local_ecp.data(),
          impl_->d_loc_ecp_atoms.data(), impl_->d_loc_ecp_groups.data(), impl_->d_loc_ecp_higher.data(),
          impl_->n_ph_atoms, impl_->d_ph_atoms.data(), impl_->d_ph_v_loc_padded.data(),
          impl_->ph_pad_cols, impl_->ph_n_grid, impl_->ph_inv_dr,
          impl_->n_gen_erf_atoms, impl_->d_gen_erf_atoms.data(), impl_->d_gen_erf_terms.data(),
          impl_->v_ii_obc, vee_scale_, vee_soft_eps_ * vee_soft_eps_,
          d_v_tot_f64, d_v_local_total_out, d_v_ee_out, d_v_ei_out);
    }
    if (impl_->fde.enabled) {
      impl_->fde.eval(ctx, batch_size, impl_->ne, d_R_b_x_d,
                      /*include_const_energy=*/true, /*accumulate=*/true,
                      d_v_tot_f64, d_v_local_total_out, d_v_ei_out);
    }
  } else {
    pbc_ewald_local_potentials_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
        batch_size, impl_->ne, impl_->na, d_R_b_x_d,
        impl_->d_atom_coords.data(), impl_->d_atom_charges.data(),
        impl_->d_A_lll.data(), impl_->d_inv_A_lll.data(),
        impl_->ew_gamma, impl_->ew_v_ii, impl_->ew_v_ei_const, impl_->ew_v_ee_const,
        impl_->n_ew_shifts, impl_->d_ew_shifts.data(),
        impl_->num_g, impl_->d_g_vecs.data(), impl_->d_g_weights.data(),
        impl_->d_s_ion_re.data(), impl_->d_s_ion_im.data(),
        impl_->d_ewald_atom_hooks.data(), impl_->d_ewald_hook_shifts.data(),
        impl_->d_loc_ecp_atoms.data(), impl_->d_loc_ecp_groups.data(), impl_->d_loc_ecp_higher.data(),
        impl_->d_ph_atoms.data(), impl_->d_ph_v_loc_padded.data(),
        impl_->ph_pad_cols, impl_->ph_n_grid, impl_->ph_inv_dr,
        impl_->d_gen_erf_atoms.data(), impl_->d_gen_erf_terms.data(),
        vee_scale_, vee_soft_eps_ * vee_soft_eps_,
        nullptr, d_v_local_total_out, d_v_ee_out, d_v_ei_out);
  }
}

template <typename T>
void GpuLocalEnergy<T>::eval_fde_batch(CudaContext& ctx,
                                       std::size_t batch_size,
                                       const T* d_R_b_x_d,
                                       T* d_v_fde_out,
                                       bool include_const_energy,
                                       int n_alpha_override) const {
  if (batch_size == 0 || d_v_fde_out == nullptr) return;
  impl_->fde.eval(ctx, batch_size, impl_->ne, d_R_b_x_d,
                  include_const_energy, /*accumulate=*/false,
                  nullptr, d_v_fde_out, nullptr, n_alpha_override);
}

template <typename T>
void GpuLocalEnergy<T>::eval_metric_chol_and_drift_batch(CudaContext& ctx,
                                                         std::size_t batch_size,
                                                         const T* d_R_b_x_d,
                                                         T* d_metric_chol_LT_out,
                                                         T* d_drift_b_out,
                                                         double* d_u_vec_f64_out) const {
  if (batch_size == 0 || impl_->ne == 0) return;
  const std::size_t total = batch_size * static_cast<std::size_t>(impl_->ne);
  const unsigned int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
  if (impl_->zora_active) {
    compute_zora_fields_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
        batch_size, impl_->ne, impl_->na, d_R_b_x_d,
        impl_->d_atom_coords.data(), impl_->d_atom_charges.data(),
        impl_->zora_potential_kind, impl_->zora_so_screening,
        impl_->zora_c, impl_->zora_mapa_p,
        impl_->d_zora_yukawa_amps.data(), impl_->d_zora_yukawa_alphas.data(),
        d_metric_chol_LT_out, d_drift_b_out, d_u_vec_f64_out,
        nullptr, nullptr, nullptr);
    return;
  }
  compute_metric_chol_and_u_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
      batch_size, impl_->ne, d_R_b_x_d, impl_->d_atom_coords.data(),
      impl_->pbc_enabled, impl_->d_A_lll.data(), impl_->d_inv_A_lll.data(),
      impl_->n_gen_mass_atoms, impl_->d_gen_mass_atoms.data(), impl_->d_gen_groups.data(),
      impl_->d_gen_poly_coeffs.data(), impl_->n_gen_shifts, impl_->d_gen_shifts.data(),
      impl_->n_ph_atoms, impl_->d_ph_atoms.data(), impl_->d_ph_v_l2_padded.data(),
      impl_->ph_pad_cols, impl_->ph_n_grid, impl_->ph_inv_dr,
      impl_->n_ph_shifts, impl_->d_ph_shifts.data(),
      d_metric_chol_LT_out, d_drift_b_out, d_u_vec_f64_out);
}

template <typename T>
void GpuLocalEnergy<T>::eval_zora_fields_batch(CudaContext& ctx,
                                               std::size_t batch_size,
                                               const T* d_R_b_x_d,
                                               double* d_k_ne_f64_out,
                                               double* d_grad_k_3ne_f64_out,
                                               double* d_w_so_3ne_f64_out) const {
  if (batch_size == 0 || impl_->ne == 0 || !impl_->zora_active) return;
  const std::size_t total = batch_size * static_cast<std::size_t>(impl_->ne);
  const unsigned int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
  compute_zora_fields_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
      batch_size, impl_->ne, impl_->na, d_R_b_x_d,
      impl_->d_atom_coords.data(), impl_->d_atom_charges.data(),
      impl_->zora_potential_kind, impl_->zora_so_screening,
      impl_->zora_c, impl_->zora_mapa_p,
      impl_->d_zora_yukawa_amps.data(), impl_->d_zora_yukawa_alphas.data(),
      nullptr, nullptr, nullptr,
      d_k_ne_f64_out, d_grad_k_3ne_f64_out, d_w_so_3ne_f64_out);
}

template <typename T>
void GpuLocalEnergy<T>::eval_scaled_zora_d_ibp_batch(CudaContext& ctx,
                                                     std::size_t batch_size,
                                                     const T* d_R_b_x_d,
                                                     const T* d_grad_re_b_x_d,
                                                     const T* d_grad_im_b_x_d,
                                                     T* d_d_ibp_out) const {
  if (batch_size == 0 || d_d_ibp_out == nullptr) return;
  if (!impl_->zora_active || impl_->ne == 0 || d_grad_re_b_x_d == nullptr) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_d_ibp_out, 0, batch_size * sizeof(T), ctx.stream()));
    return;
  }
  DeviceArenaScope scope(ctx.arena());
  double* d_k = ctx.arena().alloc<double>(batch_size * static_cast<std::size_t>(impl_->ne));
  eval_zora_fields_batch(ctx, batch_size, d_R_b_x_d, d_k, nullptr, nullptr);
  compute_scaled_zora_d_ibp_kernel<T>
      <<<static_cast<unsigned int>((batch_size + 255) / 256), 256, 0, ctx.stream()>>>(
          batch_size, impl_->ne, impl_->zora_c, d_k, d_grad_re_b_x_d, d_grad_im_b_x_d, d_d_ibp_out);
}

template <typename T>
void GpuLocalEnergy<T>::eval_scaled_zora_d_op_batch(CudaContext& ctx,
                                                    std::size_t batch_size,
                                                    const T* d_R_b_x_d,
                                                    const GpuJetBatchFn<T>& jet_fn,
                                                    T* d_d_op_out) const {
  if (batch_size == 0 || d_d_op_out == nullptr) return;
  if (!impl_->zora_active || impl_->ne == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_d_op_out, 0, batch_size * sizeof(T), ctx.stream()));
    return;
  }
  const std::size_t ne = static_cast<std::size_t>(impl_->ne);
  const std::size_t D = 3 * ne;
  const std::size_t total_e = batch_size * ne;

  DeviceArenaScope scope(ctx.arena());
  double* d_k = ctx.arena().alloc<double>(total_e);
  double* d_gk = ctx.arena().alloc<double>(batch_size * D);
  eval_zora_fields_batch(ctx, batch_size, d_R_b_x_d, d_k, d_gk, nullptr);

  T* d_chol_D = ctx.arena().alloc<T>(total_e * 9);
  double* d_u_D = ctx.arena().alloc<double>(batch_size * D);
  build_scaled_zora_d_chol_u_kernel<T>
      <<<static_cast<unsigned int>((total_e + 255) / 256), 256, 0, ctx.stream()>>>(
          total_e, impl_->zora_c, d_k, d_gk, d_chol_D, d_u_D);

  T* d_s = ctx.arena().alloc<T>(batch_size);
  T* d_la = ctx.arena().alloc<T>(batch_size);
  T* d_gt = ctx.arena().alloc<T>(batch_size * D);
  T* d_lap = ctx.arena().alloc<T>(batch_size);
  jet_fn(ctx, batch_size, d_R_b_x_d, d_s, d_la, d_gt, d_lap, d_chol_D);

  assemble_kinetic_and_local_kernel<T>
      <<<static_cast<unsigned int>((batch_size + 255) / 256), 256, 0, ctx.stream()>>>(
          batch_size, static_cast<int>(D), /*has_metric=*/true, d_gt, d_lap, d_u_D,
          nullptr, nullptr, d_d_op_out);
}

namespace {

template <typename T>
void eval_nonlocal_ecp_internal(CudaContext& ctx,
                                std::size_t batch_size,
                                int ne,
                                int n_nl_atoms,
                                int n_nl_img,
                                int outer_rule_idx,
                                int max_rule_nq,
                                std::size_t max_ecp_quad_batch,
                                const ham::PPOptions& pp_opts,
                                const T* d_R_b_x_d,
                                const T* d_denom_sign,
                                const T* d_denom_log_abs,
                                const double* d_atom_coords,
                                bool pbc_enabled,
                                const double* d_A_lll,
                                const double* d_inv_A_lll,
                                const double* d_nl_shifts,
                                const DevNlAtom* d_nl_atoms,
                                const DevNlGaussianTerm* d_nl_terms,
                                const DevQuadRule* d_quad_rules,
                                const double* d_quad_pts,
                                const double* d_quad_weights,
                                const GpuLogPsiBatchFn<T>& log_psi_fn,
                                std::uint64_t base_seed,
                                std::uint64_t step,
                                const double* d_fixed_so3_rotations_f64,
                                double* d_v_nl_f64_out,
                                T* d_v_nl_t_out,
                                const GpuSingleElectronBatchFn<T>& se_fn = {}) {
  if (batch_size == 0) return;
  if (n_nl_atoms <= 0 || ne <= 0) {
    if (d_v_nl_f64_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_nl_f64_out, 0, batch_size * sizeof(double), ctx.stream()));
    }
    if (d_v_nl_t_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_nl_t_out, 0, batch_size * sizeof(T), ctx.stream()));
    }
    return;
  }

  const std::size_t pairs_per_w = static_cast<std::size_t>(ne * n_nl_atoms * n_nl_img);
  const std::size_t total_cand = batch_size * pairs_per_w;
  const std::size_t D = static_cast<std::size_t>(3 * ne);

  DeviceArenaScope scope(ctx.arena());
  int* d_active_flags = ctx.arena().alloc<int>(total_cand);
  std::size_t* d_active_prefix = ctx.arena().alloc<std::size_t>(total_cand + 1);
  DevActiveNlPair* d_cand_pairs = ctx.arena().alloc<DevActiveNlPair>(total_cand);

  constexpr unsigned int kThreads = 256;
  const unsigned int cand_blocks = static_cast<unsigned int>((total_cand + kThreads - 1) / kThreads);
  prescreen_nonlocal_pairs_kernel<T><<<cand_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, ne, n_nl_atoms, n_nl_img, d_R_b_x_d, d_denom_sign, d_denom_log_abs,
      d_atom_coords, pbc_enabled, d_A_lll, d_inv_A_lll, d_nl_shifts,
      d_nl_atoms, d_nl_terms, d_quad_rules,
      pp_opts.cutoff_tol, pp_opts.adaptive_quad, outer_rule_idx,
      pp_opts.adaptive_v_threshold, pp_opts.russian_roulette_tol,
      d_fixed_so3_rotations_f64 != nullptr, base_seed, step,
      d_active_flags, d_cand_pairs);

  exclusive_scan_int_to_size_t(ctx, d_active_flags, d_active_prefix, total_cand);

  std::size_t* h_count = ctx.staging_ptr<std::size_t>(2);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_count, d_active_prefix + total_cand, sizeof(std::size_t), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  const std::size_t m_active = h_count[0];

  if (m_active == 0) {
    if (d_v_nl_f64_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_nl_f64_out, 0, batch_size * sizeof(double), ctx.stream()));
    }
    if (d_v_nl_t_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_nl_t_out, 0, batch_size * sizeof(T), ctx.stream()));
    }
    return;
  }

  DevActiveNlPair* d_active_pairs = ctx.arena().alloc<DevActiveNlPair>(m_active);
  int* d_active_nq = ctx.arena().alloc<int>(m_active);
  std::size_t* d_quad_offsets = ctx.arena().alloc<std::size_t>(m_active + 1);
  double* d_pair_vnl = ctx.arena().alloc<double>(m_active);

  compact_active_pairs_kernel<<<cand_blocks, kThreads, 0, ctx.stream()>>>(
      total_cand, d_active_flags, d_active_prefix, d_cand_pairs, d_active_pairs, d_active_nq);
  exclusive_scan_int_to_size_t(ctx, d_active_nq, d_quad_offsets, m_active);

  if (se_fn) {
    DeviceArenaScope se_scope(ctx.arena());
    int* d_is_new_group = ctx.arena().alloc<int>(m_active);
    std::size_t* d_group_prefix = ctx.arena().alloc<std::size_t>(m_active + 1);
    const unsigned int m_blocks = static_cast<unsigned int>((m_active + kThreads - 1) / kThreads);
    mark_se_group_starts_kernel<<<m_blocks, kThreads, 0, ctx.stream()>>>(
        m_active, d_active_pairs, d_is_new_group);
    exclusive_scan_int_to_size_t(ctx, d_is_new_group, d_group_prefix, m_active);

    std::size_t* h_meta = ctx.staging_ptr<std::size_t>(2);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        h_meta + 0, d_quad_offsets + m_active, sizeof(std::size_t),
        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        h_meta + 1, d_group_prefix + m_active, sizeof(std::size_t),
        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    const std::size_t total_nq = h_meta[0];
    const std::size_t num_groups = h_meta[1];

    if (total_nq > 0 && num_groups > 0 && total_nq <= (1ULL << 30)) {
      int* d_group_walker = ctx.arena().alloc<int>(num_groups);
      int* d_group_elec = ctx.arena().alloc<int>(num_groups);
      int* d_group_q_offsets = ctx.arena().alloc<int>(num_groups + 1);
      int* d_move_group = ctx.arena().alloc<int>(total_nq);
      T* d_move_pos_3 = ctx.arena().alloc<T>(total_nq * 3);
      double* d_cos_theta = ctx.arena().alloc<double>(total_nq);
      T* d_quad_sign = ctx.arena().alloc<T>(total_nq);
      T* d_quad_log_abs = ctx.arena().alloc<T>(total_nq);

      build_se_groups_and_moves_kernel<T><<<m_blocks, kThreads, 0, ctx.stream()>>>(
          m_active, num_groups, ne, pairs_per_w, d_R_b_x_d, d_active_pairs,
          d_quad_offsets, d_is_new_group, d_group_prefix,
          d_quad_rules, d_quad_pts, d_fixed_so3_rotations_f64, base_seed, step,
          d_group_walker, d_group_elec, d_group_q_offsets,
          d_move_group, d_move_pos_3, d_cos_theta);

      se_fn(ctx, batch_size, d_R_b_x_d, num_groups, total_nq,
            d_group_walker, d_group_elec, d_group_q_offsets,
            d_move_group, d_move_pos_3, d_quad_sign, d_quad_log_abs);

      reduce_nonlocal_pairs_kernel<T><<<m_blocks, kThreads, 0, ctx.stream()>>>(
          0, m_active, 0, d_active_pairs, d_quad_offsets, d_nl_atoms, d_quad_rules,
          d_quad_weights, d_denom_sign, d_denom_log_abs, d_quad_sign, d_quad_log_abs,
          d_cos_theta, pp_opts.use_expm1_centering, pp_opts.log_ratio_clip, d_pair_vnl);

      const unsigned int w_blocks = static_cast<unsigned int>((batch_size + kThreads - 1) / kThreads);
      sum_walker_nonlocal_ecp_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
          batch_size, pairs_per_w, d_active_prefix, d_pair_vnl, d_v_nl_f64_out, d_v_nl_t_out);
      return;
    }
  }

  const std::size_t max_pairs_per_chunk =
      std::max<std::size_t>(1, max_ecp_quad_batch / static_cast<std::size_t>(std::max(1, max_rule_nq)));

  // Download all `m_active + 1` quadrature prefix offsets in ONE single sync before the chunk loop,
  // copying out of `ctx.staging_ptr` so `log_psi_fn` callbacks cannot overwrite or reallocate it:
  std::vector<std::size_t> h_offsets(m_active + 1, 0);
  {
    std::size_t* h_offsets_stg = ctx.staging_ptr<std::size_t>(m_active + 1);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(
        h_offsets_stg, d_quad_offsets, (m_active + 1) * sizeof(std::size_t), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    std::memcpy(h_offsets.data(), h_offsets_stg, (m_active + 1) * sizeof(std::size_t));
  }

  for (std::size_t m0 = 0; m0 < m_active; m0 += max_pairs_per_chunk) {
    const std::size_t m1 = std::min(m0 + max_pairs_per_chunk, m_active);
    const std::size_t q_begin = h_offsets[m0];
    const std::size_t q_end = h_offsets[m1];
    const std::size_t chunk_nq = q_end - q_begin;
    if (chunk_nq == 0) continue;

    DeviceArenaScope chunk_scope(ctx.arena());
    T* d_R_quad = ctx.arena().alloc<T>(chunk_nq * D);
    T* d_quad_sign = ctx.arena().alloc<T>(chunk_nq);
    T* d_quad_log_abs = ctx.arena().alloc<T>(chunk_nq);
    double* d_cos_theta = ctx.arena().alloc<double>(chunk_nq);

    const unsigned int m_blocks = static_cast<unsigned int>(((m1 - m0) + kThreads - 1) / kThreads);
    build_nonlocal_quad_positions_kernel<T><<<m_blocks, kThreads, 0, ctx.stream()>>>(
        m0, m1, q_begin, ne, pairs_per_w, d_R_b_x_d, d_active_pairs, d_quad_offsets,
        d_quad_rules, d_quad_pts, d_fixed_so3_rotations_f64, base_seed, step,
        d_R_quad, d_cos_theta);

    log_psi_fn(ctx, chunk_nq, d_R_quad, d_quad_sign, d_quad_log_abs);

    reduce_nonlocal_pairs_kernel<T><<<m_blocks, kThreads, 0, ctx.stream()>>>(
        m0, m1, q_begin, d_active_pairs, d_quad_offsets, d_nl_atoms, d_quad_rules,
        d_quad_weights, d_denom_sign, d_denom_log_abs, d_quad_sign, d_quad_log_abs,
        d_cos_theta, pp_opts.use_expm1_centering, pp_opts.log_ratio_clip, d_pair_vnl);
  }

  const unsigned int w_blocks = static_cast<unsigned int>((batch_size + kThreads - 1) / kThreads);
  sum_walker_nonlocal_ecp_kernel<T><<<w_blocks, kThreads, 0, ctx.stream()>>>(
      batch_size, pairs_per_w, d_active_prefix, d_pair_vnl, d_v_nl_f64_out, d_v_nl_t_out);
}

}  // namespace

template <typename T>
void GpuLocalEnergy<T>::eval_nonlocal_ecp_batch(CudaContext& ctx,
                                                std::size_t batch_size,
                                                const T* d_R_b_x_d,
                                                const T* d_denom_sign,
                                                const T* d_denom_log_abs,
                                                const GpuLogPsiBatchFn<T>& log_psi_fn,
                                                std::uint64_t base_seed,
                                                std::uint64_t step,
                                                T* d_v_nl_out,
                                                const double* d_fixed_so3_rotations_f64,
                                                const GpuSingleElectronBatchFn<T>& se_fn) const {
  eval_nonlocal_ecp_internal<T>(
      ctx, batch_size, impl_->ne, impl_->n_nl_atoms, impl_->n_nl_img,
      impl_->outer_rule_idx, impl_->max_rule_nq, max_ecp_quad_batch_,
      impl_->nl_pp_opts, d_R_b_x_d, d_denom_sign, d_denom_log_abs,
      impl_->d_atom_coords.data(), impl_->pbc_enabled, impl_->d_A_lll.data(), impl_->d_inv_A_lll.data(),
      impl_->d_nl_shifts.data(), impl_->d_nl_atoms.data(), impl_->d_nl_terms.data(),
      impl_->d_quad_rules.data(), impl_->d_quad_pts.data(), impl_->d_quad_weights.data(),
      log_psi_fn, base_seed, step, d_fixed_so3_rotations_f64, nullptr, d_v_nl_out, se_fn);
}

template <typename T>
void GpuLocalEnergy<T>::eval_batch(CudaContext& ctx,
                                   std::size_t batch_size,
                                   const T* d_R_b_x_d,
                                   const GpuJetBatchFn<T>& jet_fn,
                                   const GpuLogPsiBatchFn<T>& log_psi_fn,
                                   std::uint64_t base_seed,
                                   std::uint64_t step,
                                   T* d_E_L_out,
                                   T* d_sign_out,
                                   T* d_log_abs_out,
                                   T* d_grad_r_out,
                                   const double* d_fixed_so3_rotations_f64,
                                   const GpuSingleElectronBatchFn<T>& se_fn) const {
  if (batch_size == 0) return;
  const std::size_t D = coord_dim();
  const bool use_metric = has_metric_mass();
  const bool use_nl = has_nonlocal_ecp();

  DeviceArenaScope scope(ctx.arena());
  T* d_sign = (d_sign_out != nullptr) ? d_sign_out : ctx.arena().alloc<T>(batch_size);
  T* d_log_abs = (d_log_abs_out != nullptr) ? d_log_abs_out : ctx.arena().alloc<T>(batch_size);
  T* d_grad_jet = (d_grad_r_out != nullptr && !use_metric)
                      ? d_grad_r_out
                      : ctx.arena().alloc<T>(batch_size * D);
  T* d_lap = ctx.arena().alloc<T>(batch_size);

  T* d_chol = nullptr;
  double* d_u_vec_f64 = nullptr;
  if (use_metric) {
    d_chol = ctx.arena().alloc<T>(batch_size * static_cast<std::size_t>(impl_->ne) * 9ULL);
    d_u_vec_f64 = ctx.arena().alloc<double>(batch_size * D);
    eval_metric_chol_and_drift_batch(ctx, batch_size, d_R_b_x_d, d_chol, nullptr, d_u_vec_f64);
  }

  // 1. Forward-Laplacian Jet pass (Euclidean or 1-pass Cholesky metric)
  jet_fn(ctx, batch_size, d_R_b_x_d, d_sign, d_log_abs, d_grad_jet, d_lap, d_chol);

  // Recover Euclidean gradient `L^{-T} g_tilde` if requested under PH/GenECP
  if (use_metric && d_grad_r_out != nullptr && impl_->ne > 0) {
    const std::size_t total_elecs = batch_size * static_cast<std::size_t>(impl_->ne);
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total_elecs + threads - 1) / threads);
    recover_euclidean_grad_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
        total_elecs, d_chol, d_grad_jet, d_grad_r_out);
  }

  // 2. Local potentials in IEEE `double`
  double* d_v_loc_f64 = ctx.arena().alloc<double>(batch_size);
  {
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((batch_size * 32ULL + threads - 1) / threads);
    if (!impl_->pbc_enabled) {
      obc_local_potentials_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
          batch_size, impl_->ne, impl_->na, d_R_b_x_d,
          impl_->d_atom_coords.data(), impl_->d_atom_charges.data(),
          impl_->d_atom_replaces_coulomb.data(), impl_->d_atom_to_local_ecp.data(),
          impl_->d_loc_ecp_atoms.data(), impl_->d_loc_ecp_groups.data(), impl_->d_loc_ecp_higher.data(),
          impl_->n_ph_atoms, impl_->d_ph_atoms.data(), impl_->d_ph_v_loc_padded.data(),
          impl_->ph_pad_cols, impl_->ph_n_grid, impl_->ph_inv_dr,
          impl_->n_gen_erf_atoms, impl_->d_gen_erf_atoms.data(), impl_->d_gen_erf_terms.data(),
          impl_->v_ii_obc, vee_scale_, vee_soft_eps_ * vee_soft_eps_,
          d_v_loc_f64, nullptr, nullptr, nullptr);
      if (impl_->fde.enabled) {
        impl_->fde.eval(ctx, batch_size, impl_->ne, d_R_b_x_d,
                        /*include_const_energy=*/true, /*accumulate=*/true,
                        d_v_loc_f64, nullptr, nullptr);
      }
    } else {
      pbc_ewald_local_potentials_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
          batch_size, impl_->ne, impl_->na, d_R_b_x_d,
          impl_->d_atom_coords.data(), impl_->d_atom_charges.data(),
          impl_->d_A_lll.data(), impl_->d_inv_A_lll.data(),
          impl_->ew_gamma, impl_->ew_v_ii, impl_->ew_v_ei_const, impl_->ew_v_ee_const,
          impl_->n_ew_shifts, impl_->d_ew_shifts.data(),
          impl_->num_g, impl_->d_g_vecs.data(), impl_->d_g_weights.data(),
          impl_->d_s_ion_re.data(), impl_->d_s_ion_im.data(),
          impl_->d_ewald_atom_hooks.data(), impl_->d_ewald_hook_shifts.data(),
          impl_->d_loc_ecp_atoms.data(), impl_->d_loc_ecp_groups.data(), impl_->d_loc_ecp_higher.data(),
          impl_->d_ph_atoms.data(), impl_->d_ph_v_loc_padded.data(),
          impl_->ph_pad_cols, impl_->ph_n_grid, impl_->ph_inv_dr,
          impl_->d_gen_erf_atoms.data(), impl_->d_gen_erf_terms.data(),
          vee_scale_, vee_soft_eps_ * vee_soft_eps_,
          d_v_loc_f64, nullptr, nullptr, nullptr);
    }
  }

  // 3. Batched Nonlocal ECP in IEEE `double` (if active)
  double* d_v_nl_f64 = nullptr;
  if (use_nl) {
    if (!log_psi_fn && !se_fn) {
      throw std::invalid_argument("GpuLocalEnergy::eval_batch: nonlocal ECP active but log_psi_fn is empty");
    }
    d_v_nl_f64 = ctx.arena().alloc<double>(batch_size);
    eval_nonlocal_ecp_internal<T>(
        ctx, batch_size, impl_->ne, impl_->n_nl_atoms, impl_->n_nl_img,
        impl_->outer_rule_idx, impl_->max_rule_nq, max_ecp_quad_batch_,
        impl_->nl_pp_opts, d_R_b_x_d, d_sign, d_log_abs,
        impl_->d_atom_coords.data(), impl_->pbc_enabled, impl_->d_A_lll.data(), impl_->d_inv_A_lll.data(),
        impl_->d_nl_shifts.data(), impl_->d_nl_atoms.data(), impl_->d_nl_terms.data(),
        impl_->d_quad_rules.data(), impl_->d_quad_pts.data(), impl_->d_quad_weights.data(),
        log_psi_fn, base_seed, step, d_fixed_so3_rotations_f64, d_v_nl_f64, nullptr, se_fn);
  }

  // 4. Assemble total `E_L = T_kin + V_loc + V_nl` in IEEE `double`!
  const unsigned int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>((batch_size + threads - 1) / threads);
  assemble_kinetic_and_local_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
      batch_size, static_cast<int>(D), use_metric, d_grad_jet, d_lap,
      d_u_vec_f64, d_v_loc_f64, d_v_nl_f64, d_E_L_out);
}

// =============================================================================
// `GpuScfTarget<T>` Implementation
// =============================================================================

namespace {

constexpr int kMaxScfMetaStates = 16;

template <typename T>
__global__ void scf_gather_planned_targets_kernel(std::size_t B,
                                                  int K_det,
                                                  int M_slots,
                                                  int n_spin,
                                                  bool apply_col0_sign,
                                                  const T* src_b_k_n_n,
                                                  const int* slot_det_idx,
                                                  const double* slot_scale,
                                                  const double* slot_col0_sign,
                                                  T* dst_b_m_n_n) {
  const std::size_t nn = static_cast<std::size_t>(n_spin * n_spin);
  const std::size_t total = B * static_cast<std::size_t>(M_slots) * nn;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t ij = idx % nn;
  const std::size_t bm = idx / nn;
  const std::size_t b = bm / static_cast<std::size_t>(M_slots);
  const int m = static_cast<int>(bm % static_cast<std::size_t>(M_slots));
  const int j = static_cast<int>(ij % static_cast<std::size_t>(n_spin));
  const int k = slot_det_idx[m];
  double factor = slot_scale[m];
  if (apply_col0_sign && j == 0) {
    factor *= slot_col0_sign[m];
  }
  const std::size_t src_off = (b * static_cast<std::size_t>(K_det) + static_cast<std::size_t>(k)) * nn + ij;
  dst_b_m_n_n[idx] = static_cast<T>(static_cast<double>(src_b_k_n_n[src_off]) * factor);
}

template <typename T>
__global__ void scf_slice_replica_coords_kernel(std::size_t B,
                                                std::size_t S,
                                                std::size_t D1,
                                                std::size_t j,
                                                const T* R_concat,
                                                T* R_j_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * D1;
  if (idx >= total) return;
  const std::size_t b = idx / D1;
  const std::size_t d = idx % D1;
  R_j_out[idx] = R_concat[(b * S + j) * D1 + d];
}

template <typename T>
__global__ void scf_total_ansatz_slogdet_kernel(std::size_t B,
                                                int S,
                                                const T* s_ji_s_s_b,
                                                const T* la_ji_s_s_b,
                                                T* sign_out,
                                                T* log_abs_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B) return;

  double l_max = -INFINITY;
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = static_cast<std::size_t>(j * S + i) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      if (s != 0.0 && isfinite(la) && la > l_max) l_max = la;
    }
  }
  if (!isfinite(l_max)) {
    if (sign_out != nullptr) sign_out[b] = T(0);
    if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
    return;
  }

  double A[kMaxScfMetaStates * kMaxScfMetaStates];
  for (int j = 0; j < S; ++j) {
    for (int i = 0; i < S; ++i) {
      const std::size_t off = static_cast<std::size_t>(j * S + i) * B + b;
      const double s = static_cast<double>(s_ji_s_s_b[off]);
      const double la = static_cast<double>(la_ji_s_s_b[off]);
      A[j * S + i] = (s != 0.0 && isfinite(la)) ? (s * exp(la - l_max)) : 0.0;
    }
  }

  double sgn = 1.0;
  double lad = 0.0;
  for (int col = 0; col < S; ++col) {
    int piv = col;
    double best = fabs(A[col * S + col]);
    for (int r = col + 1; r < S; ++r) {
      const double v = fabs(A[r * S + col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (best < 1.0e-300 || !isfinite(best)) {
      if (sign_out != nullptr) sign_out[b] = T(0);
      if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(-INFINITY);
      return;
    }
    if (piv != col) {
      sgn = -sgn;
      for (int c = col; c < S; ++c) {
        const double tmp = A[col * S + c];
        A[col * S + c] = A[piv * S + c];
        A[piv * S + c] = tmp;
      }
    }
    const double diag = A[col * S + col];
    if (diag < 0.0) sgn = -sgn;
    lad += log(fabs(diag));
    const double inv_diag = 1.0 / diag;
    for (int r = col + 1; r < S; ++r) {
      const double f = A[r * S + col] * inv_diag;
      for (int c = col + 1; c < S; ++c) {
        A[r * S + c] -= f * A[col * S + c];
      }
    }
  }
  if (sign_out != nullptr) sign_out[b] = static_cast<T>(sgn);
  if (log_abs_out != nullptr) log_abs_out[b] = static_cast<T>(lad + static_cast<double>(S) * l_max);
}

__device__ inline void scf_small_slogdet_f64_dev(int n,
                                                 double* M,
                                                 double& sgn_out,
                                                 double& log_abs_out) {
  if (n <= 0) {
    sgn_out = 1.0;
    log_abs_out = 0.0;
    return;
  }
  double sgn = 1.0;
  double lad = 0.0;
  for (int col = 0; col < n; ++col) {
    int piv = col;
    double best = fabs(M[col * n + col]);
    for (int r = col + 1; r < n; ++r) {
      const double v = fabs(M[r * n + col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (best < 1.0e-300 || !isfinite(best)) {
      sgn_out = 0.0;
      log_abs_out = -INFINITY;
      return;
    }
    if (piv != col) {
      sgn = -sgn;
      for (int c = col; c < n; ++c) {
        const double tmp = M[col * n + c];
        M[col * n + c] = M[piv * n + c];
        M[piv * n + c] = tmp;
      }
    }
    const double diag = M[col * n + col];
    if (diag < 0.0) sgn = -sgn;
    lad += log(fabs(diag));
    const double inv_diag = 1.0 / diag;
    for (int r = col + 1; r < n; ++r) {
      const double f = M[r * n + col] * inv_diag;
      for (int c = col + 1; c < n; ++c) {
        M[r * n + c] -= f * M[col * n + c];
      }
    }
  }
  sgn_out = sgn;
  log_abs_out = lad;
}

template <typename T, int MaxN>
__global__ void scf_spin_block_slogdet_batch_kernel(std::size_t bc,
                                                    int K_det,
                                                    int n_alpha,
                                                    int n_beta,
                                                    const T* __restrict__ d_ta,
                                                    const T* __restrict__ d_tb,
                                                    double* __restrict__ det_sign_out,
                                                    double* __restrict__ det_log_abs_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = bc * static_cast<std::size_t>(K_det);
  if (idx >= total) return;

  double sgn_a = 1.0, log_a = 0.0;
  double sgn_b = 1.0, log_b = 0.0;
  double M[MaxN * MaxN];

  if (n_alpha > 0 && d_ta != nullptr) {
    const std::size_t nn = static_cast<std::size_t>(n_alpha * n_alpha);
    const T* src = d_ta + idx * nn;
    for (int i = 0; i < n_alpha * n_alpha; ++i) M[i] = static_cast<double>(src[i]);
    scf_small_slogdet_f64_dev(n_alpha, M, sgn_a, log_a);
  }
  if (n_beta > 0 && d_tb != nullptr && sgn_a != 0.0) {
    const std::size_t nn = static_cast<std::size_t>(n_beta * n_beta);
    const T* src = d_tb + idx * nn;
    for (int i = 0; i < n_beta * n_beta; ++i) M[i] = static_cast<double>(src[i]);
    scf_small_slogdet_f64_dev(n_beta, M, sgn_b, log_b);
  }
  const double sgn = sgn_a * sgn_b;
  det_sign_out[idx] = sgn;
  det_log_abs_out[idx] = (sgn == 0.0) ? -INFINITY : (log_a + log_b);
}

template <typename T>
__global__ void scf_combine_states_ci_kernel(std::size_t bc,
                                             std::size_t batch_stride,
                                             std::size_t num_states,
                                             int K_det,
                                             const double* __restrict__ det_sign,
                                             const double* __restrict__ det_log_abs,
                                             const T* __restrict__ ci_weights_s_x_k,
                                             T* __restrict__ sign_s_x_b_out,
                                             T* __restrict__ log_abs_s_x_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bc * num_states) return;
  const std::size_t s = idx / bc;
  const std::size_t b = idx % bc;
  const T* w_s = ci_weights_s_x_k + s * static_cast<std::size_t>(K_det);
  const double* s_row = det_sign + b * static_cast<std::size_t>(K_det);
  const double* l_row = det_log_abs + b * static_cast<std::size_t>(K_det);

  double max_l = -INFINITY;
  for (int k = 0; k < K_det; ++k) {
    const double w = static_cast<double>(w_s[k]);
    if (w == 0.0) continue;
    const double lk = l_row[k];
    if (s_row[k] != 0.0 && isfinite(lk)) {
      const double eff = lk + log(fabs(w));
      if (eff > max_l) max_l = eff;
    }
  }
  if (!isfinite(max_l)) {
    if (sign_s_x_b_out != nullptr) sign_s_x_b_out[s * batch_stride + b] = T(0);
    if (log_abs_s_x_b_out != nullptr) {
      log_abs_s_x_b_out[s * batch_stride + b] = static_cast<T>(-INFINITY);
    }
    return;
  }
  double sum = 0.0;
  for (int k = 0; k < K_det; ++k) {
    const double w = static_cast<double>(w_s[k]);
    if (w == 0.0) continue;
    const double lk = l_row[k];
    if (s_row[k] != 0.0 && isfinite(lk)) {
      const double eff = lk + log(fabs(w));
      const double ws = (w > 0.0) ? 1.0 : -1.0;
      sum += ws * s_row[k] * exp(eff - max_l);
    }
  }
  const double sgn = (sum > 0.0) ? 1.0 : ((sum < 0.0) ? -1.0 : 0.0);
  const double la = (sum == 0.0) ? -INFINITY : (log(fabs(sum)) + max_l);
  if (sign_s_x_b_out != nullptr) sign_s_x_b_out[s * batch_stride + b] = static_cast<T>(sgn);
  if (log_abs_s_x_b_out != nullptr) log_abs_s_x_b_out[s * batch_stride + b] = static_cast<T>(la);
}

}  // namespace

template <typename T>
struct GpuScfTarget<T>::Impl {
  int n_ao = 0;
  int n_shells = 0;
  int n_alpha = 0;
  int n_beta = 0;
  int ne = 0;
  int K_det = 1;
  int S_states = 1;
  bool pbc_enabled = false;
  int n_pbc_shifts = 1;

  DeviceBuffer<DevGtoShell> d_shells;
  DeviceBuffer<double> d_exps;
  DeviceBuffer<double> d_norm_coeffs;
  DeviceBuffer<double> d_c2s_pool;
  DeviceBuffer<double> d_A_lll;
  DeviceBuffer<double> d_inv_A_lll;
  DeviceBuffer<double> d_pbc_shifts;

  // Pre-packed occupied MO coefficient matrices (`[N_AO, K_det * N_s]`) in both `T` and `double`!
  DeviceBuffer<T> d_C_occ_alpha_t;
  DeviceBuffer<T> d_C_occ_beta_t;
  DeviceBuffer<double> d_C_occ_alpha_f64;
  DeviceBuffer<double> d_C_occ_beta_f64;
  DeviceBuffer<T> d_ci_weights_t;      ///< `[S_states * K_det]`
  DeviceBuffer<double> d_ci_weights_f64;

  // Cached GPU upload of the active `MultiStatePretrainPlan` (zero PCIe copy per pretrain step!)
  std::vector<int> cached_plan_det_idx;
  std::vector<double> cached_plan_scales;
  std::vector<double> cached_plan_signs;
  DeviceBuffer<int> d_plan_det_idx;
  DeviceBuffer<double> d_plan_scales;
  DeviceBuffer<double> d_plan_signs;
};

template <typename T>
GpuScfTarget<T>::GpuScfTarget(ham::ScfSpec spec)
    : spec_(std::move(spec)), impl_(std::make_unique<Impl>()) {
  upload_basis_and_mos();
}

template <typename T>
GpuScfTarget<T>::~GpuScfTarget() = default;

template <typename T>
GpuScfTarget<T>::GpuScfTarget(GpuScfTarget&&) noexcept = default;

template <typename T>
GpuScfTarget<T>& GpuScfTarget<T>::operator=(GpuScfTarget&&) noexcept = default;

template <typename T>
void GpuScfTarget<T>::upload_basis_and_mos() {
  if (spec_.num_dets == 0) spec_.num_dets = 1;
  if (spec_.num_states == 0) spec_.num_states = 1;

  impl_->n_ao = static_cast<int>(spec_.basis.num_ao());
  impl_->n_alpha = spec_.system.nspins[0];
  impl_->n_beta = spec_.system.nspins[1];
  impl_->ne = impl_->n_alpha + impl_->n_beta;
  impl_->K_det = static_cast<int>(spec_.num_dets);
  impl_->S_states = static_cast<int>(spec_.num_states);

  if (spec_.occ_alpha.empty() && impl_->n_alpha > 0) {
    spec_.occ_alpha.resize(static_cast<std::size_t>(impl_->K_det * impl_->n_alpha));
    for (int k = 0; k < impl_->K_det; ++k) {
      for (int i = 0; i < impl_->n_alpha; ++i) {
        spec_.occ_alpha[static_cast<std::size_t>(k * impl_->n_alpha + i)] = i;
      }
    }
  }
  if (spec_.occ_beta.empty() && impl_->n_beta > 0) {
    spec_.occ_beta.resize(static_cast<std::size_t>(impl_->K_det * impl_->n_beta));
    for (int k = 0; k < impl_->K_det; ++k) {
      for (int i = 0; i < impl_->n_beta; ++i) {
        spec_.occ_beta[static_cast<std::size_t>(k * impl_->n_beta + i)] = i;
      }
    }
  }
  const std::size_t expected_w = static_cast<std::size_t>(impl_->S_states * impl_->K_det);
  if (spec_.ci_weights.empty()) {
    spec_.ci_weights.assign(expected_w, 0.0);
    for (int s = 0; s < impl_->S_states; ++s) {
      const int k = std::min(s, impl_->K_det - 1);
      spec_.ci_weights[static_cast<std::size_t>(s * impl_->K_det + k)] = 1.0;
    }
  } else if (spec_.ci_weights.size() < expected_w) {
    throw std::invalid_argument("GpuScfTarget: ci_weights size must be >= num_states * num_dets");
  }

  const bool is_cart = spec_.basis.is_cartesian();
  std::vector<DevGtoShell> h_shells;
  std::vector<double> h_exps;
  std::vector<double> h_coeffs;
  std::vector<double> h_c2s;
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

  const auto& shells = spec_.basis.shells();
  impl_->n_shells = static_cast<int>(shells.size());
  double min_alpha = std::numeric_limits<double>::infinity();
  int running_ao_off = 0;

  for (std::size_t s = 0; s < shells.size(); ++s) {
    const auto& sh = shells[s];
    const int n_cart = (sh.l + 1) * (sh.l + 2) / 2;
    const int n_ang = is_cart ? n_cart : (2 * sh.l + 1);
    DevGtoShell ds{};
    ds.center[0] = sh.center[0];
    ds.center[1] = sh.center[1];
    ds.center[2] = sh.center[2];
    ds.l = sh.l;
    ds.n_prim = static_cast<int>(sh.n_prim);
    ds.n_ctr = static_cast<int>(sh.n_ctr);
    ds.n_cart = n_cart;
    ds.n_ang = n_ang;
    ds.ao_offset = running_ao_off;
    running_ao_off += ds.n_ctr * n_ang;
    ds.exp_offset = static_cast<int>(h_exps.size());
    ds.coeff_offset = static_cast<int>(h_coeffs.size());
    ds.c2s_offset = is_cart ? -1 : c2s_offsets[static_cast<std::size_t>(sh.l)];
    h_exps.insert(h_exps.end(), sh.exponents.begin(), sh.exponents.end());
    h_coeffs.insert(h_coeffs.end(), sh.norm_coeffs.begin(), sh.norm_coeffs.end());
    for (double a : sh.exponents) min_alpha = std::min(min_alpha, a);
    h_shells.push_back(ds);
  }

  if (!h_shells.empty()) impl_->d_shells.upload(h_shells.data(), h_shells.size());
  if (!h_exps.empty()) impl_->d_exps.upload(h_exps.data(), h_exps.size());
  if (!h_coeffs.empty()) impl_->d_norm_coeffs.upload(h_coeffs.data(), h_coeffs.size());
  if (!h_c2s.empty()) impl_->d_c2s_pool.upload(h_c2s.data(), h_c2s.size());

  impl_->pbc_enabled = spec_.system.pbc.enabled;
  std::vector<std::array<double, 3>> pbc_sh;
  if (impl_->pbc_enabled && !shells.empty() && std::isfinite(min_alpha) && min_alpha > 0.0) {
    const LatticeSpec lat = (spec_.system.pbc.volume > 0.0)
                                ? spec_.system.pbc
                                : LatticeSpec::from_lattice(spec_.system.pbc.lattice.data());
    impl_->d_A_lll.upload(lat.lattice.data(), 9);
    impl_->d_inv_A_lll.upload(lat.inv_lattice.data(), 9);
    pbc_sh = ham::compute_pbc_lattice_shifts(lat.lattice.data(), std::sqrt(40.0 / min_alpha), true);
  } else {
    pbc_sh.push_back({0.0, 0.0, 0.0});
  }
  impl_->n_pbc_shifts = static_cast<int>(pbc_sh.size());
  std::vector<double> flat_sh(pbc_sh.size() * 3);
  for (std::size_t i = 0; i < pbc_sh.size(); ++i) {
    flat_sh[3 * i + 0] = pbc_sh[i][0];
    flat_sh[3 * i + 1] = pbc_sh[i][1];
    flat_sh[3 * i + 2] = pbc_sh[i][2];
  }
  impl_->d_pbc_shifts.upload(flat_sh.data(), flat_sh.size());

  // Pre-pack occupied MO matrices `[N_AO, K_det * N_s]`
  auto pack_spin_mos = [&](const core::Tensor<double>& mo_c,
                           const std::vector<int>& occ,
                           int n_spin,
                           DeviceBuffer<T>& out_t,
                           DeviceBuffer<double>& out_f64) {
    if (n_spin <= 0 || impl_->n_ao <= 0) return;
    const int cols = impl_->K_det * n_spin;
    std::vector<double> h_f64(static_cast<std::size_t>(impl_->n_ao * cols), 0.0);
    std::vector<T> h_t(static_cast<std::size_t>(impl_->n_ao * cols), T(0));
    for (int mu = 0; mu < impl_->n_ao; ++mu) {
      for (int k = 0; k < impl_->K_det; ++k) {
        for (int j = 0; j < n_spin; ++j) {
          const int mo_col = occ[static_cast<std::size_t>(k * n_spin + j)];
          const double v = mo_c(static_cast<std::size_t>(mu), static_cast<std::size_t>(mo_col));
          const std::size_t dst = static_cast<std::size_t>(mu * cols + k * n_spin + j);
          h_f64[dst] = v;
          h_t[dst] = static_cast<T>(v);
        }
      }
    }
    out_f64.upload(h_f64.data(), h_f64.size());
    out_t.upload(h_t.data(), h_t.size());
  };

  pack_spin_mos(spec_.mo_coeff_alpha, spec_.occ_alpha, impl_->n_alpha,
                impl_->d_C_occ_alpha_t, impl_->d_C_occ_alpha_f64);
  const core::Tensor<double>& mo_b =
      (spec_.restricted || spec_.mo_coeff_beta.empty()) ? spec_.mo_coeff_alpha : spec_.mo_coeff_beta;
  pack_spin_mos(mo_b, spec_.occ_beta, impl_->n_beta,
                impl_->d_C_occ_beta_t, impl_->d_C_occ_beta_f64);

  const std::size_t total_w = static_cast<std::size_t>(impl_->S_states * impl_->K_det);
  std::vector<T> h_w(total_w, T(0));
  for (std::size_t i = 0; i < total_w; ++i) {
    h_w[i] = static_cast<T>(spec_.ci_weights[i]);
  }
  impl_->d_ci_weights_t.upload(h_w.data(), h_w.size());
  impl_->d_ci_weights_f64.upload(spec_.ci_weights.data(), total_w);
}

template <typename T>
void GpuScfTarget<T>::eval_ao_batch(CudaContext& ctx,
                                    std::size_t num_points,
                                    const T* d_pts_x_3,
                                    T* d_ao_out) const {
  if (num_points == 0 || impl_->n_ao == 0) return;
  const unsigned int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>((num_points + threads - 1) / threads);
  eval_ao_gpu_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
      num_points, impl_->n_ao, impl_->n_shells, d_pts_x_3,
      impl_->d_shells.data(), impl_->d_exps.data(), impl_->d_norm_coeffs.data(),
      impl_->d_c2s_pool.data(), impl_->pbc_enabled,
      impl_->d_A_lll.data(), impl_->d_inv_A_lll.data(),
      impl_->n_pbc_shifts, impl_->d_pbc_shifts.data(), d_ao_out);
}

template <typename T>
void GpuScfTarget<T>::eval_target_matrices_batch(CudaContext& ctx,
                                                 std::size_t batch_size,
                                                 const T* d_R_b_x_d,
                                                 T* d_target_alpha_out,
                                                 T* d_target_beta_out) const {
  if (batch_size == 0) return;
  DeviceArenaScope scope(ctx.arena());

  auto eval_channel = [&](int e_offset, int n_spin, const T* d_C_occ, T* d_out) {
    if (n_spin <= 0 || d_out == nullptr) return;
    const std::size_t n_pts = batch_size * static_cast<std::size_t>(n_spin);
    T* d_pts = ctx.arena().alloc<T>(n_pts * 3ULL);
    T* d_ao = ctx.arena().alloc<T>(n_pts * static_cast<std::size_t>(impl_->n_ao));
    const int cols = impl_->K_det * n_spin;
    T* d_bnkn = (impl_->K_det == 1) ? d_out : ctx.arena().alloc<T>(n_pts * static_cast<std::size_t>(cols));

    const unsigned int threads = 256;
    const unsigned int s_blocks = static_cast<unsigned int>((n_pts * 3ULL + threads - 1) / threads);
    slice_spin_coords_kernel<T><<<s_blocks, threads, 0, ctx.stream()>>>(
        batch_size, impl_->ne, e_offset, n_spin, d_R_b_x_d, d_pts);

    eval_ao_batch(ctx, n_pts, d_pts, d_ao);

    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                  n_pts, static_cast<std::size_t>(cols), static_cast<std::size_t>(impl_->n_ao),
                  T(1), d_ao, static_cast<std::size_t>(impl_->n_ao),
                  d_C_occ, static_cast<std::size_t>(cols),
                  T(0), d_bnkn, static_cast<std::size_t>(cols));

    if (impl_->K_det > 1) {
      const std::size_t total_el = batch_size * static_cast<std::size_t>(impl_->K_det * n_spin * n_spin);
      const unsigned int p_blocks = static_cast<unsigned int>((total_el + threads - 1) / threads);
      permute_bnkn_to_bknn_kernel<T><<<p_blocks, threads, 0, ctx.stream()>>>(
          batch_size, impl_->K_det, n_spin, d_bnkn, d_out);
    }
  };

  eval_channel(0, impl_->n_alpha, impl_->d_C_occ_alpha_t.data(), d_target_alpha_out);
  eval_channel(impl_->n_alpha, impl_->n_beta, impl_->d_C_occ_beta_t.data(), d_target_beta_out);
}

template <typename T>
void GpuScfTarget<T>::eval_planned_target_matrices_batch(CudaContext& ctx,
                                                         std::size_t batch_size,
                                                         const T* d_R_b_x_d,
                                                         const ham::MultiStatePretrainPlan& plan,
                                                         T* d_target_alpha_out,
                                                         T* d_target_beta_out) const {
  const std::size_t M_slots = plan.det_indices.size();
  if (batch_size == 0 || M_slots == 0) return;

  std::vector<int> h_idx(M_slots, 0);
  for (std::size_t m = 0; m < M_slots; ++m) {
    const std::size_t k = std::min(plan.det_indices[m], static_cast<std::size_t>(impl_->K_det - 1));
    h_idx[m] = static_cast<int>(k);
  }
  if (impl_->cached_plan_det_idx != h_idx || impl_->cached_plan_scales != plan.orb_scales ||
      impl_->cached_plan_signs != plan.col0_signs) {
    impl_->cached_plan_det_idx = h_idx;
    impl_->cached_plan_scales = plan.orb_scales;
    impl_->cached_plan_signs = plan.col0_signs;
    impl_->d_plan_det_idx.upload(impl_->cached_plan_det_idx.data(), M_slots);
    impl_->d_plan_scales.upload(impl_->cached_plan_scales.data(), M_slots);
    impl_->d_plan_signs.upload(impl_->cached_plan_signs.data(), M_slots);
  }

  DeviceArenaScope scope(ctx.arena());
  const std::size_t na = static_cast<std::size_t>(impl_->n_alpha);
  const std::size_t nb = static_cast<std::size_t>(impl_->n_beta);
  T* d_raw_a = (na > 0 && d_target_alpha_out != nullptr)
                   ? ctx.arena().alloc<T>(batch_size * static_cast<std::size_t>(impl_->K_det) * na * na)
                   : nullptr;
  T* d_raw_b = (nb > 0 && d_target_beta_out != nullptr)
                   ? ctx.arena().alloc<T>(batch_size * static_cast<std::size_t>(impl_->K_det) * nb * nb)
                   : nullptr;
  eval_target_matrices_batch(ctx, batch_size, d_R_b_x_d, d_raw_a, d_raw_b);

  const unsigned int threads = 256;
  if (d_raw_a != nullptr) {
    const std::size_t total_a = batch_size * M_slots * na * na;
    const unsigned int blocks_a = static_cast<unsigned int>((total_a + threads - 1) / threads);
    scf_gather_planned_targets_kernel<T><<<blocks_a, threads, 0, ctx.stream()>>>(
        batch_size, impl_->K_det, static_cast<int>(M_slots), impl_->n_alpha,
        /*apply_col0_sign=*/true, d_raw_a, impl_->d_plan_det_idx.data(),
        impl_->d_plan_scales.data(), impl_->d_plan_signs.data(), d_target_alpha_out);
  }
  if (d_raw_b != nullptr) {
    const std::size_t total_b = batch_size * M_slots * nb * nb;
    const unsigned int blocks_b = static_cast<unsigned int>((total_b + threads - 1) / threads);
    scf_gather_planned_targets_kernel<T><<<blocks_b, threads, 0, ctx.stream()>>>(
        batch_size, impl_->K_det, static_cast<int>(M_slots), impl_->n_beta,
        /*apply_col0_sign=*/(na == 0), d_raw_b, impl_->d_plan_det_idx.data(),
        impl_->d_plan_scales.data(), impl_->d_plan_signs.data(), d_target_beta_out);
  }
}

template <typename T>
void GpuScfTarget<T>::eval_full_det_target_batch(CudaContext& ctx,
                                                 std::size_t batch_size,
                                                 const T* d_R_b_x_d,
                                                 T* d_target_full_out) const {
  if (batch_size == 0 || d_target_full_out == nullptr) return;
  DeviceArenaScope scope(ctx.arena());
  T* d_a = (impl_->n_alpha > 0)
               ? ctx.arena().alloc<T>(
                     batch_size * static_cast<std::size_t>(impl_->K_det * impl_->n_alpha * impl_->n_alpha))
               : nullptr;
  T* d_b = (impl_->n_beta > 0)
               ? ctx.arena().alloc<T>(
                     batch_size * static_cast<std::size_t>(impl_->K_det * impl_->n_beta * impl_->n_beta))
               : nullptr;
  eval_target_matrices_batch(ctx, batch_size, d_R_b_x_d, d_a, d_b);

  const std::size_t total = batch_size * static_cast<std::size_t>(impl_->K_det * impl_->ne * impl_->ne);
  const unsigned int threads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
  scatter_block_diag_full_det_kernel<T><<<blocks, threads, 0, ctx.stream()>>>(
      batch_size, impl_->K_det, impl_->n_alpha, impl_->n_beta, d_a, d_b, d_target_full_out);
}

template <typename T>
void GpuScfTarget<T>::eval_log_psi_batch(CudaContext& ctx,
                                         std::size_t batch_size,
                                         const T* d_R_b_x_d,
                                         T* d_sign_out,
                                         T* d_log_abs_out) const {
  if (batch_size == 0) return;
  // Chunk at 4096 walkers so large NonlocalECP batches (`65536`) keep tiny temporary footprint!
  constexpr std::size_t kChunk = 4096;
  for (std::size_t b0 = 0; b0 < batch_size; b0 += kChunk) {
    const std::size_t bc = std::min(kChunk, batch_size - b0);
    DeviceArenaScope scope(ctx.arena());
    // Note: `coord_dim = 0` gives `num_planes = 2` (only plane 0 primal is read when `grad/lap == nullptr`!)
    DeviceJetView<T> jet_a{}, jet_b{};
    if (impl_->n_alpha > 0) {
      jet_a = make_device_arena_jet<T>(
          ctx.arena(), bc, 0, static_cast<std::size_t>(impl_->K_det),
          static_cast<std::size_t>(impl_->n_alpha * impl_->n_alpha), true, ctx.stream());
      // Fill plane 0 of each walker `b` via temporary `[bc, K_det, n_a, n_a]`
      T* d_ta = ctx.arena().alloc<T>(bc * static_cast<std::size_t>(impl_->K_det * impl_->n_alpha * impl_->n_alpha));
      eval_target_matrices_batch(ctx, bc, d_R_b_x_d + b0 * coord_dim(), d_ta, nullptr);
      // Copy `[bc, K*N_a^2]` into `jet_a.val_ptr(b)` (stride `2 * K * N_a^2`) via `cudaMemcpy2DAsync`!
      const std::size_t row_bytes =
          static_cast<std::size_t>(impl_->K_det * impl_->n_alpha * impl_->n_alpha) * sizeof(T);
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          jet_a.data(), 2 * row_bytes, d_ta, row_bytes, row_bytes, bc,
          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (impl_->n_beta > 0) {
      jet_b = make_device_arena_jet<T>(
          ctx.arena(), bc, 0, static_cast<std::size_t>(impl_->K_det),
          static_cast<std::size_t>(impl_->n_beta * impl_->n_beta), true, ctx.stream());
      T* d_tb = ctx.arena().alloc<T>(bc * static_cast<std::size_t>(impl_->K_det * impl_->n_beta * impl_->n_beta));
      eval_target_matrices_batch(ctx, bc, d_R_b_x_d + b0 * coord_dim(), nullptr, d_tb);
      const std::size_t row_bytes =
          static_cast<std::size_t>(impl_->K_det * impl_->n_beta * impl_->n_beta) * sizeof(T);
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          jet_b.data(), 2 * row_bytes, d_tb, row_bytes, row_bytes, bc,
          cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    cuda_slater_spin_block_slogdet_jet_vjp<T>(
        ctx, jet_a, static_cast<std::size_t>(impl_->n_alpha),
        jet_b, static_cast<std::size_t>(impl_->n_beta),
        impl_->d_ci_weights_t.data(), nullptr,
        d_sign_out + b0, d_log_abs_out + b0, nullptr, nullptr);
  }
}

template <typename T>
void GpuScfTarget<T>::eval_states_log_psi_batch(CudaContext& ctx,
                                                std::size_t batch_size,
                                                std::size_t num_states_eval,
                                                const T* d_R_b_x_d,
                                                T* d_sign_s_x_b_out,
                                                T* d_log_abs_s_x_b_out) const {
  if (batch_size == 0 || num_states_eval == 0) return;
  if (num_states_eval > static_cast<std::size_t>(impl_->S_states)) {
    throw std::invalid_argument(
        "GpuScfTarget::eval_states_log_psi_batch: requested states exceed spec.num_states");
  }
  constexpr std::size_t kChunk = 4096;
  const int na = impl_->n_alpha;
  const int nb = impl_->n_beta;
  const int K = impl_->K_det;
  const int max_n = std::max(na, nb);

  for (std::size_t b0 = 0; b0 < batch_size; b0 += kChunk) {
    const std::size_t bc = std::min(kChunk, batch_size - b0);
    DeviceArenaScope scope(ctx.arena());

    // Compute alpha & beta orbital matrices in a single pass.
    T* d_ta = (na > 0) ? ctx.arena().alloc<T>(bc * static_cast<std::size_t>(K * na * na)) : nullptr;
    T* d_tb = (nb > 0) ? ctx.arena().alloc<T>(bc * static_cast<std::size_t>(K * nb * nb)) : nullptr;
    eval_target_matrices_batch(ctx, bc, d_R_b_x_d + b0 * coord_dim(), d_ta, d_tb);

    // Fast shared-determinant path: factor each of the `K` spin-block Slater determinants ONCE
    // in FP64 registers and combine across all `S` states with `ci_weights[s, k]`.
    if (max_n <= 16) {
      const std::size_t n_dets = bc * static_cast<std::size_t>(K);
      double* d_det_sgn = ctx.arena().alloc<double>(n_dets);
      double* d_det_log = ctx.arena().alloc<double>(n_dets);
      constexpr unsigned int kThr = 256;
      const unsigned int det_blks = static_cast<unsigned int>((n_dets + kThr - 1) / kThr);
      if (max_n <= 8) {
        scf_spin_block_slogdet_batch_kernel<T, 8><<<det_blks, kThr, 0, ctx.stream()>>>(
            bc, K, na, nb, d_ta, d_tb, d_det_sgn, d_det_log);
      } else {
        scf_spin_block_slogdet_batch_kernel<T, 16><<<det_blks, kThr, 0, ctx.stream()>>>(
            bc, K, na, nb, d_ta, d_tb, d_det_sgn, d_det_log);
      }
      const std::size_t n_sb = bc * num_states_eval;
      const unsigned int ci_blks = static_cast<unsigned int>((n_sb + kThr - 1) / kThr);
      scf_combine_states_ci_kernel<T><<<ci_blks, kThr, 0, ctx.stream()>>>(
          bc, batch_size, num_states_eval, K, d_det_sgn, d_det_log,
          impl_->d_ci_weights_t.data(),
          (d_sign_s_x_b_out != nullptr) ? (d_sign_s_x_b_out + b0) : nullptr,
          (d_log_abs_s_x_b_out != nullptr) ? (d_log_abs_s_x_b_out + b0) : nullptr);
      continue;
    }

    // Large-electron fallback (`max(n_alpha, n_beta) > 16`):
    DeviceJetView<T> jet_a{}, jet_b{};
    if (na > 0) {
      jet_a = make_device_arena_jet<T>(
          ctx.arena(), bc, 0, static_cast<std::size_t>(K),
          static_cast<std::size_t>(na * na), true, ctx.stream());
      const std::size_t row_bytes = static_cast<std::size_t>(K * na * na) * sizeof(T);
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          jet_a.data(), 2 * row_bytes, d_ta, row_bytes, row_bytes, bc,
          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (nb > 0) {
      jet_b = make_device_arena_jet<T>(
          ctx.arena(), bc, 0, static_cast<std::size_t>(K),
          static_cast<std::size_t>(nb * nb), true, ctx.stream());
      const std::size_t row_bytes = static_cast<std::size_t>(K * nb * nb) * sizeof(T);
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          jet_b.data(), 2 * row_bytes, d_tb, row_bytes, row_bytes, bc,
          cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    for (std::size_t s = 0; s < num_states_eval; ++s) {
      const T* w_s = impl_->d_ci_weights_t.data() + s * static_cast<std::size_t>(K);
      cuda_slater_spin_block_slogdet_jet_vjp<T>(
          ctx, jet_a, static_cast<std::size_t>(na),
          jet_b, static_cast<std::size_t>(nb),
          w_s, nullptr,
          d_sign_s_x_b_out + s * batch_size + b0,
          d_log_abs_s_x_b_out + s * batch_size + b0,
          nullptr, nullptr);
    }
  }
}

template <typename T>
void GpuScfTarget<T>::eval_total_ansatz_log_psi_batch(CudaContext& ctx,
                                                      std::size_t batch_size,
                                                      std::size_t num_states_eval,
                                                      const T* d_R_b_x_sd,
                                                      T* d_sign_out,
                                                      T* d_log_abs_out) const {
  if (batch_size == 0) return;
  if (num_states_eval <= 1) {
    eval_log_psi_batch(ctx, batch_size, d_R_b_x_sd, d_sign_out, d_log_abs_out);
    return;
  }
  if (num_states_eval > static_cast<std::size_t>(kMaxScfMetaStates)) {
    throw std::invalid_argument(
        "GpuScfTarget::eval_total_ansatz_log_psi_batch requires num_states <= 16");
  }
  const std::size_t S = num_states_eval;
  const std::size_t D1 = coord_dim();
  DeviceArenaScope scope(ctx.arena());
  T* d_R_j = ctx.arena().alloc<T>(batch_size * D1);
  T* d_s_ji = ctx.arena().alloc<T>(S * S * batch_size);
  T* d_la_ji = ctx.arena().alloc<T>(S * S * batch_size);

  const unsigned int threads = 256;
  const unsigned int r_blocks = static_cast<unsigned int>((batch_size * D1 + threads - 1) / threads);
  for (std::size_t j = 0; j < S; ++j) {
    scf_slice_replica_coords_kernel<T><<<r_blocks, threads, 0, ctx.stream()>>>(
        batch_size, S, D1, j, d_R_b_x_sd, d_R_j);
    eval_states_log_psi_batch(ctx, batch_size, S, d_R_j,
                              d_s_ji + j * S * batch_size,
                              d_la_ji + j * S * batch_size);
  }
  const unsigned int b_blocks = static_cast<unsigned int>((batch_size + threads - 1) / threads);
  scf_total_ansatz_slogdet_kernel<T><<<b_blocks, threads, 0, ctx.stream()>>>(
      batch_size, static_cast<int>(S), d_s_ji, d_la_ji, d_sign_out, d_log_abs_out);
}

template <typename T>
void GpuScfTarget<T>::eval_jet_batch(CudaContext& ctx,
                                     std::size_t batch_size,
                                     const T* d_R_b_x_d,
                                     T* d_sign_out,
                                     T* d_log_abs_out,
                                     T* d_grad_r_out,
                                     T* d_lap_r_out,
                                     const T* d_metric_chol_LT_b_x_ne_x_9) const {
  if (batch_size == 0) return;
  const std::size_t D = coord_dim();
  constexpr std::size_t kChunk = 512;

  for (std::size_t b0 = 0; b0 < batch_size; b0 += kChunk) {
    const std::size_t bc = std::min(kChunk, batch_size - b0);
    DeviceArenaScope scope(ctx.arena());

    const T* R_sub = d_R_b_x_d + b0 * D;
    const T* chol_sub = (d_metric_chol_LT_b_x_ne_x_9 != nullptr)
                            ? (d_metric_chol_LT_b_x_ne_x_9 + b0 * static_cast<std::size_t>(impl_->ne) * 9ULL)
                            : nullptr;

    auto build_spin_jet = [&](int e_offset, int n_spin, const double* d_C_f64) -> DeviceJetView<double> {
      if (n_spin <= 0) return DeviceJetView<double>{};
      DeviceJetView<double> sjet = make_device_arena_jet<double>(
          ctx.arena(), bc, D, static_cast<std::size_t>(impl_->K_det),
          static_cast<std::size_t>(n_spin * n_spin), true, ctx.stream());

      const std::size_t n_pts = bc * static_cast<std::size_t>(n_spin);
      T* d_pts = ctx.arena().alloc<T>(n_pts * 3ULL);
      double* d_ao_10 = ctx.arena().alloc<double>(n_pts * 10ULL * static_cast<std::size_t>(impl_->n_ao));
      const int cols = impl_->K_det * n_spin;
      double* d_mo_10 = ctx.arena().alloc<double>(n_pts * 10ULL * static_cast<std::size_t>(cols));

      const unsigned int threads = 256;
      const unsigned int s_blocks = static_cast<unsigned int>((n_pts * 3ULL + threads - 1) / threads);
      slice_spin_coords_kernel<T><<<s_blocks, threads, 0, ctx.stream()>>>(
          bc, impl_->ne, e_offset, n_spin, R_sub, d_pts);

      const unsigned int p_blocks = static_cast<unsigned int>((n_pts + threads - 1) / threads);
      eval_ao_val_grad_hess_f64_kernel<T><<<p_blocks, threads, 0, ctx.stream()>>>(
          n_pts, impl_->n_ao, impl_->n_shells, d_pts,
          impl_->d_shells.data(), impl_->d_exps.data(), impl_->d_norm_coeffs.data(),
          impl_->d_c2s_pool.data(), impl_->pbc_enabled,
          impl_->d_A_lll.data(), impl_->d_inv_A_lll.data(),
          impl_->n_pbc_shifts, impl_->d_pbc_shifts.data(), d_ao_10);

      blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                         n_pts * 10ULL, static_cast<std::size_t>(cols), static_cast<std::size_t>(impl_->n_ao),
                         1.0, d_ao_10, static_cast<std::size_t>(impl_->n_ao),
                         d_C_f64, static_cast<std::size_t>(cols),
                         0.0, d_mo_10, static_cast<std::size_t>(cols));

      const std::size_t total_pack = bc * static_cast<std::size_t>(n_spin * impl_->K_det * n_spin);
      const unsigned int k_blocks = static_cast<unsigned int>((total_pack + threads - 1) / threads);
      pack_mo_hess_to_slater_jet_kernel<T><<<k_blocks, threads, 0, ctx.stream()>>>(
          bc, impl_->ne, e_offset, n_spin, impl_->K_det, d_mo_10, chol_sub, sjet);
      return sjet;
    };

    DeviceJetView<double> jet_a = build_spin_jet(0, impl_->n_alpha, impl_->d_C_occ_alpha_f64.data());
    DeviceJetView<double> jet_b = build_spin_jet(impl_->n_alpha, impl_->n_beta, impl_->d_C_occ_beta_f64.data());

    if constexpr (std::is_same_v<T, double>) {
      cuda_slater_spin_block_slogdet_jet_vjp<double>(
          ctx, jet_a, static_cast<std::size_t>(impl_->n_alpha),
          jet_b, static_cast<std::size_t>(impl_->n_beta),
          impl_->d_ci_weights_f64.data(), nullptr,
          d_sign_out + b0,
          d_log_abs_out + b0,
          (d_grad_r_out != nullptr) ? (d_grad_r_out + b0 * D) : nullptr,
          (d_lap_r_out != nullptr) ? (d_lap_r_out + b0) : nullptr);
    } else {
      double* s_d = ctx.arena().alloc<double>(bc);
      double* la_d = ctx.arena().alloc<double>(bc);
      double* g_d = (d_grad_r_out != nullptr) ? ctx.arena().alloc<double>(bc * D) : nullptr;
      double* lap_d = (d_lap_r_out != nullptr) ? ctx.arena().alloc<double>(bc) : nullptr;

      cuda_slater_spin_block_slogdet_jet_vjp<double>(
          ctx, jet_a, static_cast<std::size_t>(impl_->n_alpha),
          jet_b, static_cast<std::size_t>(impl_->n_beta),
          impl_->d_ci_weights_f64.data(), nullptr,
          s_d, la_d, g_d, lap_d);

      const unsigned int threads = 256;
      const unsigned int b_blocks = static_cast<unsigned int>((bc + threads - 1) / threads);
      cast_f64_array_to_t_kernel<T><<<b_blocks, threads, 0, ctx.stream()>>>(bc, s_d, d_sign_out + b0);
      cast_f64_array_to_t_kernel<T><<<b_blocks, threads, 0, ctx.stream()>>>(bc, la_d, d_log_abs_out + b0);
      if (d_grad_r_out != nullptr && bc * D > 0) {
        const unsigned int g_blocks = static_cast<unsigned int>((bc * D + threads - 1) / threads);
        cast_f64_array_to_t_kernel<T><<<g_blocks, threads, 0, ctx.stream()>>>(bc * D, g_d, d_grad_r_out + b0 * D);
      }
      if (d_lap_r_out != nullptr) {
        cast_f64_array_to_t_kernel<T><<<b_blocks, threads, 0, ctx.stream()>>>(bc, lap_d, d_lap_r_out + b0);
      }
    }
  }
}

template <typename T>
void eval_fde_electrons_batch_cuda(CudaContext& ctx,
                                   std::size_t batch_size,
                                   std::size_t num_electrons,
                                   const T* d_R_b_x_d,
                                   const ham::FDEPotentialSpec& spec,
                                   T* d_v_fde_out,
                                   bool include_const_energy,
                                   int n_alpha_override) {
  if (batch_size == 0 || d_v_fde_out == nullptr) return;
  spec.validate();
  if (!spec.enabled()) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_v_fde_out, 0, batch_size * sizeof(T), ctx.stream()));
    return;
  }

  DevFDEState<T> tmp_state;
  tmp_state.upload(spec, nullptr, ctx.stream());
  tmp_state.eval(ctx, batch_size, static_cast<int>(num_electrons), d_R_b_x_d,
                 include_const_energy, /*accumulate=*/false,
                 nullptr, d_v_fde_out, nullptr, n_alpha_override);
  ctx.synchronize();
}

// Explicit template instantiations (`float` & `double`)
template class GpuLocalEnergy<float>;
template class GpuLocalEnergy<double>;
template class GpuScfTarget<float>;
template class GpuScfTarget<double>;
template void eval_fde_electrons_batch_cuda<float>(
    CudaContext&, std::size_t, std::size_t, const float*, const ham::FDEPotentialSpec&, float*, bool, int);
template void eval_fde_electrons_batch_cuda<double>(
    CudaContext&, std::size_t, std::size_t, const double*, const ham::FDEPotentialSpec&, double*, bool, int);

}  // namespace ferminet::cuda
