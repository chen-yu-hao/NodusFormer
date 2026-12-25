#pragma once

#include "ferminet/cuda/net.hpp"
#include "ferminet/net/pair_damping.hpp"
#include "ferminet/net/pair_rbf.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/net_tape.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ferminet::cuda {

namespace detail {

struct NodusFormerAccess {
  template <typename T>
  static const SystemSpec& sys(const GpuNodusFormer<T>& wf) noexcept {
    return wf.sys_;
  }
  template <typename T>
  static const net::NodusFormerConfig& cfg(const GpuNodusFormer<T>& wf) noexcept {
    return wf.cfg_;
  }
  template <typename T>
  static const net::NodusFormerWavefunction::Layout& lay(const GpuNodusFormer<T>& wf) noexcept {
    return wf.lay_;
  }
  template <typename T>
  static const DeviceBuffer<T>& d_params(const GpuNodusFormer<T>& wf) noexcept {
    return wf.d_params_;
  }
  template <typename T>
  static const DeviceBuffer<T>& d_atoms(const GpuNodusFormer<T>& wf) noexcept {
    return wf.d_atoms_;
  }
  template <typename T>
  static const DeviceBuffer<T>& d_spins(const GpuNodusFormer<T>& wf) noexcept {
    return wf.d_spins_;
  }
  template <typename T>
  static const DeviceBuffer<T>& d_kpoints(const GpuNodusFormer<T>& wf) noexcept {
    return wf.d_kpoints_;
  }
  template <typename T>
  static const DeviceBuffer<double>& d_z_scales(const GpuNodusFormer<T>& wf) noexcept {
    return wf.d_z_scales_;
  }
  template <typename T>
  static typename GpuNodusFormer<T>::JetTape& tape(const GpuNodusFormer<T>& wf) noexcept {
    return wf.tape_;
  }
  template <typename T>
  static typename GpuNodusFormer<T>::CheckpointStats& stats(const GpuNodusFormer<T>& wf) noexcept {
    return wf.checkpoint_stats_;
  }
};

}  // namespace detail

namespace detail_nf {

constexpr double kRmsNormEps = 1e-5;
constexpr double kTwoPiNf = 6.283185307179586476925286766559;
constexpr std::size_t kNumRbfPerSpin = net::kNfNumRbfPerSpin;
constexpr std::size_t kPairFeatDim = net::kNfPairFeatDim;
constexpr unsigned int kFullMask = 0xffffffffu;

// =============================================================================
// Fast Type-Generic Device Math & Unordered-Pair Indexing
// =============================================================================

template <typename T>
__device__ __forceinline__ T nf_fma(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>)
    return fmaf(a, b, c);
  else
    return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T nf_ldg(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
  return __ldg(p);
#else
  return *p;
#endif
}

template <typename T>
__device__ __forceinline__ T nf_exp(T x) {
  if constexpr (std::is_same_v<T, float>)
    return expf(x);
  else
    return exp(x);
}

template <typename T>
__device__ __forceinline__ T nf_tanh(T x) {
  if constexpr (std::is_same_v<T, float>)
    return tanhf(x);
  else
    return tanh(x);
}

template <typename T>
__device__ __forceinline__ T nf_sqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return sqrtf(x);
  else
    return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T nf_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return rsqrtf(x);
  else
    return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T nf_fabs(T x) {
  if constexpr (std::is_same_v<T, float>)
    return fabsf(x);
  else
    return fabs(x);
}

template <typename T>
__device__ __forceinline__ T nf_log(T x) {
  if constexpr (std::is_same_v<T, float>)
    return logf(x);
  else
    return log(x);
}

template <typename T>
__device__ __forceinline__ T nf_log1p(T x) {
  if constexpr (std::is_same_v<T, float>)
    return log1pf(x);
  else
    return log1p(x);
}

template <typename T>
__device__ __forceinline__ T nf_fmax(T a, T b) {
  if constexpr (std::is_same_v<T, float>)
    return fmaxf(a, b);
  else
    return fmax(a, b);
}

template <typename T>
__device__ __forceinline__ void nf_sincos(T x, T* s, T* c) {
  if constexpr (std::is_same_v<T, float>)
    sincosf(x, s, c);
  else
    sincos(x, s, c);
}

template <typename T>
__device__ __forceinline__ T nf_neg_inf() {
  if constexpr (std::is_same_v<T, float>)
    return -INFINITY;
  else
    return -INFINITY;
}

template <typename T>
__device__ __forceinline__ T warp_sum_nf(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T warp_max_nf(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const T other = __shfl_xor_sync(kFullMask, val, offset);
    if (other > val)
      val = other;
  }
  return val;
}

// Bijective upper-triangular index for `0 <= a < b < ne`:
__device__ __forceinline__ std::size_t upair_index_dev(std::size_t a, std::size_t b, std::size_t ne) {
  return (a * (2 * ne - 1 - a)) / 2 + (b - a - 1);
}

// Evaluate a single RBF feature `k` in `0..15` using fast `rsqrt` (no slow `pow`):
template <typename T, bool CoreRbf = false>
__device__ __forceinline__ void eval_rbf_single_dev(int k, T u, T& val, T* d1_out, T* d2_out) {
  net::eval_rbf_single_hd<T, CoreRbf>(k, u, val, d1_out, d2_out);
}

template <typename T>
__device__ __forceinline__ void
get_pair_jac_T(std::size_t b, std::size_t i, std::size_t j, std::size_t ne, const T* metric_b, T Ji[3][3], T Jj[3][3]) {
  if (!metric_b) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = (c == a) ? T(-1) : T(0);
        Jj[c][a] = (c == a) ? T(1) : T(0);
      }
    }
  } else {
    const T* Li = metric_b + (b * ne + i) * 9;
    const T* Lj = metric_b + (b * ne + j) * 9;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = -Li[a * 3 + c];
        Jj[c][a] = Lj[a * 3 + c];
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void nf_rescale_derivs_dev(T r, T& s, T& ds, T& d2s) {
  constexpr T kThresh = std::is_same_v<T, float> ? static_cast<T>(0.18) : static_cast<T>(1e-4);
  if (r < kThresh) {
    s = static_cast<T>(1.0 / 11.0);
    s = static_cast<T>(-1.0 / 10.0) + r * s;
    s = static_cast<T>(1.0 / 9.0) + r * s;
    s = static_cast<T>(-1.0 / 8.0) + r * s;
    s = static_cast<T>(1.0 / 7.0) + r * s;
    s = static_cast<T>(-1.0 / 6.0) + r * s;
    s = static_cast<T>(1.0 / 5.0) + r * s;
    s = static_cast<T>(-1.0 / 4.0) + r * s;
    s = static_cast<T>(1.0 / 3.0) + r * s;
    s = static_cast<T>(-1.0 / 2.0) + r * s;
    s = T(1) + r * s;

    ds = static_cast<T>(10.0 / 11.0);
    ds = static_cast<T>(-9.0 / 10.0) + r * ds;
    ds = static_cast<T>(8.0 / 9.0) + r * ds;
    ds = static_cast<T>(-7.0 / 8.0) + r * ds;
    ds = static_cast<T>(6.0 / 7.0) + r * ds;
    ds = static_cast<T>(-5.0 / 6.0) + r * ds;
    ds = static_cast<T>(4.0 / 5.0) + r * ds;
    ds = static_cast<T>(-3.0 / 4.0) + r * ds;
    ds = static_cast<T>(2.0 / 3.0) + r * ds;
    ds = static_cast<T>(-1.0 / 2.0) + r * ds;

    d2s = static_cast<T>(90.0 / 11.0);
    d2s = static_cast<T>(-72.0 / 10.0) + r * d2s;
    d2s = static_cast<T>(56.0 / 9.0) + r * d2s;
    d2s = static_cast<T>(-42.0 / 8.0) + r * d2s;
    d2s = static_cast<T>(30.0 / 7.0) + r * d2s;
    d2s = static_cast<T>(-20.0 / 6.0) + r * d2s;
    d2s = static_cast<T>(12.0 / 5.0) + r * d2s;
    d2s = static_cast<T>(-6.0 / 4.0) + r * d2s;
    d2s = static_cast<T>(2.0 / 3.0) + r * d2s;
  } else {
    const T lp = nf_log1p(r);
    const T inv_r = T(1) / r;
    const T inv_1pr = T(1) / (T(1) + r);
    s = lp * inv_r;
    ds = (inv_1pr - s) * inv_r;
    d2s = (T(2) * lp * inv_r - (T(2) + T(3) * r) * inv_1pr * inv_1pr) * inv_r * inv_r;
  }
}

__device__ __forceinline__ std::size_t nf_atom_feature_dim(const detail::GpuFeatureParams& fp) {
  return fp.kind == 0 ? (fp.zora_features ? 8 : 4) : (fp.include_r_ae ? 7 : 6);
}

template <typename T>
__device__ __forceinline__ T
nf_zora_features(const detail::GpuFeatureParams& fp, std::size_t atom, T r, T x, T y, T z, T* dst) {
  const T scale = (atom < static_cast<std::size_t>(fp.z_scale_len) && fp.d_z_scale != nullptr)
                      ? static_cast<T>(fp.d_z_scale[atom])
                      : T(1);
  const T g = scale / (T(1) + scale * r);
  dst[4] = nf_log1p(scale * r);
  dst[5] = x * g;
  dst[6] = y * g;
  dst[7] = z * g;
  return g;
}

template <typename T>
__device__ __forceinline__ void nf_eval_1e_atom_5p_dev(const detail::GpuFeatureParams& fp,
                                                       std::size_t atom,
                                                       const T u_val[3],
                                                       const T u_grad[3][3],
                                                       T& r_val_out,
                                                       T r_grad_out[3],
                                                       T& r_lap_out,
                                                       T feat[5][8]) {
  const T r2 = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
  const T r = nf_sqrt(r2);
  r_val_out = r;
  constexpr T kTiny = std::is_same_v<T, float> ? static_cast<T>(1e-30f) : static_cast<T>(1e-30);
  if (r <= kTiny) {
    r_grad_out[0] = T(0);
    r_grad_out[1] = T(0);
    r_grad_out[2] = T(0);
    r_lap_out = T(0);
  } else {
    const T inv_r = T(1) / r;
    T gu_frob2 = T(0);
    T gr_norm2 = T(0);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const T g0 = u_grad[d][0], g1 = u_grad[d][1], g2 = u_grad[d][2];
      gu_frob2 += g0 * g0 + g1 * g1 + g2 * g2;
      const T grd = (u_val[0] * g0 + u_val[1] * g1 + u_val[2] * g2) * inv_r;
      r_grad_out[d] = grd;
      gr_norm2 += grd * grd;
    }
    r_lap_out = (gu_frob2 - gr_norm2) * inv_r;
  }

  if (fp.kind == 0) {
    if (!fp.rescale_inputs) {
      feat[0][0] = r_val_out;
      feat[0][1] = u_val[0];
      feat[0][2] = u_val[1];
      feat[0][3] = u_val[2];
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        feat[1 + d][0] = r_grad_out[d];
        feat[1 + d][1] = u_grad[d][0];
        feat[1 + d][2] = u_grad[d][1];
        feat[1 + d][3] = u_grad[d][2];
      }
      feat[4][0] = r_lap_out;
      feat[4][1] = T(0);
      feat[4][2] = T(0);
      feat[4][3] = T(0);
    } else {
      const T inv_1pr = T(1) / (T(1) + r_val_out);
      const T inv_1pr2 = inv_1pr * inv_1pr;
      T s = T(0), ds = T(0), d2s = T(0);
      nf_rescale_derivs_dev<T>(r_val_out, s, ds, d2s);
      const T gr_norm2 = r_grad_out[0] * r_grad_out[0] + r_grad_out[1] * r_grad_out[1] + r_grad_out[2] * r_grad_out[2];
      feat[0][0] = nf_log1p(r_val_out);
      feat[1][0] = inv_1pr * r_grad_out[0];
      feat[2][0] = inv_1pr * r_grad_out[1];
      feat[3][0] = inv_1pr * r_grad_out[2];
      feat[4][0] = inv_1pr * r_lap_out - inv_1pr2 * gr_norm2;

      const T gs0 = ds * r_grad_out[0];
      const T gs1 = ds * r_grad_out[1];
      const T gs2 = ds * r_grad_out[2];
      const T lap_s = ds * r_lap_out + d2s * gr_norm2;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        feat[0][1 + a] = u_val[a] * s;
        const T gu0 = u_grad[0][a], gu1 = u_grad[1][a], gu2 = u_grad[2][a];
        feat[1][1 + a] = gu0 * s + u_val[a] * gs0;
        feat[2][1 + a] = gu1 * s + u_val[a] * gs1;
        feat[3][1 + a] = gu2 * s + u_val[a] * gs2;
        feat[4][1 + a] = u_val[a] * lap_s + T(2) * (gu0 * gs0 + gu1 * gs1 + gu2 * gs2);
      }
    }
    if (fp.zora_features) {
      // g = d log(1 + Z r) / dr. Keep the metric-weighted distance derivatives.
      const T g = nf_zora_features(fp, atom, r, u_val[0], u_val[1], u_val[2], feat[0]);
      const T dg = -g * g;
      T grad_r_sq = T(0);
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        feat[1 + d][4] = g * r_grad_out[d];
        grad_r_sq += r_grad_out[d] * r_grad_out[d];
      }
      feat[4][4] = g * r_lap_out + dg * grad_r_sq;
      const T lap_g = dg * r_lap_out + T(2) * g * g * g * grad_r_sq;
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        T cross = T(0);
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          const T grad_g = dg * r_grad_out[d];
          feat[1 + d][5 + a] = u_grad[d][a] * g + u_val[a] * grad_g;
          cross += u_grad[d][a] * grad_g;
        }
        feat[4][5 + a] = u_val[a] * lap_g + T(2) * cross;
      }
    }
    return;
  }

  constexpr T k2Pi = static_cast<T>(kTwoPiNf);
  T s_val[3], s_grad[3][3];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    const T b0 = static_cast<T>(fp.inv_lattice[3 * m + 0]);
    const T b1 = static_cast<T>(fp.inv_lattice[3 * m + 1]);
    const T b2 = static_cast<T>(fp.inv_lattice[3 * m + 2]);
    s_val[m] = b0 * u_val[0] + b1 * u_val[1] + b2 * u_val[2];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      s_grad[d][m] = b0 * u_grad[d][0] + b1 * u_grad[d][1] + b2 * u_grad[d][2];
    }
  }
  T sin_v[3], cos_v[3];
#pragma unroll
  for (int m = 0; m < 3; ++m)
    nf_sincos(k2Pi * s_val[m], &sin_v[m], &cos_v[m]);

  const int off = fp.include_r_ae ? 1 : 0;
  const T k2 = k2Pi * k2Pi;
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    const T sg0 = s_grad[0][m], sg1 = s_grad[1][m], sg2 = s_grad[2][m];
    const T sg_norm2 = sg0 * sg0 + sg1 * sg1 + sg2 * sg2;
    feat[0][off + m] = sin_v[m];
    feat[1][off + m] = k2Pi * cos_v[m] * sg0;
    feat[2][off + m] = k2Pi * cos_v[m] * sg1;
    feat[3][off + m] = k2Pi * cos_v[m] * sg2;
    feat[4][off + m] = -k2 * sin_v[m] * sg_norm2;

    feat[0][off + 3 + m] = cos_v[m];
    feat[1][off + 3 + m] = -k2Pi * sin_v[m] * sg0;
    feat[2][off + 3 + m] = -k2Pi * sin_v[m] * sg1;
    feat[3][off + 3 + m] = -k2Pi * sin_v[m] * sg2;
    feat[4][off + 3 + m] = -k2 * cos_v[m] * sg_norm2;
  }
  if (!fp.include_r_ae)
    return;

  T a_val[3], b_val[3], a_grad[3][3], b_grad[3][3], a_lap[3], b_lap[3];
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    a_val[m] = T(1) - cos_v[m];
    b_val[m] = sin_v[m];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      b_grad[d][m] = feat[1 + d][off + m];
      a_grad[d][m] = -feat[1 + d][off + 3 + m];
    }
    b_lap[m] = feat[4][off + m];
    a_lap[m] = -feat[4][off + 3 + m];
  }

  T Q_val = T(0), Q_grad[3]{T(0), T(0), T(0)}, Q_lap = T(0);
#pragma unroll
  for (int m = 0; m < 3; ++m) {
#pragma unroll
    for (int n = 0; n < 3; ++n) {
      const T Mmn = static_cast<T>(fp.metric[3 * m + n]);
      Q_val += Mmn * (a_val[m] * a_val[n] + b_val[m] * b_val[n]);
      T grad_dot = T(0);
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        Q_grad[d] += T(2) * Mmn * (a_val[m] * a_grad[d][n] + b_val[m] * b_grad[d][n]);
        grad_dot += a_grad[d][m] * a_grad[d][n] + b_grad[d][m] * b_grad[d][n];
      }
      Q_lap += T(2) * Mmn * (a_val[m] * a_lap[n] + b_val[m] * b_lap[n] + grad_dot);
    }
  }
  const T sqrt_Q = nf_sqrt(nf_fmax(Q_val, T(0)));
  const T inv_2pi = T(1) / k2Pi;
  const T rho = inv_2pi * sqrt_Q;
  T rho_grad[3]{T(0), T(0), T(0)}, rho_lap = T(0);
  constexpr T kTinyQ = std::is_same_v<T, float> ? static_cast<T>(1e-20f) : static_cast<T>(1e-30);
  if (sqrt_Q > kTinyQ) {
    const T inv_2sqrtQ = T(0.5) / sqrt_Q;
#pragma unroll
    for (int d = 0; d < 3; ++d)
      rho_grad[d] = inv_2pi * inv_2sqrtQ * Q_grad[d];
    const T qg_norm2 = Q_grad[0] * Q_grad[0] + Q_grad[1] * Q_grad[1] + Q_grad[2] * Q_grad[2];
    rho_lap = inv_2pi * (inv_2sqrtQ * Q_lap - (T(0.25) / (Q_val * sqrt_Q)) * qg_norm2);
  }
  if (!fp.rescale_inputs) {
    feat[0][0] = rho;
    feat[1][0] = rho_grad[0];
    feat[2][0] = rho_grad[1];
    feat[3][0] = rho_grad[2];
    feat[4][0] = rho_lap;
  } else {
    const T inv_1pr = T(1) / (T(1) + rho);
    const T rg_norm2 = rho_grad[0] * rho_grad[0] + rho_grad[1] * rho_grad[1] + rho_grad[2] * rho_grad[2];
    feat[0][0] = nf_log1p(rho);
    feat[1][0] = inv_1pr * rho_grad[0];
    feat[2][0] = inv_1pr * rho_grad[1];
    feat[3][0] = inv_1pr * rho_grad[2];
    feat[4][0] = inv_1pr * rho_lap - (inv_1pr * inv_1pr) * rg_norm2;
  }
}

struct PairWeightOffsets {
  std::size_t off[16];
};

inline bool needs_nf_sigma_floor(const net::NodusFormerConfig& cfg, const net::EnvelopeSpec& spec) noexcept {
  return (cfg.envelope_sigma_min > 0.0) && (spec.natoms > 0) &&
         (spec.cfg.kind == net::EnvelopeKind::kIsotropic || spec.cfg.kind == net::EnvelopeKind::kBottleneck);
}

inline bool needs_nf_pi_norm(const net::NodusFormerConfig& cfg, const net::EnvelopeSpec& spec) noexcept {
  return cfg.normalize_envelope_pi && (spec.natoms > 0) &&
         (spec.cfg.kind == net::EnvelopeKind::kIsotropic || spec.cfg.kind == net::EnvelopeKind::kBottleneck);
}

inline std::size_t nf_layout_num_electrons(const net::NodusFormerWavefunction::Layout& lay) noexcept {
  std::size_t ne = 0;
  for (std::size_t ns : lay.active_spin_counts)
    ne += ns;
  return ne;
}

inline bool needs_nf_lr_head_norm(const net::NodusFormerConfig& cfg,
                                  const net::NodusFormerWavefunction::Layout& lay) noexcept {
  return cfg.normalize_lowrank_heads && (cfg.lowrank_rank > 0) && (lay.k_tot > 0) && (lay.many_body_dim > 0) &&
         (nf_layout_num_electrons(lay) > 0);
}

template <typename T>
__device__ __forceinline__ bool block_lu_factor_smem(std::size_t N,
                                                     T* lu,
                                                     int* piv,
                                                     double* s_max,
                                                     int* s_idx,
                                                     int* s_sign,
                                                     int* s_sing,
                                                     double& logdet_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  for (std::size_t i = static_cast<std::size_t>(tid); i < N; i += 256) {
    piv[i] = static_cast<int>(i);
  }
  if (tid == 0) {
    *s_sign = 1;
    *s_sing = 0;
  }
  __syncthreads();

  for (std::size_t k = 0; k < N; ++k) {
    T best_v = T(-1);
    int best_r = static_cast<int>(k);
    for (std::size_t r = k + static_cast<std::size_t>(tid); r < N; r += 256) {
      const T v = nf_fabs(lu[r * N + k]);
      if (v > best_v) {
        best_v = v;
        best_r = static_cast<int>(r);
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const T ov = __shfl_xor_sync(kFullMask, best_v, off);
      const int orow = __shfl_xor_sync(kFullMask, best_r, off);
      if (ov > best_v || (ov == best_v && orow < best_r)) {
        best_v = ov;
        best_r = orow;
      }
    }
    if (lane == 0) {
      s_max[warp_id] = static_cast<double>(best_v);
      s_idx[warp_id] = best_r;
    }
    __syncthreads();

    if (tid == 0) {
      double gmax = s_max[0];
      int grow = s_idx[0];
      for (int w = 1; w < 8; ++w) {
        if (s_max[w] > gmax || (s_max[w] == gmax && s_idx[w] < grow)) {
          gmax = s_max[w];
          grow = s_idx[w];
        }
      }
      constexpr double kMinPivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
      if (!(gmax >= kMinPivot)) {
        *s_sing = 1;
      } else {
        s_idx[0] = grow;
        if (grow != static_cast<int>(k)) {
          *s_sign = -(*s_sign);
          const int tp = piv[k];
          piv[k] = piv[grow];
          piv[grow] = tp;
        }
      }
    }
    __syncthreads();

    if (*s_sing)
      return true;
    const std::size_t p_row = static_cast<std::size_t>(s_idx[0]);
    if (p_row != k) {
      for (std::size_t c = static_cast<std::size_t>(tid); c < N; c += 256) {
        const T tmp = lu[k * N + c];
        lu[k * N + c] = lu[p_row * N + c];
        lu[p_row * N + c] = tmp;
      }
      __syncthreads();
    }

    const T diag = lu[k * N + k];
    if (tid == 0 && diag < T(0))
      *s_sign = -(*s_sign);
    const T inv_d = T(1) / diag;
    for (std::size_t r = k + 1 + static_cast<std::size_t>(tid); r < N; r += 256) {
      lu[r * N + k] *= inv_d;
    }
    __syncthreads();

    for (std::size_t r = k + 1 + static_cast<std::size_t>(warp_id); r < N; r += 8) {
      const T f = lu[r * N + k];
      for (std::size_t c = k + 1 + static_cast<std::size_t>(lane); c < N; c += 32) {
        lu[r * N + c] = nf_fma(-f, lu[k * N + c], lu[r * N + c]);
      }
    }
    __syncthreads();
  }

  double ld_loc = 0.0;
  for (std::size_t k = static_cast<std::size_t>(tid); k < N; k += 256) {
    ld_loc += static_cast<double>(nf_log(nf_fabs(lu[k * N + k])));
  }
  ld_loc = warp_sum_nf<double>(ld_loc);
  if (lane == 0)
    s_max[warp_id] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w)
      s += s_max[w];
    s_max[0] = s;
  }
  __syncthreads();
  logdet_out = s_max[0];
  return false;
}

// Solve L U X = I in identity-column order, then apply the pivot permutation
// when storing A^{-1}. RHS columns in a warp share an exact lower-triangular
// zero prefix. Preserve the ascending FMA order of each triangular solve.
template <typename T>
__device__ __forceinline__ void block_lu_invert_smem(std::size_t N, const T* lu, const int* piv, T* work, T* inv_out) {
  const std::size_t tid = threadIdx.x;
  // Retain IEEE propagation of nonfinite entries in products with structural zeros.
  bool nonfinite = false;
  for (std::size_t i = tid; i < N * N; i += blockDim.x)
    nonfinite |= !isfinite(lu[i]);
  const bool dense = __syncthreads_or(nonfinite);
  for (std::size_t col = tid; col < N; col += blockDim.x) {
    const std::size_t first = dense ? 0 : col - col % warpSize;
    for (std::size_t r = first; r < N; ++r) {
      T y = (r == col) ? T(1) : T(0);
      for (std::size_t k = first; k < r; ++k) {
        y = nf_fma(-lu[r * N + k], work[k * N + col], y);
      }
      work[r * N + col] = y;
    }
    for (std::size_t r = N; r-- > 0;) {
      T x = r < first ? T(0) : work[r * N + col];
      for (std::size_t k = r + 1; k < N; ++k) {
        x = nf_fma(-lu[r * N + k], work[k * N + col], x);
      }
      work[r * N + col] = x / lu[r * N + r];
    }
  }
  // The Jet caller reuses the LU slab as the inverse destination.
  __syncthreads();
  for (std::size_t i = tid; i < N * N; i += blockDim.x) {
    inv_out[(i / N) * N + piv[i % N]] = work[i];
  }
}

template <typename T>
__device__ void slogdet_and_inv_warp(std::size_t n,
                                     double* lu,
                                     int* piv,
                                     double* sign_out,
                                     double* log_out,
                                     T* inv,
                                     double min_pivot = 0.0) {
  const int lane = threadIdx.x % 32;
  for (std::size_t i = lane; i < n; i += 32)
    piv[i] = static_cast<int>(i);
  __syncwarp();
  int sign = 1;
  double log_abs = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    int pivot = static_cast<int>(k);
    if (lane == 0) {
      for (std::size_t r = k + 1; r < n; ++r) {
        if (fabs(lu[r * n + k]) > fabs(lu[pivot * n + k]))
          pivot = static_cast<int>(r);
      }
      const double abs_pivot = fabs(lu[pivot * n + k]);
      if (abs_pivot == 0.0 || (min_pivot > 0.0 && !(abs_pivot >= min_pivot)))
        pivot = -1;
    }
    pivot = __shfl_sync(kFullMask, pivot, 0);
    if (pivot < 0) {
      sign = 0;
      log_abs = -INFINITY;
      break;
    }
    if (static_cast<std::size_t>(pivot) != k) {
      sign = -sign;
      if (lane == 0) {
        const int tmp = piv[k];
        piv[k] = piv[pivot];
        piv[pivot] = tmp;
      }
      for (std::size_t c = lane; c < n; c += 32) {
        const double tmp = lu[k * n + c];
        lu[k * n + c] = lu[pivot * n + c];
        lu[pivot * n + c] = tmp;
      }
      __syncwarp();
    }
    const double diag = lu[k * n + k];
    if (diag < 0.0)
      sign = -sign;
    log_abs += log(fabs(diag));
    const double inv_diag = 1.0 / diag;
    for (std::size_t r = k + 1 + lane; r < n; r += 32)
      lu[r * n + k] *= inv_diag;
    __syncwarp();
    for (std::size_t r = k + 1; r < n; ++r) {
      for (std::size_t c = k + 1 + lane; c < n; c += 32) {
        lu[r * n + c] = fma(-lu[r * n + k], lu[k * n + c], lu[r * n + c]);
      }
    }
    __syncwarp();
  }
  if (lane == 0) {
    *sign_out = sign;
    *log_out = log_abs;
  }
  if (!inv)
    return;
  if (sign == 0) {
    for (std::size_t i = lane; i < n * n; i += 32)
      inv[i] = T(0);
    return;
  }
  for (std::size_t col = lane; col < n; col += 32) {
    for (std::size_t r = 0; r < n; ++r) {
      double y = (piv[r] == static_cast<int>(col)) ? 1.0 : 0.0;
      for (std::size_t k = 0; k < r; ++k)
        y = fma(-lu[r * n + k], static_cast<double>(inv[k * n + col]), y);
      inv[r * n + col] = static_cast<T>(y);
    }
    for (std::size_t r = n; r-- > 0;) {
      double x = inv[r * n + col];
      for (std::size_t k = r + 1; k < n; ++k)
        x = fma(-lu[r * n + k], static_cast<double>(inv[k * n + col]), x);
      inv[r * n + col] = static_cast<T>(x / lu[r * n + r]);
    }
  }
}

template <typename T>
struct NodusBackboneState {
  DeviceMatrixView<T> g0;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_x;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y;
  std::vector<DeviceMatrixView<T>> g_prenorm;
  std::vector<DeviceMatrixView<T>> g_post;
  DeviceMatrixView<T> q0, k0, v0, a0_attn_out, a0_prenorm, a_cur;
  T* p0_probs = nullptr;
  std::vector<DeviceMatrixView<T>> da_in, dq_mat, dk_mat, dv_mat;
  std::vector<T*> dp_probs;
  std::vector<DeviceMatrixView<T>> da_attn_out, da_after_attn, dm_tanh, da_prenorm;
  DeviceMatrixView<T> g_cur;
};

template <typename T>
void launch_build_raw_ae_only(CudaContext& ctx,
                              std::size_t B_c,
                              std::size_t ne,
                              std::size_t na,
                              const T* R,
                              const T* atoms,
                              T* ae_out,
                              T* r_ae_out);

template <typename T>
void launch_build_1e_feat_with_spin_primal(CudaContext& ctx,
                                           std::size_t B_c,
                                           detail::GpuFeatureParams fp,
                                           const T* ae,
                                           const T* r_ae,
                                           const T* spins,
                                           T* feat_out);

template <typename T>
void launch_build_1e_feat_with_spin_5p_jet(CudaContext& ctx,
                                           bool first_order,
                                           std::size_t B_c,
                                           detail::GpuFeatureParams fp,
                                           const T* R,
                                           const T* atoms,
                                           const T* spins,
                                           const T* metric_chol_LT,
                                           DeviceJetView<T> feat_5p,
                                           DeviceJetView<T> ae_loc_5p,
                                           DeviceJetView<T> rae_loc_5p,
                                           T* feat_primal = nullptr,
                                           T* ae_primal = nullptr,
                                           T* rae_primal = nullptr);

template <typename T>
void launch_pack_qkv_weights(CudaContext& ctx,
                             std::size_t rows,
                             std::size_t c0,
                             std::size_t c1,
                             std::size_t c2,
                             std::size_t c3,
                             const T* w0,
                             T scale0,
                             const T* w1,
                             const T* w2,
                             const T* w3,
                             T* dst);

template <typename T>
void launch_tanh_bias_nf(CudaContext& ctx, const T* lin, const T* bias, T* out, std::size_t rows, std::size_t cols);

template <typename T>
void launch_fused_tanh_res_g0_rmsnorm_primal_warp(CudaContext& ctx,
                                                  const T* x_in,
                                                  const T* z_lin,
                                                  const T* z_bias,
                                                  const T* g0,
                                                  const T* g0_scale,
                                                  const T* norm_scale,
                                                  T* tanh_out,
                                                  T* prenorm_out,
                                                  T* out,
                                                  std::size_t rows,
                                                  std::size_t C,
                                                  std::size_t z_ld = 0);

template <typename T>
void launch_rmsnorm_primal_warp(CudaContext& ctx, const T* X, const T* scale, T* Y, std::size_t rows, std::size_t C);

template <typename T>
void launch_rmsnorm_vjp_tokens_warp(CudaContext& ctx,
                                    const T* X,
                                    const T* scale,
                                    const T* dY,
                                    T* dX,
                                    T* dy_yu_out,
                                    std::size_t rows,
                                    std::size_t C);

template <typename T>
void launch_biased_attention_primal_strided(CudaContext& ctx,
                                            bool upair_bias,
                                            std::size_t smem_bytes,
                                            std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t H,
                                            std::size_t qk_dim,
                                            std::size_t v_dim,
                                            const T* Q,
                                            const T* K,
                                            const T* V,
                                            const T* bias_all,
                                            std::size_t bias_ld,
                                            std::size_t bias_col0,
                                            T* out,
                                            bool accum_out,
                                            T* probs_out,
                                            std::size_t q_ld = 0,
                                            std::size_t k_ld = 0,
                                            std::size_t v_ld = 0);

template <typename T>
void launch_biased_attention_vjp(CudaContext& ctx,
                                 std::size_t B_c,
                                 std::size_t ne,
                                 std::size_t H,
                                 std::size_t qk_dim,
                                 std::size_t v_dim,
                                 const T* Q,
                                 const T* K,
                                 const T* V,
                                 const T* P_probs,
                                 const T* dOut,
                                 T inv_sqrt_qk,
                                 T* dBias_out,
                                 T* dQ_out,
                                 T* dK_out,
                                 T* dV_out);

template <typename T>
void launch_scatter_orb_env(CudaContext& ctx,
                            std::size_t B_c,
                            std::size_t ne,
                            std::size_t ns,
                            std::size_t s0,
                            std::size_t k_tot,
                            std::size_t M,
                            const T* lin_ch,
                            const T* bias,
                            const T* env_ch,
                            T* lin_plus_bias_out,
                            T* dst_b_k_n_m);

template <typename T>
void launch_assemble_lowrank_A(CudaContext& ctx,
                               std::size_t B_c,
                               std::size_t k_tot,
                               std::size_t ne,
                               std::size_t rank,
                               const T* a1e_opt,
                               const T* plr,
                               const T* v_mat,
                               T* full_A);

template <typename T>
void launch_lowrank_dP(CudaContext& ctx,
                       std::size_t B_c,
                       std::size_t k_tot,
                       std::size_t ne,
                       std::size_t rank,
                       const T* dA,
                       const T* v_mat,
                       T* dP_out);

template <typename T>
void launch_gather_dorb_channel(CudaContext& ctx,
                                std::size_t B_c,
                                std::size_t ne,
                                std::size_t ns,
                                std::size_t s0,
                                std::size_t k_tot,
                                std::size_t M,
                                const T* src_b_k_n_m,
                                T* dst_bns_km);

template <typename T>
void launch_scatter_add_spin_dx(CudaContext& ctx,
                                std::size_t B_c,
                                std::size_t ne,
                                std::size_t ns,
                                std::size_t s0,
                                std::size_t C,
                                const T* src_bns_c,
                                T* dst_bne_c);

template <typename T>
void launch_gather_spin_rows(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t ne,
                             std::size_t ns,
                             std::size_t s0,
                             std::size_t C,
                             const T* src_bne_c,
                             T* dst_bns_c);

template <typename T>
void preconfigure_eval_slater_kernels(CudaContext& ctx, std::size_t ne);

template <typename T>
void launch_nf_slogdet_and_inv(CudaContext& ctx,
                               DeviceArena& arena,
                               std::size_t M_mats,
                               std::size_t ne,
                               T* full_A,
                               double* signs_k,
                               double* logdets_k,
                               T* ainv_typed_out);

template <typename T>
void launch_combine_logsumexp_primal_vjp_warp(CudaContext& ctx,
                                              bool per_matrix,
                                              std::size_t B_c,
                                              std::size_t k_tot,
                                              std::size_t K_det,
                                              std::size_t ne,
                                              const double* signs_k,
                                              const double* logdets_k,
                                              const T* ainv_k,
                                              const T* j_simple,
                                              const T* j_neural,
                                              double state_scale,
                                              const T* walker_weights,
                                              T* sign_out,
                                              T* log_abs_out,
                                              T* dA_out,
                                              std::size_t state_idx = 0,
                                              const T* det_log_weights = nullptr,
                                              T* d_det_w_out = nullptr);

template <typename T>
void launch_eval_en_jastrow_primal_accum(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t na,
                                         const T* en_params,
                                         const T* d_r_ae,
                                         T* d_log_abs_inout);

template <typename T>
void launch_eval_en_jastrow_jet_accum(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t na,
                                      const T* en_params,
                                      ConstDeviceJetView<T> rae_loc_5p,
                                      bool has_metric,
                                      T* d_log_abs_inout,
                                      T* d_grad_inout,
                                      T* d_lap_inout);

template <typename T>
void launch_mb_jastrow_sum_primal(CudaContext& ctx,
                                  bool from_tanh,
                                  std::size_t B_c,
                                  std::size_t ne,
                                  std::size_t d_h,
                                  const T* h_mat,
                                  const T* b1,
                                  const T* w2,
                                  T* j_mb_out);

template <typename T>
void launch_transform_olr_det_rms_norm(CudaContext& ctx,
                                       std::size_t d_a,
                                       std::size_t k_tot,
                                       std::size_t rank,
                                       const T* raw_w,
                                       T* eff_w_out,
                                       double* inv_r_out);

template <typename T>
void launch_transform_lv_det_rms_norm(CudaContext& ctx,
                                      std::size_t k_tot,
                                      std::size_t rank,
                                      std::size_t ne,
                                      const T* raw_v,
                                      T* eff_v_out,
                                      double* inv_r_out);

template <typename T>
void launch_apply_lv_det_rms_norm_vjp_per_walker(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t k_tot,
                                                 std::size_t rank,
                                                 std::size_t ne,
                                                 const T* raw_v,
                                                 const double* inv_r_k,
                                                 T* dv_b_inout);

template <typename T>
void launch_apply_olr_det_rms_norm_vjp_accum(CudaContext& ctx,
                                             std::size_t d_a,
                                             std::size_t k_tot,
                                             std::size_t rank,
                                             const T* raw_w,
                                             const double* inv_r_k,
                                             const T* g_eff,
                                             T* g_raw_acc);

template <typename T>
void eval_nf_envelope_channel_vjp(CudaContext& ctx,
                                  std::size_t B_c,
                                  std::size_t B_total,
                                  std::size_t nelec_tot,
                                  std::size_t row_offset,
                                  const net::NodusFormerConfig& cfg,
                                  const net::EnvelopeSpec& spec,
                                  std::size_t ch_idx,
                                  const T* d_params_raw,
                                  const T* d_kpoints,
                                  const T* d_ae_all,
                                  const T* d_r_ae_all,
                                  ConstDeviceMatrixView<T> X_pre_env,
                                  ConstDeviceMatrixView<T> dY,
                                  DeviceMatrixView<T> dX_out,
                                  T* d_grad_params_acc,
                                  DeviceMatrixView<T> spring_dO,
                                  DeviceKfacStats<T>* kfac_stats,
                                  const T* d_walker_weights);

template <typename T>
void launch_reduce_scale_per_walker(CudaContext& ctx,
                                    std::size_t B_c,
                                    std::size_t ne,
                                    std::size_t C,
                                    const T* per_token_ds,
                                    T* ds_per_b_out);

template <typename T>
void launch_g0_scale_vjp(CudaContext& ctx,
                         std::size_t B_c,
                         std::size_t ne,
                         std::size_t d_g,
                         const T* g0,
                         const T* g0_scale,
                         const T* dg,
                         T* dg0_acc,
                         T* dgs_per_tok);

template <typename T>
void eval_rmsnorm_vjp_helper(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             std::size_t ne,
                             std::size_t C,
                             const net::NodusFormerWavefunction::ScaleRef& sr,
                             const T* P,
                             ConstDeviceMatrixView<T> X_in,
                             ConstDeviceMatrixView<T> dY,
                             DeviceMatrixView<T> dX_out,
                             const T* d_walker_weights,
                             T* d_grad_params_acc,
                             DeviceMatrixView<T> spring_dO,
                             DeviceKfacStats<T>* kfac_stats);

template <typename T>
const T* get_eff_iso_sigma_ptr(CudaContext& ctx,
                               DeviceArena& arena,
                               const net::NodusFormerConfig& cfg,
                               const net::EnvelopeSpec& spec,
                               std::size_t ch,
                               const T* P);

template <typename T>
const T* get_eff_iso_pi_ptr(CudaContext& ctx,
                            DeviceArena& arena,
                            const net::NodusFormerConfig& cfg,
                            const net::EnvelopeSpec& spec,
                            std::size_t ch,
                            const T* P);

template <typename T>
void get_eff_olr_ptrs(CudaContext& ctx,
                      DeviceArena& arena,
                      const net::NodusFormerConfig& cfg,
                      const net::NodusFormerWavefunction::Layout& lay,
                      const T* P,
                      const T*& w0_out,
                      const T*& w1_out,
                      long long& stride_out);

template <typename T>
const T* get_eff_lv_ptr(CudaContext& ctx,
                        DeviceArena& arena,
                        const net::NodusFormerConfig& cfg,
                        const net::NodusFormerWavefunction::Layout& lay,
                        const T* P,
                        double** inv_r_out = nullptr);

template <typename T>
const T* build_eff_params_if_needed(CudaContext& ctx,
                                    DeviceArena& arena,
                                    const net::NodusFormerConfig& cfg,
                                    const net::NodusFormerWavefunction::Layout& lay,
                                    std::size_t num_params,
                                    const T* P);

template <typename T>
const T* build_packed_pair_weights(CudaContext& ctx,
                                   DeviceArena& arena,
                                   const net::NodusFormerWavefunction::Layout& lay,
                                   std::size_t H,
                                   const T* P,
                                   std::size_t& h_tot_out);

template <typename T>
void evict_se_cache(const T* d_params);

void launch_large_fp64_slogdet_inverse(CudaContext& ctx,
                                       DeviceArena& arena,
                                       std::size_t matrices,
                                       std::size_t n,
                                       double* row_major_matrices,
                                       double* signs,
                                       double* logs,
                                       double* row_major_inverses,
                                       double min_pivot);

template <typename T>
void preconfigure_jet_kernels(CudaContext& ctx, const net::NodusFormerConfig& cfg, std::size_t ne, std::size_t rank);
void destroy_jet_graphs(const void* owner) noexcept;

template <typename T>
void nf_forward_backbone(const GpuNodusFormer<T>& wf,
                         CudaContext& ctx,
                         std::size_t B_c,
                         bool reuse,
                         std::size_t offset,
                         DeviceMatrixView<T> feat,
                         ConstDeviceMatrixView<T> pair_f_u,
                         NodusBackboneState<T>& st,
                         bool use_pg_attn_fwd_fast);

template <typename T>
void nf_backward_backbone(const GpuNodusFormer<T>& wf,
                          CudaContext& ctx,
                          std::size_t B_c,
                          std::size_t B_total,
                          DeviceMatrixView<T> feat,
                          ConstDeviceMatrixView<T> pair_f_u,
                          const NodusBackboneState<T>& st,
                          DeviceMatrixView<T> dg_cur,
                          DeviceMatrixView<T> da_cur,
                          T* eff_grad_acc,
                          DeviceKfacStats<T>* kfac_stats,
                          DeviceMatrixView<T> spring_buf,
                          const T* linear_walker_weights);

}  // namespace detail_nf

}  // namespace ferminet::cuda
