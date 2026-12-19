#include "ferminet/cuda/net.hpp"
#include "ferminet/net/pair_damping.hpp"
#include "ferminet/net/pair_rbf.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"
#include "src/cuda/net_nodusformer_jastrow_fast.cuh"
#include "src/cuda/net_nodusformer_se.cuh"
#include "src/cuda/net_nodusformer_slater.cuh"
#include "src/cuda/net_nodusformer_valgrad_fast.cuh"
#include "src/cuda/net_tape.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace {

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
  if constexpr (std::is_same_v<T, float>) return fmaf(a, b, c);
  else return fma(a, b, c);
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
  if constexpr (std::is_same_v<T, float>) return expf(x);
  else return exp(x);
}

template <typename T>
__device__ __forceinline__ T nf_tanh(T x) {
  if constexpr (std::is_same_v<T, float>) return tanhf(x);
  else return tanh(x);
}

template <typename T>
__device__ __forceinline__ T nf_sqrt(T x) {
  if constexpr (std::is_same_v<T, float>) return sqrtf(x);
  else return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T nf_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>) return rsqrtf(x);
  else return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T nf_fabs(T x) {
  if constexpr (std::is_same_v<T, float>) return fabsf(x);
  else return fabs(x);
}

template <typename T>
__device__ __forceinline__ T nf_log(T x) {
  if constexpr (std::is_same_v<T, float>) return logf(x);
  else return log(x);
}

template <typename T>
__device__ __forceinline__ T nf_log1p(T x) {
  if constexpr (std::is_same_v<T, float>) return log1pf(x);
  else return log1p(x);
}

template <typename T>
__device__ __forceinline__ T nf_fmax(T a, T b) {
  if constexpr (std::is_same_v<T, float>) return fmaxf(a, b);
  else return fmax(a, b);
}

template <typename T>
__device__ __forceinline__ void nf_sincos(T x, T* s, T* c) {
  if constexpr (std::is_same_v<T, float>) sincosf(x, s, c);
  else sincos(x, s, c);
}

template <typename T>
__device__ __forceinline__ T nf_neg_inf() {
  if constexpr (std::is_same_v<T, float>) return -INFINITY;
  else return -INFINITY;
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
    if (other > val) val = other;
  }
  return val;
}

// Bijective upper-triangular index for `0 <= a < b < ne`:
__device__ __forceinline__ std::size_t upair_index_dev(std::size_t a,
                                                       std::size_t b,
                                                       std::size_t ne) {
  return (a * (2 * ne - 1 - a)) / 2 + (b - a - 1);
}

// O(1) exact inverse mapping `0 <= p < ne * (ne - 1) / 2` -> `(i, j)` with `0 <= i < j < ne`
// (integer-verified FP32 sqrtf with zero FP64 `sqrt(double)` instructions):
__device__ __forceinline__ void unpack_upair_dev(std::size_t p,
                                                 std::size_t ne,
                                                 std::size_t& i_out,
                                                 std::size_t& j_out) {
  nf_attn_fast::unpack_upair_fast_dev(p, ne, i_out, j_out);
}

// Evaluate a single RBF feature `k` in `0..15` using fast `rsqrt` (no slow `pow`):
template <typename T, bool CoreRbf = false>
__device__ __forceinline__ void eval_rbf_single_dev(int k,
                                                    T u,
                                                    T& val,
                                                    T* d1_out,
                                                    T* d2_out) {
  net::eval_rbf_single_hd<T, CoreRbf>(k, u, val, d1_out, d2_out);
}

template <typename T>
__device__ __forceinline__ void get_pair_jac_T(std::size_t b,
                                               std::size_t i,
                                               std::size_t j,
                                               std::size_t ne,
                                               const T* metric_b,
                                               T Ji[3][3],
                                               T Jj[3][3]) {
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
__device__ __forceinline__ T nf_zora_features(const detail::GpuFeatureParams& fp,
                                             std::size_t atom, T r, T x, T y, T z, T* dst) {
  const T scale = atom < 64 ? static_cast<T>(fp.z_scale[atom]) : T(1);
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
      const T gr_norm2 = r_grad_out[0] * r_grad_out[0] + r_grad_out[1] * r_grad_out[1] +
                         r_grad_out[2] * r_grad_out[2];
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
  for (int m = 0; m < 3; ++m) nf_sincos(k2Pi * s_val[m], &sin_v[m], &cos_v[m]);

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
  if (!fp.include_r_ae) return;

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
    for (int d = 0; d < 3; ++d) rho_grad[d] = inv_2pi * inv_2sqrtQ * Q_grad[d];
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
    const T rg_norm2 =
        rho_grad[0] * rho_grad[0] + rho_grad[1] * rho_grad[1] + rho_grad[2] * rho_grad[2];
    feat[0][0] = nf_log1p(rho);
    feat[1][0] = inv_1pr * rho_grad[0];
    feat[2][0] = inv_1pr * rho_grad[1];
    feat[3][0] = inv_1pr * rho_grad[2];
    feat[4][0] = inv_1pr * rho_lap - (inv_1pr * inv_1pr) * rg_norm2;
  }
}

// =============================================================================
// 1. Fused Primal & Unordered-Pair Kernels (`eval_log_psi_chunk`, `eval_val_grad_chunk`)
// =============================================================================

// Build ONLY `ae` and `r_ae` (`[B_c * ne * na]`) without `O(N^2)` `ee / r_ee`!
template <typename T>
__global__ void build_raw_ae_only_kernel(std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t na,
                                         const T* R,
                                         const T* atoms,
                                         T* ae_out,
                                         T* r_ae_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * na) return;
  const std::size_t I = idx % na;
  const std::size_t bi = idx / na;
  const T* ri = R + bi * 3;
  const T* aI = atoms + I * 3;
  const T ux = ri[0] - aI[0];
  const T uy = ri[1] - aI[1];
  const T uz = ri[2] - aI[2];
  ae_out[idx * 3 + 0] = ux;
  ae_out[idx * 3 + 1] = uy;
  ae_out[idx * 3 + 2] = uz;
  r_ae_out[idx] = nf_sqrt(ux * ux + uy * uy + uz * uz);
}

// Pack up to 16 `[32, H]` `pair_w` parameter matrices into `[32, n_layers_pair * H]` for single-GEMM bias projection!
struct PairWeightOffsets {
  std::size_t off[16];
};

template <typename T>
__global__ void pack_pair_weights_kernel(const T* P,
                                         PairWeightOffsets offs,
                                         std::size_t n_pair_layers,
                                         std::size_t H,
                                         T* dst_32_x_htot) {
  const std::size_t h_tot = n_pair_layers * H;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= kPairFeatDim * h_tot) return;
  const std::size_t m = idx / h_tot;
  const std::size_t col = idx % h_tot;
  const std::size_t l = col / H;
  const std::size_t h = col % H;
  dst_32_x_htot[idx] = P[offs.off[l] + m * H + h];
}

template <typename T>
__global__ void scale_copy_weights_kernel(const T* src, T scale, std::size_t n, T* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = src[idx] * scale;
}

template <typename T>
__device__ __forceinline__ void eval_sigma_eff_dev(T raw_s,
                                                   T sigma_min,
                                                   T& s_eff,
                                                   T* ds_out = nullptr) {
  constexpr T kBeta = static_cast<T>(net::NodusFormerWavefunction::kEnvelopeSigmaSoftplusBeta);
  const T x = kBeta * (raw_s - sigma_min);
  const T abs_x = nf_fabs(x);
  const T sp = nf_fmax(x, T(0)) + nf_log1p(nf_exp(-abs_x));
  s_eff = sigma_min + sp / kBeta;
  if (ds_out != nullptr) {
    if (x >= T(0)) {
      *ds_out = T(1) / (T(1) + nf_exp(-x));
    } else {
      const T ex = nf_exp(x);
      *ds_out = ex / (T(1) + ex);
    }
  }
}

template <typename T>
__global__ void transform_sigma_eff_kernel(std::size_t n,
                                           T sigma_min,
                                           const T* __restrict__ raw_sig,
                                           T* __restrict__ eff_sig_out,
                                           T* __restrict__ dsig_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  T se = T(0), ds = T(0);
  eval_sigma_eff_dev<T>(raw_sig[idx], sigma_min, se, dsig_out ? &ds : nullptr);
  eff_sig_out[idx] = se;
  if (dsig_out != nullptr) dsig_out[idx] = ds;
}

inline bool needs_nf_sigma_floor(const net::NodusFormerConfig& cfg,
                                 const net::EnvelopeSpec& spec) noexcept {
  return (cfg.envelope_sigma_min > 0.0) && (spec.natoms > 0) &&
         (spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
          spec.cfg.kind == net::EnvelopeKind::kBottleneck);
}

inline bool needs_nf_pi_norm(const net::NodusFormerConfig& cfg,
                             const net::EnvelopeSpec& spec) noexcept {
  return cfg.normalize_envelope_pi && (spec.natoms > 0) &&
         (spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
          spec.cfg.kind == net::EnvelopeKind::kBottleneck);
}

inline std::size_t nf_layout_num_electrons(const net::NodusFormerWavefunction::Layout& lay) noexcept {
  std::size_t ne = 0;
  for (std::size_t ns : lay.active_spin_counts) ne += ns;
  return ne;
}

inline bool needs_nf_lr_head_norm(const net::NodusFormerConfig& cfg,
                                  const net::NodusFormerWavefunction::Layout& lay) noexcept {
  return cfg.normalize_lowrank_heads && (cfg.lowrank_rank > 0) && (lay.k_tot > 0) &&
         (lay.many_body_dim > 0) && (nf_layout_num_electrons(lay) > 0);
}

__device__ inline double lr_norm_block_sum_256(double v) {
  constexpr unsigned int kFullMask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(kFullMask, v, off);
  }
  __shared__ double smem[8];
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  double total = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0;
  if (warp == 0) {
    for (int off = 4; off > 0; off >>= 1) {
      total += __shfl_xor_sync(kFullMask, total, off);
    }
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  const double res = smem[0];
  __syncthreads();
  return res;
}

template <typename T>
__global__ void transform_olr_det_rms_norm_kernel(std::size_t d_a,
                                                  std::size_t k_tot,
                                                  std::size_t rank,
                                                  const T* __restrict__ raw_w,
                                                  T* __restrict__ eff_w_out,
                                                  double* __restrict__ inv_r_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n = d_a * rank;
  if (k >= k_tot || n == 0) return;
  const std::size_t mr = k_tot * rank;
  double local_ms = 0.0;
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const double v = static_cast<double>(raw_w[i * mr + k * rank + r]);
    local_ms += v * v;
  }
  const double ms = lr_norm_block_sum_256(local_ms);
  const double inv_r = 1.0 / sqrt(ms / static_cast<double>(n) +
                                  net::NodusFormerWavefunction::kLowrankHeadNormEps);
  if (inv_r_out != nullptr && threadIdx.x == 0) inv_r_out[k] = inv_r;
  if (eff_w_out == nullptr) return;
  const double s = (0.2 / sqrt(static_cast<double>(d_a))) * inv_r;
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    eff_w_out[idx] = static_cast<T>(static_cast<double>(raw_w[idx]) * s);
  }
}

template <typename T>
__global__ void transform_lv_det_rms_norm_kernel(std::size_t k_tot,
                                                 std::size_t rank,
                                                 std::size_t ne,
                                                 const T* __restrict__ raw_v,
                                                 T* __restrict__ eff_v_out,
                                                 double* __restrict__ inv_r_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n = rank * ne;
  if (k >= k_tot || n == 0) return;
  const T* src = raw_v + k * n;
  double local_ms = 0.0;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    const double v = static_cast<double>(src[j]);
    local_ms += v * v;
  }
  const double ms = lr_norm_block_sum_256(local_ms);
  const double inv_r = 1.0 / sqrt(ms / static_cast<double>(n) +
                                  net::NodusFormerWavefunction::kLowrankHeadNormEps);
  if (inv_r_out != nullptr && threadIdx.x == 0) inv_r_out[k] = inv_r;
  if (eff_v_out == nullptr) return;
  const double s = (1.0 / sqrt(static_cast<double>(rank))) * inv_r;
  T* dst = eff_v_out + k * n;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    dst[j] = static_cast<T>(static_cast<double>(src[j]) * s);
  }
}

template <typename T>
__global__ void apply_lv_det_rms_norm_vjp_per_walker_kernel(std::size_t B_c,
                                                            std::size_t k_tot,
                                                            std::size_t rank,
                                                            std::size_t ne,
                                                            const T* __restrict__ raw_v,
                                                            const double* __restrict__ inv_r_k,
                                                            T* __restrict__ dv_b_inout) {
  const std::size_t bk = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t n = rank * ne;
  if (bk >= B_c * k_tot || n == 0) return;
  const std::size_t k = bk % k_tot;
  const T* src = raw_v + k * n;
  T* g = dv_b_inout + bk * n;
  const double inv_r = inv_r_k[k];
  const double s = (1.0 / sqrt(static_cast<double>(rank))) * inv_r;
  double dot = 0.0;
  for (std::size_t j = static_cast<std::size_t>(lane); j < n; j += 32) {
    dot += static_cast<double>(g[j]) * (static_cast<double>(src[j]) * inv_r);
  }
  constexpr unsigned int kFullMask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor_sync(kFullMask, dot, off);
  }
  const double c = dot / static_cast<double>(n);
  for (std::size_t j = static_cast<std::size_t>(lane); j < n; j += 32) {
    const double u = static_cast<double>(src[j]) * inv_r;
    g[j] = static_cast<T>(s * (static_cast<double>(g[j]) - c * u));
  }
}

template <typename T>
__global__ void apply_olr_det_rms_norm_vjp_accum_kernel(std::size_t d_a,
                                                        std::size_t k_tot,
                                                        std::size_t rank,
                                                        const T* __restrict__ raw_w,
                                                        const double* __restrict__ inv_r_k,
                                                        const T* __restrict__ g_eff,
                                                        T* __restrict__ g_raw_acc) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n = d_a * rank;
  if (k >= k_tot || n == 0) return;
  const std::size_t mr = k_tot * rank;
  const double inv_r = inv_r_k[k];
  const double s = (0.2 / sqrt(static_cast<double>(d_a))) * inv_r;
  double local_dot = 0.0;
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    local_dot += static_cast<double>(g_eff[idx]) * (static_cast<double>(raw_w[idx]) * inv_r);
  }
  const double dot = lr_norm_block_sum_256(local_dot);
  const double c = dot / static_cast<double>(n);
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    const double u = static_cast<double>(raw_w[idx]) * inv_r;
    const double proj = s * (static_cast<double>(g_eff[idx]) - c * u);
    g_raw_acc[idx] = static_cast<T>(static_cast<double>(g_raw_acc[idx]) + proj);
  }
}

template <typename T>
__global__ void apply_olr_det_rms_norm_vjp_per_walker_kernel(std::size_t B_c,
                                                             std::size_t d_a,
                                                             std::size_t k_tot,
                                                             std::size_t rank,
                                                             const T* __restrict__ raw_w,
                                                             const double* __restrict__ inv_r_k,
                                                             T* __restrict__ spring_olr_base,
                                                             std::size_t spring_ld) {
  const std::size_t bk = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t n = d_a * rank;
  if (bk >= B_c * k_tot || n == 0) return;
  const std::size_t b = bk / k_tot;
  const std::size_t k = bk % k_tot;
  const std::size_t mr = k_tot * rank;
  T* g_b = spring_olr_base + b * spring_ld;
  const double inv_r = inv_r_k[k];
  const double s = (0.2 / sqrt(static_cast<double>(d_a))) * inv_r;
  double dot = 0.0;
  for (std::size_t t = static_cast<std::size_t>(lane); t < n; t += 32) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    dot += static_cast<double>(g_b[idx]) * (static_cast<double>(raw_w[idx]) * inv_r);
  }
  constexpr unsigned int kFullMask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor_sync(kFullMask, dot, off);
  }
  const double c = dot / static_cast<double>(n);
  for (std::size_t t = static_cast<std::size_t>(lane); t < n; t += 32) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    const double u = static_cast<double>(raw_w[idx]) * inv_r;
    g_b[idx] = static_cast<T>(s * (static_cast<double>(g_b[idx]) - c * u));
  }
}

template <typename T>
__global__ void scale_olr_kfac_g_kernel(std::size_t d_a,
                                        std::size_t k_tot,
                                        std::size_t rank,
                                        const double* __restrict__ inv_r_k,
                                        T* __restrict__ g_mat,
                                        std::size_t g_ld) {
  const std::size_t mr = k_tot * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= mr * mr || d_a == 0 || rank == 0) return;
  const std::size_t p = idx / mr;
  const std::size_t q = idx % mr;
  const double target = 0.2 / sqrt(static_cast<double>(d_a));
  const double sc = (target * inv_r_k[p / rank]) * (target * inv_r_k[q / rank]);
  T& val = g_mat[p * g_ld + q];
  val = static_cast<T>(static_cast<double>(val) * sc);
}

template <typename T>
__global__ void scale_lv_kron_kfac_g_kernel(std::size_t k,
                                            std::size_t rank,
                                            std::size_t ne,
                                            const double* __restrict__ inv_r_k,
                                            T* __restrict__ g_mat,
                                            std::size_t g_ld) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= ne * ne || rank == 0) return;
  const std::size_t p = idx / ne;
  const std::size_t q = idx % ne;
  const double s = (1.0 / sqrt(static_cast<double>(rank))) * inv_r_k[k];
  T& val = g_mat[p * g_ld + q];
  val = static_cast<T>(static_cast<double>(val) * (s * s));
}

template <typename T>
__global__ void transform_pi_rms_norm_kernel(std::size_t na,
                                             std::size_t n_cols,
                                             const T* __restrict__ raw_pi,
                                             T* __restrict__ eff_pi_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= n_cols || na == 0) return;
  double ms = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double v = static_cast<double>(raw_pi[I * n_cols + m]);
    ms += v * v;
  }
  const double s =
      1.0 / sqrt(ms / static_cast<double>(na) + net::NodusFormerWavefunction::kEnvelopePiNormEps);
  for (std::size_t I = 0; I < na; ++I) {
    eff_pi_out[I * n_cols + m] = static_cast<T>(static_cast<double>(raw_pi[I * n_cols + m]) * s);
  }
}

template <typename T>
__global__ void apply_pi_rms_norm_vjp_per_walker_kernel(std::size_t B_c,
                                                        std::size_t na,
                                                        std::size_t n_cols,
                                                        const T* __restrict__ raw_pi,
                                                        T* __restrict__ dpi_b_inout) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_cols || na == 0) return;
  const std::size_t b = idx / n_cols;
  const std::size_t m = idx % n_cols;
  const double inv_na = 1.0 / static_cast<double>(na);
  double ms = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double v = static_cast<double>(raw_pi[I * n_cols + m]);
    ms += v * v;
  }
  const double s = 1.0 / sqrt(ms * inv_na + net::NodusFormerWavefunction::kEnvelopePiNormEps);
  T* base = dpi_b_inout + b * (na * n_cols) + m;
  double dot = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double pi_eff = static_cast<double>(raw_pi[I * n_cols + m]) * s;
    dot += static_cast<double>(base[I * n_cols]) * pi_eff;
  }
  const double c = dot * inv_na;
  for (std::size_t I = 0; I < na; ++I) {
    const double pi_eff = static_cast<double>(raw_pi[I * n_cols + m]) * s;
    const double g_eff = static_cast<double>(base[I * n_cols]);
    base[I * n_cols] = static_cast<T>(s * (g_eff - c * pi_eff));
  }
}

template <typename T>
const T* get_eff_iso_sigma_ptr(CudaContext& ctx,
                               DeviceArena& arena,
                               const net::NodusFormerConfig& cfg,
                               const net::EnvelopeSpec& spec,
                               std::size_t ch,
                               const T* P) {
  if (spec.cfg.kind == net::EnvelopeKind::kNull || spec.natoms == 0 || ch >= spec.channels.size()) {
    return nullptr;
  }
  const auto& cm = spec.channels[ch];
  if (!needs_nf_sigma_floor(cfg, spec)) return P + cm.off_sigma;
  const std::size_t n_inner =
      (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : cm.out_dim;
  const std::size_t cnt = spec.natoms * n_inner;
  if (cnt == 0) return P + cm.off_sigma;
  T* eff = arena.alloc<T>(cnt);
  transform_sigma_eff_kernel<T>
      <<<static_cast<unsigned int>((cnt + 255) / 256), 256, 0, ctx.stream()>>>(
          cnt, static_cast<T>(cfg.envelope_sigma_min), P + cm.off_sigma, eff, nullptr);
  return eff;
}

template <typename T>
const T* get_eff_iso_pi_ptr(CudaContext& ctx,
                            DeviceArena& arena,
                            const net::NodusFormerConfig& cfg,
                            const net::EnvelopeSpec& spec,
                            std::size_t ch,
                            const T* P) {
  if (spec.cfg.kind == net::EnvelopeKind::kNull || spec.natoms == 0 || ch >= spec.channels.size()) {
    return nullptr;
  }
  const auto& cm = spec.channels[ch];
  if (!needs_nf_pi_norm(cfg, spec)) return P + cm.off_pi;
  const std::size_t n_inner =
      (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : cm.out_dim;
  const std::size_t cnt = spec.natoms * n_inner;
  if (cnt == 0) return P + cm.off_pi;
  T* eff = arena.alloc<T>(cnt);
  transform_pi_rms_norm_kernel<T>
      <<<static_cast<unsigned int>((n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
          spec.natoms, n_inner, P + cm.off_pi, eff);
  return eff;
}

template <typename T>
const T* get_eff_olr_ptr(CudaContext& ctx,
                         DeviceArena& arena,
                         const net::NodusFormerConfig& cfg,
                         const net::NodusFormerWavefunction::Layout& lay,
                         std::size_t ch,
                         const T* P,
                         double** inv_r_out = nullptr) {
  if (inv_r_out) *inv_r_out = nullptr;
  if (ch >= lay.orbital_lr.size()) return nullptr;
  const auto& olr = lay.orbital_lr[ch];
  if (!needs_nf_lr_head_norm(cfg, lay) || lay.many_body_dim == 0) return P + olr.off_w;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t k_tot = lay.k_tot;
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t cnt = d_a * k_tot * rank;
  T* eff = arena.alloc<T>(cnt);
  double* d_inv_r = inv_r_out ? arena.alloc<double>(k_tot) : nullptr;
  transform_olr_det_rms_norm_kernel<T>
      <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
          d_a, k_tot, rank, P + olr.off_w, eff, d_inv_r);
  if (inv_r_out) *inv_r_out = d_inv_r;
  return eff;
}

template <typename T>
void get_eff_olr_ptrs(CudaContext& ctx,
                      DeviceArena& arena,
                      const net::NodusFormerConfig& cfg,
                      const net::NodusFormerWavefunction::Layout& lay,
                      const T* P,
                      const T*& w0_out,
                      const T*& w1_out,
                      long long& stride_out) {
  const std::size_t n_ch = lay.orbital_lr.size();
  w0_out = nullptr;
  w1_out = nullptr;
  stride_out = -1LL;
  if (n_ch == 0) return;
  if (!needs_nf_lr_head_norm(cfg, lay) || lay.many_body_dim == 0) {
    w0_out = P + lay.orbital_lr[0].off_w;
    if (n_ch > 1) {
      w1_out = P + lay.orbital_lr[1].off_w;
      if (lay.orbital_lr[1].off_w >= lay.orbital_lr[0].off_w) {
        stride_out = static_cast<long long>(lay.orbital_lr[1].off_w - lay.orbital_lr[0].off_w);
      }
    }
    return;
  }
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t k_tot = lay.k_tot;
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t sz_ch = d_a * k_tot * rank;
  T* buf = arena.alloc<T>(n_ch * sz_ch);
  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    transform_olr_det_rms_norm_kernel<T>
        <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
            d_a, k_tot, rank, P + lay.orbital_lr[ch].off_w, buf + ch * sz_ch, nullptr);
  }
  w0_out = buf;
  if (n_ch > 1) {
    w1_out = buf + sz_ch;
    stride_out = static_cast<long long>(sz_ch);
  }
}

template <typename T>
const T* get_eff_lv_ptr(CudaContext& ctx,
                        DeviceArena& arena,
                        const net::NodusFormerConfig& cfg,
                        const net::NodusFormerWavefunction::Layout& lay,
                        const T* P,
                        double** inv_r_out = nullptr) {
  if (inv_r_out) *inv_r_out = nullptr;
  if (!needs_nf_lr_head_norm(cfg, lay)) return P + lay.off_lowrank_v;
  const std::size_t ne = nf_layout_num_electrons(lay);
  const std::size_t k_tot = lay.k_tot;
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t cnt = k_tot * rank * ne;
  if (cnt == 0) return P + lay.off_lowrank_v;
  T* eff = arena.alloc<T>(cnt);
  double* d_inv_r = inv_r_out ? arena.alloc<double>(k_tot) : nullptr;
  transform_lv_det_rms_norm_kernel<T>
      <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
          k_tot, rank, ne, P + lay.off_lowrank_v, eff, d_inv_r);
  if (inv_r_out) *inv_r_out = d_inv_r;
  return eff;
}

template <typename T>
const T* build_eff_params_if_needed(CudaContext& ctx,
                                    DeviceArena& arena,
                                    const net::NodusFormerConfig& cfg,
                                    const net::NodusFormerWavefunction::Layout& lay,
                                    std::size_t num_params,
                                    const T* P) {
  const bool fs1 = needs_nf_sigma_floor(cfg, lay.env_1e_spec);
  const bool fsr = needs_nf_sigma_floor(cfg, lay.env_lr_spec);
  const bool fp1 = needs_nf_pi_norm(cfg, lay.env_1e_spec);
  const bool fpr = needs_nf_pi_norm(cfg, lay.env_lr_spec);
  const bool flr = needs_nf_lr_head_norm(cfg, lay);
  if (!fs1 && !fsr && !fp1 && !fpr && !flr) return P;
  T* P_eff = arena.alloc<T>(num_params);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(P_eff, P, num_params * sizeof(T), cudaMemcpyDeviceToDevice,
                                      ctx.stream()));
  const T smin = static_cast<T>(cfg.envelope_sigma_min);
  auto xform_spec = [&](const net::EnvelopeSpec& spec, bool do_sig, bool do_pi) {
    if (!do_sig && !do_pi) return;
    for (const auto& cm : spec.channels) {
      const std::size_t n_inner =
          (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : cm.out_dim;
      const std::size_t cnt = spec.natoms * n_inner;
      if (cnt == 0) continue;
      if (do_sig) {
        transform_sigma_eff_kernel<T>
            <<<static_cast<unsigned int>((cnt + 255) / 256), 256, 0, ctx.stream()>>>(
                cnt, smin, P + cm.off_sigma, P_eff + cm.off_sigma, nullptr);
      }
      if (do_pi) {
        transform_pi_rms_norm_kernel<T>
            <<<static_cast<unsigned int>((n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
                spec.natoms, n_inner, P + cm.off_pi, P_eff + cm.off_pi);
      }
    }
  };
  xform_spec(lay.env_1e_spec, fs1, fp1);
  xform_spec(lay.env_lr_spec, fsr, fpr);
  if (flr) {
    const std::size_t d_a = lay.many_body_dim;
    const std::size_t k_tot = lay.k_tot;
    const std::size_t rank = cfg.lowrank_rank;
    const std::size_t ne = nf_layout_num_electrons(lay);
    if (d_a > 0) {
      for (const auto& olr : lay.orbital_lr) {
        transform_olr_det_rms_norm_kernel<T>
            <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
                d_a, k_tot, rank, P + olr.off_w, P_eff + olr.off_w, nullptr);
      }
    }
    if (ne > 0) {
      transform_lv_det_rms_norm_kernel<T>
          <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
              k_tot, rank, ne, P + lay.off_lowrank_v, P_eff + lay.off_lowrank_v, nullptr);
    }
  }
  return P_eff;
}

template <typename T>
__global__ void eval_en_jastrow_primal_accum_kernel(std::size_t B_c,
                                                    std::size_t ne,
                                                    std::size_t na,
                                                    const T* __restrict__ en_params,
                                                    const T* __restrict__ d_r_ae,
                                                    T* __restrict__ d_log_abs_inout) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c || d_log_abs_inout == nullptr || na == 0) return;
  constexpr double eps2 = net::NodusFormerWavefunction::kEnJastrowAlphaEps *
                          net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  double acc = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const T* r_row = d_r_ae + (b * ne + i) * na;
    for (std::size_t I = 0; I < na; ++I) {
      const double cI = static_cast<double>(en_params[I]);
      const double alpI = static_cast<double>(en_params[na + I]);
      const double aI = sqrt(alpI * alpI + eps2);
      acc += (cI * aI * aI) / (aI + static_cast<double>(r_row[I]));
    }
  }
  acc = warp_sum_nf<double>(acc);
  if (lane == 0) {
    d_log_abs_inout[b] = static_cast<T>(static_cast<double>(d_log_abs_inout[b]) + acc);
  }
}

template <typename T>
__global__ void eval_en_jastrow_valgrad_obc_accum_kernel(std::size_t B_c,
                                                         std::size_t ne,
                                                         std::size_t na,
                                                         const T* __restrict__ en_params,
                                                         const T* __restrict__ d_ae,
                                                         const T* __restrict__ d_r_ae,
                                                         T* __restrict__ d_log_abs_inout,
                                                         T* __restrict__ d_grad_inout) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c || na == 0) return;
  constexpr double eps2 = net::NodusFormerWavefunction::kEnJastrowAlphaEps *
                          net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  constexpr double kTiny = 1e-30;
  double val_acc = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t bi = b * ne + i;
    const T* ae_row = d_ae + bi * na * 3;
    const T* r_row = d_r_ae + bi * na;
    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const double cI = static_cast<double>(en_params[I]);
      const double alpI = static_cast<double>(en_params[na + I]);
      const double aI = sqrt(alpI * alpI + eps2);
      const double ca2 = cI * aI * aI;
      const double r = static_cast<double>(r_row[I]);
      const double inv_apr = 1.0 / (aI + r);
      val_acc += ca2 * inv_apr;
      if (d_grad_inout != nullptr && r > kTiny) {
        const double coeff = (-ca2 * inv_apr * inv_apr) / r;
        g0 += coeff * static_cast<double>(ae_row[I * 3 + 0]);
        g1 += coeff * static_cast<double>(ae_row[I * 3 + 1]);
        g2 += coeff * static_cast<double>(ae_row[I * 3 + 2]);
      }
    }
    if (d_grad_inout != nullptr) {
      T* gd = d_grad_inout + (b * ne + i) * 3;
      gd[0] = static_cast<T>(static_cast<double>(gd[0]) + g0);
      gd[1] = static_cast<T>(static_cast<double>(gd[1]) + g1);
      gd[2] = static_cast<T>(static_cast<double>(gd[2]) + g2);
    }
  }
  if (d_log_abs_inout != nullptr) {
    val_acc = warp_sum_nf<double>(val_acc);
    if (lane == 0) {
      d_log_abs_inout[b] = static_cast<T>(static_cast<double>(d_log_abs_inout[b]) + val_acc);
    }
  }
}

template <typename T>
__global__ void eval_en_jastrow_jet_accum_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t na,
                                                 const T* __restrict__ en_params,
                                                 ConstDeviceJetView<T> rae_loc_5p,
                                                 bool has_metric,
                                                 T* __restrict__ d_log_abs_inout,
                                                 T* __restrict__ d_grad_inout,
                                                 T* __restrict__ d_lap_inout) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c || na == 0) return;
  constexpr double eps2 = net::NodusFormerWavefunction::kEnJastrowAlphaEps *
                          net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  constexpr double kTiny = 1e-30;
  double val_acc = 0.0;
  double lap_acc = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t bi = b * ne + i;
    const T* rv = rae_loc_5p.val_ptr(bi);
    const T* rg0 = rae_loc_5p.grad_ptr(bi, 0);
    const T* rg1 = rae_loc_5p.grad_ptr(bi, 1);
    const T* rg2 = rae_loc_5p.grad_ptr(bi, 2);
    const T* rlp = rae_loc_5p.lap_ptr(bi);
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const double cI = static_cast<double>(en_params[I]);
      const double alpI = static_cast<double>(en_params[na + I]);
      const double aI = sqrt(alpI * alpI + eps2);
      const double ca2 = cI * aI * aI;
      const double r = static_cast<double>(rv[I]);
      const double inv_apr = 1.0 / (aI + r);
      val_acc += ca2 * inv_apr;
      if (r > kTiny) {
        const double dr0 = static_cast<double>(rg0[I]);
        const double dr1 = static_cast<double>(rg1[I]);
        const double dr2 = static_cast<double>(rg2[I]);
        const double f1 = -ca2 * inv_apr * inv_apr;
        gx += f1 * dr0;
        gy += f1 * dr1;
        gz += f1 * dr2;
        if (d_lap_inout != nullptr) {
          const double inv_apr3 = inv_apr * inv_apr * inv_apr;
          if (!has_metric) {
            lap_acc += (-2.0 * ca2 * aI * inv_apr3) / r;
          } else {
            const double rl = static_cast<double>(rlp[I]);
            const double gr2 = dr0 * dr0 + dr1 * dr1 + dr2 * dr2;
            lap_acc += -ca2 * inv_apr3 * (aI * rl + (r * rl - 2.0 * gr2));
          }
        }
      }
    }
    if (d_grad_inout != nullptr) {
      T* gd = d_grad_inout + (b * ne + i) * 3;
      gd[0] = static_cast<T>(static_cast<double>(gd[0]) + gx);
      gd[1] = static_cast<T>(static_cast<double>(gd[1]) + gy);
      gd[2] = static_cast<T>(static_cast<double>(gd[2]) + gz);
    }
  }
  if (d_log_abs_inout != nullptr) {
    val_acc = warp_sum_nf<double>(val_acc);
    if (lane == 0) {
      d_log_abs_inout[b] = static_cast<T>(static_cast<double>(d_log_abs_inout[b]) + val_acc);
    }
  }
  if (d_lap_inout != nullptr) {
    lap_acc = warp_sum_nf<double>(lap_acc);
    if (lane == 0) {
      d_lap_inout[b] = static_cast<T>(static_cast<double>(d_lap_inout[b]) + lap_acc);
    }
  }
}

template <typename T>
__global__ void eval_en_jastrow_vjp_per_walker_kernel(std::size_t B_c,
                                                      std::size_t ne,
                                                      std::size_t na,
                                                      const T* __restrict__ en_params,
                                                      const T* __restrict__ d_r_ae,
                                                      T* __restrict__ d_en_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * na || na == 0) return;
  const std::size_t b = idx / na;
  const std::size_t I = idx % na;
  constexpr double eps2 = net::NodusFormerWavefunction::kEnJastrowAlphaEps *
                          net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  const double cI = static_cast<double>(en_params[I]);
  const double alpI = static_cast<double>(en_params[na + I]);
  const double aI = sqrt(alpI * alpI + eps2);
  const double a2 = aI * aI;
  const double c_alp = cI * alpI;
  double dc = 0.0;
  double dalp = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const double r = static_cast<double>(d_r_ae[(b * ne + i) * na + I]);
    const double inv_apr = 1.0 / (aI + r);
    dc += a2 * inv_apr;
    dalp += c_alp * (aI + 2.0 * r) * (inv_apr * inv_apr);
  }
  d_en_b_out[b * (2 * na) + I] = static_cast<T>(dc);
  d_en_b_out[b * (2 * na) + na + I] = static_cast<T>(dalp);
}

template <typename T>
__global__ void transpose_bkm_to_kbm_kernel(std::size_t B_c,
                                            std::size_t k_tot,
                                            std::size_t mat_elems,
                                            const T* __restrict__ src_b_k_m,
                                            T* __restrict__ dst_k_b_m) {
  const std::size_t total = B_c * k_tot * mat_elems;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t elem = idx % mat_elems;
  const std::size_t bk = idx / mat_elems;
  const std::size_t k = bk % k_tot;
  const std::size_t b = bk / k_tot;
  dst_k_b_m[(k * B_c + b) * mat_elems + elem] = src_b_k_m[idx];
}

__global__ void shift_raw_logdets_kernel(std::size_t B,
                                         std::size_t K_det,
                                         const double* __restrict__ delta_k,
                                         double* __restrict__ raw_logdets) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * K_det) return;
  const double v = raw_logdets[idx];
  if (isfinite(v)) {
    raw_logdets[idx] = v - delta_k[idx % K_det];
  }
}

template <typename T>
__global__ void nf_env_isotropic_primal_kernel(std::size_t B_c,
                                               std::size_t nelec_tot,
                                               std::size_t row_offset,
                                               std::size_t n_el,
                                               std::size_t na,
                                               std::size_t D_out,
                                               const T* __restrict__ pi,
                                               const T* __restrict__ sigma_eff,
                                               const T* __restrict__ d_r_ae_all,
                                               T* __restrict__ env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out) return;
  const std::size_t r_idx = idx / D_out;
  const std::size_t m = idx % D_out;
  const std::size_t b = r_idx / n_el;
  const std::size_t i = row_offset + (r_idx % n_el);
  const T* r_row = d_r_ae_all + (b * nelec_tot + i) * na;
  T acc = T(0);
  for (std::size_t I = 0; I < na; ++I) {
    const std::size_t pm = I * D_out + m;
    acc = nf_fma(pi[pm], nf_exp(-sigma_eff[pm] * r_row[I]), acc);
  }
  env_out[idx] = acc;
}

template <typename T>
__global__ void nf_env_isotropic_vjp_per_walker_kernel(std::size_t B_c,
                                                       std::size_t nelec_tot,
                                                       std::size_t row_offset,
                                                       std::size_t n_el,
                                                       std::size_t na,
                                                       std::size_t D_out,
                                                       const T* __restrict__ pi,
                                                       const T* __restrict__ sigma_eff,
                                                       const T* __restrict__ dsigma_eff,
                                                       const T* __restrict__ d_r_ae_all,
                                                       const T* __restrict__ dEnv,
                                                       T* __restrict__ dpi_b,
                                                       T* __restrict__ dsig_b) {
  const std::size_t sz = na * D_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * sz) return;
  const std::size_t b = idx / sz;
  const std::size_t pm = idx % sz;
  const std::size_t I = pm / D_out;
  const std::size_t m = pm % D_out;
  const T pi_v = pi[pm];
  const T sig_v = sigma_eff[pm];
  const T ds_v = (dsigma_eff != nullptr) ? dsigma_eff[pm] : T(1);
  T g_pi = T(0);
  T g_sig = T(0);
  for (std::size_t el = 0; el < n_el; ++el) {
    const std::size_t i = row_offset + el;
    const T r = d_r_ae_all[(b * nelec_tot + i) * na + I];
    const T e = nf_exp(-sig_v * r);
    const T dE = dEnv[(b * n_el + el) * D_out + m];
    g_pi = nf_fma(dE, e, g_pi);
    g_sig = nf_fma(-dE * pi_v, r * e, g_sig);
  }
  dpi_b[idx] = g_pi;
  dsig_b[idx] = g_sig * ds_v;
}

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
                                  const T* d_walker_weights) {
  const bool do_sig = needs_nf_sigma_floor(cfg, spec);
  const bool do_pi = needs_nf_pi_norm(cfg, spec);
  if (!do_sig && !do_pi) {
    detail::cuda_eval_envelope_channel_vjp_batch<T>(
        ctx, B_c, B_total, nelec_tot, row_offset, spec, ch_idx, d_params_raw, d_kpoints, d_ae_all,
        d_r_ae_all, X_pre_env, dY, dX_out, d_grad_params_acc, spring_dO, kfac_stats,
        d_walker_weights);
    return;
  }
  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * n_el;
  const std::size_t tot = rows * D_out;
  if (tot == 0) return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t n_inner =
      (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : D_out;
  const std::size_t sz = na * n_inner;
  const T* sig_eff = d_params_raw + cm.off_sigma;
  T* dsig_eff = nullptr;
  if (do_sig) {
    T* sig_eff_buf = ctx.arena().alloc<T>(sz);
    dsig_eff = ctx.arena().alloc<T>(sz);
    transform_sigma_eff_kernel<T>
        <<<static_cast<unsigned int>((sz + 255) / 256), 256, 0, ctx.stream()>>>(
            sz, static_cast<T>(cfg.envelope_sigma_min), d_params_raw + cm.off_sigma, sig_eff_buf,
            dsig_eff);
    sig_eff = sig_eff_buf;
  }
  const T* pi_eff = get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg, spec, ch_idx, d_params_raw);

  auto commit_block = [&](const T* d_per_w, std::size_t off, std::size_t cnt, std::size_t blk_idx) {
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, d_per_w, off, cnt, d_walker_weights,
                                             d_grad_params_acc, spring_dO, kfac_stats, blk_idx);
  };

  if (spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
    DeviceMatrixView<T> env_mat = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
    nf_env_isotropic_primal_kernel<T>
        <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, nelec_tot, row_offset, n_el, na, D_out, pi_eff, sig_eff, d_r_ae_all,
            env_mat.data());
    DeviceMatrixView<T> dEnv = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
    cuda_mul_vjp<T>(ctx, X_pre_env.data(), env_mat.data(), dY.data(),
                    dX_out.empty() ? nullptr : dX_out.data(), dEnv.data(), tot, false);
    T* dpi_b = ctx.arena().alloc<T>(B_c * sz);
    T* dsig_b = ctx.arena().alloc<T>(B_c * sz);
    nf_env_isotropic_vjp_per_walker_kernel<T>
        <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, nelec_tot, row_offset, n_el, na, D_out, pi_eff, sig_eff, dsig_eff, d_r_ae_all,
            dEnv.data(), dpi_b, dsig_b);
    if (do_pi) {
      apply_pi_rms_norm_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na, n_inner, d_params_raw + cm.off_pi, dpi_b);
    }
    commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
    commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
    return;
  }

  // `kBottleneck`: `bn_mat -> env_mat = bn_mat @ W`
  DeviceMatrixView<T> bn_mat = make_device_arena_matrix<T>(ctx.arena(), rows, n_inner);
  nf_env_isotropic_primal_kernel<T>
      <<<static_cast<unsigned int>((rows * n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, nelec_tot, row_offset, n_el, na, n_inner, pi_eff, sig_eff, d_r_ae_all,
          bn_mat.data());
  DeviceMatrixView<T> env_mat = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
  blas::gemm<T>(ctx, bn_mat, ConstDeviceMatrixView<T>(d_params_raw + cm.off_w, n_inner, D_out),
                env_mat);
  DeviceMatrixView<T> dEnv = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
  cuda_mul_vjp<T>(ctx, X_pre_env.data(), env_mat.data(), dY.data(),
                  dX_out.empty() ? nullptr : dX_out.data(), dEnv.data(), tot, false);
  DeviceMatrixView<T> dBn = make_device_arena_matrix<T>(ctx.arena(), rows, n_inner);
  DeviceMatrixView<T> dW =
      (d_grad_params_acc != nullptr)
          ? DeviceMatrixView<T>(d_grad_params_acc + cm.off_w, n_inner, D_out)
          : DeviceMatrixView<T>{};
  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, n_el, bn_mat,
                                ConstDeviceMatrixView<T>(d_params_raw + cm.off_w, n_inner, D_out),
                                dEnv, dBn, dW, nullptr, true, false, kfac_stats, cm.blk_w, false,
                                spring_dO, cm.off_w, 0, d_walker_weights);
  T* dpi_b = ctx.arena().alloc<T>(B_c * sz);
  T* dsig_b = ctx.arena().alloc<T>(B_c * sz);
  nf_env_isotropic_vjp_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, nelec_tot, row_offset, n_el, na, n_inner, pi_eff, sig_eff, dsig_eff, d_r_ae_all,
          dBn.data(), dpi_b, dsig_b);
  if (do_pi) {
    apply_pi_rms_norm_vjp_per_walker_kernel<T>
        <<<static_cast<unsigned int>((B_c * n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, na, n_inner, d_params_raw + cm.off_pi, dpi_b);
  }
  commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
  commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
}

template <typename T>
__global__ void det_weights_vjp_from_tape_kernel(std::size_t B_c,
                                                 std::size_t k_tot,
                                                 std::size_t K_det,
                                                 std::size_t state_idx,
                                                 const double* __restrict__ tape_weights,
                                                 T* __restrict__ dw_out) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c) return;
  const std::size_t k_base = state_idx * K_det;
  const std::size_t row0 = b * k_tot;
  double loc_abs = 0.0;
  for (std::size_t k = static_cast<std::size_t>(lane); k < K_det; k += 32) {
    loc_abs += fabs(tape_weights[row0 + k_base + k]);
  }
  const bool valid = (warp_sum_nf<double>(loc_abs) > 0.0);
  const double inv_K = (K_det > 0) ? (1.0 / static_cast<double>(K_det)) : 0.0;
  for (std::size_t k = static_cast<std::size_t>(lane); k < k_tot; k += 32) {
    const bool active = (k >= k_base && k < k_base + K_det);
    dw_out[row0 + k] =
        (active && valid) ? static_cast<T>(tape_weights[row0 + k] - inv_K) : T(0);
  }
}

template <typename T>
__global__ void build_1e_feat_and_rae_primal_kernel(std::size_t B_c,
                                                    detail::GpuFeatureParams fp,
                                                    const T* d_R,
                                                    const T* d_atoms,
                                                    const T* spins,
                                                    T* r_ae_out,
                                                    T* feat_out) {
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t d1 = static_cast<std::size_t>(fp.d1_in);
  const std::size_t d_in = d1 + 1;
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne) return;

  const std::size_t i = bi % ne;
  T* dst_row = feat_out + bi * d_in;
  dst_row[d1] = spins[i];
  if (na == 0) return;

  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  const std::size_t stride_a = nf_atom_feature_dim(fp);
  for (std::size_t I = 0; I < na; ++I) {
    const T* aI = d_atoms + I * 3;
    const T ux = rix - aI[0];
    const T uy = riy - aI[1];
    const T uz = riz - aI[2];
    const T r = nf_sqrt(ux * ux + uy * uy + uz * uz);
    if (r_ae_out != nullptr) r_ae_out[bi * na + I] = r;
    T* dst = dst_row + I * stride_a;
    if (fp.kind == 0) {
      if (!fp.rescale_inputs) {
        dst[0] = r;
        dst[1] = ux;
        dst[2] = uy;
        dst[3] = uz;
      } else {
        T s = T(0), ds = T(0), d2s = T(0);
        nf_rescale_derivs_dev<T>(r, s, ds, d2s);
        dst[0] = nf_log1p(r);
        dst[1] = ux * s;
        dst[2] = uy * s;
        dst[3] = uz * s;
      }
      if (fp.zora_features) nf_zora_features(fp, I, r, ux, uy, uz, dst);
    } else {
      constexpr T k2Pi = static_cast<T>(kTwoPiNf);
      T s_frac[3];
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        s_frac[m] = static_cast<T>(fp.inv_lattice[3 * m + 0]) * ux +
                    static_cast<T>(fp.inv_lattice[3 * m + 1]) * uy +
                    static_cast<T>(fp.inv_lattice[3 * m + 2]) * uz;
      }
      const std::size_t off = fp.include_r_ae ? 1 : 0;
      if (fp.include_r_ae) {
        T a_v[3], b_v[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
          T sn = T(0), cs = T(0);
          nf_sincos(k2Pi * s_frac[m], &sn, &cs);
          a_v[m] = T(1) - cs;
          b_v[m] = sn;
        }
        T q = T(0);
#pragma unroll
        for (int m = 0; m < 3; ++m) {
#pragma unroll
          for (int n = 0; n < 3; ++n) {
            q += static_cast<T>(fp.metric[3 * m + n]) * (a_v[m] * a_v[n] + b_v[m] * b_v[n]);
          }
        }
        const T rho = (T(1) / k2Pi) * nf_sqrt(nf_fmax(q, T(0)));
        dst[0] = fp.rescale_inputs ? nf_log1p(rho) : rho;
      }
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        T sn = T(0), cs = T(0);
        nf_sincos(k2Pi * s_frac[m], &sn, &cs);
        dst[off + m] = sn;
        dst[off + 3 + m] = cs;
      }
    }
  }
}

template <typename T>
__global__ void pack_qkv_weights_kernel(std::size_t rows,
                                        std::size_t c0,
                                        std::size_t c1,
                                        std::size_t c2,
                                        std::size_t c3,
                                        const T* w0,
                                        T scale0,
                                        const T* w1,
                                        const T* w2,
                                        const T* w3,
                                        T* dst) {
  const std::size_t total_cols = c0 + c1 + c2 + c3;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * total_cols) return;
  const std::size_t r = idx / total_cols;
  const std::size_t c = idx % total_cols;
  if (c < c0) {
    dst[idx] = w0[r * c0 + c] * scale0;
  } else if (c < c0 + c1) {
    dst[idx] = w1[r * c1 + (c - c0)];
  } else if (c < c0 + c1 + c2) {
    dst[idx] = w2[r * c2 + (c - c0 - c1)];
  } else {
    dst[idx] = w3[r * c3 + (c - c0 - c1 - c2)];
  }
}

template <typename T>
__global__ void build_1e_feat_with_spin_primal_kernel(std::size_t B_c,
                                                      detail::GpuFeatureParams fp,
                                                      const T* ae,
                                                      const T* r_ae,
                                                      const T* spins,
                                                      T* feat_out) {
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t d1 = static_cast<std::size_t>(fp.d1_in);
  const std::size_t d_in = d1 + 1;
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne) return;

  const std::size_t i = bi % ne;
  T* dst_row = feat_out + bi * d_in;
  dst_row[d1] = spins[i];

  const std::size_t stride_a = nf_atom_feature_dim(fp);
  for (std::size_t I = 0; I < na; ++I) {
    const std::size_t idx = bi * na + I;
    const T ux = ae[idx * 3 + 0];
    const T uy = ae[idx * 3 + 1];
    const T uz = ae[idx * 3 + 2];
    T* dst = dst_row + I * stride_a;
    if (fp.kind == 0) {
      const T r = r_ae[idx];
      if (!fp.rescale_inputs) {
        dst[0] = r;
        dst[1] = ux;
        dst[2] = uy;
        dst[3] = uz;
      } else {
        T s = T(0), ds = T(0), d2s = T(0);
        nf_rescale_derivs_dev<T>(r, s, ds, d2s);
        dst[0] = nf_log1p(r);
        dst[1] = ux * s;
        dst[2] = uy * s;
        dst[3] = uz * s;
      }
      if (fp.zora_features) nf_zora_features(fp, I, r, ux, uy, uz, dst);
    } else {
      constexpr T k2Pi = static_cast<T>(kTwoPiNf);
      T s_frac[3];
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        s_frac[m] = static_cast<T>(fp.inv_lattice[3 * m + 0]) * ux +
                    static_cast<T>(fp.inv_lattice[3 * m + 1]) * uy +
                    static_cast<T>(fp.inv_lattice[3 * m + 2]) * uz;
      }
      const std::size_t off = fp.include_r_ae ? 1 : 0;
      if (fp.include_r_ae) {
        T a_v[3], b_v[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
          T sn = T(0), cs = T(0);
          nf_sincos(k2Pi * s_frac[m], &sn, &cs);
          a_v[m] = T(1) - cs;
          b_v[m] = sn;
        }
        T q = T(0);
#pragma unroll
        for (int m = 0; m < 3; ++m) {
#pragma unroll
          for (int n = 0; n < 3; ++n) {
            q += static_cast<T>(fp.metric[3 * m + n]) * (a_v[m] * a_v[n] + b_v[m] * b_v[n]);
          }
        }
        const T rho = (T(1) / k2Pi) * nf_sqrt(nf_fmax(q, T(0)));
        dst[0] = fp.rescale_inputs ? nf_log1p(rho) : rho;
      }
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        T sn = T(0), cs = T(0);
        nf_sincos(k2Pi * s_frac[m], &sn, &cs);
        dst[off + m] = sn;
        dst[off + 3 + m] = cs;
      }
    }
  }
}

template <typename T>
__global__ void tanh_bias_nf_kernel(const T* lin,
                                    const T* bias,
                                    T* out,
                                    std::size_t rows,
                                    std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  out[idx] = nf_tanh(lin[idx] + bias[idx % cols]);
}

template <typename T>
__global__ void fused_tanh_res_g0_rmsnorm_primal_warp_kernel(const T* x_in,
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
                                                             std::size_t z_ld = 0) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0) return;

  const std::size_t base = row * C;
  z_lin += row * (z_ld ? z_ld : C);
  T ms = T(0);
  // Keep each lane's residuals live across the reduction on the default backbone.
  // x_in and out may alias. Preserve the original per-lane FMA order.
  if (C == 256 && norm_scale && !prenorm_out && !tanh_out) {
    T pre[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = lane + 32 * j;
      T v = x_in[base + c] + nf_tanh(z_lin[c] + z_bias[c]);
      if (g0_scale && g0) v = nf_fma(g0_scale[c], g0[base + c], v);
      pre[j] = v;
      ms = nf_fma(v, v, ms);
    }
    const T s = nf_rsqrt(warp_sum_nf<T>(ms) / T(256) + T(kRmsNormEps));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = lane + 32 * j;
      out[base + c] = norm_scale[c] * pre[j] * s;
    }
    return;
  }
  for (std::size_t c = lane; c < C; c += 32) {
    const T th = nf_tanh(z_lin[c] + z_bias[c]);
    if (tanh_out != nullptr) tanh_out[base + c] = th;
    T pre = x_in[base + c] + th;
    if (g0_scale != nullptr && g0 != nullptr) {
      pre = nf_fma(g0_scale[c], g0[base + c], pre);
    }
    if (prenorm_out != nullptr) prenorm_out[base + c] = pre;
    if (norm_scale == nullptr) {
      out[base + c] = pre;
    } else {
      ms = nf_fma(pre, pre, ms);
    }
  }
  if (norm_scale == nullptr) return;

  const T s =
      nf_rsqrt(warp_sum_nf<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
  for (std::size_t c = lane; c < C; c += 32) {
    T pre;
    if (prenorm_out != nullptr) {
      pre = prenorm_out[base + c];
    } else {
      const T th = nf_tanh(z_lin[c] + z_bias[c]);
      pre = x_in[base + c] + th;
      if (g0_scale != nullptr && g0 != nullptr) {
        pre = nf_fma(g0_scale[c], g0[base + c], pre);
      }
    }
    out[base + c] = norm_scale[c] * pre * s;
  }
}

template <typename T>
__global__ void rmsnorm_primal_warp_kernel(const T* X,
                                           const T* scale,
                                           T* Y,
                                           std::size_t rows,
                                           std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0) return;

  const T* xr = X + row * C;
  T* yr = Y + row * C;
  T ms = T(0);
  for (std::size_t c = lane; c < C; c += 32) {
    const T v = xr[c];
    ms = nf_fma(v, v, ms);
  }
  const T s = nf_rsqrt(warp_sum_nf<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
  for (std::size_t c = lane; c < C; c += 32) {
    yr[c] = scale[c] * xr[c] * s;
  }
}

// Unordered-pair RBF primal (`0 <= i < j < ne`, `n_upairs = ne * (ne - 1) / 2`):
// Cuts pair memory & compute by > 2x in `eval_log_psi_chunk` and `eval_val_grad_chunk`!
template <typename T, bool CoreRbf = false>
__global__ void build_upair_rbf_primal_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t n_upairs,
                                              const T* d_R,
                                              const T* d_spins,
                                              T* pair_f_u_out,
                                              T* pair_d1_u_out = nullptr,
                                              std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t up_tot = idx >> 5;
  if (up_tot >= B_c * n_upairs) return;
  const int m = static_cast<int>(idx & 31);
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_offset + (up_tot % n_upairs);
  std::size_t i = 0, j = 0;
  unpack_upair_dev(up, ne, i, j);

  const bool same = (d_spins[i] * d_spins[j] > T(0));
  const int off = same ? 0 : static_cast<int>(kNumRbfPerSpin);
  const int k = m - off;
  if (k < 0 || k >= static_cast<int>(kNumRbfPerSpin)) {
    pair_f_u_out[idx] = T(0);
    return;
  }
  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T vx = rj[0] - ri[0];
  const T vy = rj[1] - ri[1];
  const T vz = rj[2] - ri[2];
  const T u = vx * vx + vy * vy + vz * vz;
  T val = T(0), d1 = T(0);
  eval_rbf_single_dev<T, CoreRbf>(k, u, val, pair_d1_u_out ? &d1 : nullptr, nullptr);
  pair_f_u_out[idx] = val;
  if (pair_d1_u_out != nullptr) {
    pair_d1_u_out[up_tot * kNumRbfPerSpin + static_cast<std::size_t>(k)] = d1;
  }
}

template <typename T>
void launch_build_upair_rbf_primal(CudaContext& ctx,
                                   std::size_t B_c,
                                   std::size_t ne,
                                   std::size_t n_upairs,
                                   const T* d_R,
                                   const T* d_spins,
                                   T* pair_f_u_out,
                                   T* pair_d1_u_out,
                                   std::size_t up_offset,
                                   bool core_rbf) {
  const unsigned int blks = static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256);
  if (core_rbf) {
    build_upair_rbf_primal_kernel<T, true><<<blks, 256, 0, ctx.stream()>>>(
        B_c, ne, n_upairs, d_R, d_spins, pair_f_u_out, pair_d1_u_out, up_offset);
  } else {
    build_upair_rbf_primal_kernel<T, false><<<blks, 256, 0, ctx.stream()>>>(
        B_c, ne, n_upairs, d_R, d_spins, pair_f_u_out, pair_d1_u_out, up_offset);
  }
}

// 1-warp-per-(b, h, i) shared-memory pair-biased attention primal supporting BOTH:
//   - unordered-pair bias `b_u_all` (`is_upair_bias = true`, `[B_c * n_upairs, bias_ld]`), and
//   - ordered-pair strided bias `b_all` (`is_upair_bias = false`, `[B_c * ne * ne, bias_ld]`).
// Works for ALL `ne` (`extern __shared__` = `4 * ne * sizeof(T)`).
template <typename T, bool kUpairBias>
__global__ void biased_attention_primal_strided_kernel(std::size_t B_c,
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
                                                       std::size_t v_ld = 0) {
  __shared__ T s_qi[4][32];
  extern __shared__ unsigned char smem_raw[];
  T* s_base = reinterpret_cast<T*>(smem_raw);

  const int w = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(w);
  if (idx >= B_c * H * ne) return;

  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t q_stride = (q_ld > 0) ? q_ld : d_qk;
  const std::size_t k_stride = (k_ld > 0) ? k_ld : d_qk;
  const std::size_t v_stride = (v_ld > 0) ? v_ld : d_v;
  const T* qi_g = Q + (b * ne + i) * q_stride + h * qk_dim;
  if (qk_dim <= 32 && static_cast<std::size_t>(lane) < qk_dim) {
    s_qi[w][lane] = qi_g[lane];
  }
  __syncwarp();

  T* s_w = s_base + static_cast<std::size_t>(w) * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t h_col = bias_col0 + h;

  // One key per lane. Broadcast its probability directly to both output columns,
  // keeping the same max/sum reduction and increasing-j FMA order as below.
  if (kUpairBias && qk_dim == 8 && v_dim == 64 && ne <= 32) {
    const unsigned int n = static_cast<unsigned int>(ne);
    T z = nf_neg_inf<T>();
    if (lane < n) {
      z = T(0);
      if (lane != i && bias_all) {
        const std::size_t j = lane;
        const auto up = upair_index_dev(i < j ? i : j, i < j ? j : i, ne);
        z = bias_all[(b * n_upairs + up) * bias_ld + h_col];
      }
      const T* kj = K + (b * ne + lane) * k_stride + h * 8;
#pragma unroll
      for (int m = 0; m < 8; ++m) z = nf_fma(s_qi[w][m], kj[m], z);
    }
    const T max_z = warp_max_nf<T>(z);
    const T e = lane < n ? nf_exp(z - max_z) : T(0);
    const T p = e * (T(1) / warp_sum_nf<T>(e));
    if (probs_out && lane < n) probs_out[idx * ne + lane] = p;
    T* oi = out + (b * ne + i) * d_v + h * 64 + lane;
    T lo = accum_out ? oi[0] : T(0);
    T hi = accum_out ? oi[32] : T(0);
    const T* v = V + b * ne * v_stride + h * 64 + lane;
#pragma unroll 4
    for (unsigned int j = 0; j < n; ++j) {
      const T weight = __shfl_sync(kFullMask, p, j);
      lo = nf_fma(weight, v[j * v_stride], lo);
      hi = nf_fma(weight, v[j * v_stride + 32], hi);
    }
    oi[0] = lo;
    oi[32] = hi;
    return;
  }

  T max_z = nf_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kj = K + (b * ne + j) * k_stride + h * qk_dim;
    T z = T(0);
    if constexpr (kUpairBias) {
      if (j != i && bias_all != nullptr) {
        const std::size_t a = (i < j) ? i : j;
        const std::size_t b_e = (i < j) ? j : i;
        const std::size_t up = upair_index_dev(a, b_e, ne);
        z = bias_all[(b * n_upairs + up) * bias_ld + h_col];
      }
    } else {
      z = bias_all[((b * ne + i) * ne + j) * bias_ld + h_col];
    }
    if (qk_dim <= 32) {
      for (std::size_t m = 0; m < qk_dim; ++m) z = nf_fma(s_qi[w][m], kj[m], z);
    } else {
      for (std::size_t m = 0; m < qk_dim; ++m) z = nf_fma(qi_g[m], kj[m], z);
    }
    s_w[j] = z;
    if (z > max_z) max_z = z;
  }
  max_z = warp_max_nf<T>(max_z);

  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = nf_exp(s_w[j] - max_z);
    s_w[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_nf<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T p = s_w[j] * inv_s;
    s_w[j] = p;
    if (probs_out != nullptr) {
      probs_out[((b * H + h) * ne + i) * ne + j] = p;
    }
  }
  __syncwarp();

  T* oi = out + (b * ne + i) * d_v + h * v_dim;
  if (v_dim <= 16) {
    const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
    const std::size_t sub_lane = static_cast<std::size_t>(lane & 15);
    T acc = T(0);
    if (sub_lane < v_dim) {
      for (std::size_t j = sub_id; j < ne; j += 2) {
        acc = nf_fma(s_w[j], V[(b * ne + j) * v_stride + h * v_dim + sub_lane], acc);
      }
    }
    acc += __shfl_xor_sync(kFullMask, acc, 16);
    if (sub_id == 0 && sub_lane < v_dim) {
      oi[sub_lane] = accum_out ? (oi[sub_lane] + acc) : acc;
    }
  } else {
    for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
      T acc = accum_out ? oi[d] : T(0);
      for (std::size_t j = 0; j < ne; ++j) {
        acc = nf_fma(s_w[j], V[(b * ne + j) * v_stride + h * v_dim + d], acc);
      }
      oi[d] = acc;
    }
  }
}

template <typename T>
__global__ void deinterleave_spins_ga_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t ns0,
                                             std::size_t s1,
                                             std::size_t ns1,
                                             std::size_t d_g,
                                             std::size_t d_a,
                                             const T* g_in,
                                             const T* a_in,
                                             T* g_spin_out,
                                             T* a_spin_out) {
  const std::size_t tot_c = d_g + d_a;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * tot_c) return;
  const std::size_t c = idx % tot_c;
  const std::size_t bi = idx / tot_c;
  const std::size_t b = bi / ne;
  const std::size_t ig = bi % ne;
  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t dst_row =
      ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  if (c < d_g) {
    g_spin_out[dst_row * d_g + c] = g_in[bi * d_g + c];
  } else {
    a_spin_out[dst_row * d_a + (c - d_g)] = a_in[bi * d_a + (c - d_g)];
  }
}

template <typename T>
__global__ void fuse_iso_env_plr_primal_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t na,
                                               std::size_t ns0,
                                               std::size_t s1,
                                               std::size_t ns1,
                                               std::size_t k_tot,
                                               std::size_t rank,
                                               bool is_null_env,
                                               const T* pi0,
                                               const T* sig0,
                                               const T* pi1,
                                               const T* sig1,
                                               const T* r_ae_all,
                                               const T* olr_spin,
                                               T* plr_out) {
  const std::size_t mr = k_tot * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * mr) return;
  const std::size_t col = idx % mr;
  const std::size_t bi = idx / mr;
  const std::size_t b = bi / ne;
  const std::size_t ig = bi % ne;
  const std::size_t k = col / rank;
  const std::size_t r = col % rank;

  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t src_row =
      ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  const T lv = olr_spin[src_row * mr + col];
  T ev = T(1);
  if (!is_null_env) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + bi * na;
    ev = T(0);
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * mr + col;
      ev = nf_fma(pi[pm], nf_exp(-sig[pm] * r_ae[I]), ev);
    }
  }
  plr_out[((b * k_tot + k) * ne + ig) * rank + r] = lv * ev;
}

template <typename T>
__global__ void fuse_iso_env_1e_and_lowrank_A_primal_kernel(std::size_t B_c,
                                                            std::size_t ne,
                                                            std::size_t na,
                                                            std::size_t ns0,
                                                            std::size_t s1,
                                                            std::size_t ns1,
                                                            std::size_t k_tot,
                                                            std::size_t rank,
                                                            bool is_null_env,
                                                            const T* o1_spin,
                                                            const T* bias0,
                                                            const T* bias1,
                                                            const T* pi0,
                                                            const T* sig0,
                                                            const T* pi1,
                                                            const T* sig1,
                                                            const T* r_ae_all,
                                                            const T* plr_in,
                                                            const T* v_mat,
                                                            T* full_A_out,
                                                            std::size_t k_offset = 0,
                                                            std::size_t k_full = 0) {
  const std::size_t k_all = (k_full > 0) ? k_full : k_tot;
  const std::size_t m1_tile = k_tot * ne;
  const std::size_t m1_full = k_all * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_tot * ne * ne) return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t ig = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;
  const std::size_t k_glob = k_offset + k;

  const std::size_t col_tile = k * ne + j;
  const std::size_t col_full = k_glob * ne + j;
  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t src_row =
      ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  const T* bias = ch1 ? bias1 : bias0;
  const T lv = o1_spin[src_row * m1_tile + col_tile] + (bias != nullptr ? bias[col_full] : T(0));
  T ev = T(1);
  if (!is_null_env) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + (b * ne + ig) * na;
    ev = T(0);
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * m1_full + col_full;
      ev = nf_fma(pi[pm], nf_exp(-sig[pm] * r_ae[I]), ev);
    }
  }
  T acc = lv * ev;
  const T* p_row = plr_in + ((b * k_all + k_glob) * ne + ig) * rank;
  const T* v_k = v_mat + k_glob * rank * ne;
  for (std::size_t r = 0; r < rank; ++r) {
    acc = nf_fma(p_row[r], v_k[r * ne + j], acc);
  }
  full_A_out[idx] = acc;
}

__global__ void scatter_det_primal_tile_kernel(std::size_t B_c,
                                               std::size_t k_tot,
                                               std::size_t k_offset,
                                               std::size_t k_len,
                                               const double* signs_tile,
                                               const double* logdets_tile,
                                               double* signs_out,
                                               double* logdets_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_len) return;
  const std::size_t b = idx / k_len;
  const std::size_t kl = idx % k_len;
  const std::size_t dst = b * k_tot + k_offset + kl;
  signs_out[dst] = signs_tile[idx];
  logdets_out[dst] = logdets_tile[idx];
}

__global__ void scatter_det_jet_tile_kernel(std::size_t B_c,
                                            std::size_t k_tot,
                                            std::size_t k_offset,
                                            std::size_t k_len,
                                            std::size_t D,
                                            const double* signs_tile,
                                            const double* logdets_tile,
                                            const double* dlog_tile,
                                            const double* llog_tile,
                                            double* signs_out,
                                            double* logdets_out,
                                            double* dlog_out,
                                            double* llog_out) {
  const std::size_t stride = D + 3;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_len * stride) return;
  const std::size_t f = idx % stride;
  const std::size_t m_tile = idx / stride;
  const std::size_t b = m_tile / k_len;
  const std::size_t kl = m_tile % k_len;
  const std::size_t m_dst = b * k_tot + k_offset + kl;
  if (f < D) {
    dlog_out[m_dst * D + f] = dlog_tile[m_tile * D + f];
  } else if (f == D) {
    signs_out[m_dst] = signs_tile[m_tile];
  } else if (f == D + 1) {
    logdets_out[m_dst] = logdets_tile[m_tile];
  } else {
    llog_out[m_dst] = llog_tile[m_tile];
  }
}

// Short bottleneck projections feed a cancellation-sensitive Slater sum.
// Keep a fixed dot-product order and round only once, independent of batch size.
__global__ void bottleneck_orbital_projection(const float* x, const float* w, float* y,
                                              std::size_t count, std::size_t k, std::size_t n) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  double sum = 0.0;
  for (std::size_t j = 0; j < k; ++j) {
    sum = fma(static_cast<double>(x[(i / n) * k + j]), static_cast<double>(w[j * n + i % n]), sum);
  }
  y[i] = static_cast<float>(sum);
}

template <typename T>
__global__ void scatter_orb_env_kernel(std::size_t B_c,
                                       std::size_t ne,
                                       std::size_t ns,
                                       std::size_t s0,
                                       std::size_t k_tot,
                                       std::size_t M,
                                       const T* lin_ch,
                                       const T* bias,
                                       const T* env_ch,
                                       T* lin_plus_bias_out,
                                       T* dst_b_k_n_m) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ns * k_tot * M;
  if (idx >= total) return;
  const std::size_t m = idx % M;
  std::size_t rem = idx / M;
  const std::size_t k = rem % k_tot;
  rem /= k_tot;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;

  const std::size_t col = k * M + m;
  const std::size_t src_i = (b * ns + il) * (k_tot * M) + col;
  const T lv = lin_ch[src_i] + (bias ? bias[col] : T(0));
  if (lin_plus_bias_out) lin_plus_bias_out[src_i] = lv;
  dst_b_k_n_m[((b * k_tot + k) * ne + (s0 + il)) * M + m] = lv * env_ch[src_i];
}

template <typename T>
__global__ void assemble_lowrank_A_kernel(std::size_t B_c,
                                          std::size_t k_tot,
                                          std::size_t ne,
                                          std::size_t rank,
                                          const T* a1e_opt,
                                          const T* plr,
                                          const T* v_mat,
                                          T* full_A) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * k_tot * ne * ne;
  if (idx >= total) return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;

  T acc = (a1e_opt != nullptr) ? a1e_opt[idx] : full_A[idx];
  const T* p_row = plr + ((b * k_tot + k) * ne + i) * rank;
  const T* v_k = v_mat + k * rank * ne;
  for (std::size_t r = 0; r < rank; ++r) {
    acc = nf_fma(p_row[r], v_k[r * ne + j], acc);
  }
  full_A[idx] = acc;
}

// =============================================================================
// Hybrid Determinant Kernels (`ne <= 32` Multi-Warp Native-T LU + `32 < ne <= 108` Block LU)
// =============================================================================

template <typename T>
__global__ void nf_thread_lu4_only_kernel(std::size_t M_mats,
                                          int N,
                                          const T* __restrict__ A_mats,
                                          double* __restrict__ signs_out,
                                          double* __restrict__ logdets_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M_mats) return;

  const int NN = N * N;
  const T* src = A_mats + m * static_cast<std::size_t>(NN);
  T a[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      a[r][c] = (r < N && c < N) ? src[r * N + c] : ((r == c) ? T(1) : T(0));
    }
  }

  double sign = 1.0;
  double logabs = 0.0;
  for (int p = 0; p < N; ++p) {
    int piv_row = p;
    T max_abs = nf_fabs(a[p][p]);
    for (int r = p + 1; r < N; ++r) {
      const T v = nf_fabs(a[r][p]);
      if (v > max_abs) {
        max_abs = v;
        piv_row = r;
      }
    }
    if (!(max_abs > T(0))) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
      return;
    }
    if (piv_row != p) {
      sign = -sign;
      for (int c = p; c < N; ++c) {
        const T tmp = a[p][c];
        a[p][c] = a[piv_row][c];
        a[piv_row][c] = tmp;
      }
    }
    const T piv = a[p][p];
    if (piv < T(0)) sign = -sign;
    logabs += static_cast<double>(nf_log(nf_fabs(piv)));
    const T inv_piv = T(1) / piv;
    for (int r = p + 1; r < N; ++r) {
      const T f = a[r][p] * inv_piv;
      for (int c = p + 1; c < N; ++c) {
        a[r][c] = nf_fma(-f, a[p][c], a[r][c]);
      }
    }
  }
  signs_out[m] = sign;
  logdets_out[m] = logabs;
}

template <typename T, int kSub, int kMaxN>
__global__ void nf_subwarp_lu_only_kernel(std::size_t M_mats,
                                          int N,
                                          const T* __restrict__ A_mats,
                                          double* __restrict__ signs_out,
                                          double* __restrict__ logdets_out) {
  constexpr int kMatsPerBlk = 128 / kSub;
  constexpr int kStride = kMaxN + 1;
  __shared__ T smem_A[kMatsPerBlk][kMaxN * kStride];
  __shared__ T smem_fac[kMatsPerBlk][kMaxN];

  const int sub_id = static_cast<int>(threadIdx.x) / kSub;
  const int slane = static_cast<int>(threadIdx.x) & (kSub - 1);
  const std::size_t m =
      static_cast<std::size_t>(blockIdx.x) * kMatsPerBlk + static_cast<std::size_t>(sub_id);
  const bool active = (m < M_mats);

  const int NN = N * N;
  T* s_A = smem_A[sub_id];
  T* s_fac = smem_fac[sub_id];
  if (active) {
    const T* src = A_mats + m * static_cast<std::size_t>(NN);
    for (int idx = slane; idx < NN; idx += kSub) {
      const int r = idx / N;
      const int c = idx % N;
      s_A[r * kStride + c] = src[idx];
    }
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = !active;
  for (int p = 0; p < N; ++p) {
    T my_abs = (!singular && slane >= p && slane < N) ? nf_fabs(s_A[slane * kStride + p]) : T(-1);
    int my_row = slane;
#pragma unroll
    for (int offset = kSub / 2; offset > 0; offset >>= 1) {
      const T oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!singular && !(my_abs > T(0))) {
      singular = true;
      sign = 0.0;
      logabs = -INFINITY;
    }
    if (!singular && my_row != p) {
      sign = -sign;
      if (slane >= p && slane < N) {
        const T ta = s_A[p * kStride + slane];
        s_A[p * kStride + slane] = s_A[my_row * kStride + slane];
        s_A[my_row * kStride + slane] = ta;
      }
    }
    __syncwarp();
    if (!singular) {
      const T piv = s_A[p * kStride + p];
      if (piv < T(0)) sign = -sign;
      if (slane == 0) logabs += static_cast<double>(nf_log(nf_fabs(piv)));
      if (p + 1 < N) {
        const T inv_piv = T(1) / piv;
        if (slane > p && slane < N) s_fac[slane] = s_A[slane * kStride + p] * inv_piv;
      }
    }
    __syncwarp();
    if (!singular && p + 1 < N) {
      for (int idx = slane; idx < NN; idx += kSub) {
        const int r = idx / N;
        const int c = idx % N;
        if (r > p && c > p) {
          s_A[r * kStride + c] = nf_fma(-s_fac[r], s_A[p * kStride + c], s_A[r * kStride + c]);
        }
      }
    }
    __syncwarp();
  }
  if (active && slane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logabs;
  }
}

template <typename T, int kMaxN, int kWarps>
__global__ void nf_warp_lu_only_kernel(std::size_t M_mats,
                                       int N,
                                       const T* A_mats,
                                       double* signs_out,
                                       double* logdets_out) {
  __shared__ T smem_A[kWarps][kMaxN * kMaxN];
  __shared__ T smem_fac[kWarps][32];

  const int w = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kWarps + static_cast<std::size_t>(w);
  if (m >= M_mats) return;

  const int NN = N * N;
  T* s_A = smem_A[w];
  T* s_fac = smem_fac[w];
  const T* src = A_mats + m * static_cast<std::size_t>(NN);
  for (int idx = lane; idx < NN; idx += 32) {
    s_A[idx] = src[idx];
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  for (int p = 0; p < N; ++p) {
    T my_abs = (lane >= p && lane < N) ? nf_fabs(s_A[lane * N + p]) : T(-1);
    int my_row = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const T oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!(my_abs > T(0))) {
      sign = 0.0;
      logabs = -INFINITY;
      break;
    }
    if (my_row != p) {
      sign = -sign;
      if (lane >= p && lane < N) {
        const T ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[my_row * N + lane];
        s_A[my_row * N + lane] = ta;
      }
      __syncwarp();
    }
    const T piv = s_A[p * N + p];
    if (piv < T(0)) sign = -sign;
    if (lane == 0) logabs += static_cast<double>(nf_log(nf_fabs(piv)));
    if (p + 1 < N) {
      const T inv_piv = T(1) / piv;
      if (lane > p && lane < N) s_fac[lane] = s_A[lane * N + p] * inv_piv;
      __syncwarp();
      for (int idx = lane; idx < NN; idx += 32) {
        const int r = idx / N;
        const int c = idx % N;
        if (r > p && c > p) s_A[idx] = nf_fma(-s_fac[r], s_A[p * N + c], s_A[idx]);
      }
      __syncwarp();
    }
  }
  if (lane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logabs;
  }
}

template <typename T, int kMaxN, int kWarps>
__global__ void nf_warp_lu_inv_kernel(std::size_t M_mats,
                                      int N,
                                      const T* A_mats,
                                      double* signs_out,
                                      double* logdets_out,
                                      T* ainv_typed_out) {
  __shared__ T smem_A[kWarps][kMaxN * kMaxN];
  __shared__ T smem_inv[kWarps][kMaxN * kMaxN];
  __shared__ T smem_fac[kWarps][32];

  const int w = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kWarps + static_cast<std::size_t>(w);
  if (m >= M_mats) return;

  const int NN = N * N;
  T* s_A = smem_A[w];
  T* s_inv = smem_inv[w];
  T* s_fac = smem_fac[w];

  const T* src = A_mats + m * static_cast<std::size_t>(NN);
  for (int idx = lane; idx < NN; idx += 32) {
    s_A[idx] = src[idx];
    s_inv[idx] = ((idx / N) == (idx % N)) ? T(1) : T(0);
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;

  for (int p = 0; p < N; ++p) {
    T my_abs = (lane >= p && lane < N) ? nf_fabs(s_A[lane * N + p]) : T(-1);
    int my_row = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const T oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!(my_abs > T(0))) {
      singular = true;
      sign = 0.0;
      logabs = -INFINITY;
      break;
    }
    if (my_row != p) {
      sign = -sign;
      if (lane < N) {
        const T ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[my_row * N + lane];
        s_A[my_row * N + lane] = ta;
        const T ti = s_inv[p * N + lane];
        s_inv[p * N + lane] = s_inv[my_row * N + lane];
        s_inv[my_row * N + lane] = ti;
      }
      __syncwarp();
    }
    const T piv = s_A[p * N + p];
    if (piv < T(0)) sign = -sign;
    if (lane == 0) logabs += static_cast<double>(nf_log(nf_fabs(piv)));
    const T inv_piv = T(1) / piv;
    __syncwarp();

    if (lane < N) {
      s_A[p * N + lane] = (lane == p) ? T(1) : (s_A[p * N + lane] * inv_piv);
      s_inv[p * N + lane] *= inv_piv;
      s_fac[lane] = (lane == p) ? T(0) : s_A[lane * N + p];
    }
    __syncwarp();

    for (int idx = lane; idx < NN; idx += 32) {
      const int r = idx / N;
      if (r != p) {
        const int c = idx % N;
        const T f = s_fac[r];
        s_A[idx] = (c == p) ? T(0) : nf_fma(-f, s_A[p * N + c], s_A[idx]);
        s_inv[idx] = nf_fma(-f, s_inv[p * N + c], s_inv[idx]);
      }
    }
    __syncwarp();
  }

  if (lane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logabs;
  }

  const std::size_t base_nn = m * static_cast<std::size_t>(NN);
  if (singular) {
    if (ainv_typed_out) {
      for (int idx = lane; idx < NN; idx += 32) ainv_typed_out[base_nn + idx] = T(0);
    }
    return;
  }
  if (ainv_typed_out) {
    for (int idx = lane; idx < NN; idx += 32) {
      ainv_typed_out[base_nn + idx] = s_inv[idx];
    }
  }
}

// Block-collaborative (256 threads = 8 warps) native-T LU + FP64 logdet sum for `32 < ne <= 108` (`SF6 60e/70e`)!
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

    if (*s_sing) return true;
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
    if (tid == 0 && diag < T(0)) *s_sign = -(*s_sign);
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
  if (lane == 0) s_max[warp_id] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w) s += s_max[w];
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
__device__ __forceinline__ void block_lu_invert_smem(std::size_t N,
                                                     const T* lu,
                                                     const int* piv,
                                                     T* work,
                                                     T* inv_out) {
  const std::size_t tid = threadIdx.x;
  // Retain IEEE propagation of nonfinite entries in products with structural zeros.
  bool nonfinite = false;
  for (std::size_t i = tid; i < N * N; i += blockDim.x) nonfinite |= !isfinite(lu[i]);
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
__global__ void block_slogdet_and_inv_kernel(std::size_t M_mats,
                                             std::size_t N,
                                             const T* A_mats,
                                             double* signs_out,
                                             double* logdets_out,
                                             T* ainv_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats) return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;

  extern __shared__ unsigned char smem_raw[];
  double* s_max = reinterpret_cast<double*>(smem_raw);
  int* s_idx = reinterpret_cast<int*>(s_max + 8);
  int* s_sign = s_idx + 8;
  int* s_sing = s_sign + 1;
  int* piv = s_sing + 1;
  T* lu = reinterpret_cast<T*>(smem_raw + 640);
  T* minv = lu + nn;

  const T* src = A_mats + m * nn;
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
    lu[i] = src[i];
  }
  __syncthreads();

  double ld = 0.0;
  const bool singular = block_lu_factor_smem<T>(N, lu, piv, s_max, s_idx, s_sign, s_sing, ld);
  if (singular) {
    if (tid == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    if (ainv_out) {
      T* inv = ainv_out + m * nn;
      for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) inv[i] = T(0);
    }
    return;
  }

  if (tid == 0) {
    signs_out[m] = static_cast<double>(*s_sign);
    logdets_out[m] = ld;
  }
  if (ainv_out) {
    block_lu_invert_smem<T>(N, lu, piv, minv, ainv_out + m * nn);
  }
}

// One warp factors a row-major FP64 matrix. Keep the first maximum pivot, as on CPU.
template <typename T>
__device__ void slogdet_and_inv_warp(std::size_t n, double* lu, int* piv,
                                     double* sign_out, double* log_out, T* inv,
                                     double min_pivot = 0.0) {
  const int lane = threadIdx.x % 32;
  for (std::size_t i = lane; i < n; i += 32) piv[i] = static_cast<int>(i);
  __syncwarp();
  int sign = 1;
  double log_abs = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    int pivot = static_cast<int>(k);
    if (lane == 0) {
      for (std::size_t r = k + 1; r < n; ++r) {
        if (fabs(lu[r * n + k]) > fabs(lu[pivot * n + k])) pivot = static_cast<int>(r);
      }
      const double abs_pivot = fabs(lu[pivot * n + k]);
      if (abs_pivot == 0.0 || (min_pivot > 0.0 && !(abs_pivot >= min_pivot))) pivot = -1;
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
    if (diag < 0.0) sign = -sign;
    log_abs += log(fabs(diag));
    const double inv_diag = 1.0 / diag;
    for (std::size_t r = k + 1 + lane; r < n; r += 32) lu[r * n + k] *= inv_diag;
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
  if (!inv) return;
  if (sign == 0) {
    for (std::size_t i = lane; i < n * n; i += 32) inv[i] = T(0);
    return;
  }
  for (std::size_t col = lane; col < n; col += 32) {
    for (std::size_t r = 0; r < n; ++r) {
      double y = (piv[r] == static_cast<int>(col)) ? 1.0 : 0.0;
      for (std::size_t k = 0; k < r; ++k) y = fma(-lu[r * n + k], static_cast<double>(inv[k * n + col]), y);
      inv[r * n + col] = static_cast<T>(y);
    }
    for (std::size_t r = n; r-- > 0;) {
      double x = inv[r * n + col];
      for (std::size_t k = r + 1; k < n; ++k) x = fma(-lu[r * n + k], static_cast<double>(inv[k * n + col]), x);
      inv[r * n + col] = static_cast<T>(x / lu[r * n + r]);
    }
  }
}

template <typename T>
__global__ void fp64_slogdet_and_inv_fallback_kernel(std::size_t M_mats,
                                                     std::size_t N,
                                                     const T* A_mats,
                                                     double* lu_scratch,
                                                     int* piv_scratch,
                                                     double* signs_out,
                                                     double* logdets_out,
                                                     T* ainv_out) {
  const int lane = threadIdx.x & 31;
  const std::size_t m = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (m >= M_mats) return;

  const std::size_t nn = N * N;
  double* lu = lu_scratch + m * nn;
  for (std::size_t i = lane; i < nn; i += 32) lu[i] = static_cast<double>(A_mats[m * nn + i]);

  constexpr double min_pivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
  slogdet_and_inv_warp(N, lu, piv_scratch + m * N, signs_out + m, logdets_out + m,
                       ainv_out ? ainv_out + m * nn : nullptr, min_pivot);
}

// cuBLAS uses column-major matrices. Transpose explicitly so partial pivoting
// searches the same columns as the native row-major factorization.
__global__ void transpose_slater_matrices(std::size_t n, const double* src, double* dst,
                                          const double* signs = nullptr) {
  __shared__ double tile[32][33];
  const std::size_t m = blockIdx.z;
  const std::size_t offset = m * n * n;
  const std::size_t x = blockIdx.x * 32 + threadIdx.x;
  const std::size_t y = blockIdx.y * 32 + threadIdx.y;
  const bool singular = signs && signs[m] == 0.0;
  for (int j = 0; j < 32; j += 8) {
    if (x < n && y + j < n)
      tile[threadIdx.y + j][threadIdx.x] = singular ? 0.0 : src[offset + (y + j) * n + x];
  }
  __syncthreads();
  const std::size_t out_x = blockIdx.y * 32 + threadIdx.x;
  const std::size_t out_y = blockIdx.x * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8) {
    if (out_x < n && out_y + j < n)
      dst[offset + (out_y + j) * n + out_x] = tile[threadIdx.x][threadIdx.y + j];
  }
}

__global__ void make_slater_matrix_pointers(std::size_t count, std::size_t stride,
                                            double* lu, double** lu_ptrs,
                                            double* inv, double** inv_ptrs) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= count) return;
  lu_ptrs[m] = lu + m * stride;
  if (inv_ptrs) inv_ptrs[m] = inv + m * stride;
}

__global__ void slater_slogdet_from_lu(std::size_t count, int n, const double* lu,
                                       const int* pivots, const int* info, double min_pivot,
                                       double* signs, double* logs) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= count) return;
  const double* a = lu + m * n * n;
  const int* pivot = pivots + m * n;
  double sign = info[m] == 0 ? 1.0 : 0.0;
  double log_abs = 0.0;
  for (int i = 0; i < n && sign != 0.0; ++i) {
    const double diag = a[static_cast<std::size_t>(i) * n + i];
    const double mag = fabs(diag);
    if (mag == 0.0 || (min_pivot > 0.0 && !(mag >= min_pivot))) {
      sign = 0.0;
      break;
    }
    // cuBLAS returns LAPACK's one-based pivot rows.
    if ((pivot[i] != i + 1) != (diag < 0.0)) sign = -sign;
    log_abs += log(mag);
  }
  signs[m] = sign;
  logs[m] = sign == 0.0 ? -INFINITY : log_abs;
}

// P*A = L*U, so initialize each right-hand side from P before the two solves.
__global__ void make_slater_inverse_rhs(int n, const int* pivots, const double* signs,
                                        int* permutation, double* rhs) {
  const std::size_t m = blockIdx.x;
  int* rows = permutation + m * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) rows[i] = i;
  __syncthreads();
  if (threadIdx.x == 0 && signs[m] != 0.0) {
    for (int i = 0; i < n; ++i) {
      const int pivot_row = pivots[m * n + i] - 1;
      const int previous = rows[i];
      rows[i] = rows[pivot_row];
      rows[pivot_row] = previous;
    }
  }
  __syncthreads();
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  for (std::size_t idx = threadIdx.x; idx < nn; idx += blockDim.x) {
    rhs[m * nn + idx] = rows[idx % n] == static_cast<int>(idx / n) ? 1.0 : 0.0;
  }
}

constexpr int kSlaterPanelWidth = 16;

// One block owns the active tall panel of a column-major Slater matrix.
// Row swaps inside the panel include the previously factored columns.
__global__ void factor_slater_panel(int n, int first, int width, double* factors,
                                    int* pivots, int* info) {
  const std::size_t m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int rows = n - first;
  double* matrix = factors + m * n * n;
  extern __shared__ double panel[];
  __shared__ double warp_max[8];
  __shared__ int warp_pivot[8];
  __shared__ int pivot;

  if (tid == 0 && first == 0) info[m] = 0;
  for (int i = tid; i < width * rows; i += blockDim.x) {
    panel[i] = matrix[first + i % rows + std::size_t(first + i / rows) * n];
  }
  __syncthreads();
  for (int k = 0; k < width; ++k) {
    double maximum = -1.0;
    int candidate = k;
    for (int r = k + tid; r < rows; r += blockDim.x) {
      const double magnitude = fabs(panel[k * rows + r]);
      if (magnitude > maximum) {
        maximum = magnitude;
        candidate = r;
      }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      const double other = __shfl_down_sync(kFullMask, maximum, offset);
      const int row = __shfl_down_sync(kFullMask, candidate, offset);
      if (other > maximum || (other == maximum && row < candidate)) {
        maximum = other;
        candidate = row;
      }
    }
    if (lane == 0) {
      warp_max[warp] = maximum;
      warp_pivot[warp] = candidate;
    }
    __syncthreads();
    if (tid == 0) {
      maximum = warp_max[0];
      candidate = warp_pivot[0];
      for (int w = 1; w < 8; ++w) {
        if (warp_max[w] > maximum || (warp_max[w] == maximum && warp_pivot[w] < candidate)) {
          maximum = warp_max[w];
          candidate = warp_pivot[w];
        }
      }
      pivot = candidate;
      pivots[m * n + first + k] = first + pivot + 1;
      if (maximum == 0.0 && info[m] == 0) info[m] = first + k + 1;
    }
    __syncthreads();
    if (tid < width && pivot != k) {
      const double entry = panel[tid * rows + k];
      panel[tid * rows + k] = panel[tid * rows + pivot];
      panel[tid * rows + pivot] = entry;
    }
    __syncthreads();
    const double diag = panel[k * rows + k];
    if (diag != 0.0) {
      for (int r = k + 1 + tid; r < rows; r += blockDim.x) panel[k * rows + r] /= diag;
    }
    __syncthreads();
    const int remaining_rows = rows - k - 1;
    for (int i = tid; i < (width - k - 1) * remaining_rows; i += blockDim.x) {
      const int r = k + 1 + i % remaining_rows;
      const int c = k + 1 + i / remaining_rows;
      panel[c * rows + r] = fma(-panel[k * rows + r], panel[c * rows + k], panel[c * rows + r]);
    }
    __syncthreads();
  }
  for (int i = tid; i < width * rows; i += blockDim.x) {
    matrix[first + i % rows + std::size_t(first + i / rows) * n] = panel[i];
  }
}

// Apply the same pivots to the rest of the matrix and solve L11 * U12 = A12.
__global__ void apply_slater_panel(int n, int first, int width, int column_blocks,
                                   double* factors, const int* pivots) {
  const std::size_t m = blockIdx.x / column_blocks;
  const int col = (blockIdx.x % column_blocks) * blockDim.x + threadIdx.x;
  if (col >= n || (col >= first && col < first + width)) return;
  double* matrix = factors + m * n * n;
  double* column = matrix + std::size_t(col) * n;
  for (int i = 0; i < width; ++i) {
    const int target = pivots[m * n + first + i] - 1;
    const double previous = column[first + i];
    column[first + i] = column[target];
    column[target] = previous;
  }
  if (col >= first + width) {
    double solved[kSlaterPanelWidth];
    for (int i = 0; i < width; ++i) {
      double value = column[first + i];
      for (int k = 0; k < i; ++k) {
        value = fma(-matrix[first + i + std::size_t(first + k) * n], solved[k], value);
      }
      solved[i] = value;
      column[first + i] = value;
    }
  }
}

void blocked_slater_lu(CudaContext& ctx, int n, int matrices, double* lu, int* pivots, int* info) {
  const double minus_one = -1.0, one = 1.0;
  const long long stride = static_cast<long long>(n) * n;
  const int column_blocks = (n + 127) / 128;
  for (int first = 0; first < n; first += kSlaterPanelWidth) {
    const int width = std::min(kSlaterPanelWidth, n - first);
    const int next = first + width;
    const int trailing = n - next;
    const std::size_t panel_bytes = std::size_t(n - first) * width * sizeof(double);
    factor_slater_panel<<<matrices, 256, panel_bytes, ctx.stream()>>>(n, first, width, lu, pivots, info);
    apply_slater_panel<<<static_cast<unsigned int>(matrices) * column_blocks, 128, 0, ctx.stream()>>>(
        n, first, width, column_blocks, lu, pivots);
    if (trailing > 0) {
      FERMINET_CUBLAS_CHECK(cublasDgemmStridedBatched(
          ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, trailing, trailing, width, &minus_one,
          lu + next + std::size_t(first) * n, n, stride, lu + first + std::size_t(next) * n, n,
          stride, &one, lu + next + std::size_t(next) * n, n, stride, matrices));
    }
  }
}

void large_fp64_slogdet_inverse(CudaContext& ctx, DeviceArena& arena,
                                std::size_t matrices, std::size_t n,
                                double* row_major_matrices, double* signs, double* logs,
                                double* row_major_inverses, double min_pivot) {
  if (matrices == 0) return;
  DeviceArenaScope scratch(arena);
  const std::size_t elements = matrices * n * n;
  // The orbital matrix is dead once transposed. When an inverse is needed,
  // factor in its destination, solve into the original matrix, then transpose back.
  double* lu = row_major_inverses ? row_major_inverses : arena.alloc<double>(elements);
  double* solved = row_major_inverses ? row_major_matrices : nullptr;
  double** lu_ptrs = arena.alloc<double*>(matrices);
  double** inv_ptrs = row_major_inverses ? arena.alloc<double*>(matrices) : nullptr;
  int* pivots = arena.alloc<int>(matrices * n);
  int* info = arena.alloc<int>(matrices);
  const int dim = static_cast<int>(n);

  // Limit grid.z to the portable CUDA maximum. All pointer-array entries name
  // the original packed batch irrespective of the transpose launch subdivision.
  const dim3 block(32, 8);
  const unsigned int tiles = static_cast<unsigned int>((n + 31) / 32);
  auto transpose = [&](const double* src, double* dst, const double* mask) {
    for (std::size_t offset = 0; offset < matrices; offset += 65535) {
      const auto count = static_cast<unsigned int>(std::min<std::size_t>(matrices - offset, 65535));
      transpose_slater_matrices<<<dim3(tiles, tiles, count), block, 0, ctx.stream()>>>(
          n, src + offset * n * n, dst + offset * n * n, mask ? mask + offset : nullptr);
    }
  };
  transpose(row_major_matrices, lu, nullptr);
  const auto blocks = static_cast<unsigned int>((matrices + 127) / 128);
  make_slater_matrix_pointers<<<blocks, 128, 0, ctx.stream()>>>(
      matrices, n * n, lu, lu_ptrs, solved, inv_ptrs);
  // Keep the panel and block pivot reductions in the device's default shared-memory budget.
  if (n * kSlaterPanelWidth * sizeof(double) + 256 <= ctx.props().shared_mem_per_block) {
    blocked_slater_lu(ctx, dim, static_cast<int>(matrices), lu, pivots, info);
  } else {
    FERMINET_CUBLAS_CHECK(cublasDgetrfBatched(ctx.cublas(), dim, lu_ptrs, dim, pivots, info,
                                             static_cast<int>(matrices)));
  }
  slater_slogdet_from_lu<<<blocks, 128, 0, ctx.stream()>>>(
      matrices, dim, lu, pivots, info, min_pivot, signs, logs);
  if (row_major_inverses) {
    int* permutation = arena.alloc<int>(matrices * n);
    make_slater_inverse_rhs<<<static_cast<unsigned int>(matrices), 256, 0, ctx.stream()>>>(
        dim, pivots, signs, permutation, solved);
    const double one = 1.0;
    FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
        ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
        dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim, static_cast<int>(matrices)));
    FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
        ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
        dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim, static_cast<int>(matrices)));
    transpose(solved, row_major_inverses, signs);
  }
}

template <typename T>
void launch_nf_slogdet_and_inv(CudaContext& ctx,
                               DeviceArena& arena,
                               std::size_t M_mats,
                               std::size_t ne,
                               T* full_A,
                               double* signs_k,
                               double* logdets_k,
                               T* ainv_typed_out) {
  if (M_mats == 0) return;
  const int n_int = static_cast<int>(ne);
  if (ne <= 32) {
    constexpr int kW32 = std::is_same_v<T, float> ? 4 : 2;
    if (ainv_typed_out == nullptr) {
      if (ne <= 4) {
        nf_thread_lu4_only_kernel<T>
            <<<static_cast<unsigned int>((M_mats + 255) / 256), 256, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k);
      } else if (ne <= 8) {
        nf_subwarp_lu_only_kernel<T, 8, 8>
            <<<static_cast<unsigned int>((M_mats + 15) / 16), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k);
      } else if (ne <= 16) {
        nf_subwarp_lu_only_kernel<T, 16, 16>
            <<<static_cast<unsigned int>((M_mats + 7) / 8), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k);
      } else {
        nf_warp_lu_only_kernel<T, 32, kW32>
            <<<static_cast<unsigned int>((M_mats + kW32 - 1) / kW32), kW32 * 32, 0,
               ctx.stream()>>>(M_mats, n_int, full_A, signs_k, logdets_k);
      }
    } else {
      if (ne <= 8) {
        nf_warp_lu_inv_kernel<T, 8, 4>
            <<<static_cast<unsigned int>((M_mats + 3) / 4), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k, ainv_typed_out);
      } else if (ne <= 16) {
        nf_warp_lu_inv_kernel<T, 16, 4>
            <<<static_cast<unsigned int>((M_mats + 3) / 4), 128, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k, ainv_typed_out);
      } else {
        nf_warp_lu_inv_kernel<T, 32, kW32>
            <<<static_cast<unsigned int>((M_mats + kW32 - 1) / kW32), kW32 * 32, 0,
               ctx.stream()>>>(M_mats, n_int, full_A, signs_k, logdets_k, ainv_typed_out);
      }
    }
    return;
  }

  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t smem_need =
      640 + ((ainv_typed_out != nullptr) ? 2 : 1) * ne * ne * sizeof(T);
  const std::size_t smem_cap_ne = (ainv_typed_out == nullptr) ? 108 : 79;
  if (ne <= smem_cap_ne && smem_need <= max_smem) {
    if (smem_need > def_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          block_slogdet_and_inv_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_need)));
    }
    block_slogdet_and_inv_kernel<T>
        <<<static_cast<unsigned int>(M_mats), 256, smem_need, ctx.stream()>>>(
            M_mats, ne, full_A, signs_k, logdets_k, ainv_typed_out);
    return;
  }

  if constexpr (std::is_same_v<T, double>) {
    large_fp64_slogdet_inverse(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                               ainv_typed_out, 1.0e-300);
    return;
  }

  if (ainv_typed_out == nullptr) {
    nf_slater::launch_slogdet_only_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k);
  } else {
    nf_slater::launch_slogdet_and_inv_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                               ainv_typed_out);
  }
}

template <typename T, bool PerMatrix = false>
__global__ void combine_logsumexp_primal_vjp_warp_kernel(std::size_t B_c,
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
                                                         T* d_det_w_out = nullptr) {
  const std::size_t warp = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const std::size_t b = PerMatrix ? blockIdx.x / k_tot : warp;
  const std::size_t k_idx = PerMatrix ? blockIdx.x % k_tot : 0;
  const int lane = threadIdx.x & 31;
  if (b >= B_c) return;

  const std::size_t k_base = state_idx * K_det;
  const std::size_t k0 = b * k_tot + k_base;
  double w_bar = 0.0;
  if (det_log_weights != nullptr && K_det > 0) {
    double w_loc = 0.0;
    for (std::size_t k = lane; k < K_det; k += 32) {
      w_loc += static_cast<double>(det_log_weights[k_base + k]);
    }
    w_bar = warp_sum_nf<double>(w_loc) / static_cast<double>(K_det);
  }
  double loc_max = -INFINITY;
  for (std::size_t k = lane; k < K_det; k += 32) {
    const double raw_ld = logdets_k[k0 + k];
    const double eff_ld =
        (det_log_weights != nullptr && isfinite(raw_ld))
            ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
            : raw_ld;
    if (eff_ld > loc_max) loc_max = eff_ld;
  }
  const double max_ld = warp_max_nf<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld =
            (det_log_weights != nullptr)
                ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                : raw_ld;
        loc_sum += signs_k[k0 + k] * exp(eff_ld - max_ld);
      }
    }
  }
  const double sum_s = warp_sum_nf<double>(loc_sum);

  if (lane == 0 && (!PerMatrix || (threadIdx.x == 0 && k_idx == 0 && blockIdx.y == 0 && blockIdx.z == 0))) {
    const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
    if (j_simple) la += static_cast<double>(j_simple[b]);
    if (j_neural) la += static_cast<double>(j_neural[b]);
    la += state_scale;
    if (sign_out) sign_out[b] = static_cast<T>(sgn);
    if (log_abs_out) log_abs_out[b] = static_cast<T>(la);
  }

  if constexpr (PerMatrix) {
    // Each block reads and writes a coalesced 32x32 tile of the weighted transpose.
    const double ww = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
    const double inv_sum = (sum_s != 0.0 && isfinite(max_ld)) ? (1.0 / sum_s) : 0.0;
    const std::size_t m = blockIdx.x;
    const bool active = k_idx >= k_base && k_idx < k_base + K_det;
    const double eff_ld_m =
        (active && det_log_weights != nullptr && isfinite(logdets_k[m]))
            ? (logdets_k[m] + (static_cast<double>(det_log_weights[k_idx]) - w_bar))
            : logdets_k[m];
    const double wk_unit = (active && inv_sum != 0.0 && isfinite(logdets_k[m]))
                               ? (signs_k[m] * exp(eff_ld_m - max_ld) * inv_sum)
                               : 0.0;
    if (d_det_w_out != nullptr && threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
      d_det_w_out[m] =
          (active && inv_sum != 0.0)
              ? static_cast<T>(wk_unit - 1.0 / static_cast<double>(K_det))
              : T(0);
    }
    const double wk = wk_unit * ww;
    const std::size_t row0 = blockIdx.y * 32, col0 = blockIdx.z * 32;
    const T* inverse = ainv_k + m * ne * ne;
    T* adjoint = dA_out + m * ne * ne;
    __shared__ T tile[32][33];
    for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
      if (row0 + row < ne && col0 + lane < ne)
        tile[row][lane] = inverse[(row0 + row) * ne + col0 + lane];
    }
    __syncthreads();
    for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
      if (col0 + row < ne && row0 + lane < ne)
        adjoint[(col0 + row) * ne + row0 + lane] =
            wk != 0.0 ? static_cast<T>(wk * static_cast<double>(tile[lane][row])) : T(0);
    }
  }
}

template <typename T>
__global__ void combine_logsumexp_multistate_vjp_warp_kernel(std::size_t B_c,
                                                             std::size_t k_tot,
                                                             std::size_t K_det,
                                                             std::size_t ne,
                                                             const double* signs_k,
                                                             const double* logdets_k,
                                                             const T* ainv_k,
                                                             const T* state_coeffs,
                                                             std::size_t state_coeff_stride,
                                                             const T* walker_weights,
                                                             T* dA_out,
                                                             const T* det_log_weights = nullptr,
                                                             T* d_det_w_out = nullptr) {
  const std::size_t m = blockIdx.x;
  const std::size_t b = m / k_tot;
  const std::size_t k_idx = m % k_tot;
  const int lane = threadIdx.x & 31;
  if (b >= B_c || K_det == 0) return;

  const std::size_t s_m = k_idx / K_det;
  const std::size_t k_base = s_m * K_det;
  const std::size_t k0 = b * k_tot + k_base;
  double w_bar = 0.0;
  if (det_log_weights != nullptr) {
    double w_loc = 0.0;
    for (std::size_t k = lane; k < K_det; k += 32) {
      w_loc += static_cast<double>(det_log_weights[k_base + k]);
    }
    w_bar = warp_sum_nf<double>(w_loc) / static_cast<double>(K_det);
  }
  double loc_max = -INFINITY;
  for (std::size_t k = lane; k < K_det; k += 32) {
    const double raw_ld = logdets_k[k0 + k];
    const double eff_ld =
        (det_log_weights != nullptr && isfinite(raw_ld))
            ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
            : raw_ld;
    if (eff_ld > loc_max) loc_max = eff_ld;
  }
  const double max_ld = warp_max_nf<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld =
            (det_log_weights != nullptr)
                ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                : raw_ld;
        loc_sum += signs_k[k0 + k] * exp(eff_ld - max_ld);
      }
    }
  }
  const double sum_s = warp_sum_nf<double>(loc_sum);

  const double c_sb = static_cast<double>(state_coeffs[s_m * state_coeff_stride + b]);
  const double ww = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
  const double inv_sum = (sum_s != 0.0 && isfinite(max_ld)) ? (1.0 / sum_s) : 0.0;
  const double eff_ld_m =
      (det_log_weights != nullptr && isfinite(logdets_k[m]))
          ? (logdets_k[m] + (static_cast<double>(det_log_weights[k_idx]) - w_bar))
          : logdets_k[m];
  const double wk_unit = (inv_sum != 0.0 && isfinite(logdets_k[m]))
                             ? (signs_k[m] * exp(eff_ld_m - max_ld) * inv_sum)
                             : 0.0;
  if (d_det_w_out != nullptr && threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
    d_det_w_out[m] =
        (inv_sum != 0.0)
            ? static_cast<T>(c_sb * (wk_unit - 1.0 / static_cast<double>(K_det)))
            : T(0);
  }
  const double wk = wk_unit * c_sb * ww;
  const std::size_t row0 = blockIdx.y * 32, col0 = blockIdx.z * 32;
  const T* inverse = ainv_k + m * ne * ne;
  T* adjoint = dA_out + m * ne * ne;
  __shared__ T tile[32][33];
  for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
    if (row0 + row < ne && col0 + lane < ne)
      tile[row][lane] = inverse[(row0 + row) * ne + col0 + lane];
  }
  __syncthreads();
  for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
    if (col0 + row < ne && row0 + lane < ne)
      adjoint[(col0 + row) * ne + row0 + lane] =
          wk != 0.0 ? static_cast<T>(wk * static_cast<double>(tile[lane][row])) : T(0);
  }
}

template <typename T>
__global__ void reduce_state_coeffs_sum_kernel(std::size_t B_c,
                                               std::size_t num_states,
                                               const T* __restrict__ state_coeffs,
                                               std::size_t state_coeff_stride,
                                               const T* __restrict__ walker_weights,
                                               T* __restrict__ u_sum_out,
                                               T* __restrict__ uw_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  double s_acc = 0.0;
  for (std::size_t s = 0; s < num_states; ++s) {
    s_acc += static_cast<double>(state_coeffs[s * state_coeff_stride + b]);
  }
  const double w = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
  if (u_sum_out) u_sum_out[b] = static_cast<T>(s_acc);
  if (uw_out) uw_out[b] = static_cast<T>(s_acc * w);
}

template <typename T>
__global__ void scale_simple_jastrow_spring_O_kernel(std::size_t B_c,
                                                     bool is_spatial,
                                                     std::size_t off_iso,
                                                     std::size_t off_anti,
                                                     std::size_t off_par,
                                                     const T* __restrict__ u_sum,
                                                     DeviceMatrixView<T> spring_dO) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  const T u = u_sum[b];
  T* row = spring_dO.row_ptr(b);
  if (is_spatial) {
    if (off_iso < spring_dO.cols()) row[off_iso] *= u;
  } else {
    if (off_anti < spring_dO.cols()) row[off_anti] *= u;
    if (off_par < spring_dO.cols()) row[off_par] *= u;
  }
}

template <typename T>
__global__ void scale_rows_by_walker_kernel(std::size_t B_c,
                                            std::size_t width,
                                            const T* __restrict__ u_sum,
                                            T* __restrict__ mat_b_x_w) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * width) return;
  const std::size_t b = idx / width;
  mat_b_x_w[idx] *= u_sum[b];
}

// Coalesced unordered-pair Neural Jastrow context (`0 <= i < j < ne`, > 2x faster!):
template <typename T>
__global__ void build_nj_pctx_upair_primal_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t n_upairs,
                                                  std::size_t d_u,
                                                  const T* pair_f_u,
                                                  const T* u_ctx,
                                                  T* pctx_u_out,
                                                  std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  if (idx >= B_c * n_upairs * pair_in) return;
  const std::size_t c = idx % pair_in;
  const std::size_t up_tot = idx / pair_in;
  if (c < kPairFeatDim) {
    pctx_u_out[idx] = pair_f_u[up_tot * kPairFeatDim + c];
    return;
  }
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_offset + (up_tot % n_upairs);
  std::size_t i = 0, j = 0;
  unpack_upair_dev(up, ne, i, j);
  if (c < kPairFeatDim + d_u) {
    const std::size_t u_c = c - kPairFeatDim;
    pctx_u_out[idx] = T(0.5) * (u_ctx[(b * ne + i) * d_u + u_c] + u_ctx[(b * ne + j) * d_u + u_c]);
  } else {
    const std::size_t u_c = c - kPairFeatDim - d_u;
    const T diff = u_ctx[(b * ne + i) * d_u + u_c] - u_ctx[(b * ne + j) * d_u + u_c];
    pctx_u_out[idx] = T(0.5) * diff * diff;
  }
}

// Unordered-pair Neural Jastrow damped-tanh sum (`0 <= i < j < ne`, reads `d_R` directly, no `0.5` factor!):
template <typename T>
__global__ void nj_damped_tanh_sum_upair_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t n_upairs,
                                                T scale,
                                                net::PairDamping<T> damping,
                                                const T* d_R,
                                                const T* z_u_mat,
                                                T* j_out,
                                                T* dz_u_out,
                                                bool add_simple_ee = false,
                                                int n_alpha = 0,
                                                const T* p_ee_par = nullptr,
                                                const T* p_ee_anti = nullptr) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const int tid = static_cast<int>(threadIdx.x);
  const T a_par = (add_simple_ee && p_ee_par != nullptr) ? __ldg(p_ee_par) : T(0);
  const T a_anti = (add_simple_ee && p_ee_anti != nullptr) ? __ldg(p_ee_anti) : T(0);
  const T num_par = T(-0.25) * a_par * a_par;
  const T num_anti = T(-0.50) * a_anti * a_anti;

  T sum = T(0);
  for (std::size_t up = static_cast<std::size_t>(tid); up < n_upairs; up += 128) {
    std::size_t i = 0, j = 0;
    unpack_upair_dev(up, ne, i, j);
    const T* ri = d_R + (b * ne + i) * 3;
    const T* rj = d_R + (b * ne + j) * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;
    if (z_u_mat != nullptr) {
      const T gd = damping.value(scale, u_sq);
      const std::size_t idx = b * n_upairs + up;
      const T tv = nf_tanh(z_u_mat[idx]);
      sum = nf_fma(gd, tv, sum);
      if (dz_u_out != nullptr) dz_u_out[idx] = gd * (T(1) - tv * tv);
    }
    if (add_simple_ee) {
      const T r = nf_sqrt(u_sq);
      const bool same_sp = ((static_cast<int>(j) < n_alpha) == (static_cast<int>(i) < n_alpha));
      sum += same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
    }
  }
  sum = warp_sum_nf<T>(sum);
  __shared__ T s_w[4];
  if ((tid & 31) == 0) s_w[tid >> 5] = sum;
  __syncthreads();
  if (tid == 0 && j_out != nullptr) {
    j_out[b] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  }
}

// =============================================================================
// 2. Forward-Laplacian Jet Kernels (`eval_jet_chunk`)
// =============================================================================

template <typename T, bool FirstOrder = false>
__global__ void build_1e_feat_with_spin_5p_jet_kernel(std::size_t B_c,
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
                                                      T* rae_primal = nullptr) {
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t d1 = static_cast<std::size_t>(fp.d1_in);
  const std::size_t d_in = d1 + 1;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t atom_slots = na > 0 ? na : 1;
  const std::size_t bi = FirstOrder ? index / atom_slots : index;
  const std::size_t first_atom = FirstOrder ? index % atom_slots : 0;
  if (bi >= B_c * ne) return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;

  if (first_atom == 0) {
    if constexpr (FirstOrder) {
      feat_primal[bi * d_in + d1] = spins[i];
    } else {
      feat_5p.val_ptr(b)[i * d_in + d1] = spins[i];
      feat_5p.grad_ptr(b, 0)[i * d_in + d1] = T(0);
      feat_5p.grad_ptr(b, 1)[i * d_in + d1] = T(0);
      feat_5p.grad_ptr(b, 2)[i * d_in + d1] = T(0);
      feat_5p.lap_ptr(b)[i * d_in + d1] = T(0);
    }
  }

  if (na == 0) return;

  const T* ri = R + bi * 3;
  T u_grad[3][3];
  if (metric_chol_LT == nullptr) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = metric_chol_LT + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = Li[3 * a + d];
    }
  }

  const std::size_t atom_feat_dim = nf_atom_feature_dim(fp);
  for (std::size_t I = first_atom; I < (FirstOrder ? first_atom + 1 : na); ++I) {
    const T* aI = atoms + I * 3;
    const T u_val[3] = {ri[0] - aI[0], ri[1] - aI[1], ri[2] - aI[2]};
    T r_val = T(0), r_grad[3]{T(0), T(0), T(0)}, r_lap = T(0);
    T f5[5][8];
    nf_eval_1e_atom_5p_dev<T>(fp, I, u_val, u_grad, r_val, r_grad, r_lap, f5);

    if constexpr (FirstOrder) {
      for (int a = 0; a < 3; ++a) ae_primal[(bi * na + I) * 3 + a] = u_val[a];
      rae_primal[bi * na + I] = r_val;
    }

    if (!ae_loc_5p.empty()) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        ae_loc_5p.val_ptr(bi)[I * 3 + a] = u_val[a];
        ae_loc_5p.grad_ptr(bi, 0)[I * 3 + a] = u_grad[0][a];
        ae_loc_5p.grad_ptr(bi, 1)[I * 3 + a] = u_grad[1][a];
        ae_loc_5p.grad_ptr(bi, 2)[I * 3 + a] = u_grad[2][a];
        ae_loc_5p.lap_ptr(bi)[I * 3 + a] = T(0);
      }
    }
    if (!rae_loc_5p.empty()) {
      rae_loc_5p.val_ptr(bi)[I] = r_val;
      rae_loc_5p.grad_ptr(bi, 0)[I] = r_grad[0];
      rae_loc_5p.grad_ptr(bi, 1)[I] = r_grad[1];
      rae_loc_5p.grad_ptr(bi, 2)[I] = r_grad[2];
      rae_loc_5p.lap_ptr(bi)[I] = r_lap;
    }

    const std::size_t col0 = i * d_in + I * atom_feat_dim;
    for (std::size_t c = 0; c < atom_feat_dim; ++c) {
      if constexpr (FirstOrder) feat_primal[bi * d_in + I * atom_feat_dim + c] = f5[0][c];
      else feat_5p.val_ptr(b)[col0 + c] = f5[0][c];
      feat_5p.grad_ptr(b, 0)[col0 + c] = f5[1][c];
      feat_5p.grad_ptr(b, 1)[col0 + c] = f5[2][c];
      feat_5p.grad_ptr(b, 2)[col0 + c] = f5[3][c];
      if constexpr (!FirstOrder) feat_5p.lap_ptr(b)[col0 + c] = f5[4][c];
    }
  }
}

template <typename T>
__global__ void nf_tanh_jet_kernel(ConstDeviceJetView<T> in,
                                   const T* bias_opt,
                                   DeviceJetView<T> out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t M = in.flat_dim();
  if (b >= in.batch_size() || m >= M) return;

  const std::size_t D = in.coord_dim();
  const T* in_w = in.walker_ptr(b);
  T* out_w = out.walker_ptr(b);

  const T xv = in_w[m] + (bias_opt != nullptr ? bias_opt[m % in.channels()] : T(0));
  const T tv = nf_tanh(xv);
  const T d1 = T(1) - tv * tv;
  const T d2 = T(-2) * tv * d1;
  out_w[m] = tv;

  T gn2 = T(0);
  for (std::size_t d = 0; d < D; ++d) {
    const std::size_t off = (1 + d) * M + m;
    const T g = in_w[off];
    out_w[off] = d1 * g;
    gn2 = nf_fma(g, g, gn2);
  }
  const std::size_t lap_off = (D + 1) * M + m;
  out_w[lap_off] = nf_fma(d1, in_w[lap_off], d2 * gn2);
}

template <typename T>
inline void launch_nf_tanh_jet(CudaContext& ctx,
                               ConstDeviceJetView<T> in,
                               DeviceJetView<T> out,
                               const T* bias_opt = nullptr) {
  if (in.empty()) return;
  const dim3 blocks(static_cast<unsigned int>((in.flat_dim() + 255) / 256),
                    static_cast<unsigned int>(in.batch_size()));
  nf_tanh_jet_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(in, bias_opt, out);
}

template <typename T>
__global__ __launch_bounds__(128) void unpack_qkv_jet_5p_kernel(std::size_t ne,
                                                                std::size_t d_q,
                                                                std::size_t d_k,
                                                                std::size_t d_v,
                                                                std::size_t d_ga,
                                                                const T* __restrict__ packed,
                                                                T* __restrict__ q_out,
                                                                T* __restrict__ k_out,
                                                                T* __restrict__ v_out,
                                                                T* __restrict__ ga_out,
                                                                T* __restrict__ saved_q,
                                                                T* __restrict__ saved_k,
                                                                T* __restrict__ saved_v) {
  const std::size_t r = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tot_cols = d_q + d_k + d_v + d_ga;
  const T* src = packed + r * tot_cols;
  const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
  // Only plane zero of each [walker,5,ne,C] block belongs on the VJP tape.
  // The dense stream (Q or V) is recorded later, after its residual is added.
  if (saved_k != nullptr && r % (5 * ne) < ne) {
    const std::size_t tok = (r / (5 * ne)) * ne + r % ne;
    for (std::size_t c = tid; c < d_k; c += 128) saved_k[tok * d_k + c] = src[d_q + c];
    if (saved_q != nullptr) {
      for (std::size_t c = tid; c < d_q; c += 128) saved_q[tok * d_q + c] = src[c];
    }
    if (saved_v != nullptr) {
      for (std::size_t c = tid; c < d_v; c += 128) saved_v[tok * d_v + c] = src[d_q + d_k + c];
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (((d_q | d_k | d_v | d_ga) & 3u) == 0u) {
      const float4* s4 = reinterpret_cast<const float4*>(src);
      const std::size_t nq = d_q >> 2, nk = d_k >> 2, nv = d_v >> 2, ng = d_ga >> 2;
      const std::size_t ntot = nq + nk + nv + ng;
      float4* q4 = reinterpret_cast<float4*>(q_out + r * d_q);
      float4* k4 = reinterpret_cast<float4*>(k_out + r * d_k);
      float4* v4 = reinterpret_cast<float4*>(v_out + r * d_v);
      float4* g4 = (ga_out != nullptr) ? reinterpret_cast<float4*>(ga_out + r * d_ga) : nullptr;
      for (std::size_t c = tid; c < ntot; c += 128) {
        const float4 val = __ldg(s4 + c);
        if (c < nq) q4[c] = val;
        else if (c < nq + nk) k4[c - nq] = val;
        else if (c < nq + nk + nv) v4[c - nq - nk] = val;
        else if (g4 != nullptr) g4[c - nq - nk - nv] = val;
      }
      return;
    }
  } else if constexpr (std::is_same_v<T, double>) {
    if (((d_q | d_k | d_v | d_ga) & 1u) == 0u) {
      const double2* s2 = reinterpret_cast<const double2*>(src);
      const std::size_t nq = d_q >> 1, nk = d_k >> 1, nv = d_v >> 1, ng = d_ga >> 1;
      const std::size_t ntot = nq + nk + nv + ng;
      double2* q2 = reinterpret_cast<double2*>(q_out + r * d_q);
      double2* k2 = reinterpret_cast<double2*>(k_out + r * d_k);
      double2* v2 = reinterpret_cast<double2*>(v_out + r * d_v);
      double2* g2 = (ga_out != nullptr) ? reinterpret_cast<double2*>(ga_out + r * d_ga) : nullptr;
      for (std::size_t c = tid; c < ntot; c += 128) {
        const double2 val = __ldg(s2 + c);
        if (c < nq) q2[c] = val;
        else if (c < nq + nk) k2[c - nq] = val;
        else if (c < nq + nk + nv) v2[c - nq - nk] = val;
        else if (g2 != nullptr) g2[c - nq - nk - nv] = val;
      }
      return;
    }
  }
  for (std::size_t c = tid; c < tot_cols; c += 128) {
    const T val = src[c];
    if (c < d_q) q_out[r * d_q + c] = val;
    else if (c < d_q + d_k) k_out[r * d_k + (c - d_q)] = val;
    else if (c < d_q + d_k + d_v) v_out[r * d_v + (c - d_q - d_k)] = val;
    else if (ga_out != nullptr) ga_out[r * d_ga + (c - d_q - d_k - d_v)] = val;
  }
}

template <typename T>
__global__ void fused_mlp_out_tanh_res_g0_jet_5p_kernel(std::size_t B_c,
                                                        std::size_t ne,
                                                        std::size_t C,
                                                        ConstDeviceJetView<T> zn_5p,
                                                        const T* bias_opt,
                                                        const T* g0_scale_opt,
                                                        ConstDeviceJetView<T> g0_5p,
                                                        DeviceJetView<T> g_5p,
                                                        T* saved_tanh = nullptr) {
  const std::size_t M = ne * C;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * M) return;
  const std::size_t b = idx / M;
  const std::size_t m = idx % M;
  const std::size_t c = m % C;

  const T* zw = zn_5p.walker_ptr(b);
  T* gw = g_5p.walker_ptr(b);
  const T* g0w = (g0_scale_opt != nullptr) ? g0_5p.walker_ptr(b) : nullptr;
  const T gs = (g0_scale_opt != nullptr) ? g0_scale_opt[c] : T(0);

  const T tv = nf_tanh(zw[m] + (bias_opt != nullptr ? bias_opt[c] : T(0)));
  if (saved_tanh) saved_tanh[idx] = tv;
  const T d1 = T(1) - tv * tv;
  const T d2 = T(-2) * tv * d1;
  gw[m] += tv + ((g0w != nullptr) ? (gs * g0w[m]) : T(0));

  T gn2 = T(0);
#pragma unroll
  for (std::size_t d = 0; d < 3; ++d) {
    const std::size_t off = (1 + d) * M + m;
    const T zg = zw[off];
    gn2 = nf_fma(zg, zg, gn2);
    T add_g = d1 * zg;
    if (g0w != nullptr) add_g = nf_fma(gs, g0w[off], add_g);
    gw[off] += add_g;
  }
  const std::size_t lap_off = 4 * M + m;
  T add_l = nf_fma(d1, zw[lap_off], d2 * gn2);
  if (g0w != nullptr) add_l = nf_fma(gs, g0w[lap_off], add_l);
  gw[lap_off] += add_l;
}

template <typename T>
__global__ void add_g0_scale_jet_5p_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t d_g,
                                           const T* g0_scale,
                                           ConstDeviceJetView<T> g0_5p,
                                           DeviceJetView<T> g_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * 5 * ne * d_g) return;
  const std::size_t c = idx % d_g;
  g_5p.data()[idx] = nf_fma(g0_scale[c], g0_5p.data()[idx], g_5p.data()[idx]);
}

// Register-resident specialized RMSNorm Forward-Laplacian (`kMaxPerLane = 1, 2, 4, 8, 16`, plus loop fallback):
template <typename T, int kMaxPerLane>
__global__ void rmsnorm_jet_warp_spec_kernel(ConstDeviceJetView<T> X,
                                             const T* scale,
                                             DeviceJetView<T> Y) {
  const std::size_t B_c = X.batch_size();
  const std::size_t D = X.coord_dim();
  const std::size_t T_tok = X.num_tokens();
  const std::size_t C = X.channels();

  const std::size_t bt = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (bt >= B_c * T_tok || C == 0) return;

  const std::size_t b = bt / T_tok;
  const std::size_t t = bt % T_tok;
  const T inv_c = T(1) / static_cast<T>(C);

  const T* x = X.val_ptr(b) + t * C;
  const T* lx = X.lap_ptr(b) + t * C;
  T* y_out = Y.val_ptr(b) + t * C;
  T* ly_out = Y.lap_ptr(b) + t * C;

  if constexpr (kMaxPerLane > 0) {
    T yu_reg[kMaxPerLane];
    T ly_reg[kMaxPerLane];
    T sc_reg[kMaxPerLane];

    T ms = T(0);
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        const T xv = x[c];
        yu_reg[idx] = xv;
        sc_reg[idx] = scale[c];
        ms = nf_fma(xv, xv, ms);
      } else {
        yu_reg[idx] = T(0);
        sc_reg[idx] = T(0);
      }
    }
    const T s = nf_rsqrt(warp_sum_nf<T>(ms) * inv_c + static_cast<T>(kRmsNormEps));

    T beta_acc = T(0);
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        yu_reg[idx] *= s;
        const T lxc = lx[c];
        ly_reg[idx] = lxc;
        y_out[c] = sc_reg[idx] * yu_reg[idx];
        beta_acc = nf_fma(yu_reg[idx], lxc, beta_acc);
      } else {
        ly_reg[idx] = T(0);
      }
    }
    const T beta = warp_sum_nf<T>(beta_acc) * inv_c;
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      ly_reg[idx] = s * (ly_reg[idx] - yu_reg[idx] * beta);
    }

    T sum_quad = T(0);
    const T s2 = s * s;
    for (std::size_t k = 0; k < D; ++k) {
      const T* gk = X.grad_ptr(b, k) + t * C;
      T* dyk = Y.grad_ptr(b, k) + t * C;
      T g_reg[kMaxPerLane];
      T a_loc = T(0);
      T g2_loc = T(0);
#pragma unroll
      for (int idx = 0; idx < kMaxPerLane; ++idx) {
        const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          const T g = gk[c];
          g_reg[idx] = g;
          a_loc = nf_fma(yu_reg[idx], g, a_loc);
          g2_loc = nf_fma(g, g, g2_loc);
        } else {
          g_reg[idx] = T(0);
        }
      }
      const T alpha = warp_sum_nf<T>(a_loc) * inv_c;
      const T g2 = warp_sum_nf<T>(g2_loc) * inv_c;
      sum_quad += T(3) * alpha * alpha - g2;

      const T neg_2s2_a = T(-2) * s2 * alpha;
#pragma unroll
      for (int idx = 0; idx < kMaxPerLane; ++idx) {
        const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          dyk[c] = sc_reg[idx] * s * (g_reg[idx] - yu_reg[idx] * alpha);
          ly_reg[idx] = nf_fma(neg_2s2_a, g_reg[idx], ly_reg[idx]);
        }
      }
    }

#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        ly_out[c] = sc_reg[idx] * nf_fma(s2 * sum_quad, yu_reg[idx], ly_reg[idx]);
      }
    }
  } else {
    T ms = T(0);
    for (std::size_t c = lane; c < C; c += 32) ms = nf_fma(x[c], x[c], ms);
    const T s = nf_rsqrt(warp_sum_nf<T>(ms) * inv_c + static_cast<T>(kRmsNormEps));
    T beta_acc = T(0);
    for (std::size_t c = lane; c < C; c += 32) {
      const T yu = x[c] * s;
      y_out[c] = scale[c] * yu;
      beta_acc = nf_fma(yu, lx[c], beta_acc);
    }
    const T beta = warp_sum_nf<T>(beta_acc) * inv_c;
    for (std::size_t c = lane; c < C; c += 32) ly_out[c] = s * (lx[c] - (x[c] * s) * beta);
    T sum_quad = T(0);
    const T s2 = s * s;
    for (std::size_t k = 0; k < D; ++k) {
      const T* gk = X.grad_ptr(b, k) + t * C;
      T* dyk = Y.grad_ptr(b, k) + t * C;
      T a_loc = T(0), g2_loc = T(0);
      for (std::size_t c = lane; c < C; c += 32) {
        const T yu = x[c] * s;
        const T g = gk[c];
        a_loc = nf_fma(yu, g, a_loc);
        g2_loc = nf_fma(g, g, g2_loc);
      }
      const T alpha = warp_sum_nf<T>(a_loc) * inv_c;
      const T g2 = warp_sum_nf<T>(g2_loc) * inv_c;
      sum_quad += T(3) * alpha * alpha - g2;
      for (std::size_t c = lane; c < C; c += 32) {
        const T yu = x[c] * s;
        const T g = gk[c];
        dyk[c] = scale[c] * s * (g - yu * alpha);
        ly_out[c] = nf_fma(T(-2) * s2 * alpha, g, ly_out[c]);
      }
    }
    for (std::size_t c = lane; c < C; c += 32) {
      ly_out[c] = scale[c] * nf_fma(s2 * (x[c] * s), sum_quad, ly_out[c]);
    }
  }
}

template <typename T>
void launch_rmsnorm_jet(CudaContext& ctx,
                        ConstDeviceJetView<T> X,
                        const T* scale,
                        DeviceJetView<T> Y) {
  const std::size_t warps = X.batch_size() * X.num_tokens();
  if (warps == 0 || X.channels() == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  const std::size_t C = X.channels();
  if (C <= 32) {
    rmsnorm_jet_warp_spec_kernel<T, 1><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
  } else if (C <= 64) {
    rmsnorm_jet_warp_spec_kernel<T, 2><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
  } else if (C <= 128) {
    rmsnorm_jet_warp_spec_kernel<T, 4><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
  } else if (C <= 256) {
    rmsnorm_jet_warp_spec_kernel<T, 8><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
  } else if (C <= 512) {
    rmsnorm_jet_warp_spec_kernel<T, 16><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
  } else {
    rmsnorm_jet_warp_spec_kernel<T, 0><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
  }
}

// 1 warp (32 threads) per unordered pair (`0 <= i < j < ne`): 100% coalesced 32-element writes across 8 planes!
template <typename T, bool CoreRbf = false>
__global__ void build_upair_rbf_8p_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t n_upairs,
                                          const T* d_R,
                                          const T* d_spins,
                                          const T* d_metric,
                                          DeviceJetView<T> pair_rbf_8p_u,
                                          std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t up_tot = idx >> 5;
  if (up_tot >= B_c * n_upairs) return;
  const int m = static_cast<int>(idx & 31);
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up_local = up_tot % n_upairs;
  std::size_t i = 0, j = 0;
  unpack_upair_dev(up_offset + up_local, ne, i, j);

  const std::size_t col_off = up_local * kPairFeatDim + static_cast<std::size_t>(m);
  const int off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : static_cast<int>(kNumRbfPerSpin);
  const int k = m - off;
  if (k < 0 || k >= static_cast<int>(kNumRbfPerSpin)) {
    pair_rbf_8p_u.val_ptr(b)[col_off] = T(0);
    pair_rbf_8p_u.lap_ptr(b)[col_off] = T(0);
#pragma unroll
    for (std::size_t pl = 0; pl < 6; ++pl) pair_rbf_8p_u.grad_ptr(b, pl)[col_off] = T(0);
    return;
  }

  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T v[3] = {rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]};
  const T u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  T val = T(0), d1 = T(0), d2 = T(0);
  eval_rbf_single_dev<T, CoreRbf>(k, u, val, &d1, &d2);

  T Ji[3][3], Jj[3][3];
  get_pair_jac_T<T>(b, i, j, ne, d_metric, Ji, Jj);
  T du_i[3] = {T(0), T(0), T(0)}, du_j[3] = {T(0), T(0), T(0)};
  T du_lap = T(0), du_sq = T(0);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    T gi = T(0), gj = T(0);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      gi = nf_fma(v[a], Ji[c][a], gi);
      gj = nf_fma(v[a], Jj[c][a], gj);
      du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
    }
    du_i[c] = T(2) * gi;
    du_j[c] = T(2) * gj;
    du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
  }

  pair_rbf_8p_u.val_ptr(b)[col_off] = val;
  pair_rbf_8p_u.lap_ptr(b)[col_off] = nf_fma(d1, du_lap, d2 * du_sq);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    pair_rbf_8p_u.grad_ptr(b, static_cast<std::size_t>(c))[col_off] = du_i[c] * d1;
    pair_rbf_8p_u.grad_ptr(b, static_cast<std::size_t>(3 + c))[col_off] = du_j[c] * d1;
  }
}

// =============================================================================
// Permutation-Invariant Many-Body Neural Jastrow `J_mb(a) = sum_i w2^T tanh(a_i W1 + b1)`
// Strictly O(N d_a d_h) primal/VJP and O(3 N^2 d_a d_h) Forward-Laplacian Jet!
// =============================================================================

template <typename T, bool FromTanh>
__global__ void mb_jastrow_sum_primal_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t d_h,
                                             const T* __restrict__ h_mat,
                                             const T* __restrict__ b1,
                                             const T* __restrict__ w2,
                                             T* __restrict__ j_mb_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t total = ne * d_h;
  const T* h_b = h_mat + b * total;
  double acc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < total; idx += 128) {
    const std::size_t c = idx % d_h;
    const T tv = FromTanh ? h_b[idx] : nf_tanh(h_b[idx] + b1[c]);
    acc += static_cast<double>(w2[c]) * static_cast<double>(tv);
  }
  acc = warp_sum_nf<double>(acc);
  __shared__ double s_warp[4];
  if ((tid & 31) == 0) s_warp[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    j_mb_out[b] = static_cast<T>(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]);
  }
}

// Fused forward sum (into `d_log_abs_c`) + in-place `dh[b, i, c] = w2[c] * (1 - tv^2)` for valgrad!
template <typename T>
__global__ void mb_jastrow_fwd_bwd_valgrad_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t d_h,
                                                  T* __restrict__ h_inout,
                                                  const T* __restrict__ b1,
                                                  const T* __restrict__ w2,
                                                  T* __restrict__ log_abs_io) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t total = ne * d_h;
  T* h_b = h_inout + b * total;
  double acc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < total; idx += 128) {
    const std::size_t c = idx % d_h;
    const T tv = nf_tanh(h_b[idx] + b1[c]);
    const T w2c = w2[c];
    acc += static_cast<double>(w2c) * static_cast<double>(tv);
    h_b[idx] = w2c * (T(1) - tv * tv);
  }
  if (log_abs_io != nullptr) {
    acc = warp_sum_nf<double>(acc);
    __shared__ double s_warp[4];
    if ((tid & 31) == 0) s_warp[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
      log_abs_io[b] = static_cast<T>(static_cast<double>(log_abs_io[b]) +
                                     s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]);
    }
  }
}

template <typename T>
__global__ void fill_mb_dz_kernel(std::size_t B_c,
                                  std::size_t ne,
                                  const T* __restrict__ walker_weights,
                                  T* __restrict__ dz_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne) return;
  const std::size_t b = idx / ne;
  dz_out[idx] = walker_weights ? walker_weights[b] : T(1);
}

// Pass 1 of J_mb Jet: computes `wd`, `wd2`, `val_ic`, `lap_lin_ic` across `(b, i, c)`.
template <typename T, bool TokenMajor>
__global__ void mb_jastrow_jet_prep_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t D,
                                           std::size_t d_h,
                                           const T* __restrict__ h_data,
                                           const T* __restrict__ b1,
                                           const T* __restrict__ w2,
                                           T* __restrict__ wd_out,
                                           T* __restrict__ wd2_out,
                                           double* __restrict__ val_ic_out,
                                           double* __restrict__ lap_lin_ic_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ne * d_h;
  if (idx >= total) return;
  const std::size_t c = idx % d_h;
  std::size_t rem = idx / d_h;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t n_pl = D + 2;

  T hv, hl;
  if constexpr (TokenMajor) {
    const std::size_t base = (b * ne + i) * n_pl * d_h + c;
    hv = h_data[base];
    hl = h_data[base + (D + 1) * d_h];
  } else {
    const std::size_t flat = ne * d_h;
    const std::size_t base = b * n_pl * flat + i * d_h + c;
    hv = h_data[base];
    hl = h_data[base + (D + 1) * flat];
  }
  const T tv = nf_tanh(hv + b1[c]);
  const T dt = T(1) - tv * tv;
  const T d2t = T(-2) * tv * dt;
  const T w2c = w2[c];
  const T wdc = w2c * dt;
  wd_out[idx] = wdc;
  wd2_out[idx] = w2c * d2t;
  val_ic_out[idx] = static_cast<double>(w2c) * static_cast<double>(tv);
  lap_lin_ic_out[idx] = static_cast<double>(wdc) * static_cast<double>(hl);
}

// Pass 2 of J_mb Jet: 1 block (64 threads) per `(b, ec)` — 100% deterministic, zero atomics!
template <typename T, bool TokenMajor>
__global__ void mb_jastrow_jet_grad_lap_kernel(std::size_t b0,
                                               std::size_t b_sub,
                                               std::size_t ne,
                                               std::size_t D,
                                               std::size_t d_h,
                                               const T* __restrict__ h_data,
                                               const T* __restrict__ wd,
                                               const T* __restrict__ wd2,
                                               T* __restrict__ grad_out,
                                               double* __restrict__ lap_quad_ec_out) {
  const std::size_t ec = static_cast<std::size_t>(blockIdx.x);
  const std::size_t b_loc = static_cast<std::size_t>(blockIdx.y);
  if (ec >= D || b_loc >= b_sub) return;
  const std::size_t b = b0 + b_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t n_pl = D + 2;
  const std::size_t flat = ne * d_h;
  const T* wd_b = wd + b * flat;
  const T* wd2_b = wd2 + b * flat;

  double g_acc = 0.0;
  double q_acc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const T* hg_row = TokenMajor
                          ? (h_data + ((b * ne + i) * n_pl + (1 + ec)) * d_h)
                          : (h_data + (b * n_pl + (1 + ec)) * flat + i * d_h);
    const T* wd_i = wd_b + i * d_h;
    const T* wd2_i = wd2_b + i * d_h;
    for (std::size_t c = static_cast<std::size_t>(tid); c < d_h; c += 64) {
      const double g = static_cast<double>(hg_row[c]);
      g_acc += static_cast<double>(wd_i[c]) * g;
      q_acc += static_cast<double>(wd2_i[c]) * (g * g);
    }
  }
  g_acc = warp_sum_nf<double>(g_acc);
  q_acc = warp_sum_nf<double>(q_acc);
  __shared__ double s_g[2];
  __shared__ double s_q[2];
  if ((tid & 31) == 0) {
    s_g[tid >> 5] = g_acc;
    s_q[tid >> 5] = q_acc;
  }
  __syncthreads();
  if (tid == 0) {
    grad_out[b * D + ec] = static_cast<T>(s_g[0] + s_g[1]);
    lap_quad_ec_out[b * D + ec] = s_q[0] + s_q[1];
  }
}

// Pass 3 of J_mb Jet: reduces per-walker val & lap cleanly.
template <typename T>
__global__ void mb_jastrow_jet_finalize_kernel(std::size_t B_c,
                                               std::size_t ne_dh,
                                               std::size_t D,
                                               const double* __restrict__ val_ic,
                                               const double* __restrict__ lap_lin_ic,
                                               const double* __restrict__ lap_quad_ec,
                                               T* __restrict__ val_out,
                                               T* __restrict__ lap_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const int tid = static_cast<int>(threadIdx.x);
  const double* vb = val_ic + b * ne_dh;
  const double* lb = lap_lin_ic + b * ne_dh;
  const double* qb = lap_quad_ec + b * D;
  double v_acc = 0.0;
  double l_acc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne_dh; idx += 128) {
    v_acc += vb[idx];
    l_acc += lb[idx];
  }
  for (std::size_t ec = static_cast<std::size_t>(tid); ec < D; ec += 128) {
    l_acc += qb[ec];
  }
  v_acc = warp_sum_nf<double>(v_acc);
  l_acc = warp_sum_nf<double>(l_acc);
  __shared__ double s_v[4];
  __shared__ double s_l[4];
  if ((tid & 31) == 0) {
    s_v[tid >> 5] = v_acc;
    s_l[tid >> 5] = l_acc;
  }
  __syncthreads();
  if (tid == 0) {
    val_out[b] = static_cast<T>(s_v[0] + s_v[1] + s_v[2] + s_v[3]);
    lap_out[b] = static_cast<T>(s_l[0] + s_l[1] + s_l[2] + s_l[3]);
  }
}

template <typename T>
__global__ void add_mb_jastrow_jet_accum_kernel(std::size_t B_c,
                                                std::size_t D,
                                                const T* __restrict__ j_val,
                                                const T* __restrict__ j_grad,
                                                const T* __restrict__ j_lap,
                                                T* __restrict__ log_abs_io,
                                                T* __restrict__ grad_io,
                                                T* __restrict__ lap_io) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < B_c) {
    if (log_abs_io != nullptr) log_abs_io[idx] += j_val[idx];
    if (lap_io != nullptr) lap_io[idx] += j_lap[idx];
  }
  if (grad_io != nullptr && idx < B_c * D) {
    grad_io[idx] += j_grad[idx];
  }
}

template <typename T, bool TokenMajor>
void launch_mb_jastrow_jet(CudaContext& ctx,
                           DeviceArena& arena,
                           std::size_t B_c,
                           std::size_t ne,
                           std::size_t d_a,
                           std::size_t d_h,
                           const T* a_data,
                           const T* w1,
                           const T* b1,
                           const T* w2,
                           T* j_val_out,
                           T* j_grad_out,
                           T* j_lap_out) {
  DeviceArenaScope scope(arena);
  const std::size_t D = 3 * ne;
  const std::size_t rows = B_c * (D + 2) * ne;
  T* h_data = arena.alloc<T>(rows * d_h);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows, d_h, d_a, T(1),
                a_data, d_a, w1, d_h, T(0), h_data, d_h);

  const std::size_t ne_dh = ne * d_h;
  T* wd = arena.alloc<T>(B_c * ne_dh);
  T* wd2 = arena.alloc<T>(B_c * ne_dh);
  double* val_ic = arena.alloc<double>(B_c * ne_dh);
  double* lap_lin_ic = arena.alloc<double>(B_c * ne_dh);
  double* lap_quad_ec = arena.alloc<double>(B_c * D);

  mb_jastrow_jet_prep_kernel<T, TokenMajor>
      <<<static_cast<unsigned int>((B_c * ne_dh + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, D, d_h, h_data, b1, w2, wd, wd2, val_ic, lap_lin_ic);

  constexpr std::size_t kMaxGridY = 32768;
  for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
    const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
    const dim3 grid(static_cast<unsigned int>(D), static_cast<unsigned int>(b_sub));
    mb_jastrow_jet_grad_lap_kernel<T, TokenMajor><<<grid, 64, 0, ctx.stream()>>>(
        b0, b_sub, ne, D, d_h, h_data, wd, wd2, j_grad_out, lap_quad_ec);
  }
  mb_jastrow_jet_finalize_kernel<T><<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
      B_c, ne_dh, D, val_ic, lap_lin_ic, lap_quad_ec, j_val_out, j_lap_out);
}

template <typename T>
__global__ void sparse_dense_add_jet_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t C,
                                            ConstDeviceJetView<T> s_5p,
                                            DeviceJetView<T> d_full,
                                            T* saved_q = nullptr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const T qv = d_full.val_ptr(b)[i * C + c] + s_5p.val_ptr(b)[i * C + c];
  d_full.val_ptr(b)[i * C + c] = qv;
  if (saved_q) saved_q[idx] = qv;
  d_full.lap_ptr(b)[i * C + c] += s_5p.lap_ptr(b)[i * C + c];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const std::size_t ec = 3 * i + static_cast<std::size_t>(a);
    d_full.grad_ptr(b, ec)[i * C + c] +=
        s_5p.grad_ptr(b, static_cast<std::size_t>(a))[i * C + c];
  }
}

// Fused `a_full += tanh_jet(ha_full + sparse(hg_5p))`:
// Eliminates 2 full `(3*ne + 2)`-plane RMW passes (`cuda_tanh_jet` + `cuda_axpy_jet`) per dense layer!
template <typename T>
__global__ void fused_sparse_add_tanh_res_jet_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t C,
                                                     ConstDeviceJetView<T> hg_5p,
                                                     const T* bias_opt,
                                                     ConstDeviceJetView<T> ha_full,
                                                     DeviceJetView<T> a_full,
                                                     T* saved_tanh = nullptr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const std::size_t off = i * C + c;
  const std::size_t D = 3 * ne;
  const T zv = ha_full.val_ptr(b)[off] + hg_5p.val_ptr(b)[off] +
               (bias_opt != nullptr ? bias_opt[c] : T(0));
  const T tv = nf_tanh(zv);
  if (saved_tanh) saved_tanh[idx] = tv;
  const T dt = T(1) - tv * tv;
  const T d2t = T(-2) * tv * dt;

  a_full.val_ptr(b)[off] += tv;

  const T hg_g0 = hg_5p.grad_ptr(b, 0)[off];
  const T hg_g1 = hg_5p.grad_ptr(b, 1)[off];
  const T hg_g2 = hg_5p.grad_ptr(b, 2)[off];
  const std::size_t ec_i0 = 3 * i;

  T g_norm2 = T(0);
  for (std::size_t ec = 0; ec < D; ++ec) {
    T zg = ha_full.grad_ptr(b, ec)[off];
    if (ec == ec_i0) zg += hg_g0;
    else if (ec == ec_i0 + 1) zg += hg_g1;
    else if (ec == ec_i0 + 2) zg += hg_g2;
    g_norm2 = nf_fma(zg, zg, g_norm2);
    a_full.grad_ptr(b, ec)[off] = nf_fma(dt, zg, a_full.grad_ptr(b, ec)[off]);
  }

  const T zlap = ha_full.lap_ptr(b)[off] + hg_5p.lap_ptr(b)[off];
  a_full.lap_ptr(b)[off] += nf_fma(dt, zlap, d2t * g_norm2);
}

// 1-warp-per-(b, h, i) dynamic-smem Layer-0 Sparse Attention Jet reading unordered-pair `b_8p_u_all`:
template <typename T>
__global__ void sparse_qk_bias_attention_jet_upair_kernel(std::size_t B_c,
                                                          std::size_t ne,
                                                          std::size_t H,
                                                          std::size_t qk_dim,
                                                          std::size_t v_dim,
                                                          ConstDeviceJetView<T> q_5p,
                                                          ConstDeviceJetView<T> k_5p,
                                                          ConstDeviceJetView<T> v_5p,
                                                          ConstDeviceJetView<T> b_8p_u_all,
                                                          std::size_t bias_ld,
                                                          std::size_t bias_col0,
                                                          DeviceJetView<T> out,
                                                          std::size_t scratch_stride,
                                                          T* saved_probs = nullptr) {
  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(warp_in_blk);
  if (idx >= B_c * H * ne) return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;

  extern __shared__ unsigned char smem_raw[];
  T* scr = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(warp_in_blk) * scratch_stride;
  T* s_arr = scr;
  T* dqk = s_arr + ne;
  T* qdk = dqk + 3 * ne;
  T* dqk_c = qdk + 3 * ne;
  T* lz = dqk_c + 3 * ne;
  T* ls = lz + ne;
  T* o_row = ls + ne;

  const T* qix = q_5p.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_5p.lap_ptr(b) + i * d_qk + qh0;
  const T* qig[3] = {q_5p.grad_ptr(b, 0) + i * d_qk + qh0,
                     q_5p.grad_ptr(b, 1) + i * d_qk + qh0,
                     q_5p.grad_ptr(b, 2) + i * d_qk + qh0};

  T max_z = nf_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    T z = T(0);
    if (j != i && !b_8p_u_all.empty()) {
      const std::size_t a = (i < j) ? i : j;
      const std::size_t b_e = (i < j) ? j : i;
      const std::size_t up = upair_index_dev(a, b_e, ne);
      z = b_8p_u_all.val_ptr(b)[up * bias_ld + h_col];
    }
    for (std::size_t m = 0; m < qk_dim; ++m) z = nf_fma(qix[m], kjx[m], z);
    s_arr[j] = z;
    if (z > max_z) max_z = z;
  }
  max_z = warp_max_nf<T>(max_z);

  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = nf_exp(s_arr[j] - max_z);
    s_arr[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_nf<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    s_arr[j] *= inv_s;
    if (saved_probs) saved_probs[idx * ne + j] = s_arr[j];
  }
  __syncwarp();

  T* out_v = out.val_ptr(b) + i * d_v + vh0;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = nf_fma(s_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
    }
    o_row[d] = acc;
    out_v[d] = acc;
  }

  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    std::size_t b_col = 0;
    std::size_t pl_i = 0, pl_j = 3;
    if (j != i && !b_8p_u_all.empty()) {
      if (i < j) {
        b_col = upair_index_dev(i, j, ne) * bias_ld + h_col;
        pl_i = 0;
        pl_j = 3;
      } else {
        b_col = upair_index_dev(j, i, ne) * bias_ld + h_col;
        pl_i = 3;
        pl_j = 0;
      }
    }
    T lzj = (j != i && !b_8p_u_all.empty()) ? b_8p_u_all.lap_ptr(b)[b_col] : T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      lzj = nf_fma(qil[m], kjx[m], lzj);
      lzj = nf_fma(qix[m], kjl[m], lzj);
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      T d_q = (j != i && !b_8p_u_all.empty())
                  ? b_8p_u_all.grad_ptr(b, pl_i + static_cast<std::size_t>(c))[b_col]
                  : T(0);
      T d_k = (j != i && !b_8p_u_all.empty())
                  ? b_8p_u_all.grad_ptr(b, pl_j + static_cast<std::size_t>(c))[b_col]
                  : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        d_q = nf_fma(qig[c][m], kjx[m], d_q);
        d_k = nf_fma(qix[m], kjg[m], d_k);
        if (j == i) lzj = nf_fma(T(2) * qig[c][m], kjg[m], lzj);
      }
      dqk[c * ne + j] = d_q;
      qdk[c * ne + j] = d_k;
    }
    lz[j] = lzj;
  }
  __syncwarp();

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    T mean_dq = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      mean_dq = nf_fma(s_arr[j], dqk[c * ne + j], mean_dq);
    }
    mean_dq = warp_sum_nf<T>(mean_dq);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      dqk_c[c * ne + j] = dqk[c * ne + j] - mean_dq;
    }
  }
  __syncwarp();

  T sum_s2_qdk2 = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T q2 = qdk[j] * qdk[j] + qdk[ne + j] * qdk[ne + j] + qdk[2 * ne + j] * qdk[2 * ne + j];
    sum_s2_qdk2 = nf_fma(s_arr[j] * s_arr[j], q2, sum_s2_qdk2);
  }
  sum_s2_qdk2 = warp_sum_nf<T>(sum_s2_qdk2);

  const T s_ii = s_arr[i];
  T mean_in = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T q2 = qdk[j] * qdk[j] + qdk[ne + j] * qdk[ne + j] + qdk[2 * ne + j] * qdk[2 * ne + j];
    const T dqc2 =
        dqk_c[j] * dqk_c[j] + dqk_c[ne + j] * dqk_c[ne + j] + dqk_c[2 * ne + j] * dqk_c[2 * ne + j];
    T cross = T(0);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      cross = nf_fma(dqk_c[c * ne + j], -s_ii * qdk[c * ne + i], cross);
      if (j == i) cross = nf_fma(dqk_c[c * ne + i], qdk[c * ne + i], cross);
    }
    const T inn = lz[j] + (T(1) - T(2) * s_arr[j]) * q2 + sum_s2_qdk2 + dqc2 + T(2) * cross;
    ls[j] = inn;
    mean_in = nf_fma(s_arr[j], inn, mean_in);
  }
  mean_in = warp_sum_nf<T>(mean_in);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    ls[j] = s_arr[j] * (ls[j] - mean_in);
  }
  __syncwarp();

  const std::size_t D = 3 * ne;
  const std::size_t half = (v_dim <= 16) ? 2 : 1;
  const std::size_t sub_id = (half == 2) ? static_cast<std::size_t>(lane >> 4) : 0;
  const std::size_t sub_lane =
      (half == 2) ? static_cast<std::size_t>(lane & 15) : static_cast<std::size_t>(lane);
  const std::size_t sub_stride = (half == 2) ? 16 : 32;

  for (std::size_t ec = sub_id; ec < D; ec += half) {
    const std::size_t e = ec / 3;
    const std::size_t c = ec % 3;
    const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
    const T sie = s_arr[e];
    const T s_q = sie * qdk[c * ne + e];
    const T* veg = v_5p.grad_ptr(b, c) + e * d_v + vh0;
    T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
    for (std::size_t d = sub_lane; d < v_dim; d += sub_stride) {
      T acc = nf_fma(s_q, vex[d] - o_row[d], sie * veg[d]);
      if (e == i) {
        for (std::size_t j = 0; j < ne; ++j) {
          acc = nf_fma(s_arr[j] * dqk_c[c * ne + j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
        }
      }
      dst[d] = acc;
    }
  }

  T* l_dst = out.lap_ptr(b) + i * d_v + vh0;
  if (v_dim <= 16) {
    T acc = T(0);
    if (sub_lane < v_dim) {
      for (std::size_t j = sub_id; j < ne; j += 2) {
        const T sij = s_arr[j];
        acc = nf_fma(ls[j], v_5p.val_ptr(b)[j * d_v + vh0 + sub_lane], acc);
        acc = nf_fma(sij, v_5p.lap_ptr(b)[j * d_v + vh0 + sub_lane], acc);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          T cd = (T(1) - sij) * qdk[c * ne + j];
          if (j == i) cd += dqk_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd,
                       v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + sub_lane], acc);
        }
      }
    }
    acc += __shfl_xor_sync(kFullMask, acc, 16);
    if (sub_id == 0 && sub_lane < v_dim) l_dst[sub_lane] = acc;
  } else {
    for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
      T acc = T(0);
      for (std::size_t j = 0; j < ne; ++j) {
        const T sij = s_arr[j];
        acc = nf_fma(ls[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
        acc = nf_fma(sij, v_5p.lap_ptr(b)[j * d_v + vh0 + d], acc);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          T cd = (T(1) - sij) * qdk[c * ne + j];
          if (j == i) cd += dqk_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd,
                       v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + d], acc);
        }
      }
      l_dst[d] = acc;
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void nf_attention_mma884(double a, double b, double& c0, double& c1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
      "{%0, %1}, {%2}, {%3}, {%0, %1};"
      : "+d"(c0), "+d"(c1) : "d"(a), "d"(b));
}
#endif

// 1-warp-per-(b, h, i) dynamic-smem Factored Dense-Q Attention Jet reading unordered-pair `b_8p_u_all`:
template <typename T, bool DefaultHeadShape = false, bool Cooperative = false>
__global__ void factored_dense_q_bias_attention_jet_accum_upair_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t H,
    std::size_t runtime_qk_dim,
    std::size_t runtime_v_dim,
    ConstDeviceJetView<T> q_full,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    ConstDeviceJetView<T> b_8p_u_all,
    std::size_t bias_ld,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    std::size_t scratch_stride,
    T* saved_probs = nullptr) {
  const std::size_t qk_dim = DefaultHeadShape ? 8 : runtime_qk_dim;
  const std::size_t v_dim = DefaultHeadShape ? 16 : runtime_v_dim;
  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t idx =
      Cooperative ? blockIdx.x : static_cast<std::size_t>(blockIdx.x) * 4 + warp_in_blk;
  if (idx >= B_c * H * ne) return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t D = 3 * ne;
  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;

  extern __shared__ unsigned char smem_raw[];
  T* scr = reinterpret_cast<T*>(smem_raw) + (Cooperative ? 0 : static_cast<std::size_t>(warp_in_blk)) * scratch_stride;
  T* s_arr = scr;
  T* o_row = s_arr + ne;
  T* k_bar = o_row + v_dim;
  T* m_cov = k_bar + qk_dim;
  T* g_cov = m_cov + qk_dim * v_dim;
  T* b_j = g_cov + qk_dim * qk_dim;
  T* a_c = b_j + 3 * ne;
  T* u_bar = a_c + 3 * ne;
  T* c_coeff = u_bar + qk_dim;
  T* c_q_diag = c_coeff + qk_dim;
  T* ls_rem = c_q_diag + 3 * ne;

  const T* qix = q_full.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_full.lap_ptr(b) + i * d_qk + qh0;

  if (!Cooperative || warp_in_blk == 0) {
    T max_z = nf_neg_inf<T>();
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
      T z = T(0);
      if (j != i && !b_8p_u_all.empty()) {
        const std::size_t a = (i < j) ? i : j;
        const std::size_t b_e = (i < j) ? j : i;
        const std::size_t up = upair_index_dev(a, b_e, ne);
        z = b_8p_u_all.val_ptr(b)[up * bias_ld + h_col];
      }
      for (std::size_t m = 0; m < qk_dim; ++m) z = nf_fma(qix[m], kjx[m], z);
      s_arr[j] = z;
      if (z > max_z) max_z = z;
    }
    max_z = warp_max_nf<T>(max_z);

    T sum_e = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T e = nf_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_nf<T>(sum_e);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      s_arr[j] *= inv_s;
      if (saved_probs) saved_probs[idx * ne + j] = s_arr[j];
    }
    __syncwarp();

    T* out_v = out.val_ptr(b) + i * d_v + vh0;
    for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
      T acc = T(0);
      for (std::size_t j = 0; j < ne; ++j) {
        acc = nf_fma(s_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
      }
      o_row[d] = acc;
      out_v[d] += acc;
    }
    for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
      T acc = T(0);
      for (std::size_t j = 0; j < ne; ++j) {
        acc = nf_fma(s_arr[j], k_5p.val_ptr(b)[j * d_qk + qh0 + m], acc);
      }
      k_bar[m] = acc;
    }
    __syncwarp();

    if constexpr (DefaultHeadShape) {
      // The four covariance rows owned by this lane use the same value channel.
      const int d = lane & 15;
      const int first_m = lane >> 4;
      T sums[4]{};
      for (std::size_t j = 0; j < ne; ++j) {
        const T sj = s_arr[j];
        const T vj = v_5p.val_ptr(b)[j * d_v + vh0 + d];
        const T* kj = k_5p.val_ptr(b) + j * d_qk + qh0 + first_m;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const T sk = sj * kj[2 * t];
          sums[t] = nf_fma(sk, vj, sums[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int m = first_m + 2 * t;
        m_cov[m * 16 + d] = sums[t] - k_bar[m] * o_row[d];
      }
    } else {
      const std::size_t qkv = qk_dim * v_dim;
      for (std::size_t md = static_cast<std::size_t>(lane); md < qkv; md += 32) {
        const std::size_t m = md / v_dim;
        const std::size_t d = md % v_dim;
        T acc = T(0);
        for (std::size_t j = 0; j < ne; ++j) {
          const T sk = s_arr[j] * k_5p.val_ptr(b)[j * d_qk + qh0 + m];
          acc = nf_fma(sk, v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
        }
        m_cov[md] = acc - k_bar[m] * o_row[d];
      }
    }

#pragma unroll
    for (int c = 0; c < 3; ++c) {
      T mean_bi = T(0);
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
        const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
        T bj = T(0), bi = T(0);
        if (j != i && !b_8p_u_all.empty()) {
          if (i < j) {
            const std::size_t b_col = upair_index_dev(i, j, ne) * bias_ld + h_col;
            bi = b_8p_u_all.grad_ptr(b, static_cast<std::size_t>(c))[b_col];
            bj = b_8p_u_all.grad_ptr(b, 3 + static_cast<std::size_t>(c))[b_col];
          } else {
            const std::size_t b_col = upair_index_dev(j, i, ne) * bias_ld + h_col;
            bi = b_8p_u_all.grad_ptr(b, 3 + static_cast<std::size_t>(c))[b_col];
            bj = b_8p_u_all.grad_ptr(b, static_cast<std::size_t>(c))[b_col];
          }
        }
        for (std::size_t m = 0; m < qk_dim; ++m) bj = nf_fma(qix[m], kjg[m], bj);
        b_j[c * ne + j] = bj;
        a_c[c * ne + j] = bi;
        mean_bi = nf_fma(s_arr[j], bi, mean_bi);
      }
      mean_bi = warp_sum_nf<T>(mean_bi);
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) a_c[c * ne + j] -= mean_bi;
    }
    __syncwarp();
  }
  if constexpr (Cooperative) __syncthreads();

  const std::size_t half = (v_dim <= 16) ? 2 : 1;
  const std::size_t sub_id = (half == 2) ? static_cast<std::size_t>(lane >> 4) : 0;
  const std::size_t sub_lane =
      (half == 2) ? static_cast<std::size_t>(lane & 15) : static_cast<std::size_t>(lane);
  const std::size_t sub_stride = (half == 2) ? 16 : 32;

  // Each warp forms a partial 8-vector and a symmetric 8x8 covariance.
  __shared__ T moments[Cooperative ? 4 * (8 + 64) : 1];
  T* partial_u = Cooperative ? moments + warp_in_blk * 72 : u_bar;
  T* partial_g = Cooperative ? partial_u + 8 : g_cov;
  const std::size_t qk2 = qk_dim * qk_dim;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (Cooperative && std::is_same_v<T, double>) {
    // Each warp owns eight coordinates and all 16 output value channels.
    // dQ M_cov and dQ^T dQ use the Ampere FP64 8x8x4 matrix instruction.
    const int group = lane >> 2, quarter = lane & 3, col = 2 * quarter;
    const double w00 = m_cov[quarter * 16 + group];
    const double w01 = m_cov[quarter * 16 + 8 + group];
    const double w10 = m_cov[(4 + quarter) * 16 + group];
    const double w11 = m_cov[(4 + quarter) * 16 + 8 + group];
    double u0 = 0.0, u1 = 0.0, gram0 = 0.0, gram1 = 0.0;

    for (std::size_t tile = 8 * warp_in_blk; tile < D; tile += 32) {
      const std::size_t ec = tile + group;
      const bool valid = ec < D;
      const std::size_t e = valid ? ec / 3 : 0, c = valid ? ec % 3 : 0;
      const double* qg = valid ? q_full.grad_ptr(b, ec) + i * d_qk + qh0 : nullptr;
      const double qa0 = valid ? qg[quarter] : 0.0;
      const double qa1 = valid ? qg[4 + quarter] : 0.0;
      const double ss = valid ? s_arr[e] : 0.0;
      const double sb = ss * b_j[c * ne + e];
      u0 = fma(sb, qa0, u0);
      u1 = fma(sb, qa1, u1);

      const int source = 4 * quarter + (group & 3);
      const double lo0 = __shfl_sync(kFullMask, qa0, source);
      const double hi0 = __shfl_sync(kFullMask, qa1, source);
      const double lo1 = __shfl_sync(kFullMask, qa0, 16 + source);
      const double hi1 = __shfl_sync(kFullMask, qa1, 16 + source);
      const double g0 = group < 4 ? lo0 : hi0;
      const double g1 = group < 4 ? lo1 : hi1;
      nf_attention_mma884(g0, g0, gram0, gram1);
      nf_attention_mma884(g1, g1, gram0, gram1);

      double acc[4]{};
      double* dst = valid ? out.grad_ptr(b, ec) + i * d_v + vh0 : nullptr;
      if (valid) {
        const double* vv = v_5p.val_ptr(b) + e * d_v + vh0;
        const double* vg = v_5p.grad_ptr(b, c) + e * d_v + vh0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int d = col + ((t & 2) ? 8 : 0) + (t & 1);
          acc[t] = dst[d] + fma(sb, vv[d] - o_row[d], ss * vg[d]);
        }
      }
      nf_attention_mma884(qa0, w00, acc[0], acc[1]);
      nf_attention_mma884(qa1, w10, acc[0], acc[1]);
      nf_attention_mma884(qa0, w01, acc[2], acc[3]);
      nf_attention_mma884(qa1, w11, acc[2], acc[3]);
      if (valid) {
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            const double w = s_arr[j] * a_c[c * ne + j];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              const int d = col + ((t & 2) ? 8 : 0) + (t & 1);
              acc[t] = fma(w, v_5p.val_ptr(b)[j * d_v + vh0 + d], acc[t]);
            }
          }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          dst[col + ((t & 2) ? 8 : 0) + (t & 1)] = acc[t];
        }
      }
    }
    partial_g[group * 8 + col] = gram0;
    partial_g[group * 8 + col + 1] = gram1;
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
      u0 += __shfl_xor_sync(kFullMask, u0, off);
      u1 += __shfl_xor_sync(kFullMask, u1, off);
    }
    if (group == 0) {
      partial_u[quarter] = u0;
      partial_u[4 + quarter] = u1;
    }
  } else
#endif
  if (qk_dim <= 8 && v_dim <= 16) {
    T m_cov_r[8];
    const T o_row_r = (sub_lane < v_dim) ? o_row[sub_lane] : T(0);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      m_cov_r[m] = (static_cast<std::size_t>(m) < qk_dim && sub_lane < v_dim)
                       ? m_cov[static_cast<std::size_t>(m) * v_dim + sub_lane]
                       : T(0);
    }
    T u_loc = T(0);
    constexpr bool symmetric_covariance = DefaultHeadShape;
    T g_loc[symmetric_covariance ? 3 : 4]{};
    // On the 8-channel head, rows wrap around a ring. Distances 1, 2 and 3
    // cover 24 pairs, distance 4 covers four, and distance 0 is the diagonal.
    const int cov_row = lane & 7;
    const int cov_offset = (lane >> 3) & 1;
    const int cov_cols[3] = {(cov_row + cov_offset) & 7, (cov_row + cov_offset + 2) & 7,
                             cov_row ^ 4};

    // Single fused pass over ALL `ec = 0..D-1`: loads `q_full.grad` ONCE into registers via warp shuffle
    // and computes `out.grad`, `u_bar`, AND `g_cov` simultaneously!
    const std::size_t n_pairs_ec = (D + 1) / 2;
    for (std::size_t step = Cooperative ? warp_in_blk : 0; step < n_pairs_ec;
         step += Cooperative ? 4 : 1) {
      const std::size_t ec = step * 2 + sub_id;
      const bool active_ec = (ec < D);
      const std::size_t e = active_ec ? (ec / 3) : 0;
      const std::size_t c = active_ec ? (ec % 3) : 0;
      const T* qg_ptr = active_ec ? (q_full.grad_ptr(b, ec) + i * d_qk + qh0) : nullptr;
      const std::size_t qg_lane = symmetric_covariance ? static_cast<std::size_t>(cov_row) : sub_lane;
      const T my_qg = (active_ec && qg_lane < qk_dim) ? qg_ptr[qg_lane] : T(0);
      if constexpr (symmetric_covariance) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const T other = __shfl_sync(kFullMask, my_qg, cov_cols[k], 16);
          if (active_ec && (k < 2 || sub_lane < 4)) {
            g_loc[k] = nf_fma(my_qg, other, g_loc[k]);
          }
        }
      }
      T qg_r[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        qg_r[m] = __shfl_sync(kFullMask, my_qg, static_cast<int>((sub_id << 4) | static_cast<std::size_t>(m)));
      }
      if (active_ec) {
        const T sie = s_arr[e];
        const T s_sm = sie * b_j[c * ne + e];
        if (sub_lane < v_dim) {
          const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
          const T* veg = v_5p.grad_ptr(b, c) + e * d_v + vh0;
          T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
          T acc = dst[sub_lane] + nf_fma(s_sm, vex[sub_lane] - o_row_r, sie * veg[sub_lane]);
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (static_cast<std::size_t>(m) < qk_dim) acc = nf_fma(qg_r[m], m_cov_r[m], acc);
          }
          if (e == i) {
            for (std::size_t j = 0; j < ne; ++j) {
              acc = nf_fma(s_arr[j] * a_c[c * ne + j], v_5p.val_ptr(b)[j * d_v + vh0 + sub_lane], acc);
            }
          }
          dst[sub_lane] = acc;
        }
        if (sub_lane < qk_dim) {
          u_loc = nf_fma(s_sm, my_qg, u_loc);
        }
        if constexpr (!symmetric_covariance) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const std::size_t mn = sub_lane + static_cast<std::size_t>(k) * 16;
            if (mn < qk2) {
              const std::size_t gm = mn / qk_dim;
              const std::size_t gn = mn % qk_dim;
              g_loc[k] = nf_fma(qg_r[gm], qg_r[gn], g_loc[k]);
            }
          }
        }
      }
    }
    u_loc += __shfl_xor_sync(kFullMask, u_loc, 16);
    if (sub_id == 0 && sub_lane < qk_dim) {
      partial_u[sub_lane] = u_loc;
    }
    if constexpr (symmetric_covariance) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const T sum = g_loc[k] + __shfl_xor_sync(kFullMask, g_loc[k], 16);
        if (sub_id == 0 && (k < 2 || sub_lane < 4)) {
          const int col = cov_cols[k];
          partial_g[8 * cov_row + col] = sum;
          if (col != cov_row) partial_g[8 * col + cov_row] = sum;
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const T g_sum = g_loc[k] + __shfl_xor_sync(kFullMask, g_loc[k], 16);
        const std::size_t mn = sub_lane + static_cast<std::size_t>(k) * 16;
        if (sub_id == 0 && mn < qk2) {
          g_cov[mn] = g_sum;
        }
      }
    }
  } else {
    for (std::size_t ec = sub_id; ec < D; ec += half) {
      const std::size_t e = ec / 3;
      const std::size_t c = ec % 3;
      const T sie = s_arr[e];
      const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
      const T* qg = q_full.grad_ptr(b, ec) + i * d_qk + qh0;
      const T* veg = v_5p.grad_ptr(b, c) + e * d_v + vh0;
      const T s_sm = sie * b_j[c * ne + e];
      T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
      for (std::size_t d = sub_lane; d < v_dim; d += sub_stride) {
        T acc = dst[d] + nf_fma(s_sm, vex[d] - o_row[d], sie * veg[d]);
        for (std::size_t m = 0; m < qk_dim; ++m) acc = nf_fma(qg[m], m_cov[m * v_dim + d], acc);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            acc = nf_fma(s_arr[j] * a_c[c * ne + j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
      }
    }
    for (std::size_t mn = static_cast<std::size_t>(lane); mn < qk2; mn += 32) {
      const std::size_t m = mn / qk_dim;
      const std::size_t n = mn % qk_dim;
      T acc = T(0);
      for (std::size_t ec = 0; ec < D; ++ec) {
        const T* qg = q_full.grad_ptr(b, ec) + i * d_qk + qh0;
        acc = nf_fma(qg[m], qg[n], acc);
      }
      g_cov[mn] = acc;
    }
    for (std::size_t m = 0; m < qk_dim; ++m) {
      T acc = T(0);
      for (std::size_t ec = static_cast<std::size_t>(lane); ec < D; ec += 32) {
        const std::size_t e = ec / 3;
        const std::size_t c = ec % 3;
        const T s_sm = s_arr[e] * b_j[c * ne + e];
        acc = nf_fma(s_sm, q_full.grad_ptr(b, ec)[i * d_qk + qh0 + m], acc);
      }
      acc = warp_sum_nf<T>(acc);
      if (lane == 0) u_bar[m] = acc;
    }
  }
  __syncwarp();

  if constexpr (Cooperative) {
    __syncthreads();
    const unsigned j = threadIdx.x;
    if (j < 72) {
      const T total = (moments[j] + moments[72 + j]) + (moments[144 + j] + moments[216 + j]);
      if (j < 8) u_bar[j] = total;
      else g_cov[j - 8] = total;
    }
    __syncthreads();
    if (warp_in_blk != 0) return;
  }

  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T gk = T(0);
    for (std::size_t n = 0; n < qk_dim; ++n) gk = nf_fma(g_cov[m * qk_dim + n], k_bar[n], gk);
    c_coeff[m] = qil[m] - T(2) * gk - T(2) * u_bar[m];
  }

  T qgi_kbar[3] = {T(0), T(0), T(0)};
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const T* qgi = q_full.grad_ptr(b, i * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
    for (std::size_t m = 0; m < qk_dim; ++m) qgi_kbar[c] = nf_fma(qgi[m], k_bar[m], qgi_kbar[c]);
  }
  __syncwarp();

  const T s_ii = s_arr[i];
  T mean_ir = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    T q_kl = T(0), g_k2 = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      q_kl = nf_fma(qix[m], kjl[m], q_kl);
      T gk = T(0);
      for (std::size_t n = 0; n < qk_dim; ++n) gk = nf_fma(g_cov[m * qk_dim + n], kjx[n], gk);
      g_k2 = nf_fma(kjx[m], gk, g_k2);
    }
    T qg_kj = T(0), bj_sq = T(0), bj_cqd = T(0), ac_sq = T(0), ac_cqi = T(0), ac_bii = T(0);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const T* qgj = q_full.grad_ptr(b, j * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
      const T* qgi = q_full.grad_ptr(b, i * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      T cqd = T(0), cqi = -qgi_kbar[c];
      for (std::size_t m = 0; m < qk_dim; ++m) {
        const T qgjm = qgj[m];
        const T kjxm = kjx[m];
        qg_kj = nf_fma(qgjm, kjg[m], qg_kj);
        cqd = nf_fma(qgjm, kjxm - k_bar[m], cqd);
        cqi = nf_fma(qgi[m], kjxm, cqi);
      }
      c_q_diag[c * ne + j] = cqd;
      const T bj = b_j[c * ne + j];
      const T ac = a_c[c * ne + j];
      const T bii = b_j[c * ne + i];
      bj_sq = nf_fma(bj, bj, bj_sq);
      bj_cqd = nf_fma(bj, cqd, bj_cqd);
      ac_sq = nf_fma(ac, ac, ac_sq);
      ac_cqi = nf_fma(ac, cqi, ac_cqi);
      ac_bii = nf_fma(ac, -s_ii * bii, ac_bii);
      if (j == i) ac_bii = nf_fma(ac, bii, ac_bii);
    }
    T b_lap = T(0);
    if (j != i && !b_8p_u_all.empty()) {
      const std::size_t a = (i < j) ? i : j;
      const std::size_t b_e = (i < j) ? j : i;
      b_lap = b_8p_u_all.lap_ptr(b)[upair_index_dev(a, b_e, ne) * bias_ld + h_col];
    }
    const T ir = q_kl + T(2) * qg_kj + g_k2 + T(2) * bj_cqd + (T(1) - T(2) * s_arr[j]) * bj_sq +
                 b_lap + ac_sq + T(2) * ac_cqi + T(2) * ac_bii;
    ls_rem[j] = ir;
    mean_ir = nf_fma(s_arr[j], ir, mean_ir);
  }
  mean_ir = warp_sum_nf<T>(mean_ir);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    ls_rem[j] = s_arr[j] * (ls_rem[j] - mean_ir);
  }
  __syncwarp();

  T* l_dst = out.lap_ptr(b) + i * d_v + vh0;
  if (v_dim <= 16) {
    T acc = T(0);
    if (sub_lane < v_dim) {
      for (std::size_t j = sub_id; j < ne; j += 2) {
        const T sij = s_arr[j];
        acc = nf_fma(ls_rem[j], v_5p.val_ptr(b)[j * d_v + vh0 + sub_lane], acc);
        acc = nf_fma(sij, v_5p.lap_ptr(b)[j * d_v + vh0 + sub_lane], acc);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          T cd = c_q_diag[c * ne + j] + (T(1) - sij) * b_j[c * ne + j];
          if (j == i) cd += a_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd,
                       v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + sub_lane], acc);
        }
      }
    }
    acc += __shfl_xor_sync(kFullMask, acc, 16);
    if (sub_id == 0 && sub_lane < v_dim) {
      T tot = l_dst[sub_lane] + acc;
      for (std::size_t m = 0; m < qk_dim; ++m) {
        tot = nf_fma(c_coeff[m], m_cov[m * v_dim + sub_lane], tot);
      }
      l_dst[sub_lane] = tot;
    }
  } else {
    for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
      T acc = l_dst[d];
      for (std::size_t m = 0; m < qk_dim; ++m) acc = nf_fma(c_coeff[m], m_cov[m * v_dim + d], acc);
      for (std::size_t j = 0; j < ne; ++j) {
        const T sij = s_arr[j];
        acc = nf_fma(ls_rem[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
        acc = nf_fma(sij, v_5p.lap_ptr(b)[j * d_v + vh0 + d], acc);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          T cd = c_q_diag[c * ne + j] + (T(1) - sij) * b_j[c * ne + j];
          if (j == i) cd += a_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd,
                       v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + d], acc);
        }
      }
      l_dst[d] = acc;
    }
  }
}
// Specialize the common head shape so the inner products use constant indexing and loop bounds.
template <typename T>
bool use_cooperative_dense_jet(std::size_t ne, std::size_t qk, std::size_t v) {
  return std::is_same_v<T, double> && ne > 108 && qk == 8 && v == 16;
}

template <typename T>
auto dense_jet_attention_kernel(std::size_t ne, std::size_t qk_dim, std::size_t v_dim) {
  if (use_cooperative_dense_jet<T>(ne, qk_dim, v_dim)) {
    return factored_dense_q_bias_attention_jet_accum_upair_kernel<T, true, true>;
  }
  if (qk_dim == 8 && v_dim == 16) return factored_dense_q_bias_attention_jet_accum_upair_kernel<T, true>;
  return factored_dense_q_bias_attention_jet_accum_upair_kernel<T>;
}


template <typename T>
__global__ void slice_jet_tokens_kernel(std::size_t B_c,
                                        std::size_t n_planes,
                                        std::size_t ne,
                                        std::size_t s0,
                                        std::size_t ns,
                                        std::size_t C,
                                        const T* src_jet,
                                        T* dst_jet) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_planes * ns * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  rem /= ns;
  const std::size_t pl = rem % n_planes;
  const std::size_t b = rem / n_planes;
  dst_jet[idx] = src_jet[((b * n_planes + pl) * ne + (s0 + il)) * C + c];
}

// Fused native-T (`expf` / `exp`) isotropic envelope + low-rank orbital jet scatter:
// Replaces 4 kernels (`env_isotropic_5p_jet` + `fuse_env_5p_self` + `fuse_env_5p_other_grads` + `scatter_plr_jet`)!
template <typename T>
__global__ void fuse_iso_env_lr_scatter_jet_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t na,
                                                   std::size_t ns,
                                                   std::size_t s0,
                                                   std::size_t k_tot,
                                                   std::size_t rank,
                                                   bool is_null_env,
                                                   const T* env_pi,
                                                   const T* env_sigma,
                                                   ConstDeviceJetView<T> rae_loc_5p_all,
                                                   DeviceJetView<T> p_ch,
                                                   T* plr_val,
                                                   T* plr_grad,
                                                   T* plr_lap,
                                                   std::size_t col_offset = 0,
                                                   std::size_t full_cols = 0,
                                                   T* saved_olr = nullptr) {
  const std::size_t mr = k_tot * rank;
  const std::size_t env_ld = (full_cols > 0) ? full_cols : mr;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * mr) return;

  const std::size_t col = idx % mr;
  std::size_t rem = idx / mr;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / rank;
  const std::size_t r = col % rank;
  const std::size_t ig = s0 + il;
  const std::size_t D = 3 * ne;

  T ev = T(1), eg0 = T(0), eg1 = T(0), eg2 = T(0), el = T(0);
  if (!is_null_env) {
    ev = T(0);
    const std::size_t be = b * ne + ig;
    const T* rv = rae_loc_5p_all.val_ptr(be);
    const T* rg0 = rae_loc_5p_all.grad_ptr(be, 0);
    const T* rg1 = rae_loc_5p_all.grad_ptr(be, 1);
    const T* rg2 = rae_loc_5p_all.grad_ptr(be, 2);
    const T* rl = rae_loc_5p_all.lap_ptr(be);
    for (std::size_t I = 0; I < na; ++I) {
      const T ri = rv[I];
      const T g0 = rg0[I], g1 = rg1[I], g2 = rg2[I], lr = rl[I];
      const std::size_t e_idx = I * env_ld + col_offset + col;
      const T s = env_sigma[e_idx];
      const T e = env_pi[e_idx] * nf_exp(-s * ri);
      const T df = -s * e;
      const T d2f = s * s * e;
      ev += e;
      eg0 = nf_fma(df, g0, eg0);
      eg1 = nf_fma(df, g1, eg1);
      eg2 = nf_fma(df, g2, eg2);
      el = nf_fma(df, lr, nf_fma(d2f, g0 * g0 + g1 * g1 + g2 * g2, el));
    }
  }

  const std::size_t src_off = il * mr + col;
  const std::size_t d_self = 3 * ig;
  const T px = p_ch.val_ptr(b)[src_off];
  if (saved_olr) saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;
  const T plp = p_ch.lap_ptr(b)[src_off];
  const T pg0 = p_ch.grad_ptr(b, d_self + 0)[src_off];
  const T pg1 = p_ch.grad_ptr(b, d_self + 1)[src_off];
  const T pg2 = p_ch.grad_ptr(b, d_self + 2)[src_off];

  const std::size_t dst_vr = ((b * k_tot + k) * ne + ig) * rank + r;
  plr_val[dst_vr] = px * ev;
  plr_lap[dst_vr] = plp * ev + px * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);

  for (std::size_t ec = 0; ec < D; ++ec) {
    T g_out = p_ch.grad_ptr(b, ec)[src_off] * ev;
    if (ec == d_self) g_out = nf_fma(px, eg0, g_out);
    else if (ec == d_self + 1) g_out = nf_fma(px, eg1, g_out);
    else if (ec == d_self + 2) g_out = nf_fma(px, eg2, g_out);
    if (plr_grad)
      plr_grad[(((b * D + ec) * k_tot + k) * ne + ig) * rank + r] = g_out;
    else
      p_ch.grad_ptr(b, ec)[src_off] = g_out;
  }
}

// Token-major (`[B_c, ns, D+2, k_tot*rank]`) isotropic envelope + low-rank orbital jet scatter:
template <typename T>
__global__ void fuse_iso_env_lr_scatter_tm_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t na,
                                                  std::size_t ns,
                                                  std::size_t s0,
                                                  std::size_t k_tot,
                                                  std::size_t rank,
                                                  bool is_null_env,
                                                  const T* __restrict__ env_pi,
                                                  const T* __restrict__ env_sigma,
                                                  ConstDeviceJetView<T> rae_loc_5p_all,
                                                  const T* __restrict__ p_ch_tm,
                                                  T* __restrict__ plr_val,
                                                  T* __restrict__ plr_grad,
                                                  T* __restrict__ plr_lap,
                                                  std::size_t col_offset = 0,
                                                  std::size_t full_cols = 0,
                                                  T* __restrict__ saved_olr = nullptr) {
  const std::size_t mr = k_tot * rank;
  const std::size_t env_ld = (full_cols > 0) ? full_cols : mr;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * mr) return;

  const std::size_t col = idx % mr;
  std::size_t rem = idx / mr;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / rank;
  const std::size_t r = col % rank;
  const std::size_t ig = s0 + il;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;

  T ev = T(1), eg0 = T(0), eg1 = T(0), eg2 = T(0), el = T(0);
  if (!is_null_env) {
    ev = T(0);
    const std::size_t be = b * ne + ig;
    const T* rv = rae_loc_5p_all.val_ptr(be);
    const T* rg0 = rae_loc_5p_all.grad_ptr(be, 0);
    const T* rg1 = rae_loc_5p_all.grad_ptr(be, 1);
    const T* rg2 = rae_loc_5p_all.grad_ptr(be, 2);
    const T* rl = rae_loc_5p_all.lap_ptr(be);
    for (std::size_t I = 0; I < na; ++I) {
      const T ri = rv[I];
      const T g0 = rg0[I], g1 = rg1[I], g2 = rg2[I], lr = rl[I];
      const std::size_t e_idx = I * env_ld + col_offset + col;
      const T s = env_sigma[e_idx];
      const T e = env_pi[e_idx] * nf_exp(-s * ri);
      const T df = -s * e;
      const T d2f = s * s * e;
      ev += e;
      eg0 = nf_fma(df, g0, eg0);
      eg1 = nf_fma(df, g1, eg1);
      eg2 = nf_fma(df, g2, eg2);
      el = nf_fma(df, lr, nf_fma(d2f, g0 * g0 + g1 * g1 + g2 * g2, el));
    }
  }

  const T* p_base = p_ch_tm + (b * ns + il) * n_pl * mr + col;
  const std::size_t d_self = 3 * ig;
  const T px = p_base[0];
  if (saved_olr) saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;
  const T plp = p_base[(D + 1) * mr];
  const T pg0 = p_base[(1 + d_self + 0) * mr];
  const T pg1 = p_base[(1 + d_self + 1) * mr];
  const T pg2 = p_base[(1 + d_self + 2) * mr];

  const std::size_t dst_vr = ((b * k_tot + k) * ne + ig) * rank + r;
  plr_val[dst_vr] = px * ev;
  plr_lap[dst_vr] = plp * ev + px * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);

  for (std::size_t ec = 0; ec < D; ++ec) {
    T g_out = p_base[(1 + ec) * mr] * ev;
    if (ec == d_self) g_out = nf_fma(px, eg0, g_out);
    else if (ec == d_self + 1) g_out = nf_fma(px, eg1, g_out);
    else if (ec == d_self + 2) g_out = nf_fma(px, eg2, g_out);
    plr_grad[(((b * D + ec) * k_tot + k) * ne + ig) * rank + r] = g_out;
  }
}

// 5-plane isotropic/null envelope evaluation directly from `p_raw_tm[B_c, ne, D+2, k_tot*rank]`
// (or when `SpinEc == true`, from spin-separated `p_ch[B_c, D+2, ns, k_tot*rank]`):
// Writes ONLY `plr_val`, `plr_lap`, `env_lr_val`, and diagonal `env_lr_self_g` (ZERO `plr_grad` scatter!).
template <typename T, bool SpinEc = false>
__global__ void eval_iso_env_lr_5p_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t na,
                                          std::size_t ns,
                                          std::size_t s0,
                                          std::size_t k_tot,
                                          std::size_t rank,
                                          bool is_null_env,
                                          const T* __restrict__ env_pi,
                                          const T* __restrict__ env_sigma,
                                          ConstDeviceJetView<T> rae_loc_5p_all,
                                          const T* __restrict__ p_raw_tm,
                                          T* __restrict__ plr_val,
                                          T* __restrict__ plr_lap,
                                          T* __restrict__ env_lr_val,
                                          T* __restrict__ env_lr_self_g,
                                          std::size_t col_offset = 0,
                                          std::size_t full_cols = 0,
                                          T* __restrict__ saved_olr = nullptr) {
  const std::size_t mr = k_tot * rank;
  const std::size_t env_ld = (full_cols > 0) ? full_cols : mr;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * mr) return;

  const std::size_t col = idx % mr;
  std::size_t rem = idx / mr;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / rank;
  const std::size_t r = col % rank;
  const std::size_t ig = s0 + il;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;

  T ev = T(1), eg0 = T(0), eg1 = T(0), eg2 = T(0), el = T(0);
  if (!is_null_env) {
    ev = T(0);
    const std::size_t be = b * ne + ig;
    const T* rv = rae_loc_5p_all.val_ptr(be);
    const T* rg0 = rae_loc_5p_all.grad_ptr(be, 0);
    const T* rg1 = rae_loc_5p_all.grad_ptr(be, 1);
    const T* rg2 = rae_loc_5p_all.grad_ptr(be, 2);
    const T* rl = rae_loc_5p_all.lap_ptr(be);
    for (std::size_t I = 0; I < na; ++I) {
      const T ri = nf_ldg(rv + I);
      const T g0 = nf_ldg(rg0 + I), g1 = nf_ldg(rg1 + I), g2 = nf_ldg(rg2 + I), lr = nf_ldg(rl + I);
      const std::size_t e_idx = I * env_ld + col_offset + col;
      const T s = nf_ldg(env_sigma + e_idx);
      const T e = nf_ldg(env_pi + e_idx) * nf_exp(-s * ri);
      const T df = -s * e;
      const T d2f = s * s * e;
      ev += e;
      eg0 = nf_fma(df, g0, eg0);
      eg1 = nf_fma(df, g1, eg1);
      eg2 = nf_fma(df, g2, eg2);
      el = nf_fma(df, lr, nf_fma(d2f, g0 * g0 + g1 * g1 + g2 * g2, el));
    }
  }

  const std::size_t d_self = 3 * ig;
  T px, plp, pg0, pg1, pg2;
  if constexpr (SpinEc) {
    const std::size_t pl_stride = ns * mr;
    const T* p_base = p_raw_tm + (b * n_pl * ns + il) * mr + col;
    px = nf_ldg(p_base);
    plp = nf_ldg(p_base + (D + 1) * pl_stride);
    pg0 = nf_ldg(p_base + (1 + d_self + 0) * pl_stride);
    pg1 = nf_ldg(p_base + (1 + d_self + 1) * pl_stride);
    pg2 = nf_ldg(p_base + (1 + d_self + 2) * pl_stride);
  } else {
    const T* p_base = p_raw_tm + (b * ne + ig) * n_pl * mr + col;
    px = nf_ldg(p_base);
    plp = nf_ldg(p_base + (D + 1) * mr);
    pg0 = nf_ldg(p_base + (1 + d_self + 0) * mr);
    pg1 = nf_ldg(p_base + (1 + d_self + 1) * mr);
    pg2 = nf_ldg(p_base + (1 + d_self + 2) * mr);
  }
  if (saved_olr) saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;

  const std::size_t bk = b * k_tot + k;
  const std::size_t dst_vr = (bk * ne + ig) * rank + r;
  plr_val[dst_vr] = px * ev;
  plr_lap[dst_vr] = plp * ev + px * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);
  env_lr_val[dst_vr] = ev;

  const std::size_t sg_base = (bk * D + d_self) * rank + r;
  env_lr_self_g[sg_base + 0 * rank] = px * eg0;
  env_lr_self_g[sg_base + 1 * rank] = px * eg1;
  env_lr_self_g[sg_base + 2 * rank] = px * eg2;
}

// Gather ONLY the 5 envelope planes (`val`, `self_grad[0..2]`, `lap`) from `a_spin_ec_ch[B_c, D+2, ns, d_a]`
// into contiguous `a_5p_out[B_c, ns, 5, d_a]` for 36x smaller `orbital_lr` 5-plane GEMM!
template <typename T>
__global__ void gather_a_spin_ec_5p_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t ns,
                                           std::size_t s0,
                                           std::size_t d_a,
                                           const T* __restrict__ a_ch,
                                           T* __restrict__ a_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ns * 5 * d_a;
  if (idx >= total) return;
  const std::size_t c = idx % d_a;
  std::size_t rem = idx / d_a;
  const std::size_t q = rem % 5;
  rem /= 5;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t ig = s0 + il;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t pl = (q == 0) ? 0 : ((q == 4) ? (D + 1) : (1 + 3 * ig + (q - 1)));
  a_5p_out[idx] = a_ch[((b * n_pl + pl) * ns + il) * d_a + c];
}

// 5-plane isotropic/null envelope evaluation directly from contiguous `p_5p[B_c, ns, 5, k_tot*rank]`:
template <typename T>
__global__ void eval_iso_env_lr_5p_packed_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t na,
                                                 std::size_t ns,
                                                 std::size_t s0,
                                                 std::size_t k_tot,
                                                 std::size_t rank,
                                                 bool is_null_env,
                                                 const T* __restrict__ env_pi,
                                                 const T* __restrict__ env_sigma,
                                                 ConstDeviceJetView<T> rae_loc_5p_all,
                                                 const T* __restrict__ p_5p,
                                                 T* __restrict__ plr_val,
                                                 T* __restrict__ plr_lap,
                                                 T* __restrict__ env_lr_val,
                                                 T* __restrict__ env_lr_self_g,
                                                 std::size_t col_offset = 0,
                                                 std::size_t full_cols = 0,
                                                 T* __restrict__ saved_olr = nullptr) {
  const std::size_t mr = k_tot * rank;
  const std::size_t env_ld = (full_cols > 0) ? full_cols : mr;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * mr) return;

  const std::size_t col = idx % mr;
  std::size_t rem = idx / mr;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / rank;
  const std::size_t r = col % rank;
  const std::size_t ig = s0 + il;
  const std::size_t D = 3 * ne;

  T ev = T(1), eg0 = T(0), eg1 = T(0), eg2 = T(0), el = T(0);
  if (!is_null_env) {
    ev = T(0);
    const std::size_t be = b * ne + ig;
    const T* rv = rae_loc_5p_all.val_ptr(be);
    const T* rg0 = rae_loc_5p_all.grad_ptr(be, 0);
    const T* rg1 = rae_loc_5p_all.grad_ptr(be, 1);
    const T* rg2 = rae_loc_5p_all.grad_ptr(be, 2);
    const T* rl = rae_loc_5p_all.lap_ptr(be);
    for (std::size_t I = 0; I < na; ++I) {
      const T ri = nf_ldg(rv + I);
      const T g0 = nf_ldg(rg0 + I), g1 = nf_ldg(rg1 + I), g2 = nf_ldg(rg2 + I), lr = nf_ldg(rl + I);
      const std::size_t e_idx = I * env_ld + col_offset + col;
      const T s = nf_ldg(env_sigma + e_idx);
      const T e = nf_ldg(env_pi + e_idx) * nf_exp(-s * ri);
      const T df = -s * e;
      const T d2f = s * s * e;
      ev += e;
      eg0 = nf_fma(df, g0, eg0);
      eg1 = nf_fma(df, g1, eg1);
      eg2 = nf_fma(df, g2, eg2);
      el = nf_fma(df, lr, nf_fma(d2f, g0 * g0 + g1 * g1 + g2 * g2, el));
    }
  }

  const T* p_base = p_5p + (b * ns + il) * (5 * mr) + col;
  const T px = nf_ldg(p_base + 0 * mr);
  if (saved_olr) saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;
  const T pg0 = nf_ldg(p_base + 1 * mr);
  const T pg1 = nf_ldg(p_base + 2 * mr);
  const T pg2 = nf_ldg(p_base + 3 * mr);
  const T plp = nf_ldg(p_base + 4 * mr);

  const std::size_t bk = b * k_tot + k;
  const std::size_t dst_vr = (bk * ne + ig) * rank + r;
  plr_val[dst_vr] = px * ev;
  plr_lap[dst_vr] = plp * ev + px * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);
  env_lr_val[dst_vr] = ev;

  const std::size_t d_self = 3 * ig;
  const std::size_t sg_base = (bk * D + d_self) * rank + r;
  env_lr_self_g[sg_base + 0 * rank] = px * eg0;
  env_lr_self_g[sg_base + 1 * rank] = px * eg1;
  env_lr_self_g[sg_base + 2 * rank] = px * eg2;
}

// Fallback coalesced transpose `a_tm[B_c, ne, n_pl, d_a] -> a_spin_ec[ch][B_c, n_pl, ns_ch, d_a]`
// (used only when `n_dense == 0` or `d_a != 64`; otherwise fused into last dense layer at 0 cost!):
template <typename T>
__global__ void transpose_a_tm_to_spin_ec_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t n_pl,
                                                 std::size_t d_a,
                                                 std::size_t ns0,
                                                 const T* __restrict__ a_tm,
                                                 T* __restrict__ a_spin_ec) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ne * n_pl * d_a;
  if (idx >= total) return;
  const std::size_t c = idx % d_a;
  std::size_t rem = idx / d_a;
  const std::size_t pl = rem % n_pl;
  rem /= n_pl;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const bool is_ch1 = (i >= ns0);
  const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
  const std::size_t il = is_ch1 ? (i - ns0) : i;
  const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * d_a) : 0;
  a_spin_ec[ch_off + ((b * n_pl + pl) * ns_ch + il) * d_a + c] = a_tm[idx];
}

template <typename T>
__global__ __launch_bounds__(64) void transpose_a_tm_to_spin_ec_vec_kernel(
    std::size_t tok_off,
    std::size_t tok_sub,
    std::size_t B_c,
    std::size_t ne,
    std::size_t n_pl,
    std::size_t d_a,
    std::size_t ns0,
    const T* __restrict__ a_tm,
    T* __restrict__ a_spin_ec) {
  using Vec = std::conditional_t<std::is_same_v<T, float>, float4, double2>;
  constexpr std::size_t kVec = sizeof(Vec) / sizeof(T);
  const std::size_t pl = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tok_loc = static_cast<std::size_t>(blockIdx.y);
  if (pl >= n_pl || tok_loc >= tok_sub) return;
  const std::size_t tok = tok_off + tok_loc;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const bool is_ch1 = (i >= ns0);
  const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
  const std::size_t il = is_ch1 ? (i - ns0) : i;
  const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * d_a) : 0;
  const std::size_t vec_da = d_a / kVec;
  const Vec* src = reinterpret_cast<const Vec*>(a_tm + (tok * n_pl + pl) * d_a);
  Vec* dst = reinterpret_cast<Vec*>(a_spin_ec + ch_off + ((b * n_pl + pl) * ns_ch + il) * d_a);
  for (std::size_t vc = static_cast<std::size_t>(threadIdx.x); vc < vec_da; vc += 64) {
    dst[vc] = src[vc];
  }
}

// Pack `g_5p[B_c * 5, ne, d_g]` into spin-contiguous `[B_c * 5 * ns, d_g]` for giant flat `orbital_1e` GEMM:
template <typename T>
__global__ void pack_g5p_spin_kernel(std::size_t bp_tot,
                                     std::size_t ne,
                                     std::size_t ns,
                                     std::size_t s0,
                                     std::size_t d_g,
                                     const T* __restrict__ src,
                                     T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = bp_tot * ns * d_g;
  if (idx >= total) return;
  const std::size_t c = idx % d_g;
  const std::size_t rem = idx / d_g;
  const std::size_t il = rem % ns;
  const std::size_t bp = rem / ns;
  dst[idx] = src[(bp * ne + (s0 + il)) * d_g + c];
}

// 1-warp-per-matrix (`bk`) shared-memory + register Low-Rank `slogdet` Jet for `ne <= 32, rank <= 16`:
// Eliminates `314 MB+` DRAM traffic (`H_vec`, `C_all`) and all FP64 throttle!
template <typename T, int kMaxN, int kWarps, bool ZeroScatterTm = false>
__global__ void nf_warp_lowrank_slogdet_jet_kernel(std::size_t B_c,
                                                   std::size_t k_tot,
                                                   std::size_t ne,
                                                   std::size_t rank,
                                                   const T* a1e_val,
                                                   const T* a1e_grad,
                                                   const T* a1e_lap,
                                                   const T* plr_val,
                                                   const T* plr_grad,
                                                   const T* plr_lap,
                                                   const T* v_mat,
                                                   double* signs_out,
                                                   double* logdets_out,
                                                   double* dlog_out,
                                                   double* llog_out,
                                                   const T* env_lr_val = nullptr,
                                                   const T* env_lr_self_g = nullptr,
                                                   T* inverse_out = nullptr) {
  constexpr int kWorkElems =
      (kMaxN * kMaxN > (kMaxN * 16 + 2 * kMaxN + 256)) ? (kMaxN * kMaxN) : (kMaxN * 16 + 2 * kMaxN + 256);
  __shared__ T smem_work[kWarps][kWorkElems];
  __shared__ T smem_inv[kWarps][kMaxN * kMaxN];
  __shared__ T smem_fac[kWarps][32];

  const int w = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t bk = static_cast<std::size_t>(blockIdx.x) * kWarps + static_cast<std::size_t>(w);
  if (bk >= B_c * k_tot) return;

  const std::size_t b = bk / k_tot;
  const std::size_t k = bk % k_tot;
  const std::size_t D = 3 * ne;
  const int N = static_cast<int>(ne);
  const int NN = N * N;

  T* s_A = smem_work[w];
  T* s_inv = smem_inv[w];
  T* s_fac = smem_fac[w];

  const T* a0 = a1e_val + bk * static_cast<std::size_t>(NN);
  const T* l0 = a1e_lap + bk * static_cast<std::size_t>(NN);
  const T* p0 = plr_val + bk * ne * rank;
  const T* lp = plr_lap + bk * ne * rank;
  const T* vk = v_mat + k * rank * ne;

  for (int idx = lane; idx < NN; idx += 32) {
    const int i = idx / N;
    const int j = idx % N;
    T acc = a0[idx];
    for (std::size_t r = 0; r < rank; ++r) {
      acc = nf_fma(p0[static_cast<std::size_t>(i) * rank + r],
                   vk[r * ne + static_cast<std::size_t>(j)], acc);
    }
    s_A[idx] = acc;
    s_inv[idx] = (i == j) ? T(1) : T(0);
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;

  for (int p = 0; p < N; ++p) {
    T my_abs = (lane >= p && lane < N) ? nf_fabs(s_A[lane * N + p]) : T(-1);
    int my_row = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const T oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!(my_abs > T(0))) {
      singular = true;
      break;
    }
    if (my_row != p) {
      sign = -sign;
      if (lane < N) {
        const T ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[my_row * N + lane];
        s_A[my_row * N + lane] = ta;
        const T ti = s_inv[p * N + lane];
        s_inv[p * N + lane] = s_inv[my_row * N + lane];
        s_inv[my_row * N + lane] = ti;
      }
      __syncwarp();
    }
    const T piv = s_A[p * N + p];
    if (piv < T(0)) sign = -sign;
    if (lane == 0) logabs += static_cast<double>(nf_log(nf_fabs(piv)));
    const T inv_piv = T(1) / piv;
    __syncwarp();
    if (lane < N) {
      s_A[p * N + lane] = (lane == p) ? T(1) : (s_A[p * N + lane] * inv_piv);
      s_inv[p * N + lane] *= inv_piv;
      s_fac[lane] = (lane == p) ? T(0) : s_A[lane * N + p];
    }
    __syncwarp();
    for (int idx = lane; idx < NN; idx += 32) {
      const int r = idx / N;
      if (r != p) {
        const int c = idx % N;
        const T f = s_fac[r];
        s_A[idx] = (c == p) ? T(0) : nf_fma(-f, s_A[p * N + c], s_A[idx]);
        s_inv[idx] = nf_fma(-f, s_inv[p * N + c], s_inv[idx]);
      }
    }
    __syncwarp();
  }

  if (inverse_out) {
    for (int idx = lane; idx < NN; idx += 32) {
      inverse_out[bk * static_cast<std::size_t>(NN) + static_cast<std::size_t>(idx)] =
          singular ? T(0) : s_inv[idx];
    }
  }
  if (singular) {
    if (lane == 0) {
      signs_out[bk] = 0.0;
      logdets_out[bk] = -INFINITY;
      llog_out[bk] = 0.0;
    }
    for (std::size_t ec = static_cast<std::size_t>(lane); ec < D; ec += 32) {
      dlog_out[bk * D + ec] = 0.0;
    }
    return;
  }
  if (lane == 0) {
    signs_out[bk] = sign;
    logdets_out[bk] = logabs;
  }
  __syncwarp();

  T* bmat_T = s_A;
  T* g_w = bmat_T + ne * rank;
  T* h_w = g_w + ne;
  T* c_w = h_w + ne;

  for (std::size_t ir = static_cast<std::size_t>(lane); ir < ne * rank; ir += 32) {
    const std::size_t i = ir / rank;
    const std::size_t r = ir % rank;
    T acc = T(0);
    for (int j = 0; j < N; ++j) {
      acc = nf_fma(vk[r * ne + static_cast<std::size_t>(j)],
                   s_inv[j * N + static_cast<int>(i)], acc);
    }
    bmat_T[ir] = acc;
  }
  __syncwarp();

  double tr_loc = 0.0;
  for (int idx = lane; idx < NN; idx += 32) {
    const int i = idx / N;
    const int j = idx % N;
    tr_loc = fma(static_cast<double>(s_inv[j * N + i]), static_cast<double>(l0[idx]), tr_loc);
  }
  for (std::size_t ir = static_cast<std::size_t>(lane); ir < ne * rank; ir += 32) {
    tr_loc = fma(static_cast<double>(bmat_T[ir]), static_cast<double>(lp[ir]), tr_loc);
  }
  const double tr_lap = warp_sum_nf<double>(tr_loc);

  const std::size_t rr = rank * rank;
  const std::size_t half = static_cast<std::size_t>(lane >> 4);
  const std::size_t s_lane = static_cast<std::size_t>(lane & 15);
  const std::size_t r_base = half * 8;
  double q_tot = 0.0;

  for (std::size_t ec = 0; ec < D; ++ec) {
    const std::size_t e = ec / 3;
    const std::size_t c = ec % 3;
    const T* g_ec = a1e_grad + (((b * 3 + c) * k_tot + k) * ne + e) * ne;
    const T* dp_ec = ZeroScatterTm ? nullptr : (plr_grad + ((b * D + ec) * k_tot + k) * ne * rank);
    const std::size_t n_pl = D + 2;
    const std::size_t mr = k_tot * rank;
    const T* p_ec0 = ZeroScatterTm ? (plr_grad + ((b * ne) * n_pl + (1 + ec)) * mr + k * rank) : nullptr;
    const T* ev_bk = ZeroScatterTm ? (env_lr_val + bk * ne * rank) : nullptr;
    const T* sg_ec = ZeroScatterTm ? (env_lr_self_g + (bk * D + ec) * rank) : nullptr;

    T t1_loc = T(0);
    if (static_cast<std::size_t>(lane) < ne) {
      const T gj = g_ec[lane];
      g_w[lane] = gj;
      t1_loc = s_inv[lane * N + static_cast<int>(e)] * gj;
    }
    const T t1 = warp_sum_nf<T>(t1_loc);
    __syncwarp();

    if (static_cast<std::size_t>(lane) < ne) {
      T acc = T(0);
      for (int j = 0; j < N; ++j) acc = nf_fma(g_w[j], s_inv[j * N + lane], acc);
      h_w[lane] = acc;
    }
    __syncwarp();

    T c_reg[8] = {T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0)};
    T hp_reg = T(0);
    for (std::size_t i = 0; i < ne; ++i) {
      T dp_is = T(0);
      if (s_lane < rank) {
        if constexpr (ZeroScatterTm) {
          dp_is = nf_ldg(p_ec0 + i * n_pl * mr + s_lane) * nf_ldg(ev_bk + i * rank + s_lane);
          if (i == e) dp_is += nf_ldg(sg_ec + s_lane);
        } else {
          dp_is = dp_ec[i * rank + s_lane];
        }
      }
      if (half == 0) hp_reg = nf_fma(h_w[i], dp_is, hp_reg);
      const T* bi = bmat_T + i * rank + r_base;
#pragma unroll
      for (int rr0 = 0; rr0 < 8; ++rr0) {
        if (r_base + static_cast<std::size_t>(rr0) < rank) {
          c_reg[rr0] = nf_fma(bi[rr0], dp_is, c_reg[rr0]);
        }
      }
    }
    T t2_loc = T(0);
    if (s_lane < rank) {
#pragma unroll
      for (int rr0 = 0; rr0 < 8; ++rr0) {
        const std::size_t r = r_base + static_cast<std::size_t>(rr0);
        if (r < rank) {
          c_w[r * rank + s_lane] = c_reg[rr0];
          if (r == s_lane) t2_loc += c_reg[rr0];
        }
      }
    }
    const T t2 = warp_sum_nf<T>(t2_loc);
    const T cross_loc = (half == 0 && s_lane < rank) ? (hp_reg * bmat_T[e * rank + s_lane]) : T(0);
    const T cross_ec = warp_sum_nf<T>(cross_loc);
    __syncwarp();

    T q22_loc = T(0);
    for (std::size_t rs = static_cast<std::size_t>(lane); rs < rr; rs += 32) {
      const std::size_t r = rs / rank;
      const std::size_t s = rs % rank;
      q22_loc = nf_fma(c_w[rs], c_w[s * rank + r], q22_loc);
    }
    const T q22_ec = warp_sum_nf<T>(q22_loc);

    if (lane == 0) {
      dlog_out[bk * D + ec] = static_cast<double>(t1) + static_cast<double>(t2);
      q_tot += static_cast<double>(t1) * static_cast<double>(t1) +
               static_cast<double>(q22_ec) + 2.0 * static_cast<double>(cross_ec);
    }
    __syncwarp();
  }

  if (lane == 0) {
    llog_out[bk] = tr_lap - q_tot;
  }
}

// Batched SMEM-cached `rae_loc_5p` + register-hoisted `env_sigma`/`env_pi` (`kR = 4` `(b, il)` rows per CTA):
// Eliminates 960x redundant `rae_loc_5p` loads, 4x redundant `env_sigma`/`env_pi` loads, and 64-bit divisions!
template <typename T, bool DirectGLayout = false, int kR = 4>
__global__ __launch_bounds__(128) void fuse_iso_env_1e_5p_scatter_batched_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t na,
    std::size_t ns,
    std::size_t s0,
    std::size_t k_tot,
    const T* __restrict__ env_pi,
    const T* __restrict__ env_sigma,
    ConstDeviceJetView<T> rae_loc_5p_all,
    ConstDeviceJetView<T> o1_5p,
    T* __restrict__ a1e_val,
    T* __restrict__ a1e_grad,
    T* __restrict__ a1e_lap,
    std::size_t col_offset = 0,
    std::size_t full_cols = 0,
    T* __restrict__ saved_o1 = nullptr) {
  const int tid = static_cast<int>(threadIdx.x);
  const int M = static_cast<int>(k_tot * ne);
  const std::size_t env_ld = (full_cols > 0) ? full_cols : static_cast<std::size_t>(M);
  const int col = static_cast<int>(blockIdx.x) * 128 + tid;
  const int row0 = static_cast<int>(blockIdx.y) * kR;
  const int tot_rows = static_cast<int>(B_c * ns);
  const int na_i = static_cast<int>(na);
  const int ns_i = static_cast<int>(ns);
  const int ne_i = static_cast<int>(ne);

  extern __shared__ unsigned char smem_raw[];
  T* s_rae = reinterpret_cast<T*>(smem_raw);  // [kR][na][6]: r, g0, g1, g2, lr, gsq
  const int n_rae = kR * na_i;
  for (int idx = tid; idx < n_rae; idx += 128) {
    const int rr = idx / na_i;
    const int I = idx - rr * na_i;
    const int row = row0 + rr;
    if (row < tot_rows) {
      const std::size_t b = static_cast<std::size_t>(row / ns_i);
      const std::size_t il = static_cast<std::size_t>(row - static_cast<int>(b) * ns_i);
      const std::size_t be = b * ne + (s0 + il);
      const T r = nf_ldg(rae_loc_5p_all.val_ptr(be) + I);
      const T g0 = nf_ldg(rae_loc_5p_all.grad_ptr(be, 0) + I);
      const T g1 = nf_ldg(rae_loc_5p_all.grad_ptr(be, 1) + I);
      const T g2 = nf_ldg(rae_loc_5p_all.grad_ptr(be, 2) + I);
      const T lr = nf_ldg(rae_loc_5p_all.lap_ptr(be) + I);
      T* dst = s_rae + idx * 6;
      dst[0] = r;
      dst[1] = g0;
      dst[2] = g1;
      dst[3] = g2;
      dst[4] = lr;
      dst[5] = g0 * g0 + g1 * g1 + g2 * g2;
    }
  }
  __syncthreads();
  if (col >= M) return;

  const int k = col / ne_i;
  const int j = col - k * ne_i;
  T ev[kR], eg0[kR], eg1[kR], eg2[kR], el[kR];
#pragma unroll
  for (int rr = 0; rr < kR; ++rr) {
    ev[rr] = eg0[rr] = eg1[rr] = eg2[rr] = el[rr] = T(0);
  }

  for (int I = 0; I < na_i; ++I) {
    const std::size_t e_idx =
        static_cast<std::size_t>(I) * env_ld + col_offset + static_cast<std::size_t>(col);
    const T s = nf_ldg(env_sigma + e_idx);
    const T pi = nf_ldg(env_pi + e_idx);
    const T s2 = s * s;
#pragma unroll
    for (int rr = 0; rr < kR; ++rr) {
      if (row0 + rr < tot_rows) {
        const T* q = s_rae + (rr * na_i + I) * 6;
        const T e = pi * nf_exp(-s * q[0]);
        const T df = -s * e;
        ev[rr] += e;
        eg0[rr] = nf_fma(df, q[1], eg0[rr]);
        eg1[rr] = nf_fma(df, q[2], eg1[rr]);
        eg2[rr] = nf_fma(df, q[3], eg2[rr]);
        el[rr] = nf_fma(df, q[4], nf_fma(s2 * e, q[5], el[rr]));
      }
    }
  }

#pragma unroll
  for (int rr = 0; rr < kR; ++rr) {
    const int row = row0 + rr;
    if (row < tot_rows) {
      const std::size_t b = static_cast<std::size_t>(row / ns_i);
      const std::size_t il = static_cast<std::size_t>(row - static_cast<int>(b) * ns_i);
      const std::size_t ig = s0 + il;
      const std::size_t o_off = il * static_cast<std::size_t>(M) + static_cast<std::size_t>(col);
      const T ox = nf_ldg(o1_5p.val_ptr(b) + o_off);
      if (saved_o1) {
        saved_o1[static_cast<std::size_t>(row) * env_ld + col_offset +
                 static_cast<std::size_t>(col)] = ox;
      }
      const T og0 = nf_ldg(o1_5p.grad_ptr(b, 0) + o_off);
      const T og1 = nf_ldg(o1_5p.grad_ptr(b, 1) + o_off);
      const T og2 = nf_ldg(o1_5p.grad_ptr(b, 2) + o_off);
      const T ol = nf_ldg(o1_5p.lap_ptr(b) + o_off);
      const std::size_t bk = b * k_tot + static_cast<std::size_t>(k);
      const std::size_t dst_off = (bk * ne + ig) * ne + static_cast<std::size_t>(j);
      a1e_val[dst_off] = ox * ev[rr];
      a1e_lap[dst_off] =
          ol * ev[rr] + ox * el[rr] + T(2) * (og0 * eg0[rr] + og1 * eg1[rr] + og2 * eg2[rr]);
      if constexpr (DirectGLayout) {
        const std::size_t g_base = (bk * (3 * ne) + 3 * ig) * ne + static_cast<std::size_t>(j);
        a1e_grad[g_base + 0 * ne] = og0 * ev[rr] + ox * eg0[rr];
        a1e_grad[g_base + 1 * ne] = og1 * ev[rr] + ox * eg1[rr];
        a1e_grad[g_base + 2 * ne] = og2 * ev[rr] + ox * eg2[rr];
      } else {
        a1e_grad[(((b * 3 + 0) * k_tot + static_cast<std::size_t>(k)) * ne + ig) * ne +
                 static_cast<std::size_t>(j)] = og0 * ev[rr] + ox * eg0[rr];
        a1e_grad[(((b * 3 + 1) * k_tot + static_cast<std::size_t>(k)) * ne + ig) * ne +
                 static_cast<std::size_t>(j)] = og1 * ev[rr] + ox * eg1[rr];
        a1e_grad[(((b * 3 + 2) * k_tot + static_cast<std::size_t>(k)) * ne + ig) * ne +
                 static_cast<std::size_t>(j)] = og2 * ev[rr] + ox * eg2[rr];
      }
    }
  }
}

// `32 < ne <= 108` (`SF6 60e/70e`) block-collaborative shared-memory Low-Rank Jet scatterers & kernel:
template <typename T, bool DirectGLayout = false>
__global__ void fuse_iso_env_1e_5p_scatter_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t na,
                                                  std::size_t ns,
                                                  std::size_t s0,
                                                  std::size_t k_tot,
                                                  bool is_null_env,
                                                  const T* __restrict__ env_pi,
                                                  const T* __restrict__ env_sigma,
                                                  ConstDeviceJetView<T> rae_loc_5p_all,
                                                  ConstDeviceJetView<T> o1_5p,
                                                  T* __restrict__ a1e_val,
                                                  T* __restrict__ a1e_grad,
                                                  T* __restrict__ a1e_lap,
                                                  std::size_t col_offset = 0,
                                                  std::size_t full_cols = 0,
                                                  T* __restrict__ saved_o1 = nullptr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t M = k_tot * ne;
  const std::size_t env_ld = (full_cols > 0) ? full_cols : M;
  if (idx >= B_c * ns * M) return;
  const std::size_t col = idx % M;
  std::size_t rem = idx / M;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / ne;
  const std::size_t j = col % ne;
  const std::size_t ig = s0 + il;

  T ev = T(1), eg0 = T(0), eg1 = T(0), eg2 = T(0), el = T(0);
  if (!is_null_env) {
    ev = T(0);
    const std::size_t be = b * ne + ig;
    const T* rv = rae_loc_5p_all.val_ptr(be);
    const T* rg0 = rae_loc_5p_all.grad_ptr(be, 0);
    const T* rg1 = rae_loc_5p_all.grad_ptr(be, 1);
    const T* rg2 = rae_loc_5p_all.grad_ptr(be, 2);
    const T* rl = rae_loc_5p_all.lap_ptr(be);
    for (std::size_t I = 0; I < na; ++I) {
      const T r = nf_ldg(rv + I);
      const T g0 = nf_ldg(rg0 + I), g1 = nf_ldg(rg1 + I), g2 = nf_ldg(rg2 + I), lr = nf_ldg(rl + I);
      const std::size_t e_idx = I * env_ld + col_offset + col;
      const T s = nf_ldg(env_sigma + e_idx);
      const T e = nf_ldg(env_pi + e_idx) * nf_exp(-s * r);
      const T df = -s * e;
      const T d2f = s * s * e;
      ev += e;
      eg0 = nf_fma(df, g0, eg0);
      eg1 = nf_fma(df, g1, eg1);
      eg2 = nf_fma(df, g2, eg2);
      el = nf_fma(df, lr, nf_fma(d2f, g0 * g0 + g1 * g1 + g2 * g2, el));
    }
  }

  const T ox = nf_ldg(o1_5p.val_ptr(b) + il * M + col);
  if (saved_o1) saved_o1[(b * ns + il) * env_ld + col_offset + col] = ox;
  const T og0 = nf_ldg(o1_5p.grad_ptr(b, 0) + il * M + col);
  const T og1 = nf_ldg(o1_5p.grad_ptr(b, 1) + il * M + col);
  const T og2 = nf_ldg(o1_5p.grad_ptr(b, 2) + il * M + col);
  const T ol = nf_ldg(o1_5p.lap_ptr(b) + il * M + col);

  const std::size_t bk = b * k_tot + k;
  const std::size_t dst_off = (bk * ne + ig) * ne + j;
  a1e_val[dst_off] = ox * ev;
  a1e_lap[dst_off] = ol * ev + ox * el + T(2) * (og0 * eg0 + og1 * eg1 + og2 * eg2);
  if constexpr (DirectGLayout) {
    const std::size_t g_base = (bk * (3 * ne) + 3 * ig) * ne + j;
    a1e_grad[g_base + 0 * ne] = og0 * ev + ox * eg0;
    a1e_grad[g_base + 1 * ne] = og1 * ev + ox * eg1;
    a1e_grad[g_base + 2 * ne] = og2 * ev + ox * eg2;
  } else {
    a1e_grad[(((b * 3 + 0) * k_tot + k) * ne + ig) * ne + j] = og0 * ev + ox * eg0;
    a1e_grad[(((b * 3 + 1) * k_tot + k) * ne + ig) * ne + j] = og1 * ev + ox * eg1;
    a1e_grad[(((b * 3 + 2) * k_tot + k) * ne + ig) * ne + j] = og2 * ev + ox * eg2;
  }
}

template <typename T>
__global__ void nf_env_iso_5p_jet_kernel(std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t na,
                                         std::size_t ns,
                                         std::size_t s0,
                                         std::size_t n_out,
                                         const T* __restrict__ env_pi,
                                         const T* __restrict__ env_sigma,
                                         ConstDeviceJetView<T> rae_loc_5p_all,
                                         DeviceJetView<T> env_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * n_out) return;
  const std::size_t col = idx % n_out;
  const std::size_t rem = idx / n_out;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t be = b * ne + (s0 + il);

  const T* rv = rae_loc_5p_all.val_ptr(be);
  const T* rg0 = rae_loc_5p_all.grad_ptr(be, 0);
  const T* rg1 = rae_loc_5p_all.grad_ptr(be, 1);
  const T* rg2 = rae_loc_5p_all.grad_ptr(be, 2);
  const T* rl = rae_loc_5p_all.lap_ptr(be);

  T ev = T(0), eg0 = T(0), eg1 = T(0), eg2 = T(0), el = T(0);
  for (std::size_t I = 0; I < na; ++I) {
    const T r = nf_ldg(rv + I);
    const T g0 = nf_ldg(rg0 + I), g1 = nf_ldg(rg1 + I), g2 = nf_ldg(rg2 + I), lr = nf_ldg(rl + I);
    const std::size_t e_idx = I * n_out + col;
    const T s = nf_ldg(env_sigma + e_idx);
    const T e = nf_ldg(env_pi + e_idx) * nf_exp(-s * r);
    const T df = -s * e;
    const T d2f = s * s * e;
    ev += e;
    eg0 = nf_fma(df, g0, eg0);
    eg1 = nf_fma(df, g1, eg1);
    eg2 = nf_fma(df, g2, eg2);
    el = nf_fma(df, lr, nf_fma(d2f, g0 * g0 + g1 * g1 + g2 * g2, el));
  }
  const std::size_t off = il * n_out + col;
  env_5p.val_ptr(b)[off] = ev;
  env_5p.grad_ptr(b, 0)[off] = eg0;
  env_5p.grad_ptr(b, 1)[off] = eg1;
  env_5p.grad_ptr(b, 2)[off] = eg2;
  env_5p.lap_ptr(b)[off] = el;
}

template <typename T>
__global__ void nf_mul_env_5p_scatter_a1e_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t ns,
                                                 std::size_t s0,
                                                 std::size_t k_tot,
                                                 ConstDeviceJetView<T> o1_5p,
                                                 ConstDeviceJetView<T> env_5p,
                                                 T* __restrict__ a1e_val,
                                                 T* __restrict__ a1e_grad,
                                                 T* __restrict__ a1e_lap,
                                                 std::size_t col_offset,
                                                 std::size_t full_cols,
                                                 T* __restrict__ saved_o1) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t M = k_tot * ne;
  const std::size_t env_ld = (full_cols > 0) ? full_cols : M;
  if (idx >= B_c * ns * M) return;
  const std::size_t col = idx % M;
  const std::size_t rem = idx / M;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / ne;
  const std::size_t j = col % ne;
  const std::size_t ig = s0 + il;
  const std::size_t off = il * M + col;
  const std::size_t eoff = il * env_ld + col_offset + col;

  const T ox = nf_ldg(o1_5p.val_ptr(b) + off);
  if (saved_o1) saved_o1[(b * ns + il) * env_ld + col_offset + col] = ox;
  const T og0 = nf_ldg(o1_5p.grad_ptr(b, 0) + off);
  const T og1 = nf_ldg(o1_5p.grad_ptr(b, 1) + off);
  const T og2 = nf_ldg(o1_5p.grad_ptr(b, 2) + off);
  const T ol = nf_ldg(o1_5p.lap_ptr(b) + off);

  const T ev = nf_ldg(env_5p.val_ptr(b) + eoff);
  const T eg0 = nf_ldg(env_5p.grad_ptr(b, 0) + eoff);
  const T eg1 = nf_ldg(env_5p.grad_ptr(b, 1) + eoff);
  const T eg2 = nf_ldg(env_5p.grad_ptr(b, 2) + eoff);
  const T el = nf_ldg(env_5p.lap_ptr(b) + eoff);

  const std::size_t bk = b * k_tot + k;
  const std::size_t dst_off = (bk * ne + ig) * ne + j;
  a1e_val[dst_off] = ox * ev;
  a1e_lap[dst_off] = ol * ev + ox * el + T(2) * (og0 * eg0 + og1 * eg1 + og2 * eg2);
  a1e_grad[(((b * 3 + 0) * k_tot + k) * ne + ig) * ne + j] = og0 * ev + ox * eg0;
  a1e_grad[(((b * 3 + 1) * k_tot + k) * ne + ig) * ne + j] = og1 * ev + ox * eg1;
  a1e_grad[(((b * 3 + 2) * k_tot + k) * ne + ig) * ne + j] = og2 * ev + ox * eg2;
}

template <typename T>
__global__ void nf_lift_o1_5p_to_full_kernel(std::size_t B_c,
                                             std::size_t ns,
                                             std::size_t s0,
                                             std::size_t M,
                                             ConstDeviceJetView<T> o1_5p,
                                             DeviceJetView<T> o1_full) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * M) return;
  const std::size_t col = idx % M;
  const std::size_t rem = idx / M;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t off = il * M + col;
  const std::size_t d_self = 3 * (s0 + il);
  o1_full.val_ptr(b)[off] = o1_5p.val_ptr(b)[off];
  o1_full.grad_ptr(b, d_self + 0)[off] = o1_5p.grad_ptr(b, 0)[off];
  o1_full.grad_ptr(b, d_self + 1)[off] = o1_5p.grad_ptr(b, 1)[off];
  o1_full.grad_ptr(b, d_self + 2)[off] = o1_5p.grad_ptr(b, 2)[off];
  o1_full.lap_ptr(b)[off] = o1_5p.lap_ptr(b)[off];
}

template <typename T>
__global__ void nf_scatter_o1_full_to_a1e_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t ns,
                                                 std::size_t s0,
                                                 std::size_t k_tot,
                                                 ConstDeviceJetView<T> o1_full,
                                                 T* __restrict__ a1e_val,
                                                 T* __restrict__ a1e_grad,
                                                 T* __restrict__ a1e_lap) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t M = k_tot * ne;
  if (idx >= B_c * ns * M) return;
  const std::size_t col = idx % M;
  const std::size_t rem = idx / M;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / ne;
  const std::size_t j = col % ne;
  const std::size_t ig = s0 + il;
  const std::size_t off = il * M + col;
  const std::size_t d_self = 3 * ig;
  const std::size_t dst_off = ((b * k_tot + k) * ne + ig) * ne + j;
  a1e_val[dst_off] = o1_full.val_ptr(b)[off];
  a1e_lap[dst_off] = o1_full.lap_ptr(b)[off];
  a1e_grad[(((b * 3 + 0) * k_tot + k) * ne + ig) * ne + j] = o1_full.grad_ptr(b, d_self + 0)[off];
  a1e_grad[(((b * 3 + 1) * k_tot + k) * ne + ig) * ne + j] = o1_full.grad_ptr(b, d_self + 1)[off];
  a1e_grad[(((b * 3 + 2) * k_tot + k) * ne + ig) * ne + j] = o1_full.grad_ptr(b, d_self + 2)[off];
}

template <typename T>
__global__ void scatter_plr_jet_kernel(std::size_t B_c,
                                       std::size_t ne,
                                       std::size_t ns,
                                       std::size_t s0,
                                       std::size_t k_tot,
                                       std::size_t rank,
                                       ConstDeviceJetView<T> p_ch,
                                       T* plr_val,
                                       T* plr_grad,
                                       T* plr_lap) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t mr = k_tot * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_pl * ns * mr) return;

  const std::size_t col = idx % mr;
  std::size_t rem = idx / mr;
  const std::size_t il = rem % ns;
  rem /= ns;
  const std::size_t pl = rem % n_pl;
  const std::size_t b = rem / n_pl;

  const std::size_t k = col / rank;
  const std::size_t r = col % rank;
  const std::size_t ig = s0 + il;
  const T val = p_ch.data()[idx];
  if (pl == 0) {
    plr_val[((b * k_tot + k) * ne + ig) * rank + r] = val;
  } else if (pl == D + 1) {
    plr_lap[((b * k_tot + k) * ne + ig) * rank + r] = val;
  } else {
    const std::size_t ec = pl - 1;
    plr_grad[(((b * D + ec) * k_tot + k) * ne + ig) * rank + r] = val;
  }
}

template <typename T, bool Rank16 = false>
__global__ void block_lowrank_slogdet_jet_kernel(std::size_t B_c,
                                                 std::size_t k_tot,
                                                 std::size_t ne,
                                                 std::size_t runtime_rank,
                                                 const T* a1e_val,
                                                 const T* a1e_grad,
                                                 const T* a1e_lap,
                                                 const T* plr_val,
                                                 const T* plr_grad,
                                                 const T* plr_lap,
                                                 const T* v_mat,
                                                 double* signs_out,
                                                 double* logdets_out,
                                                 double* dlog_out,
                                                 double* llog_out,
                                                 T* inverse_out = nullptr) {
  const std::size_t rank = Rank16 ? 16 : runtime_rank;
  const std::size_t bk = static_cast<std::size_t>(blockIdx.x);
  if (bk >= B_c * k_tot) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const std::size_t b = bk / k_tot;
  const std::size_t k = bk % k_tot;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;

  extern __shared__ unsigned char smem_raw[];
  double* s_max = reinterpret_cast<double*>(smem_raw);
  int* s_idx = reinterpret_cast<int*>(s_max + 8);
  int* s_sign = s_idx + 8;
  int* s_sing = s_sign + 1;
  int* piv = s_sing + 1;
  T* lu = reinterpret_cast<T*>(smem_raw + 640);
  T* minv_tmp = lu + nn;

  const T* a0 = a1e_val + bk * nn;
  const T* l0 = a1e_lap + bk * nn;
  const T* p0 = plr_val + bk * ne * rank;
  const T* lp = plr_lap + bk * ne * rank;
  const T* vk = v_mat + k * rank * ne;

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
    const std::size_t i = idx / ne;
    const std::size_t j = idx % ne;
    T acc = a0[idx];
    for (std::size_t r = 0; r < rank; ++r) {
      acc = nf_fma(p0[i * rank + r], vk[r * ne + j], acc);
    }
    lu[idx] = acc;
  }
  __syncthreads();

  double ld = 0.0;
  const bool singular = block_lu_factor_smem<T>(ne, lu, piv, s_max, s_idx, s_sign, s_sing, ld);
  if (singular) {
    if (inverse_out) {
      for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
        inverse_out[bk * nn + i] = T(0);
      }
    }
    if (tid == 0) {
      signs_out[bk] = 0.0;
      logdets_out[bk] = -INFINITY;
      llog_out[bk] = 0.0;
    }
    for (std::size_t ec = static_cast<std::size_t>(tid); ec < D; ec += 256) {
      dlog_out[bk * D + ec] = 0.0;
    }
    return;
  }
  if (tid == 0) {
    signs_out[bk] = static_cast<double>(*s_sign);
    logdets_out[bk] = ld;
  }

  T* minv = lu;
  block_lu_invert_smem<T>(ne, lu, piv, minv_tmp, minv);
  __syncthreads();
  if (inverse_out) {
    for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
      inverse_out[bk * nn + i] = minv[i];
    }
  }

  T* work2 = minv + nn;
  T* bmat_T = work2;
  T* g_all = bmat_T + ne * rank;
  T* h_all = g_all + 8 * ne;
  T* c_all = h_all + 8 * ne;

  for (std::size_t ir = static_cast<std::size_t>(tid); ir < ne * rank; ir += 256) {
    const std::size_t i = ir / rank;
    const std::size_t r = ir % rank;
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = nf_fma(vk[r * ne + j], minv[j * ne + i], acc);
    }
    bmat_T[ir] = acc;
  }
  __syncthreads();

  double tr_loc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
    const std::size_t i = idx / ne;
    const std::size_t j = idx % ne;
    tr_loc = fma(static_cast<double>(minv[j * ne + i]), static_cast<double>(l0[idx]), tr_loc);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * rank; idx += 256) {
    tr_loc = fma(static_cast<double>(bmat_T[idx]), static_cast<double>(lp[idx]), tr_loc);
  }
  tr_loc = warp_sum_nf<double>(tr_loc);
  if (lane == 0) s_max[warp_id] = tr_loc;
  __syncthreads();
  double tr_lap = 0.0;
  for (int w = 0; w < 8; ++w) tr_lap += s_max[w];
  __syncthreads();

  T* g_w = g_all + static_cast<std::size_t>(warp_id) * ne;
  T* h_w = h_all + static_cast<std::size_t>(warp_id) * ne;
  T* c_w = c_all + static_cast<std::size_t>(warp_id) * (rank * rank);
  double q_warp = 0.0;
  const std::size_t rr = rank * rank;
  const std::size_t half = static_cast<std::size_t>(lane >> 4);
  const std::size_t s_lane = static_cast<std::size_t>(lane & 15);
  const std::size_t r_base = Rank16 ? half : half * 8;
  constexpr int row_stride = Rank16 ? 2 : 1;

  for (std::size_t ec = static_cast<std::size_t>(warp_id); ec < D; ec += 8) {
    const std::size_t e = ec / 3;
    const std::size_t c = ec % 3;
    const T* g_ec = a1e_grad + (((b * 3 + c) * k_tot + k) * ne + e) * ne;
    const T* dp_ec = plr_grad + ((b * D + ec) * k_tot + k) * ne * rank;

    T t1_loc = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T gj = g_ec[j];
      g_w[j] = gj;
      t1_loc = nf_fma(minv[j * ne + e], gj, t1_loc);
    }
    const T t1 = warp_sum_nf<T>(t1_loc);
    __syncwarp();

    for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
      T acc = T(0);
      for (std::size_t j = 0; j < ne; ++j) acc = nf_fma(g_w[j], minv[j * ne + i], acc);
      h_w[i] = acc;
    }
    __syncwarp();

    T t2 = T(0);
    T q22_ec = T(0);
    T cross_ec = T(0);
    if (rank <= 16) {
      T c_reg[8] = {T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0)};
      T hp_reg = T(0);
      for (std::size_t i = 0; i < ne; ++i) {
        const T dp_is = (s_lane < rank) ? dp_ec[i * rank + s_lane] : T(0);
        if (half == 0) hp_reg = nf_fma(h_w[i], dp_is, hp_reg);
        const T* bi = bmat_T + i * rank + r_base;
#pragma unroll
        for (int rr0 = 0; rr0 < 8; ++rr0) {
          if (r_base + static_cast<std::size_t>(row_stride * rr0) < rank) {
            c_reg[rr0] = nf_fma(bi[row_stride * rr0], dp_is, c_reg[rr0]);
          }
        }
      }
      T t2_loc = T(0);
      if (s_lane < rank) {
#pragma unroll
        for (int rr0 = 0; rr0 < 8; ++rr0) {
          const std::size_t r = r_base + static_cast<std::size_t>(row_stride * rr0);
          if (r < rank) {
            if constexpr (Rank16) {
              // Keep C[r,s] in the lane that consumes it. The XOR swizzle lets
              // both the row write and the transposed C[s,r] read use all 32 banks.
              c_w[16 * r + (r ^ s_lane)] = c_reg[rr0];
            } else {
              c_w[r * rank + s_lane] = c_reg[rr0];
              if (r == s_lane) t2_loc += c_reg[rr0];
            }
          }
        }
      }
      if constexpr (Rank16) {
        __syncwarp();
        // Preserve the original lane assignment in the diagonal reduction tree.
        if (half == (s_lane >> 3)) t2_loc += c_w[16 * s_lane];
      }
      t2 = warp_sum_nf<T>(t2_loc);
      const T cross_loc =
          (half == 0 && s_lane < rank) ? (hp_reg * bmat_T[e * rank + s_lane]) : T(0);
      cross_ec = warp_sum_nf<T>(cross_loc);
      if constexpr (!Rank16) __syncwarp();

      T q22_loc = T(0);
      if constexpr (Rank16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const std::size_t r = 2 * j + half;
          q22_loc = nf_fma(c_reg[j], c_w[16 * s_lane + (s_lane ^ r)], q22_loc);
        }
      } else {
        for (std::size_t rs = static_cast<std::size_t>(lane); rs < rr; rs += 32) {
          const std::size_t r = rs / rank;
          const std::size_t s = rs % rank;
          q22_loc = nf_fma(c_w[rs], c_w[s * rank + r], q22_loc);
        }
      }
      q22_ec = warp_sum_nf<T>(q22_loc);
    } else {
      for (std::size_t rs = static_cast<std::size_t>(lane); rs < rr; rs += 32) {
        const std::size_t r = rs / rank;
        const std::size_t s = rs % rank;
        T acc = T(0);
        for (std::size_t i = 0; i < ne; ++i) acc = nf_fma(bmat_T[i * rank + r], dp_ec[i * rank + s], acc);
        c_w[rs] = acc;
      }
      __syncwarp();
      T t2_loc = T(0);
      for (std::size_t r = static_cast<std::size_t>(lane); r < rank; r += 32) t2_loc += c_w[r * rank + r];
      t2 = warp_sum_nf<T>(t2_loc);
      T q22_loc = T(0);
      for (std::size_t rs = static_cast<std::size_t>(lane); rs < rr; rs += 32) {
        const std::size_t r = rs / rank;
        const std::size_t s = rs % rank;
        q22_loc = nf_fma(c_w[rs], c_w[s * rank + r], q22_loc);
      }
      q22_ec = warp_sum_nf<T>(q22_loc);
      T cross_loc = T(0);
      for (std::size_t r = static_cast<std::size_t>(lane); r < rank; r += 32) {
        T hp = T(0);
        for (std::size_t i = 0; i < ne; ++i) hp = nf_fma(h_w[i], dp_ec[i * rank + r], hp);
        cross_loc = nf_fma(hp, bmat_T[e * rank + r], cross_loc);
      }
      cross_ec = warp_sum_nf<T>(cross_loc);
    }

    if (lane == 0) {
      dlog_out[bk * D + ec] = static_cast<double>(t1) + static_cast<double>(t2);
      q_warp += static_cast<double>(t1) * static_cast<double>(t1) +
                static_cast<double>(q22_ec) + 2.0 * static_cast<double>(cross_ec);
    }
  }

  if (lane == 0) s_max[warp_id] = q_warp;
  __syncthreads();
  if (tid == 0) {
    double q_tot = 0.0;
    for (int w = 0; w < 8; ++w) q_tot += s_max[w];
    llog_out[bk] = tr_lap - q_tot;
  }
}

template <typename T>
auto block_lowrank_jet_kernel(std::size_t rank) {
  if (rank == 16) return block_lowrank_slogdet_jet_kernel<T, true>;
  return block_lowrank_slogdet_jet_kernel<T>;
}

// High-occupancy 128-thread in-place GETRI (`1 * ne * (ne|1)` SMEM = HALF SMEM, 2/3 N^3 inv FLOPs!)
// fused LU + `U^{-1}` + `X L = U^{-1}` + coalesced `inv_piv` + `B_T = (V @ A^{-1})^T` + on-the-fly `tr_lap`!
// Achieves 1.77x speedup in FP64 and 1.25x+ in FP32 with ZERO SMEM bank conflicts and ZERO 64-bit divisions!
template <typename T, int kThreads = 128>
__global__ __launch_bounds__(kThreads) void block_slogdet_inv_bt_lap_inplace_kernel(
    std::size_t bk0,
    std::size_t M_wtile,
    std::size_t k_tot,
    std::size_t ne_sz,
    std::size_t rank_sz,
    const T* __restrict__ a1e_val,
    const T* __restrict__ a1e_lap,
    const T* __restrict__ plr_val,
    const T* __restrict__ plr_lap,
    const T* __restrict__ v_mat,
    double* __restrict__ signs_out,
    double* __restrict__ logdets_out,
    double* __restrict__ dlog_out,
    double* __restrict__ llog_out,
    T* __restrict__ d_ainv,
    T* __restrict__ d_bt) {
  constexpr int kWarps = kThreads / 32;
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.x);
  if (m_loc >= M_wtile) return;
  const std::size_t bk = bk0 + m_loc;
  const std::size_t k_det = bk % k_tot;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int N = static_cast<int>(ne_sz);
  const int ld = N | 1;  // Odd stride => ZERO SMEM bank conflicts on column access!
  const int rank = static_cast<int>(rank_sz);
  const std::size_t D = 3 * ne_sz;
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t nr = ne_sz * rank_sz;

  extern __shared__ unsigned char smem_raw[];
  double* s_max = reinterpret_cast<double*>(smem_raw);
  int* s_idx = reinterpret_cast<int*>(s_max + 8);
  int* s_sign = s_idx + 8;
  int* s_sing = s_sign + 1;
  int* piv = s_sing + 1;  // max 128 ints (512 B; fits well inside 640 B header)
  T* s_vec = reinterpret_cast<T*>(smem_raw + 640);
  T* lu = s_vec + 128;    // ONLY ONE `N * ld` matrix!

  const T* a0 = a1e_val + bk * nn;
  const T* l0 = a1e_lap + bk * nn;
  const T* p0 = plr_val + bk * nr;
  const T* lp = plr_lap + bk * nr;
  const T* vk = v_mat + k_det * nr;

  // 1. Assemble `lu = A_1e + P @ V` (ZERO `/` `%` divisions!)
  for (int i = wid; i < N; i += kWarps) {
    const T* a_row = a0 + i * N;
    const T* p_row = p0 + i * rank;
    T* lu_row = lu + i * ld;
    for (int j = lane; j < N; j += 32) {
      T acc = nf_ldg(a_row + j);
      for (int r = 0; r < rank; ++r) {
        acc = nf_fma(nf_ldg(p_row + r), nf_ldg(vk + r * N + j), acc);
      }
      lu_row[j] = acc;
    }
  }
  for (int i = tid; i < N; i += kThreads) piv[i] = i;
  if (tid == 0) {
    *s_sign = 1;
    *s_sing = 0;
  }
  __syncthreads();

  // 2. Partial-pivoting LU factorization in-place in `lu[N * ld]`
  for (int k = 0; k < N; ++k) {
    T best_v = T(-1);
    int best_r = k;
    for (int r = k + tid; r < N; r += kThreads) {
      const T v = nf_fabs(lu[r * ld + k]);
      if (v > best_v) {
        best_v = v;
        best_r = r;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const T ov = __shfl_xor_sync(kFullMask, best_v, off);
      const int orow = __shfl_xor_sync(kFullMask, best_r, off);
      if (ov > best_v || (ov == best_v && orow < best_r)) {
        best_v = ov;
        best_r = orow;
      }
    }
    if (lane == 0) {
      s_max[wid] = static_cast<double>(best_v);
      s_idx[wid] = best_r;
    }
    __syncthreads();

    if (tid == 0) {
      double gmax = s_max[0];
      int grow = s_idx[0];
#pragma unroll
      for (int w = 1; w < kWarps; ++w) {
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
        if (grow != k) {
          *s_sign = -(*s_sign);
          const int tp = piv[k];
          piv[k] = piv[grow];
          piv[grow] = tp;
        }
      }
    }
    __syncthreads();

    if (*s_sing) {
      if (tid == 0) {
        signs_out[bk] = 0.0;
        logdets_out[bk] = -INFINITY;
        llog_out[bk] = 0.0;
      }
      for (std::size_t ec = static_cast<std::size_t>(tid); ec < D; ec += kThreads) {
        dlog_out[bk * D + ec] = 0.0;
      }
      T* ainv_m = d_ainv + m_loc * nn;
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += kThreads) {
        ainv_m[idx] = T(0);
      }
      T* bt_m = d_bt + m_loc * nr;
      for (std::size_t idx = static_cast<std::size_t>(tid); idx < nr; idx += kThreads) {
        bt_m[idx] = T(0);
      }
      return;
    }

    const int p_row = s_idx[0];
    if (p_row != k) {
      for (int c = tid; c < N; c += kThreads) {
        const T tmp = lu[k * ld + c];
        lu[k * ld + c] = lu[p_row * ld + c];
        lu[p_row * ld + c] = tmp;
      }
      __syncthreads();
    }

    const T diag = lu[k * ld + k];
    if (tid == 0 && diag < T(0)) *s_sign = -(*s_sign);
    const T inv_d = T(1) / diag;
    for (int r = k + 1 + tid; r < N; r += kThreads) {
      lu[r * ld + k] *= inv_d;
    }
    __syncthreads();

    const int rem_c = N - (k + 1);
    if (rem_c <= 32) {
      if (lane < rem_c) {
        const int c0 = k + 1 + lane;
        const T uk0 = lu[k * ld + c0];
        for (int r = k + 1 + wid; r < N; r += kWarps) {
          lu[r * ld + c0] = nf_fma(-lu[r * ld + k], uk0, lu[r * ld + c0]);
        }
      }
    } else if (rem_c <= 64) {
      const int c0 = k + 1 + lane;
      const bool has1 = (lane + 32 < rem_c);
      const T uk0 = lu[k * ld + c0];
      const T uk1 = has1 ? lu[k * ld + c0 + 32] : T(0);
      for (int r = k + 1 + wid; r < N; r += kWarps) {
        const T neg_f = -lu[r * ld + k];
        lu[r * ld + c0] = nf_fma(neg_f, uk0, lu[r * ld + c0]);
        if (has1) lu[r * ld + c0 + 32] = nf_fma(neg_f, uk1, lu[r * ld + c0 + 32]);
      }
    } else {
      for (int r = k + 1 + wid; r < N; r += kWarps) {
        const T neg_f = -lu[r * ld + k];
        for (int c = k + 1 + lane; c < N; c += 32) {
          lu[r * ld + c] = nf_fma(neg_f, lu[k * ld + c], lu[r * ld + c]);
        }
      }
    }
    __syncthreads();
  }

  // 3. Log-determinant in FP64
  double ld_loc = 0.0;
  for (int k = tid; k < N; k += kThreads) {
    ld_loc += static_cast<double>(nf_log(nf_fabs(lu[k * ld + k])));
  }
  ld_loc = warp_sum_nf<double>(ld_loc);
  if (lane == 0) s_max[wid] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s += s_max[w];
    signs_out[bk] = static_cast<double>(*s_sign);
    logdets_out[bk] = s;
  }

  // 4a. Invert upper triangular `U -> U^{-1}` in-place (row-oriented right-looking, 1/6 N^3 FMAs):
  for (int k = N - 1; k >= 0; --k) {
    const T inv_u = T(1) / lu[k * ld + k];
    for (int r = k + 1 + tid; r < N; r += kThreads) {
      s_vec[r] = -inv_u * lu[k * ld + r];
    }
    __syncthreads();
    if (tid == 0) lu[k * ld + k] = inv_u;
    for (int c = k + 1 + tid; c < N; c += kThreads) {
      T sum = T(0);
      for (int r = k + 1; r <= c; ++r) {
        sum = nf_fma(s_vec[r], lu[r * ld + c], sum);
      }
      lu[k * ld + c] = sum;
    }
    __syncthreads();
  }

  // 4b. Solve `X * L = U^{-1}` in-place (1/2 N^3 FMAs, 0 SMEM bank conflicts via odd `ld`!):
  for (int k = N - 2; k >= 0; --k) {
    for (int j = k + 1 + tid; j < N; j += kThreads) {
      s_vec[j] = -lu[j * ld + k];
    }
    __syncthreads();
    for (int i = tid; i < N; i += kThreads) {
      T sum = (i <= k) ? lu[i * ld + k] : T(0);
      const T* row_i = lu + i * ld;
      for (int j = k + 1; j < N; ++j) {
        sum = nf_fma(row_i[j], s_vec[j], sum);
      }
      lu[i * ld + k] = sum;
    }
    __syncthreads();
  }

  // 5. Build inverse column permutation `inv_piv[piv[c]] = c` in `s_vec` & write coalesced `A^{-1}`:
  int* inv_piv = reinterpret_cast<int*>(s_vec);
  for (int c = tid; c < N; c += kThreads) {
    inv_piv[piv[c]] = c;
  }
  __syncthreads();

  T* ainv_m = d_ainv + m_loc * nn;
  for (int r = wid; r < N; r += kWarps) {
    const T* lu_r = lu + r * ld;
    T* dst_r = ainv_m + r * N;
    for (int c = lane; c < N; c += 32) {
      dst_r[c] = lu_r[inv_piv[c]];
    }
  }

  // 6. Compute `B_T[i, r] = sum_j V[r, j] * A^{-1}[j, i]` AND accumulate `tr_lap` on-the-fly!
  //    Note `A^{-1}[j, i] = lu[j * ld + inv_piv[i]]` (odd stride `ld` => 0 SMEM bank conflicts!)
  T* bt_m = d_bt + m_loc * nr;
  double tr_loc = 0.0;
  for (int ir = tid; ir < N * rank; ir += kThreads) {
    const int i = ir / rank;
    const int r = ir - i * rank;
    const int col_i = inv_piv[i];
    const T* v_r = vk + r * N;
    T acc = T(0);
    for (int j = 0; j < N; ++j) {
      acc = nf_fma(nf_ldg(v_r + j), lu[j * ld + col_i], acc);
    }
    bt_m[ir] = acc;
    tr_loc = fma(static_cast<double>(acc), static_cast<double>(nf_ldg(lp + ir)), tr_loc);
  }
  for (int i = wid; i < N; i += kWarps) {
    const int col_i = inv_piv[i];
    const T* l_row = l0 + i * N;
    for (int j = lane; j < N; j += 32) {
      tr_loc = fma(static_cast<double>(lu[j * ld + col_i]), static_cast<double>(nf_ldg(l_row + j)),
                   tr_loc);
    }
  }
  tr_loc = warp_sum_nf<double>(tr_loc);
  if (lane == 0) s_max[wid] = tr_loc;
  __syncthreads();
  if (tid == 0) {
    double tr_lap = 0.0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tr_lap += s_max[w];
    llog_out[bk] = tr_lap;
  }
}

// Fused SMEM LU + parallel 8-warp inverse + `B_T = (V @ A^{-1})^T` + base Laplacian trace `tr_lap`
// for `32 < ne <= 108`: feeds directly into single batched cuBLAS `H = G @ A^{-1}` + zero-scatter traces!
template <typename T>
__global__ __launch_bounds__(256) void block_slogdet_inv_bt_lap_kernel(std::size_t bk0,
                                                                       std::size_t M_wtile,
                                                                       std::size_t k_tot,
                                                                       std::size_t ne,
                                                                       std::size_t rank,
                                                                       const T* __restrict__ a1e_val,
                                                                       const T* __restrict__ a1e_lap,
                                                                       const T* __restrict__ plr_val,
                                                                       const T* __restrict__ plr_lap,
                                                                       const T* __restrict__ v_mat,
                                                                       double* __restrict__ signs_out,
                                                                       double* __restrict__ logdets_out,
                                                                       double* __restrict__ dlog_out,
                                                                       double* __restrict__ llog_out,
                                                                       T* __restrict__ d_ainv,
                                                                       T* __restrict__ d_bt) {
  const std::size_t m_loc = static_cast<std::size_t>(blockIdx.x);
  if (m_loc >= M_wtile) return;
  const std::size_t bk = bk0 + m_loc;
  const std::size_t k = bk % k_tot;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;

  extern __shared__ unsigned char smem_raw[];
  double* s_max = reinterpret_cast<double*>(smem_raw);
  int* s_idx = reinterpret_cast<int*>(s_max + 8);
  int* s_sign = s_idx + 8;
  int* s_sing = s_sign + 1;
  int* piv = s_sing + 1;
  T* lu = reinterpret_cast<T*>(smem_raw + 640);
  T* minv_tmp = lu + nn;

  const T* a0 = a1e_val + bk * nn;
  const T* l0 = a1e_lap + bk * nn;
  const T* p0 = plr_val + bk * nr;
  const T* lp = plr_lap + bk * nr;
  const T* vk = v_mat + k * nr;

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
    const std::size_t i = idx / ne;
    const std::size_t j = idx % ne;
    T acc = nf_ldg(a0 + idx);
    for (std::size_t r = 0; r < rank; ++r) {
      acc = nf_fma(nf_ldg(p0 + i * rank + r), nf_ldg(vk + r * ne + j), acc);
    }
    lu[idx] = acc;
  }
  __syncthreads();

  double ld = 0.0;
  const bool singular = block_lu_factor_smem<T>(ne, lu, piv, s_max, s_idx, s_sign, s_sing, ld);
  if (singular) {
    if (tid == 0) {
      signs_out[bk] = 0.0;
      logdets_out[bk] = -INFINITY;
      llog_out[bk] = 0.0;
    }
    for (std::size_t ec = static_cast<std::size_t>(tid); ec < D; ec += 256) {
      dlog_out[bk * D + ec] = 0.0;
    }
    T* ainv_m = d_ainv + m_loc * nn;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
      ainv_m[idx] = T(0);
    }
    T* bt_m = d_bt + m_loc * nr;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < nr; idx += 256) {
      bt_m[idx] = T(0);
    }
    return;
  }
  if (tid == 0) {
    signs_out[bk] = static_cast<double>(*s_sign);
    logdets_out[bk] = ld;
  }

  T* minv = lu;
  block_lu_invert_smem<T>(ne, lu, piv, minv_tmp, minv);
  __syncthreads();

  T* ainv_m = d_ainv + m_loc * nn;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
    ainv_m[idx] = minv[idx];
  }

  T* bmat_T = minv_tmp;
  T* bt_m = d_bt + m_loc * nr;
  for (std::size_t ir = static_cast<std::size_t>(tid); ir < nr; ir += 256) {
    const std::size_t i = ir / rank;
    const std::size_t r = ir % rank;
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = nf_fma(nf_ldg(vk + r * ne + j), minv[j * ne + i], acc);
    }
    bmat_T[ir] = acc;
    bt_m[ir] = acc;
  }
  __syncthreads();

  double tr_loc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
    const std::size_t i = idx / ne;
    const std::size_t j = idx % ne;
    tr_loc = fma(static_cast<double>(minv[j * ne + i]), static_cast<double>(nf_ldg(l0 + idx)),
                 tr_loc);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nr; idx += 256) {
    tr_loc = fma(static_cast<double>(bmat_T[idx]), static_cast<double>(nf_ldg(lp + idx)), tr_loc);
  }
  tr_loc = warp_sum_nf<double>(tr_loc);
  if (lane == 0) s_max[warp_id] = tr_loc;
  __syncthreads();
  if (tid == 0) {
    double tr_lap = 0.0;
    for (int w = 0; w < 8; ++w) tr_lap += s_max[w];
    llog_out[bk] = tr_lap;
  }
}

// One block per determinant. Each warp differentiates one electron coordinate at a time.
template <typename T>
__global__ void lowrank_slogdet_jet_fallback_kernel(std::size_t k_tot,
                                                std::size_t ne,
                                                std::size_t rank,
                                                const T* a1e_val,
                                                const T* a1e_grad,
                                                const T* a1e_lap,
                                                const T* plr_val,
                                                const T* plr_grad,
                                                const T* plr_lap,
                                                const T* v_mat,
                                                double* mat_scratch,
                                                int* piv_scratch,
                                                double* signs_out,
                                                double* logdets_out,
                                                double* dlog_out,
                                                double* llog_out,
                                                T* inverse_out = nullptr) {
  const std::size_t bk = blockIdx.x;
  const std::size_t b = bk / k_tot;
  const std::size_t k = bk % k_tot;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t nr = ne * rank;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  double* lu = mat_scratch + bk * (2 * nn + nr);
  double* minv = lu + nn;
  double* bmat = minv + nn;
  const T* vk = v_mat + k * nr;
  for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
    const std::size_t i = ij / ne, j = ij % ne;
    double acc = double(a1e_val[bk * nn + ij]);
    for (std::size_t r = 0; r < rank; ++r) {
      acc = fma(double(plr_val[bk * nr + i * rank + r]), double(vk[r * ne + j]), acc);
    }
    lu[ij] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    slogdet_and_inv_warp(ne, lu, piv_scratch + bk * ne, signs_out + bk, logdets_out + bk, minv);
  }
  __syncthreads();
  if (signs_out[bk] == 0.0) {
    if (inverse_out) {
      for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) inverse_out[bk * nn + ij] = T(0);
    }
    for (std::size_t ec = threadIdx.x; ec < D; ec += blockDim.x) dlog_out[bk * D + ec] = 0.0;
    if (threadIdx.x == 0) llog_out[bk] = 0.0;
    return;
  }
  if (inverse_out) {
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      inverse_out[bk * nn + ij] = static_cast<T>(minv[ij]);
    }
  }
  // B = V M^{-1}.
  for (std::size_t ri = threadIdx.x; ri < nr; ri += blockDim.x) {
    const std::size_t r = ri / ne, i = ri % ne;
    double acc = 0.0;
    for (std::size_t j = 0; j < ne; ++j) acc = fma(double(vk[r * ne + j]), minv[j * ne + i], acc);
    bmat[ri] = acc;
  }
  __syncthreads();
  double lap = 0.0;
  for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
    lap = fma(minv[(ij % ne) * ne + ij / ne], double(a1e_lap[bk * nn + ij]), lap);
  }
  for (std::size_t ir = threadIdx.x; ir < nr; ir += blockDim.x) {
    lap = fma(bmat[(ir % rank) * ne + ir / rank], double(plr_lap[bk * nr + ir]), lap);
  }
  for (std::size_t ec = warp; ec < D; ec += blockDim.x / 32) {
    const std::size_t e = ec / 3;
    const T* g = a1e_grad + (((b * 3 + ec % 3) * k_tot + k) * ne + e) * ne;
    const T* dp = plr_grad + ((b * D + ec) * k_tot + k) * nr;
    double trace = 0.0;
    for (std::size_t i = lane; i < ne; i += 32) {
      double h = 0.0, dp_b = 0.0;
      for (std::size_t j = 0; j < ne; ++j) h = fma(double(g[j]), minv[j * ne + i], h);
      for (std::size_t r = 0; r < rank; ++r) dp_b = fma(double(dp[i * rank + r]), bmat[r * ne + e], dp_b);
      lap -= 2.0 * h * dp_b;
      if (i == e) {
        trace = h;
        lap -= h * h;
      }
    }
    if (ne < rank) {
      // Cyclicity gives tr(B dP) = tr(dP B) and tr((B dP)^2) = tr((dP B)^2).
      for (std::size_t ij = lane; ij < nn; ij += 32) {
        const std::size_t i = ij / ne, j = ij % ne;
        if (j < i) continue;
        double cij = 0.0;
        for (std::size_t r = 0; r < rank; ++r) {
          cij = fma(double(dp[i * rank + r]), bmat[r * ne + j], cij);
        }
        if (i == j) {
          trace += cij;
          lap -= cij * cij;
        } else {
          double cji = 0.0;
          for (std::size_t r = 0; r < rank; ++r) {
            cji = fma(double(dp[j * rank + r]), bmat[r * ne + i], cji);
          }
          lap -= 2.0 * cij * cji;
        }
      }
    } else {
      // C = B dP. Each pair contributes C_rs C_sr twice off the diagonal to tr(C^2).
      for (std::size_t rs = lane; rs < rank * rank; rs += 32) {
        const std::size_t r = rs / rank, s = rs % rank;
        if (s < r) continue;
        double crs = 0.0;
        for (std::size_t i = 0; i < ne; ++i) crs = fma(bmat[r * ne + i], double(dp[i * rank + s]), crs);
        if (r == s) {
          trace += crs;
          lap -= crs * crs;
        } else {
          double csr = 0.0;
          for (std::size_t i = 0; i < ne; ++i) csr = fma(bmat[s * ne + i], double(dp[i * rank + r]), csr);
          lap -= 2.0 * crs * csr;
        }
      }
    }
    trace = warp_sum_nf(trace);
    if (lane == 0) dlog_out[bk * D + ec] = trace;
  }
  __shared__ double warp_laps[4];
  lap = warp_sum_nf(lap);
  if (lane == 0) warp_laps[warp] = lap;
  __syncthreads();
  if (threadIdx.x == 0) llog_out[bk] = warp_laps[0] + warp_laps[1] + warp_laps[2] + warp_laps[3];
}

// For M = A + PV, the coordinate derivative of A has only row e nonzero.
// With B = V M^{-1}, H = (dA)_e M^{-1} and C = B dP, the quadratic
// part of the log-determinant Laplacian is H_e^2 + 2 H dP B_:e + tr(C C).
__global__ void rank16_logdet_coord_kernel(std::size_t ne, std::size_t k_tot,
                                           int component, const double* h_rows,
                                           const double* bmat, const double* dp_all,
                                           const double* dp_down, std::size_t n_up,
                                           const double* signs, double* dlog,
                                           double* quadratic) {
  constexpr int rank = 16;
  const std::size_t e = blockIdx.x;
  const std::size_t k = blockIdx.y;
  const std::size_t ec = 3 * e + component;
  const std::size_t idx = k * 3 * ne + ec;
  if (signs[k] == 0.0) {
    if (threadIdx.x == 0) dlog[idx] = quadratic[idx] = 0.0;
    return;
  }
  const int tid = threadIdx.x, r = tid / rank, s = tid % rank;
  // Spin-resolved projections already hold [plane, spin-electron, determinant, rank].
  const std::size_t mr = k_tot * rank;
  auto row = [&](std::size_t i) {
    if (n_up == 0) return dp_all + ((ec * k_tot + k) * ne + i) * rank;
    if (i < n_up) return dp_all + ((ec + 1) * n_up + i) * mr + k * rank;
    return dp_down + ((ec + 1) * (ne - n_up) + i - n_up) * mr + k * rank;
  };
  const double* b = bmat + k * rank * ne;
  const double* h = h_rows + (k * ne + e) * ne;
  __shared__ double c[rank][rank + 1], warp_terms[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (tid < 128) {
    // Four warps form the four 8x8 tiles of C = B dP in IEEE double precision.
    const int warp = tid / 32, lane = tid % 32;
    const int tile_row = (warp / 2) * 8 + lane / 4;
    const int block_col = (warp % 2) * 8;
    double c0 = 0.0, c1 = 0.0;
    for (std::size_t i = lane % 4; i < (ne + 3) / 4 * 4; i += 4) {
      const double av = i < ne ? b[tile_row * ne + i] : 0.0;
      const double bv = i < ne ? row(i)[block_col + lane / 4] : 0.0;
      asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
          "{%0, %1}, {%2}, {%3}, {%0, %1};"
          : "+d"(c0), "+d"(c1) : "d"(av), "d"(bv));
    }
    const int col = block_col + 2 * (lane % 4);
    c[tile_row][col] = c0;
    c[tile_row][col + 1] = c1;
  }
#else
  __shared__ double tile_b[rank][rank + 1], tile_dp[rank][rank];
  double crs = 0.0;
  for (std::size_t start = 0; start < ne; start += rank) {
    tile_b[r][s] = start + s < ne ? b[r * ne + start + s] : 0.0;
    tile_dp[r][s] = start + r < ne ? row(start + r)[s] : 0.0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < rank; ++i) crs = fma(tile_b[r][i], tile_dp[i][s], crs);
    __syncthreads();
  }
  c[r][s] = crs;
#endif
  __syncthreads();
  double q = c[r][s] * c[s][r];
  for (std::size_t i = tid; i < ne; i += blockDim.x) {
    double dp_be = 0.0;
#pragma unroll
    for (int t = 0; t < rank; ++t) dp_be = fma(row(i)[t], b[t * ne + e], dp_be);
    q += 2.0 * h[i] * dp_be;
  }
  q = warp_sum_nf(q);
  if (tid % 32 == 0) warp_terms[tid / 32] = q;
  __syncthreads();
  if (tid == 0) {
    double trace = h[e], total = h[e] * h[e];
#pragma unroll
    for (int t = 0; t < rank; ++t) trace += c[t][t];
#pragma unroll
    for (int t = 0; t < 8; ++t) total += warp_terms[t];
    dlog[idx] = trace;
    quadratic[idx] = total;
  }
}

__global__ void rank16_logdet_laplacian_kernel(std::size_t ne,
                                               const double* inverses, const double* bmat,
                                               const double* lap_a, const double* lap_p,
                                               const double* signs, const double* quadratic,
                                               double* llog) {
  constexpr int rank = 16;
  const std::size_t bk = blockIdx.x;
  const int tid = threadIdx.x;
  if (signs[bk] == 0.0) {
    if (tid == 0) llog[bk] = 0.0;
    return;
  }
  const std::size_t nn = ne * ne, nr = ne * rank;
  const double* inv = inverses + bk * nn;
  const double* b = bmat + bk * nr;
  double lap = 0.0;
  for (std::size_t ij = tid; ij < nn; ij += blockDim.x)
    lap = fma(inv[(ij % ne) * ne + ij / ne], lap_a[bk * nn + ij], lap);
  for (std::size_t ir = tid; ir < nr; ir += blockDim.x)
    lap = fma(b[(ir % rank) * ne + ir / rank], lap_p[bk * nr + ir], lap);
  for (std::size_t ec = tid; ec < 3 * ne; ec += blockDim.x)
    lap -= quadratic[bk * 3 * ne + ec];
  __shared__ double warp_laps[8];
  lap = warp_sum_nf(lap);
  if (tid % 32 == 0) warp_laps[tid / 32] = lap;
  __syncthreads();
  if (tid == 0) {
    double sum = 0.0;
    for (int i = 0; i < 8; ++i) sum += warp_laps[i];
    llog[bk] = sum;
  }
}

template <typename T>
void launch_large_lowrank_jet(CudaContext& ctx, std::size_t batch, std::size_t k_tot,
                              std::size_t ne, std::size_t rank, T* a1e_val,
                              const T* a1e_grad, const T* a1e_lap, const T* plr_val,
                              const T* plr_grad, const T* plr_lap, const T* v,
                              double* signs, double* logs, double* dlog, double* llog,
                              std::size_t n_up, T* inverse_out = nullptr) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t matrices = batch * k_tot;
  const std::size_t nn = ne * ne, nr = ne * rank;
  if constexpr (std::is_same_v<T, double>) {
    if (ne > 108 && rank == 16) {
      assemble_lowrank_A_kernel<T><<<static_cast<unsigned int>((matrices * nn + 255) / 256),
                                     256, 0, ctx.stream()>>>(
          batch, k_tot, ne, rank, nullptr, plr_val, v, a1e_val);
      double* inv = inverse_out ? inverse_out : ctx.arena().alloc<double>(matrices * nn);
      large_fp64_slogdet_inverse(ctx, ctx.arena(), matrices, ne, a1e_val, signs, logs, inv, 0.0);
      double* bmat = ctx.arena().alloc<double>(matrices * nr);
      double* quadratic = ctx.arena().alloc<double>(matrices * 3 * ne);
      double* h = ctx.arena().alloc<double>(k_tot * nn);
      for (std::size_t walker = 0; walker < batch; ++walker) {
        const std::size_t bk = walker * k_tot;
        blas::gemm_strided_batched<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
            rank, ne, ne, 1.0, v, ne, nr, inv + bk * nn, ne, nn, 0.0, bmat + bk * nr,
            ne, nr, k_tot);
        const std::size_t spin_planes = (3 * ne + 2) * k_tot * rank;
        const double* dp_first = n_up ? plr_grad + walker * spin_planes * n_up
                                      : plr_grad + bk * 3 * ne * nr;
        const double* dp_second = n_up
            ? plr_grad + batch * spin_planes * n_up + walker * spin_planes * (ne - n_up)
            : nullptr;
        // Stack all electrons' one-electron derivative rows for each Cartesian component.
        for (int component = 0; component < 3; ++component) {
          const double* g = a1e_grad + (walker * 3 + component) * k_tot * nn;
          blas::gemm_strided_batched<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
              ne, ne, ne, 1.0, g, ne, nn, inv + bk * nn, ne, nn, 0.0, h, ne, nn, k_tot);
          rank16_logdet_coord_kernel<<<dim3(ne, k_tot), 256, 0, ctx.stream()>>>(
              ne, k_tot, component, h, bmat + bk * nr, dp_first, dp_second, n_up,
              signs + bk, dlog + bk * 3 * ne, quadratic + bk * 3 * ne);
        }
      }
      rank16_logdet_laplacian_kernel<<<static_cast<unsigned int>(matrices), 256, 0, ctx.stream()>>>(
          ne, inv, bmat, a1e_lap, plr_lap, signs, quadratic, llog);
      return;
    }
  }
  const std::size_t stride = 2 * nn + nr;
  double* scratch = ctx.arena().alloc<double>(matrices * stride);
  int* piv = ctx.arena().alloc<int>(matrices * ne);
  lowrank_slogdet_jet_fallback_kernel<T><<<static_cast<unsigned int>(matrices), 128, 0, ctx.stream()>>>(
      k_tot, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap, v, scratch,
      piv, signs, logs, dlog, llog, inverse_out);
}

template <typename T>
__global__ void build_nj_pctx_8p_upair_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t n_upairs,
                                              std::size_t d_u,
                                              ConstDeviceJetView<T> pair_rbf_8p_u,
                                              ConstDeviceJetView<T> u_5p,
                                              DeviceJetView<T> pctx_8p_u,
                                              std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  if (idx >= B_c * n_upairs * pair_in) return;
  const std::size_t c = idx % pair_in;
  const std::size_t up_tot = idx / pair_in;
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up_local = up_tot % n_upairs;
  const std::size_t col_off = up_local * pair_in + c;

  if (c < kPairFeatDim) {
    const std::size_t src_off = up_local * kPairFeatDim + c;
    pctx_8p_u.val_ptr(b)[col_off] = pair_rbf_8p_u.val_ptr(b)[src_off];
    pctx_8p_u.lap_ptr(b)[col_off] = pair_rbf_8p_u.lap_ptr(b)[src_off];
#pragma unroll
    for (std::size_t pl = 0; pl < 6; ++pl) {
      pctx_8p_u.grad_ptr(b, pl)[col_off] = pair_rbf_8p_u.grad_ptr(b, pl)[src_off];
    }
    return;
  }

  std::size_t i = 0, j = 0;
  unpack_upair_dev(up_offset + up_local, ne, i, j);
  if (c < kPairFeatDim + d_u) {
    const std::size_t uc = c - kPairFeatDim;
    const std::size_t io = i * d_u + uc;
    const std::size_t jo = j * d_u + uc;
    pctx_8p_u.val_ptr(b)[col_off] = T(0.5) * (u_5p.val_ptr(b)[io] + u_5p.val_ptr(b)[jo]);
    pctx_8p_u.lap_ptr(b)[col_off] = T(0.5) * (u_5p.lap_ptr(b)[io] + u_5p.lap_ptr(b)[jo]);
#pragma unroll
    for (std::size_t a = 0; a < 3; ++a) {
      pctx_8p_u.grad_ptr(b, a)[col_off] = T(0.5) * u_5p.grad_ptr(b, a)[io];
      pctx_8p_u.grad_ptr(b, 3 + a)[col_off] = T(0.5) * u_5p.grad_ptr(b, a)[jo];
    }
  } else {
    const std::size_t uc = c - kPairFeatDim - d_u;
    const std::size_t io = i * d_u + uc;
    const std::size_t jo = j * d_u + uc;
    const T diff = u_5p.val_ptr(b)[io] - u_5p.val_ptr(b)[jo];
    pctx_8p_u.val_ptr(b)[col_off] = T(0.5) * diff * diff;
    T g2 = T(0);
#pragma unroll
    for (std::size_t a = 0; a < 3; ++a) {
      const T gi = u_5p.grad_ptr(b, a)[io];
      const T gj = u_5p.grad_ptr(b, a)[jo];
      g2 = nf_fma(gi, gi, nf_fma(gj, gj, g2));
      pctx_8p_u.grad_ptr(b, a)[col_off] = diff * gi;
      pctx_8p_u.grad_ptr(b, 3 + a)[col_off] = -diff * gj;
    }
    pctx_8p_u.lap_ptr(b)[col_off] = nf_fma(diff, u_5p.lap_ptr(b)[io] - u_5p.lap_ptr(b)[jo], g2);
  }
}

// Unordered-pair 8-plane Neural Jastrow damped-tanh Jet accumulation (`0 <= i < j < ne`, no `0.5` factor!):
template <typename T>
__global__ void nj_damped_tanh_jet_accum_upair_kernel(std::size_t B_c,
                                                      std::size_t ne,
                                                      std::size_t n_upairs,
                                                      T scale,
                                                      net::PairDamping<T> damping,
                                                      const T* d_R,
                                                      const T* d_metric,
                                                      ConstDeviceJetView<T> z_8p_u,
                                                      T* log_abs_io,
                                                      T* grad_r_io,
                                                      T* lap_r_io) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t D = 3 * ne;

  constexpr std::size_t kMaxNjNe = 128;
  const bool use_smem = (ne <= kMaxNjNe);
  __shared__ T grad_smem[3 * kMaxNjNe];
  __shared__ T s_val[4];
  __shared__ T s_lap[4];
  if (use_smem && grad_r_io != nullptr) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) grad_smem[d] = T(0);
  }
  __syncthreads();

  T j_val = T(0), j_lap = T(0);
  T Ji[3][3], Jj[3][3];
  for (std::size_t up = static_cast<std::size_t>(tid); up < n_upairs; up += 128) {
    std::size_t i = 0, j = 0;
    unpack_upair_dev(up, ne, i, j);
    const T* ri = d_R + (b * ne + i) * 3;
    const T* rj = d_R + (b * ne + j) * 3;
    const T v[3] = {rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]};
    const T u_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const auto radial = damping.eval(scale, u_sq);
    const T gd = radial.value;
    const T g1 = radial.first;
    const T g2 = radial.second;

    get_pair_jac_T<T>(b, i, j, ne, d_metric, Ji, Jj);
    T du_i[3] = {T(0), T(0), T(0)}, du_j[3] = {T(0), T(0), T(0)};
    T du_lap = T(0), du_sq = T(0);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      T gi = T(0), gj = T(0);
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        gi = nf_fma(v[a], Ji[c][a], gi);
        gj = nf_fma(v[a], Jj[c][a], gj);
        du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
      }
      du_i[c] = T(2) * gi;
      du_j[c] = T(2) * gj;
      du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
    }
    const T g_lap = nf_fma(g1, du_lap, g2 * du_sq);

    const T tv = nf_tanh(z_8p_u.val_ptr(b)[up]);
    const T t1 = T(1) - tv * tv;
    const T t2 = T(-2) * tv * t1;
    T z_g2 = T(0), g_t_dot = T(0);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const T gji = g1 * du_i[c];
      const T gjj = g1 * du_j[c];
      const T zji = z_8p_u.grad_ptr(b, static_cast<std::size_t>(c))[up];
      const T zjj = z_8p_u.grad_ptr(b, 3 + static_cast<std::size_t>(c))[up];
      const T tji = t1 * zji;
      const T tjj = t1 * zjj;
      z_g2 += zji * zji + zjj * zjj;
      g_t_dot += gji * tji + gjj * tjj;
      if (grad_r_io != nullptr) {
        const T di = gji * tv + gd * tji;
        const T dj = gjj * tv + gd * tjj;
        if (use_smem) {
          atomicAdd(&grad_smem[i * 3 + static_cast<std::size_t>(c)], di);
          atomicAdd(&grad_smem[j * 3 + static_cast<std::size_t>(c)], dj);
        } else {
          atomicAdd(&grad_r_io[b * D + i * 3 + static_cast<std::size_t>(c)], di);
          atomicAdd(&grad_r_io[b * D + j * 3 + static_cast<std::size_t>(c)], dj);
        }
      }
    }
    const T t_lap = nf_fma(t1, z_8p_u.lap_ptr(b)[up], t2 * z_g2);
    j_val += gd * tv;
    j_lap += g_lap * tv + gd * t_lap + T(2) * g_t_dot;
  }

  j_val = warp_sum_nf<T>(j_val);
  j_lap = warp_sum_nf<T>(j_lap);
  if ((tid & 31) == 0) {
    s_val[tid >> 5] = j_val;
    s_lap[tid >> 5] = j_lap;
  }
  __syncthreads();
  if (tid == 0) {
    if (log_abs_io != nullptr) log_abs_io[b] += s_val[0] + s_val[1] + s_val[2] + s_val[3];
    if (lap_r_io != nullptr) lap_r_io[b] += s_lap[0] + s_lap[1] + s_lap[2] + s_lap[3];
  }
  if (use_smem && grad_r_io != nullptr) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
      grad_r_io[b * D + d] += grad_smem[d];
    }
  }
}

template <typename T>
__global__ void combine_logsumexp_jet_warp_kernel(std::size_t B_c,
                                                  std::size_t k_tot,
                                                  std::size_t K_det,
                                                  std::size_t D,
                                                  const T* positions,
                                                  const double* signs_k,
                                                  const double* logdets_k,
                                                  const double* dlog_k,
                                                  const double* llog_k,
                                                  double state_scale,
                                                  T* sign_out,
                                                  T* log_abs_out,
                                                  T* grad_r_out,
                                                  T* lap_r_out,
                                                  std::size_t state_idx = 0,
                                                  double* weights = nullptr,
                                                  T* det_sign = nullptr,
                                                  T* det_log = nullptr,
                                                  const T* det_log_weights = nullptr) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (b >= B_c) return;

  // A non-finite walker is not an ordinary singular Slater matrix. In
  // particular, no post-determinant Jastrow may be present to propagate NaN.
  bool invalid = false;
  for (std::size_t i = lane; i < D; i += 32) invalid |= !isfinite(positions[b * D + i]);
  if (__any_sync(kFullMask, invalid)) {
    if (lane == 0) {
      if (sign_out) sign_out[b] = T(0);
      if (log_abs_out) log_abs_out[b] = T(NAN);
      if (lap_r_out) lap_r_out[b] = T(NAN);
      if (det_sign) det_sign[b] = T(0);
      if (det_log) det_log[b] = T(NAN);
    }
    if (grad_r_out) {
      for (std::size_t i = lane; i < D; i += 32) grad_r_out[b * D + i] = T(NAN);
    }
    if (weights) {
      for (std::size_t k = lane; k < k_tot; k += 32) weights[b * k_tot + k] = 0.0;
    }
    return;
  }
  const std::size_t k_base = state_idx * K_det;
  const std::size_t k0 = b * k_tot + k_base;
  double w_bar = 0.0;
  if (det_log_weights != nullptr && K_det > 0) {
    double w_loc = 0.0;
    for (std::size_t k = lane; k < K_det; k += 32) {
      w_loc += static_cast<double>(det_log_weights[k_base + k]);
    }
    w_bar = warp_sum_nf<double>(w_loc) / static_cast<double>(K_det);
  }
  double loc_max = -INFINITY;
  for (std::size_t k = lane; k < K_det; k += 32) {
    const double raw_ld = logdets_k[k0 + k];
    const double eff_ld =
        (det_log_weights != nullptr && isfinite(raw_ld))
            ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
            : raw_ld;
    if (eff_ld > loc_max) loc_max = eff_ld;
  }
  const double max_ld = warp_max_nf<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld =
            (det_log_weights != nullptr)
                ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                : raw_ld;
        loc_sum += signs_k[k0 + k] * exp(eff_ld - max_ld);
      }
    }
  }
  const double sum_s = warp_sum_nf<double>(loc_sum);

  if (lane == 0) {
    const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    const double la = ((sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld)) + state_scale;
    if (det_sign) det_sign[b] = static_cast<T>(sgn);
    if (det_log) det_log[b] = static_cast<T>(la);
    if (sign_out) sign_out[b] = static_cast<T>(sgn);
    if (log_abs_out) log_abs_out[b] = static_cast<T>(la);
  }

  if (weights) {
    for (std::size_t k = lane; k < k_tot; k += 32) {
      const std::size_t m = b * k_tot + k;
      if (k >= k_base && k < k_base + K_det && sum_s != 0.0 && isfinite(max_ld) &&
          isfinite(logdets_k[m])) {
        const double eff_ld =
            (det_log_weights != nullptr)
                ? (logdets_k[m] + (static_cast<double>(det_log_weights[k]) - w_bar))
                : logdets_k[m];
        weights[m] = signs_k[m] * exp(eff_ld - max_ld) / sum_s;
      } else {
        weights[m] = 0.0;
      }
    }
  }

  if (sum_s == 0.0 || !isfinite(max_ld)) {
    if (grad_r_out) {
      for (std::size_t ec = lane; ec < D; ec += 32) grad_r_out[b * D + ec] = T(0);
    }
    if (lap_r_out && lane == 0) lap_r_out[b] = T(0);
    return;
  }

  const double inv_s = 1.0 / sum_s;
  constexpr std::size_t kMaxCachedDet = 64;
  __shared__ double s_wk[4][kMaxCachedDet];
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  if (K_det <= kMaxCachedDet) {
    for (std::size_t k = static_cast<std::size_t>(lane); k < K_det; k += 32) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld =
            (det_log_weights != nullptr)
                ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                : raw_ld;
        s_wk[wid][k] = signs_k[k0 + k] * exp(eff_ld - max_ld) * inv_s;
      } else {
        s_wk[wid][k] = 0.0;
      }
    }
    __syncwarp();
  }

  double loc_diff_g2 = 0.0;
  for (std::size_t ec = lane; ec < D; ec += 32) {
    double g_ec = 0.0;
    if (K_det <= kMaxCachedDet) {
      for (std::size_t k = 0; k < K_det; ++k) {
        g_ec = fma(s_wk[wid][k], dlog_k[(k0 + k) * D + ec], g_ec);
      }
      if (grad_r_out) grad_r_out[b * D + ec] = static_cast<T>(g_ec);
      if (lap_r_out) {
        for (std::size_t k = 0; k < K_det; ++k) {
          const double diff = dlog_k[(k0 + k) * D + ec] - g_ec;
          loc_diff_g2 = fma(s_wk[wid][k], diff * diff, loc_diff_g2);
        }
      }
    } else {
      for (std::size_t k = 0; k < K_det; ++k) {
        const double raw_ld = logdets_k[k0 + k];
        const double eff_ld =
            (det_log_weights != nullptr && isfinite(raw_ld))
                ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                : raw_ld;
        const double wk = isfinite(raw_ld) ? (signs_k[k0 + k] * exp(eff_ld - max_ld) * inv_s) : 0.0;
        g_ec = fma(wk, dlog_k[(k0 + k) * D + ec], g_ec);
      }
      if (grad_r_out) grad_r_out[b * D + ec] = static_cast<T>(g_ec);
      if (lap_r_out) {
        for (std::size_t k = 0; k < K_det; ++k) {
          const double raw_ld = logdets_k[k0 + k];
          const double eff_ld =
              (det_log_weights != nullptr && isfinite(raw_ld))
                  ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                  : raw_ld;
          const double wk = isfinite(raw_ld) ? (signs_k[k0 + k] * exp(eff_ld - max_ld) * inv_s) : 0.0;
          const double diff = dlog_k[(k0 + k) * D + ec] - g_ec;
          loc_diff_g2 = fma(wk, diff * diff, loc_diff_g2);
        }
      }
    }
  }

  if (lap_r_out) {
    const double sum_diff_g2 = warp_sum_nf<double>(loc_diff_g2);
    double loc_lap = 0.0;
    for (std::size_t k = lane; k < K_det; k += 32) {
      double wk = 0.0;
      if (K_det <= kMaxCachedDet) {
        wk = s_wk[wid][k];
      } else if (isfinite(logdets_k[k0 + k])) {
        const double eff_ld =
            (det_log_weights != nullptr)
                ? (logdets_k[k0 + k] + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                : logdets_k[k0 + k];
        wk = signs_k[k0 + k] * exp(eff_ld - max_ld) * inv_s;
      }
      loc_lap = fma(wk, llog_k[k0 + k], loc_lap);
    }
    const double lap_tot = warp_sum_nf<double>(loc_lap) + sum_diff_g2;
    if (lane == 0) lap_r_out[b] = static_cast<T>(lap_tot);
  }
}

// =============================================================================
// 3. Reverse-Mode VJP Kernels (Parameter VJP & Fast O(1)-Plane Coordinate VJP!)
// =============================================================================

template <typename T>
__global__ void rmsnorm_vjp_tokens_warp_kernel(const T* X,
                                               const T* scale,
                                               const T* dY,
                                               T* dX,
                                               T* dy_yu_out,
                                               std::size_t rows,
                                               std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0) return;

  const T* xr = X + row * C;
  const T* dyr = dY + row * C;
  T* dxr = dX + row * C;
  T* dsr = dy_yu_out ? (dy_yu_out + row * C) : nullptr;
  const T inv_c = T(1) / static_cast<T>(C);

  T ms = T(0);
  for (std::size_t c = lane; c < C; c += 32) {
    const T xv = xr[c];
    ms = nf_fma(xv, xv, ms);
  }
  const T s = nf_rsqrt(warp_sum_nf<T>(ms) * inv_c + static_cast<T>(kRmsNormEps));

  T dot = T(0);
  for (std::size_t c = lane; c < C; c += 32) {
    const T yu = xr[c] * s;
    const T dy = dyr[c];
    if (dsr) dsr[c] = dy * yu;
    dot = nf_fma(dy * scale[c], yu, dot);
  }
  const T coeff = warp_sum_nf<T>(dot) * inv_c;
  for (std::size_t c = lane; c < C; c += 32) {
    const T yu = xr[c] * s;
    dxr[c] = s * (dyr[c] * scale[c] - yu * coeff);
  }
}

template <typename T>
__global__ void reduce_scale_per_walker_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t C,
                                               const T* per_token_ds,
                                               T* ds_per_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C) return;
  const std::size_t b = idx / C;
  const std::size_t c = idx % C;
  T sum = T(0);
  for (std::size_t i = 0; i < ne; ++i) sum += per_token_ds[(b * ne + i) * C + c];
  ds_per_b_out[idx] = sum;
}

template <typename T>
__global__ void g0_scale_vjp_kernel(std::size_t B_c,
                                    std::size_t ne,
                                    std::size_t d_g,
                                    const T* g0,
                                    const T* g0_scale,
                                    const T* dg,
                                    T* dg0_acc,
                                    T* dgs_per_tok) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_g) return;
  const std::size_t c = idx % d_g;
  const T d = dg[idx];
  if (dgs_per_tok) dgs_per_tok[idx] = d * g0[idx];
  dg0_acc[idx] = nf_fma(d, g0_scale[c], dg0_acc[idx]);
}

template <typename T>
__device__ T attention_value_dot(const T* d_out, const T* value, std::size_t channels) {
  T dot = T(0);
  if constexpr (std::is_same_v<T, float>) {
    if (channels == 16) {
#pragma unroll
      for (int d = 0; d < 16; d += 4) {
        const float4 v = *reinterpret_cast<const float4*>(value + d);
        dot = nf_fma(d_out[d], v.x, dot);
        dot = nf_fma(d_out[d + 1], v.y, dot);
        dot = nf_fma(d_out[d + 2], v.z, dot);
        dot = nf_fma(d_out[d + 3], v.w, dot);
      }
      return dot;
    }
  }
  for (std::size_t d = 0; d < channels; ++d) dot = nf_fma(d_out[d], value[d], dot);
  return dot;
}

// Dynamic-smem warp-collaborative attention VJP (`1` warp per `(b, h, i)`, works for ALL `ne` including 60e/70e!):
template <typename T>
__global__ void biased_attn_vjp_dbias_dq_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t H,
                                                std::size_t qk_dim,
                                                std::size_t v_dim,
                                                const T* K,
                                                const T* V,
                                                const T* P_probs,
                                                const T* dOut,
                                                T inv_sqrt_qk,
                                                T* dBias_out,
                                                T* dQ_out) {
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(wid);
  if (idx >= B_c * H * ne) return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const T* p_row = P_probs + ((b * H + h) * ne + i) * ne;
  const T* doi = dOut + (b * ne + i) * d_v + h * v_dim;

  extern __shared__ unsigned char smem_raw[];
  T* s_base = reinterpret_cast<T*>(smem_raw);
  const std::size_t stride_w = ne + v_dim;
  T* dp_s = s_base + static_cast<std::size_t>(wid) * stride_w;
  T* doi_s = dp_s + ne;

  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    doi_s[d] = doi[d];
  }
  __syncwarp();

  T dot_p_loc = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* vj = V + (b * ne + j) * d_v + h * v_dim;
    const T dp = attention_value_dot(doi_s, vj, v_dim);
    dp_s[j] = dp;
    dot_p_loc = nf_fma(p_row[j], dp, dot_p_loc);
  }
  const T dot_p = warp_sum_nf<T>(dot_p_loc);

  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T dz = p_row[j] * (dp_s[j] - dot_p);
    dBias_out[((b * ne + i) * ne + j) * H + h] = dz;
    dp_s[j] = dz * inv_sqrt_qk;
  }
  __syncwarp();

  T* dqi = dQ_out + (b * ne + i) * d_qk + h * qk_dim;
  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = nf_fma(dp_s[j], K[(b * ne + j) * d_qk + h * qk_dim + m], acc);
    }
    dqi[m] = acc;
  }
}

template <typename T>
__global__ void biased_attn_vjp_dk_dv_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t H,
                                             std::size_t qk_dim,
                                             std::size_t v_dim,
                                             const T* Q,
                                             const T* P_probs,
                                             const T* dBias,
                                             const T* dOut,
                                             T* dK_out,
                                             T* dV_out) {
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(wid);
  if (idx >= B_c * H * ne) return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;

  extern __shared__ unsigned char smem_raw[];
  T* s_base = reinterpret_cast<T*>(smem_raw);
  T* dz_s = s_base + static_cast<std::size_t>(wid) * (2 * ne);
  T* p_s = dz_s + ne;

  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    dz_s[i] = dBias[((b * ne + i) * ne + j) * H + h];
    p_s[i] = P_probs[((b * H + h) * ne + i) * ne + j];
  }
  __syncwarp();

  T* dkj = dK_out + (b * ne + j) * d_qk + h * qk_dim;
  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T acc = T(0);
    for (std::size_t i = 0; i < ne; ++i) {
      acc = nf_fma(dz_s[i], Q[(b * ne + i) * d_qk + h * qk_dim + m], acc);
    }
    dkj[m] = acc;
  }
  T* dvj = dV_out + (b * ne + j) * d_v + h * v_dim;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = T(0);
    for (std::size_t i = 0; i < ne; ++i) {
      acc = nf_fma(p_s[i], dOut[(b * ne + i) * d_v + h * v_dim + d], acc);
    }
    dvj[d] = acc;
  }
}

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
                                 T* dV_out) {
  const std::size_t bhi = B_c * H * ne;
  if (bhi == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((bhi + 3) / 4);
  const std::size_t smem_dq = 4 * (ne + v_dim) * sizeof(T);
  const std::size_t smem_dk = 4 * (2 * ne) * sizeof(T);
  biased_attn_vjp_dbias_dq_kernel<T><<<blocks, 128, smem_dq, ctx.stream()>>>(
      B_c, ne, H, qk_dim, v_dim, K, V, P_probs, dOut, inv_sqrt_qk, dBias_out, dQ_out);
  biased_attn_vjp_dk_dv_kernel<T><<<blocks, 128, smem_dk, ctx.stream()>>>(
      B_c, ne, H, qk_dim, v_dim, Q, P_probs, dBias_out, dOut, dK_out, dV_out);
}

// Pack `dB[b, i, j, h] + dB[b, j, i, h]` (`0 <= i < j < ne`) into `d_b_u_all[b * n_upairs + up, bias_col0 + h]`:
template <typename T>
__global__ void pack_dbias_to_upair_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t n_upairs,
                                           std::size_t H,
                                           const T* dB_ordered,
                                           T* d_b_u_all,
                                           std::size_t bias_ld,
                                           std::size_t bias_col0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_upairs * H) return;
  const std::size_t h = idx % H;
  const std::size_t up_tot = idx / H;
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_tot % n_upairs;
  std::size_t i = 0, j = 0;
  unpack_upair_dev(up, ne, i, j);
  const T db_ij = dB_ordered[((b * ne + i) * ne + j) * H + h];
  const T db_ji = dB_ordered[((b * ne + j) * ne + i) * H + h];
  d_b_u_all[up_tot * bias_ld + bias_col0 + h] = db_ij + db_ji;
}

template <typename T>
__global__ void lowrank_dP_kernel(std::size_t B_c,
                                  std::size_t k_tot,
                                  std::size_t ne,
                                  std::size_t rank,
                                  const T* dA,
                                  const T* v_mat,
                                  T* dP_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_tot * ne * rank) return;
  const std::size_t r = idx % rank;
  std::size_t rem = idx / rank;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;

  const T* dAi = dA + ((b * k_tot + k) * ne + i) * ne;
  const T* vkr = v_mat + (k * rank + r) * ne;
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) acc = nf_fma(dAi[j], vkr[j], acc);
  dP_out[idx] = acc;
}

template <typename T>
__global__ void gather_dorb_channel_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t ns,
                                           std::size_t s0,
                                           std::size_t k_tot,
                                           std::size_t M,
                                           const T* src_b_k_n_m,
                                           T* dst_bns_km) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t km = k_tot * M;
  if (idx >= B_c * ns * km) return;
  const std::size_t col = idx % km;
  std::size_t rem = idx / km;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / M;
  const std::size_t m = col % M;
  dst_bns_km[idx] = src_b_k_n_m[((b * k_tot + k) * ne + (s0 + il)) * M + m];
}

template <typename T>
__global__ void scatter_add_spin_dx_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t ns,
                                           std::size_t s0,
                                           std::size_t C,
                                           const T* src_bns_c,
                                           T* dst_bne_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  dst_bne_c[(b * ne + (s0 + il)) * C + c] += src_bns_c[idx];
}

template <typename T>
__global__ void gather_spin_rows_kernel(std::size_t B_c,
                                        std::size_t ne,
                                        std::size_t ns,
                                        std::size_t s0,
                                        std::size_t C,
                                        const T* src_bne_c,
                                        T* dst_bns_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  dst_bns_c[idx] = src_bne_c[(b * ne + (s0 + il)) * C + c];
}

template <typename T>
__global__ void nj_dpctx_to_du_kernel(std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t d_u,
                                      const T* u_ctx,
                                      const T* dpctx,
                                      T* du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u) return;
  const std::size_t c = idx % d_u;
  std::size_t rem = idx / d_u;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const T ui = u_ctx[(b * ne + i) * d_u + c];
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) {
    if (j == i) continue;
    const T uj = u_ctx[(b * ne + j) * d_u + c];
    const std::size_t p_ij = (b * ne + i) * ne + j;
    const T ds_ij = dpctx[p_ij * pair_in + kPairFeatDim + c];
    const T dq_ij = dpctx[p_ij * pair_in + kPairFeatDim + d_u + c];
    acc += T(0.5) * ds_ij + dq_ij * (ui - uj);
    const std::size_t p_ji = (b * ne + j) * ne + i;
    const T ds_ji = dpctx[p_ji * pair_in + kPairFeatDim + c];
    const T dq_ji = dpctx[p_ji * pair_in + kPairFeatDim + d_u + c];
    acc += T(0.5) * ds_ji - dq_ji * (uj - ui);
  }
  du_out[idx] = acc;
}

// Each warp contracts one nucleus and electron over orbital channels. Keep the
// warp sum and the subsequent accumulation over nuclei in their original order.
template <typename T>
__global__ void iso_env_atom_vjp_kernel(std::size_t rows, std::size_t ne,
                                         std::size_t s0, std::size_t ns, std::size_t na,
                                         std::size_t channels, const T* o, const T* dy,
                                         const T* pi, const T* sigma, ConstDeviceJetView<T> rae,
                                         T* radial) {
  const std::size_t pair = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (pair >= rows * na) return;
  const std::size_t row = pair / na;
  const std::size_t atom = pair % na;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  const T r = rae.val_ptr(be)[atom];
  const int lane = threadIdx.x & 31;
  T sum = T(0);
  for (std::size_t m = lane; m < channels; m += 32) {
    const T de = dy[row * channels + m] * o[row * channels + m];
    const T sig = sigma[atom * channels + m];
    sum = nf_fma(de, -sig * pi[atom * channels + m] * nf_exp(-sig * r), sum);
  }
  sum = warp_sum_nf(sum);
  if (lane == 0) radial[pair] = sum;
}

template <typename T>
__global__ void apply_iso_env_vjp_kernel(std::size_t ne, std::size_t s0, std::size_t ns,
                                         std::size_t na, std::size_t channels,
                                         const T* env, const T* dy, T* dx,
                                         ConstDeviceJetView<T> rae, const T* radial, T* grad) {
  const std::size_t row = blockIdx.x;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  for (std::size_t m = threadIdx.x; m < channels; m += blockDim.x) {
    dx[row * channels + m] = dy[row * channels + m] * env[row * channels + m];
  }
  if (threadIdx.x < 3 && radial) {
    const T* dr = rae.grad_ptr(be, threadIdx.x);
    T sum = T(0);
    for (std::size_t atom = 0; atom < na; ++atom) {
      sum = nf_fma(radial[row * na + atom], dr[atom], sum);
    }
    grad[be * 3 + threadIdx.x] += sum;
  }
}

// For the first-order coordinate path, evaluate each isotropic
// orbital envelope and its three Cartesian derivatives in the same atom loop.
template <typename T>
__global__ void iso_env_value_and_coord_kernel(std::size_t rows, std::size_t ne, std::size_t s0,
                                               std::size_t ns, std::size_t na, std::size_t channels,
                                               const T* pi, const T* sigma, ConstDeviceJetView<T> rae,
                                               T* value, T* coord) {
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= rows * channels) return;
  const std::size_t row = q / channels;
  const std::size_t m = q % channels;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  const T* r = rae.val_ptr(be);
  const T* dr0 = rae.grad_ptr(be, 0);
  const T* dr1 = rae.grad_ptr(be, 1);
  const T* dr2 = rae.grad_ptr(be, 2);
  T v = T(0), d0 = T(0), d1 = T(0), d2 = T(0);
  for (std::size_t atom = 0; atom < na; ++atom) {
    const std::size_t pm = atom * channels + m;
    const T s = sigma[pm];
    const T weight = pi[pm];
    const T e = nf_exp(-s * r[atom]);
    v = nf_fma(weight, e, v);
    const T radial = (-s * weight) * e;
    d0 = nf_fma(radial, dr0[atom], d0);
    d1 = nf_fma(radial, dr1[atom], d1);
    d2 = nf_fma(radial, dr2[atom], d2);
  }
  value[q] = v;
  const std::size_t base = row * 3 * channels + m;
  coord[base] = d0;
  coord[base + channels] = d1;
  coord[base + 2 * channels] = d2;
}

template <typename T>
__global__ void apply_cached_iso_env_coord_kernel(std::size_t ne, std::size_t s0, std::size_t ns,
                                                  std::size_t channels, const T* o, const T* env,
                                                  const T* coord, const T* dy, T* dx, T* grad) {
  const std::size_t row = blockIdx.x;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  const std::size_t offset = row * channels;
  const T* v = coord + 3 * offset;
  T d0 = T(0), d1 = T(0), d2 = T(0);
  for (std::size_t m = threadIdx.x; m < channels; m += blockDim.x) {
    const T weight = dy[offset + m] * o[offset + m];
    dx[offset + m] = dy[offset + m] * env[offset + m];
    d0 = nf_fma(weight, v[m], d0);
    d1 = nf_fma(weight, v[channels + m], d1);
    d2 = nf_fma(weight, v[2 * channels + m], d2);
  }
  __shared__ T totals[3][4];
  const int lane = threadIdx.x & 31;
  d0 = warp_sum_nf(d0);
  d1 = warp_sum_nf(d1);
  d2 = warp_sum_nf(d2);
  if (lane == 0) {
    const int warp = threadIdx.x / 32;
    totals[0][warp] = d0;
    totals[1][warp] = d1;
    totals[2][warp] = d2;
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    const T* partial = totals[threadIdx.x];
    grad[3 * be + threadIdx.x] += (partial[0] + partial[1]) + (partial[2] + partial[3]);
  }
}

template <typename T>
void launch_iso_env_coord_vjp(CudaContext& ctx, DeviceArena& arena, std::size_t B_c,
                              std::size_t ne, std::size_t s0, std::size_t ns, std::size_t na,
                              std::size_t channels, bool null_env, const T* o, const T* env,
                              const T* dy, T* dx, const T* pi, const T* sigma,
                              ConstDeviceJetView<T> rae, T* grad) {
  const std::size_t rows = B_c * ns;
  if (null_env) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx, dy, rows * channels * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    return;
  }
  DeviceArenaScope scratch(arena);
  T* radial = nullptr;
  if (na && grad) {
    radial = arena.alloc<T>(rows * na);
    iso_env_atom_vjp_kernel<T><<<static_cast<unsigned int>((rows * na + 3) / 4), 128, 0, ctx.stream()>>>(
        rows, ne, s0, ns, na, channels, o, dy, pi, sigma, rae, radial);
  }
  apply_iso_env_vjp_kernel<T><<<static_cast<unsigned int>(rows), 128, 0, ctx.stream()>>>(
      ne, s0, ns, na, channels, env, dy, dx, rae, radial, grad);
}

template <typename T>
__global__ void nj_dpctx_upair_to_du_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t n_upairs,
                                            std::size_t d_u,
                                            const T* u_ctx,
                                            const T* dpctx_u,
                                            T* du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u) return;
  const std::size_t c = idx % d_u;
  std::size_t rem = idx / d_u;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const T ui = u_ctx[(b * ne + i) * d_u + c];
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) {
    if (j == i) continue;
    const std::size_t a = (i < j) ? i : j;
    const std::size_t b_e = (i < j) ? j : i;
    const std::size_t up = b * n_upairs + upair_index_dev(a, b_e, ne);
    const T uj = u_ctx[(b * ne + j) * d_u + c];
    const T ds = dpctx_u[up * pair_in + kPairFeatDim + c];
    const T dq = dpctx_u[up * pair_in + kPairFeatDim + d_u + c];
    acc += T(0.5) * ds + dq * (ui - uj);
  }
  du_out[idx] = acc;
}

template <typename T>
__global__ void copy_dpctx_pair_f_kernel(std::size_t n_rows,
                                         std::size_t pair_in,
                                         const T* dpctx,
                                         T* d_pair_f) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_rows * kPairFeatDim) return;
  const std::size_t r = idx / kPairFeatDim;
  const std::size_t c = idx % kPairFeatDim;
  d_pair_f[idx] = dpctx[r * pair_in + c];
}

// 1-warp-per-(b, i) fused coordinate VJP contraction over unordered pairs (`0 <= a < b_e < ne`):
template <typename T>
__global__ void accum_nf_coord_vjp_upair_warp_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t n_upairs,
                                                     std::size_t d1_in,
                                                     const T* d_R,
                                                     const T* d_spins,
                                                     const T* d_metric,
                                                     ConstDeviceJetView<T> feat_5p,
                                                     const T* d_feat,
                                                     const T* pair_d1_u,
                                                     const T* d_pair_f_u,
                                                     bool nj_enabled,
                                                     T nj_scale,
                                                     net::PairDamping<T> damping,
                                                     const T* nj_z_u,
                                                     T* grad_r_acc) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (bi >= B_c * ne) return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t d_in = d1_in + 1;

  T g1e_0 = T(0), g1e_1 = T(0), g1e_2 = T(0);
  if (d1_in > 0 && d_feat != nullptr) {
    const T* df_i = d_feat + bi * d1_in;
    const T* fg0 = feat_5p.grad_ptr(b, 0) + i * d_in;
    const T* fg1 = feat_5p.grad_ptr(b, 1) + i * d_in;
    const T* fg2 = feat_5p.grad_ptr(b, 2) + i * d_in;
    for (std::size_t c = lane; c < d1_in; c += 32) {
      const T df = df_i[c];
      g1e_0 = nf_fma(df, fg0[c], g1e_0);
      g1e_1 = nf_fma(df, fg1[c], g1e_1);
      g1e_2 = nf_fma(df, fg2[c], g1e_2);
    }
  }
  const T s1e_0 = warp_sum_nf<T>(g1e_0);
  const T s1e_1 = warp_sum_nf<T>(g1e_1);
  const T s1e_2 = warp_sum_nf<T>(g1e_2);

  T euc_0 = T(0), euc_1 = T(0), euc_2 = T(0);
  if (n_upairs > 0 && d_pair_f_u != nullptr && pair_d1_u != nullptr) {
    const T* ri = d_R + bi * 3;
    const T rix = ri[0], riy = ri[1], riz = ri[2];
    const T sp_i = d_spins[i];
    for (std::size_t j = lane; j < ne; j += 32) {
      if (j == i) continue;
      const std::size_t a = (i < j) ? i : j;
      const std::size_t b_e = (i < j) ? j : i;
      const std::size_t up_tot = b * n_upairs + upair_index_dev(a, b_e, ne);

      const T* rj = d_R + (b * ne + j) * 3;
      const T dx = rix - rj[0];
      const T dy = riy - rj[1];
      const T dz = riz - rj[2];

      const std::size_t off = (sp_i * d_spins[j] > T(0)) ? 0 : kNumRbfPerSpin;
      const T* dpf = d_pair_f_u + up_tot * kPairFeatDim + off;
      const T* d1 = pair_d1_u + up_tot * kNumRbfPerSpin;
      T du_coeff = T(0);
#pragma unroll
      for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
        du_coeff = nf_fma(dpf[m], d1[m], du_coeff);
      }

      if (nj_enabled && nj_z_u != nullptr) {
        const T u_sq = dx * dx + dy * dy + dz * dz;
        const auto radial = damping.eval(nj_scale, u_sq);
        const T g1 = radial.first;
        du_coeff = nf_fma(nf_tanh(nj_z_u[up_tot]), g1, du_coeff);
      }

      euc_0 = nf_fma(du_coeff, T(2) * dx, euc_0);
      euc_1 = nf_fma(du_coeff, T(2) * dy, euc_1);
      euc_2 = nf_fma(du_coeff, T(2) * dz, euc_2);
    }
  }

  const T pe0 = warp_sum_nf<T>(euc_0);
  const T pe1 = warp_sum_nf<T>(euc_1);
  const T pe2 = warp_sum_nf<T>(euc_2);

  if (lane == 0) {
    T pm0 = pe0, pm1 = pe1, pm2 = pe2;
    if (d_metric != nullptr) {
      const T* Li = d_metric + bi * 9;
      pm0 = Li[0] * pe0 + Li[3] * pe1 + Li[6] * pe2;
      pm1 = Li[1] * pe0 + Li[4] * pe1 + Li[7] * pe2;
      pm2 = Li[2] * pe0 + Li[5] * pe1 + Li[8] * pe2;
    }
    T* dst = grad_r_acc + bi * 3;
    dst[0] += s1e_0 + pm0;
    dst[1] += s1e_1 + pm1;
    dst[2] += s1e_2 + pm2;
  }
}

template <typename T>
__global__ void nf_orb_mse_loss_cot_warp_kernel(std::size_t B_c,
                                                std::size_t K_state,
                                                std::size_t K_det,
                                                std::size_t ne,
                                                std::size_t na,
                                                std::size_t nb,
                                                double inv_denom,
                                                const T* full_A,
                                                const T* target_alpha,
                                                const T* target_beta,
                                                T* cot_A_out,
                                                double* loss_b_out,
                                                std::size_t kdet_scf = 1) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (b >= B_c) return;

  const std::size_t k_tot = K_state * K_det;
  const std::size_t nn = ne * ne;
  const std::size_t total_items = k_tot * nn;
  const std::size_t w_base = b * total_items;

  double l_acc = 0.0;
  for (std::size_t idx = lane; idx < total_items; idx += 32) {
    const std::size_t ij = idx % nn;
    const std::size_t sk = idx / nn;
    const std::size_t s = sk / K_det;
    const std::size_t k = sk % K_det;
    const std::size_t i = ij / ne;
    const std::size_t j = ij % ne;
    const std::size_t t_idx = (b * K_state + s) * kdet_scf + (k % kdet_scf);

    double t_val = 0.0;
    if (i < na && j < na && target_alpha != nullptr) {
      t_val = static_cast<double>(target_alpha[t_idx * na * na + i * na + j]);
    } else if (i >= na && j >= na && nb > 0 && target_beta != nullptr) {
      t_val = static_cast<double>(target_beta[t_idx * nb * nb + (i - na) * nb + (j - na)]);
    }
    const double diff = static_cast<double>(full_A[w_base + idx]) - t_val;
    l_acc += diff * diff * inv_denom;
    if (cot_A_out != nullptr) {
      cot_A_out[w_base + idx] = static_cast<T>(2.0 * diff * inv_denom);
    }
  }
  const double l_sum = warp_sum_nf<double>(l_acc);
  if (lane == 0) loss_b_out[b] = l_sum;
}

template <typename T>
__global__ void scale_matrix_det_cols_kernel(std::size_t rows,
                                             std::size_t K_det,
                                             std::size_t cols_per_det,
                                             const double* scales_k,
                                             T* mat) {
  const std::size_t cols = K_det * cols_per_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  const std::size_t col = idx % cols;
  const std::size_t k = col / cols_per_det;
  mat[idx] = static_cast<T>(static_cast<double>(mat[idx]) * scales_k[k]);
}

template <typename T>
__global__ void scale_lowrank_v_det_kernel(std::size_t K_det,
                                           std::size_t elems_per_det,
                                           const double* scales_k,
                                           T* v_mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= K_det * elems_per_det) return;
  const std::size_t k = idx / elems_per_det;
  v_mat[idx] = static_cast<T>(static_cast<double>(v_mat[idx]) * scales_k[k]);
}

template <typename T>
__global__ void update_det_log_weights_gauge_kernel(std::size_t K_det,
                                                    const double* alpha_new,
                                                    const double* delta_k,
                                                    double alpha_max_shift,
                                                    double floor_val,
                                                    double pull_val,
                                                    bool hold_alpha_zero,
                                                    const double* vel_scale,
                                                    int mode,
                                                    T* alpha_buf) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= K_det) return;
  if (mode == 0) {
    alpha_buf[k] = static_cast<T>(alpha_new[k]);
  } else if (mode == 1) {
    if (hold_alpha_zero) {
      alpha_buf[k] = T(0);
    } else {
      double ak = static_cast<double>(alpha_buf[k]) + delta_k[k] - alpha_max_shift;
      if (pull_val <= 0.0 && floor_val < 0.0 && ak < floor_val) ak = floor_val;
      alpha_buf[k] = static_cast<T>(ak);
    }
  } else if ((mode == 2 || mode == -1) && vel_scale != nullptr && vel_scale[k] != 1.0) {
    alpha_buf[k] = static_cast<T>(static_cast<double>(alpha_buf[k]) * vel_scale[k]);
  } else if (mode == -2 && vel_scale != nullptr && vel_scale[k] != 1.0) {
    const double vs = vel_scale[k];
    alpha_buf[k] = static_cast<T>(static_cast<double>(alpha_buf[k]) * vs * vs);
  }
}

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
                             DeviceKfacStats<T>* kfac_stats) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t rows = B_c * ne;
  const bool need_param =
      (d_grad_params_acc != nullptr) || !spring_dO.empty() || (kfac_stats != nullptr);
  T* dy_yu = need_param ? ctx.arena().alloc<T>(rows * C) : nullptr;
  const unsigned int warp_blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  rmsnorm_vjp_tokens_warp_kernel<T><<<warp_blks, 128, 0, ctx.stream()>>>(
      X_in.data(), P + sr.off, dY.data(), dX_out.data(), dy_yu, rows, C);
  if (!need_param) return;

  T* ds_b = ctx.arena().alloc<T>(B_c * C);
  reduce_scale_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, C, dy_yu, ds_b);
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, ds_b, sr.off, C, d_walker_weights,
                                           d_grad_params_acc, spring_dO, kfac_stats, sr.blk_idx);
}

template <typename T>
const T* build_packed_pair_weights(CudaContext& ctx,
                                    DeviceArena& arena,
                                    const net::NodusFormerWavefunction::Layout& lay,
                                    std::size_t H,
                                    const T* P,
                                    std::size_t& h_tot_out) {
  const std::size_t n_pair_layers = 1 + lay.dense_attn.size();
  h_tot_out = n_pair_layers * H;
  if (n_pair_layers == 1) {
    // The single attention layer already stores pair_w contiguously as
    // [kPairFeatDim, H].  Reuse it directly instead of packing an identical
    // copy into the arena on every evaluation.
    h_tot_out = H;
    return P + lay.attn_l0.pair_w.off_w;
  }
  T* pair_w_cat = arena.alloc<T>(kPairFeatDim * h_tot_out);
  if (n_pair_layers <= 16) {
    PairWeightOffsets offs{};
    offs.off[0] = lay.attn_l0.pair_w.off_w;
    for (std::size_t d = 0; d < lay.dense_attn.size(); ++d) {
      offs.off[1 + d] = lay.dense_attn[d].pair_w.off_w;
    }
    const std::size_t n_el = kPairFeatDim * h_tot_out;
    pack_pair_weights_kernel<T>
        <<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(
            P, offs, n_pair_layers, H, pair_w_cat);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
        pair_w_cat, h_tot_out * sizeof(T), P + lay.attn_l0.pair_w.off_w, H * sizeof(T),
        H * sizeof(T), kPairFeatDim, cudaMemcpyDeviceToDevice, ctx.stream()));
    for (std::size_t d = 0; d < lay.dense_attn.size(); ++d) {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          pair_w_cat + (1 + d) * H, h_tot_out * sizeof(T), P + lay.dense_attn[d].pair_w.off_w,
          H * sizeof(T), H * sizeof(T), kPairFeatDim, cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  }
  return pair_w_cat;
}

}  // namespace

// =============================================================================
// GpuNodusFormer<T> Constructors, Destructor & Parameter Sync
// =============================================================================

template <typename T>
GpuNodusFormer<T>::GpuNodusFormer(CudaContext& ctx, const net::NodusFormerWavefunction& cpu_wf)
    : sys_(cpu_wf.system()),
      cfg_(cpu_wf.config()),
      lay_(cpu_wf.layout()),
      spins_(cpu_wf.spins()),
      num_params_(cpu_wf.num_params()),
      blocks_(cpu_wf.param_blocks()),
      d_params_(cpu_wf.num_params()),
      d_atoms_(cpu_wf.system().num_atoms() * 3),
      d_spins_(cpu_wf.system().num_electrons()) {
  ctx.bind_device();
  upload_params(ctx, cpu_wf.params_data());

  const std::size_t na = sys_.num_atoms();
  if (na > 0) {
    std::vector<double> h_atoms(na * 3);
    for (std::size_t i = 0; i < na; ++i) {
      h_atoms[3 * i + 0] = sys_.atoms[i].coords[0];
      h_atoms[3 * i + 1] = sys_.atoms[i].coords[1];
      h_atoms[3 * i + 2] = sys_.atoms[i].coords[2];
    }
    detail::upload_fp64_array<T>(ctx, h_atoms.data(), d_atoms_.data(), na * 3);
  }
  detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());

  const std::size_t ne = sys_.num_electrons();
  const std::size_t rank = cfg_.lowrank_rank;

  // Pre-configure dynamic shared memory limits once at construction (graph-capture safe!):
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  if (ne > 32 && ne <= 108) {
    const std::size_t smem_inv = 640 + 2 * ne * ne * sizeof(T);
    const std::size_t smem_only = 640 + ne * ne * sizeof(T);
    const std::size_t smem_det =
        (ne < 80 && smem_inv <= max_smem) ? smem_inv : smem_only;
    if (smem_det > def_smem && smem_det <= max_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          block_slogdet_and_inv_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_det)));
    }
  }
  if (ne > 32 && ne <= 108) {
    const std::size_t smem_inv_bt =
        640 + (ne * ne + std::max(ne * ne, ne * rank)) * sizeof(T);
    if (smem_inv_bt > def_smem && smem_inv_bt <= max_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          block_slogdet_inv_bt_lap_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_inv_bt)));
    }
    const std::size_t smem_inv_inp = 640 + (128 + ne * (ne | 1)) * sizeof(T);
    if (smem_inv_inp > def_smem && smem_inv_inp <= max_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          block_slogdet_inv_bt_lap_inplace_kernel<T, 128>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_inv_inp)));
    }
  }
  if (rank == 16) {
    constexpr int kEcPerWarp = std::is_same_v<T, float> ? 4 : 2;
    const std::size_t smem_r16_tm = (2 * ne * 16 + 2048) * sizeof(T);
    if (smem_r16_tm + 256 > def_smem && smem_r16_tm + 256 <= max_smem) {
      (void)nf_slater::detail::configure_slater_smem<2, T>(
          ctx, nf_slater::detail::fused_tm_lowrank_traces_r16_v2_kernel<T, kEcPerWarp>,
          smem_r16_tm);
      (void)nf_slater::detail::configure_slater_smem<1, T>(
          ctx, nf_slater::detail::fused_spin_ec_lowrank_traces_r16_kernel<T>,
          smem_r16_tm);
    }
    if constexpr (std::is_same_v<T, float>) {
      if (nf_slater::detail::kFusedOlrTracesSmemBytes + 256 > def_smem &&
          nf_slater::detail::kFusedOlrTracesSmemBytes + 256 <= max_smem) {
        (void)nf_slater::detail::configure_slater_smem<3, float>(
            ctx, nf_slater::detail::fused_olr_traces_r16_fp32_kernel,
            nf_slater::detail::kFusedOlrTracesSmemBytes, true);
      }
    }
  } else if (rank == 24) {
    const std::size_t smem_r24 = nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 24>(ne);
    if (smem_r24 + 256 > def_smem && smem_r24 + 256 <= max_smem) {
      (void)nf_slater::detail::configure_slater_smem<4, T>(
          ctx, nf_slater::detail::fused_spin_ec_lowrank_traces_r_kernel<T, 24>, smem_r24);
    }
  } else if (rank == 32) {
    const std::size_t smem_r32 = nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 32>(ne);
    if (smem_r32 + 256 > def_smem && smem_r32 + 256 <= max_smem) {
      (void)nf_slater::detail::configure_slater_smem<5, T>(
          ctx, nf_slater::detail::fused_spin_ec_lowrank_traces_r_kernel<T, 32>, smem_r32);
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    nf_attn_fast::preconfigure_fp32_waa_hm_kernels(ctx);
  }
  if (ne > 32 && (std::is_same_v<T, double> || !nf_slater::prefer_gemm_lowrank_jet<T>(ne, rank)) &&
      ne <= 108) {
    const std::size_t work2_bytes = (rank * ne + 16 * ne + 8 * rank * rank) * sizeof(T);
    const std::size_t smem_jet =
        640 + ne * ne * sizeof(T) + std::max(ne * ne * sizeof(T), work2_bytes);
    if (smem_jet > def_smem && smem_jet <= max_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          block_lowrank_jet_kernel<T>(rank), cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_jet)));
    }
  }
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t scr_l0 = 12 * ne + cfg_.heads_dim;
    const std::size_t scr_dn = 11 * ne + cfg_.heads_dim + 3 * cfg_.qk_dim +
                               cfg_.qk_dim * cfg_.heads_dim + cfg_.qk_dim * cfg_.qk_dim;
    const std::size_t smem_attn = 4 * std::max(scr_l0, scr_dn) * sizeof(T);
    const std::size_t smem_dense = smem_attn / 4;
    if (use_cooperative_dense_jet<T>(ne, cfg_.qk_dim, cfg_.heads_dim) &&
        ctx.props().major >= 8 && smem_attn <= max_smem) {
      if (smem_attn > def_smem) {
        FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
            sparse_qk_bias_attention_jet_upair_kernel<T>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_attn)));
      }
      if (smem_dense > def_smem) {
        FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
            dense_jet_attention_kernel<T>(ne, cfg_.qk_dim, cfg_.heads_dim),
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_dense)));
      }
    }
  }

  bool any_dense_v = false;
  bool any_out_proj = lay_.attn_l0.has_out_proj;
  for (const auto& da : lay_.dense_attn) {
    if (da.is_dense_v) any_dense_v = true;
    if (da.has_out_proj) any_out_proj = true;
  }
  if ((any_dense_v || any_out_proj) && ne > 0) {
    nf_attn_fast::preconfigure_dense_v_scores_smem<T>(ctx, ne);
  }

  {
    const std::size_t d_a_cfg = lay_.many_body_dim;
    if (d_a_cfg >= 128 && ne >= 2 && nf_attn_fast::is_non_dmma_sm80_plus<double>(ctx)) {
      // Balance VRAM safety (~180 MiB a_tm cap -> zero OOM even at B=1024 on 22 GiB GPUs) with
      // full SM saturation in Slater (`B_c * k_tot >= SM_count`) & 1e MLP (`B_c * 5 * ne >= 2048`)!
      const bool fast_fp32_dv_c256 =
          any_dense_v && std::is_same_v<T, float> && (d_a_cfg == 256) && (ne <= 32);
      const std::size_t bytes_per_walker_a =
          ((any_dense_v && !fast_fp32_dv_c256) ? 2ull : 1ull) * ne * (3 * ne + 2) * d_a_cfg *
          sizeof(T);
      const std::size_t target_bytes = std::is_same_v<T, float>
                                           ? (200ull * 1024ull * 1024ull)
                                           : (200ull * 1024ull * 1024ull);
      std::size_t raw_c =
          std::max<std::size_t>(1, target_bytes / std::max<std::size_t>(1, bytes_per_walker_a));
      std::size_t pow2 = 1;
      while ((pow2 << 1) <= raw_c) pow2 <<= 1;
      const std::size_t max_cap = std::is_same_v<T, float> ? 128 : 64;
      this->jet_chunk_size_ = std::min(pow2, max_cap);
    } else {
      this->jet_chunk_size_ = (ne >= 48) ? 256 : 1024;
    }
  }
  this->vjp_chunk_size_ = (ne >= 48) ? 256 : 1024;
  this->coordinate_chunk_size_ = this->vjp_chunk_size_;
  this->log_psi_chunk_size_ =
      (ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 48) ? 1024 : 4096));
}

template <typename T>
GpuNodusFormer<T>::GpuNodusFormer(CudaContext& ctx,
                                  SystemSpec sys,
                                  net::NodusFormerConfig cfg,
                                  std::uint64_t init_seed)
    : GpuNodusFormer(ctx, net::NodusFormerWavefunction(std::move(sys), std::move(cfg), init_seed)) {}

template <typename T>
void GpuNodusFormer<T>::invalidate_log_psi_graphs() const noexcept {
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    auto& bk = log_psi_buckets_[b];
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (bk.direct_slots[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(bk.direct_slots[i].exec);
        bk.direct_slots[i].exec = nullptr;
      }
      bk.direct_slots[i].r_ptr = nullptr;
      bk.direct_slots[i].s_ptr = nullptr;
      bk.direct_slots[i].l_ptr = nullptr;
    }
    if (bk.staging_exec != nullptr) {
      (void)cudaGraphExecDestroy(bk.staging_exec);
      bk.staging_exec = nullptr;
    }
    bk.bc = 0;
    bk.last_use = 0;
  }
  for (int b = 0; b < kNumValGradBuckets; ++b) {
    auto& bk = val_grad_buckets_[b];
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (bk.direct_slots[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(bk.direct_slots[i].exec);
        bk.direct_slots[i].exec = nullptr;
      }
      bk.direct_slots[i].r_ptr = nullptr;
      bk.direct_slots[i].s_ptr = nullptr;
      bk.direct_slots[i].l_ptr = nullptr;
      bk.direct_slots[i].g_ptr = nullptr;
    }
    bk.bc = 0;
    bk.last_use = 0;
  }
}

namespace {

struct JetGraphKey {
  std::size_t B = 0;
  std::size_t chunk = 0;
  std::size_t active_state = 0;
  bool all_states = false;
  std::uint64_t state_scale_bits = 0;
  int matmul_prec = 0;
  bool record = false;
  const void* d_R = nullptr;
  const void* d_sign = nullptr;
  const void* d_log_abs = nullptr;
  const void* d_grad_r = nullptr;
  const void* d_lap_r = nullptr;
  const void* d_metric = nullptr;
  const void* d_params = nullptr;
  std::uint64_t tape_ptr_hash = 0;
  const void* ctx_obj = nullptr;
  const void* stream_ptr = nullptr;
  const void* arena_obj = nullptr;
  const void* arena_probe = nullptr;
  std::size_t arena_slab = 0;
  std::size_t arena_off = 0;

  bool operator==(const JetGraphKey& o) const noexcept {
    return B == o.B && chunk == o.chunk && active_state == o.active_state &&
           all_states == o.all_states &&
           state_scale_bits == o.state_scale_bits && matmul_prec == o.matmul_prec &&
           record == o.record && d_R == o.d_R && d_sign == o.d_sign &&
           d_log_abs == o.d_log_abs && d_grad_r == o.d_grad_r && d_lap_r == o.d_lap_r &&
           d_metric == o.d_metric && d_params == o.d_params &&
           tape_ptr_hash == o.tape_ptr_hash && ctx_obj == o.ctx_obj &&
           stream_ptr == o.stream_ptr && arena_obj == o.arena_obj &&
           arena_probe == o.arena_probe && arena_slab == o.arena_slab &&
           arena_off == o.arena_off;
  }
};

struct JetGraphSlot {
  JetGraphKey key{};
  std::size_t arena_tot = 0;
  std::size_t actual_chunk = 0;
  cudaGraphExec_t exec = nullptr;
  std::uint64_t last_use = 0;
};

struct JetGraphOwnerCache {
  static constexpr int kMaxSlots = 4;
  JetGraphSlot slots[kMaxSlots]{};
  std::uint64_t tick = 0;
  bool has_last_eager = false;
  JetGraphKey last_eager_key{};
  std::size_t last_eager_arena_tot = 0;
};

inline std::mutex& jet_graph_mutex() {
  static std::mutex mu;
  return mu;
}

inline std::unordered_map<const void*, JetGraphOwnerCache>& jet_graph_registry() {
  static std::unordered_map<const void*, JetGraphOwnerCache> reg;
  return reg;
}

inline void destroy_jet_graphs(const void* owner) noexcept {
  std::lock_guard<std::mutex> lk(jet_graph_mutex());
  auto& reg = jet_graph_registry();
  auto it = reg.find(owner);
  if (it == reg.end()) return;
  for (int i = 0; i < JetGraphOwnerCache::kMaxSlots; ++i) {
    if (it->second.slots[i].exec != nullptr) {
      (void)cudaGraphExecDestroy(it->second.slots[i].exec);
      it->second.slots[i].exec = nullptr;
    }
  }
  reg.erase(it);
}

}  // namespace

template <typename T>
GpuNodusFormer<T>::~GpuNodusFormer() {
  invalidate_log_psi_graphs();
  destroy_jet_graphs(this);
  if (d_params_.data() != nullptr) {
    nf_se::evict_se_cache_for_params<T>(d_params_.data());
  }
}

template <typename T>
void GpuNodusFormer<T>::upload_params(CudaContext& ctx, const double* h_params) {
  tape_.batch = 0;
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), num_params_);
}

template <typename T>
void GpuNodusFormer<T>::download_params(CudaContext& ctx, double* h_params) const {
  detail::download_fp64_array<T>(ctx, d_params_.data(), h_params, num_params_);
}

template <typename T>
void GpuNodusFormer<T>::set_spins(CudaContext& ctx, std::vector<double> spins) {
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("GpuNodusFormer::set_spins: length mismatch");
  }
  tape_.batch = 0;
  spins_ = std::move(spins);
  detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());
}

// =============================================================================
// 1. Primal Batched Evaluation (`eval_log_psi_batch`) + 2-Slot Zero-Copy CUDA Graph!
// =============================================================================

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_chunk_impl(CudaContext& ctx,
                                                DeviceArena& arena,
                                                std::size_t B_c,
                                                const T* d_R_c,
                                                T* d_sign_c,
                                                T* d_log_abs_c,
                                                bool all_states,
                                                std::size_t state_stride) const {
  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const bool use_attn_fwd_fast =
      ((cfg_.qk_dim == 32 && cfg_.heads_dim == 32) ||
       (cfg_.qk_dim == 48 && cfg_.heads_dim == 48) ||
       (cfg_.qk_dim == 64 && cfg_.heads_dim == 64)) &&
      nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);

  const bool env_1e_iso_or_null =
      (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
       lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool env_lr_iso_or_null =
      (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
       lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool fast_iso_orb = env_1e_iso_or_null && env_lr_iso_or_null;

  T* d_ae = (!fast_iso_orb && na > 0) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  DeviceMatrixView<T> g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  const std::size_t M_mats = B_c * k_tot;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  T* j_mb = (lay_.mbj.enabled && d_log_abs_c != nullptr) ? arena.alloc<T>(B_c) : nullptr;

  {
    DeviceArenaScope pre_jastrow_scope(arena);
    DeviceMatrixView<T> a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    {
      DeviceArenaScope backbone_scope(arena);
      DeviceMatrixView<T> g0 =
          (cfg_.num_layers > 0) ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g;
      {
        DeviceArenaScope feat_scope(arena);
        DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
        if (fast_iso_orb) {
          build_1e_feat_and_rae_primal_kernel<T>
              <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_R_c, d_atoms_.data(),
                  d_spins_.data(), d_r_ae, feat.data());
        } else {
          if (na > 0) {
            build_raw_ae_only_kernel<T>
                <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
          }
          build_1e_feat_with_spin_primal_kernel<T>
              <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_ae, d_r_ae,
                  d_spins_.data(), feat.data());
        }
        blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
      }

      // Unordered-pair RBFs + single fused projection for ALL attention layers (`pair_f_u` freed immediately!)
      std::size_t h_tot = 0;
      T* b_u_all_ptr = nullptr;
      if (n_upairs > 0 && cfg_.num_layers > 0) {
        h_tot = H * (1 + lay_.dense_attn.size());
        DeviceMatrixView<T> b_u_all = make_device_arena_matrix<T>(arena, B_c * n_upairs, h_tot);
        {
          DeviceArenaScope rbf_scope(arena);
          DeviceMatrixView<T> pair_f_u =
              make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
          launch_build_upair_rbf_primal<T>(ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(),
                                           pair_f_u.data(), nullptr, 0, cfg_.use_core_rbf());
          std::size_t packed_h_tot = 0;
          const T* pair_w_cat = build_packed_pair_weights<T>(ctx, arena, lay_, H, P, packed_h_tot);
          blas::gemm<T>(ctx, pair_f_u,
                        ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, packed_h_tot), b_u_all);
        }
        b_u_all_ptr = b_u_all.data();
      }

      // Pack wide `[q_w*inv_sqrt_qk | k_w | v_w]` (L0) & `[q_w*inv_sqrt_qk | k_w | v_w | w_ga]` (dense)
      // to fuse 11 small GEMMs on `g` down to 3 wide GEMMs!
      const std::size_t l0_cols = 2 * d_qk + d_a;
      const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
      T* w_l0_qkv = nullptr;
      if (cfg_.num_layers > 0) {
        const auto& a0 = lay_.attn_l0;
        w_l0_qkv = arena.alloc<T>(d_g * l0_cols);
        pack_qkv_weights_kernel<T>
            <<<static_cast<unsigned int>((d_g * l0_cols + 255) / 256), 256, 0, ctx.stream()>>>(
                d_g, d_qk, d_qk, d_a, 0, P + a0.q_w.off_w, inv_sqrt_qk, P + a0.k_w.off_w,
                P + a0.v_w.off_w, nullptr, w_l0_qkv);
      }
      std::vector<T*> w_dn_qkvga(lay_.dense_attn.size(), nullptr);
      for (std::size_t d = 0; d < lay_.dense_attn.size(); ++d) {
        const auto& da = lay_.dense_attn[d];
        const auto& dm = lay_.dense_mlp[d];
        w_dn_qkvga[d] = arena.alloc<T>(d_g * dn_cols);
        pack_qkv_weights_kernel<T>
            <<<static_cast<unsigned int>((d_g * dn_cols + 255) / 256), 256, 0, ctx.stream()>>>(
                d_g, d_qk, d_qk, d_a, d_a, P + da.q_w.off_w, inv_sqrt_qk, P + da.k_w.off_w,
                P + da.v_w.off_w, P + dm.w_ga.off_w, w_dn_qkvga[d]);
      }

      const std::size_t max_qkv_cols = lay_.dense_attn.empty() ? l0_cols : dn_cols;
      T* qkv_buf = (cfg_.num_layers > 0) ? arena.alloc<T>(B_c * ne * max_qkv_cols) : nullptr;
      const bool any_out_proj =
          (cfg_.num_layers > 0) &&
          (lay_.attn_l0.has_out_proj ||
           std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                       [](const auto& da) { return da.has_out_proj; }));
      DeviceMatrixView<T> tmp_attn_o =
          any_out_proj ? make_device_arena_matrix<T>(arena, B_c * ne, d_a) : DeviceMatrixView<T>{};

      const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
      const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
      const std::size_t smem_attn_p = 4 * ne * sizeof(T);

      std::size_t d_idx = 0;
      for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
        DeviceMatrixView<T> g_in = (t == 0) ? g0 : g;
        const std::size_t n_mlp = lay_.mlp[t].size();
        if (n_mlp == 0 && t == 0) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(g.data(), g0.data(), g.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        {
          DeviceArenaScope mlp_scope(arena);
          DeviceMatrixView<T> z = g_in;
          for (std::size_t p = 0; p < n_mlp; ++p) {
            const auto& mr = lay_.mlp[t][p];
            DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
            blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                          zn);
            if (p + 1 < n_mlp) {
              tanh_bias_nf_kernel<T>
                  <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                      zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
              z = zn;
            } else {
              const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
              const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
              fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                  g_in.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                  g.data(), B_c * ne, d_g);
            }
          }
        }

        if (t == 0) {
          blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols),
                        DeviceMatrixView<T>(qkv_buf, B_c * ne, l0_cols));
          T* l0_dst = lay_.attn_l0.has_out_proj ? tmp_attn_o.data() : a.data();
          if (use_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(
                ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                qkv_buf + 2 * d_qk, l0_cols, l0_cols, l0_cols, b_u_all_ptr, h_tot, 0, l0_dst,
                false, nullptr, /*bias_head_major=*/false);
          } else {
            biased_attention_primal_strided_kernel<T, true>
                <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                    B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                    qkv_buf + 2 * d_qk, b_u_all_ptr, h_tot, 0, l0_dst, false, nullptr, l0_cols,
                    l0_cols, l0_cols);
          }
          if (lay_.attn_l0.has_out_proj) {
            blas::gemm<T>(ctx, tmp_attn_o,
                          ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a), a);
          }
          if (cfg_.use_l0_residual) {
            if (lay_.attn_l0.has_res_proj) {
              blas::gemm<T>(ctx, g,
                            ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), a,
                            T(1), T(1));
            } else {
              blas::axpy<T>(ctx, a.size(), T(1), g.data(), a.data());
            }
          }
          if (cfg_.use_layer_norm) {
            rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                a.data(), P + lay_.norm_a0.off, a.data(), B_c * ne, d_a);
          }
        } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
          const auto& da = lay_.dense_attn[d_idx];
          blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols),
                        DeviceMatrixView<T>(qkv_buf, B_c * ne, dn_cols));
          if (da.is_dense_v) {
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a,
                          d_a, T(1), a.data(), d_a, P + da.v_w_a.off_w, d_a, T(1),
                          qkv_buf + 2 * d_qk, dn_cols);
          } else {
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_qk,
                          d_a, inv_sqrt_qk, a.data(), d_a, P + da.q_w_a.off_w, d_qk, T(1), qkv_buf,
                          dn_cols);
          }
          if (da.has_out_proj) {
            if (use_attn_fwd_fast) {
              nf_valgrad_fast::launch_attn_fwd_smem<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                  qkv_buf + 2 * d_qk, dn_cols, dn_cols, dn_cols, b_u_all_ptr, h_tot,
                  (1 + d_idx) * H, tmp_attn_o.data(), false, nullptr, /*bias_head_major=*/false);
            } else {
              biased_attention_primal_strided_kernel<T, true>
                  <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                      B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                      qkv_buf + 2 * d_qk, b_u_all_ptr, h_tot, (1 + d_idx) * H, tmp_attn_o.data(),
                      false, nullptr, dn_cols, dn_cols, dn_cols);
            }
            blas::gemm<T>(ctx, tmp_attn_o, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), a,
                          T(1), T(1));
          } else {
            if (use_attn_fwd_fast) {
              nf_valgrad_fast::launch_attn_fwd_smem<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                  qkv_buf + 2 * d_qk, dn_cols, dn_cols, dn_cols, b_u_all_ptr, h_tot,
                  (1 + d_idx) * H, a.data(), true, nullptr, /*bias_head_major=*/false);
            } else {
              biased_attention_primal_strided_kernel<T, true>
                  <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                      B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                      qkv_buf + 2 * d_qk, b_u_all_ptr, h_tot, (1 + d_idx) * H, a.data(), true,
                      nullptr, dn_cols, dn_cols, dn_cols);
            }
          }

          const auto& dm = lay_.dense_mlp[d_idx];
          T* ga_slice = qkv_buf + 2 * d_qk + d_a;
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a,
                        d_a, T(1), a.data(), d_a, P + dm.w_aa.off_w, d_a, T(1), ga_slice, dn_cols);
          const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
          fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              a.data(), ga_slice, P + dm.off_b_a, nullptr, nullptr, ns_a, nullptr, nullptr,
              a.data(), B_c * ne, d_a, dn_cols);
          ++d_idx;
        }
      }
    }  // `backbone_scope` freed before Step 4 Determinants!

    if (j_mb != nullptr) {
      DeviceArenaScope mb_scope(arena);
      const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
      DeviceMatrixView<T> h_mb = make_device_arena_matrix<T>(arena, B_c * ne, d_h);
      blas::gemm<T>(ctx, a, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), h_mb);
      mb_jastrow_sum_primal_kernel<T, false>
          <<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
              B_c, ne, d_h, h_mb.data(), P + lay_.mbj.off_b1, P + lay_.mbj.w2.off_w, j_mb);
    }

    ScopedHighPrecisionMatmul hp_guard(ctx);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    if (fast_iso_orb && n_ch >= 1 && n_ch <= 2 && lay_.active_spin_offsets[0] == 0) {
      const std::size_t ns0 = lay_.active_spin_counts[0];
      const std::size_t s1 = (n_ch == 2) ? lay_.active_spin_offsets[1] : ne;
      const std::size_t ns1 = (n_ch == 2) ? lay_.active_spin_counts[1] : 0;
      const std::size_t m1_full = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      T* g_spin = arena.alloc<T>(B_c * ne * d_g);
      T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
      {
        DeviceArenaScope lr_scope(arena);
        T* a_spin = arena.alloc<T>(B_c * ne * d_a);
        deinterleave_spins_ga_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * (d_g + d_a) + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, ns0, s1, ns1, d_g, d_a, g.data(), a.data(), g_spin, a_spin);

        T* olr_spin = arena.alloc<T>(B_c * ne * mr);
        const T* olr_w0 = nullptr;
        const T* olr_w1 = nullptr;
        long long olr_stride = -1LL;
        get_eff_olr_ptrs<T>(ctx, arena, cfg_, lay_, P, olr_w0, olr_w1, olr_stride);
        if (n_ch == 2 && ns0 == ns1 && olr_stride >= 0) {
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, mr, d_a, T(1),
              a_spin, d_a, static_cast<long long>(B_c * ns0 * d_a), olr_w0,
              mr, olr_stride, T(0),
              olr_spin, mr, static_cast<long long>(B_c * ns0 * mr), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_spin + r_off * d_a, B_c * ns, d_a),
                          ConstDeviceMatrixView<T>(w_lr_ch, d_a, mr),
                          DeviceMatrixView<T>(olr_spin + r_off * mr, B_c * ns, mr));
            r_off += B_c * ns;
          }
        }

        const bool null_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
        const T* lr_pi0 =
            null_lr ? nullptr : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_sig0 =
            null_lr ? nullptr : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_pi1 =
            (null_lr || n_ch < 2)
                ? nullptr
                : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        const T* lr_sig1 =
            (null_lr || n_ch < 2)
                ? nullptr
                : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        fuse_iso_env_plr_primal_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, ns0, s1, ns1, k_tot, rank, null_lr, lr_pi0, lr_sig0, lr_pi1, lr_sig1,
                d_r_ae, olr_spin, plr);
      }

      const bool null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
      const T* e1_pi0 =
          null_1e ? nullptr : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
      const T* e1_sig0 =
          null_1e ? nullptr : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
      const T* e1_pi1 =
          (null_1e || n_ch < 2)
              ? nullptr
              : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
      const T* e1_sig1 =
          (null_1e || n_ch < 2)
              ? nullptr
              : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
      const T* b0 = lay_.orbital_1e[0].has_bias ? (P + lay_.orbital_1e[0].off_b) : nullptr;
      const T* b1 =
          (n_ch == 2 && lay_.orbital_1e[1].has_bias) ? (P + lay_.orbital_1e[1].off_b) : nullptr;

      const T* lv_eff = get_eff_lv_ptr<T>(ctx, arena, cfg_, lay_, P);
      const std::size_t K_tile = (ne > 32 && k_tot > 4) ? 4 : k_tot;
      for (std::size_t k0 = 0; k0 < k_tot; k0 += K_tile) {
        DeviceArenaScope k_scope(arena);
        const std::size_t k_len = std::min(K_tile, k_tot - k0);
        const std::size_t m1_tile = k_len * ne;
        const std::size_t M_tile = B_c * k_len;
        T* full_A_t = arena.alloc<T>(M_tile * ne * ne);
        {
          DeviceArenaScope o1_scope(arena);
          T* o1_spin_t = arena.alloc<T>(B_c * ne * m1_tile);
          if (n_ch == 2 && ns0 == ns1 && lay_.orbital_1e[1].off_w >= lay_.orbital_1e[0].off_w) {
            blas::gemm_strided_batched<T>(
                ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, m1_tile, d_g,
                T(1), g_spin, d_g, static_cast<long long>(B_c * ns0 * d_g),
                P + lay_.orbital_1e[0].off_w + k0 * ne, m1_full,
                static_cast<long long>(lay_.orbital_1e[1].off_w - lay_.orbital_1e[0].off_w), T(0),
                o1_spin_t, m1_tile, static_cast<long long>(B_c * ns0 * m1_tile), 2);
          } else {
            std::size_t r_off = 0;
            for (std::size_t ch = 0; ch < n_ch; ++ch) {
              const std::size_t ns = lay_.active_spin_counts[ch];
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(g_spin + r_off * d_g, B_c * ns, d_g),
                            ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k0 * ne, d_g,
                                                     m1_tile, m1_full),
                            DeviceMatrixView<T>(o1_spin_t + r_off * m1_tile, B_c * ns, m1_tile));
              r_off += B_c * ns;
            }
          }
          fuse_iso_env_1e_and_lowrank_A_primal_kernel<T>
              <<<static_cast<unsigned int>((M_tile * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, na, ns0, s1, ns1, k_len, rank, null_1e, o1_spin_t, b0, b1, e1_pi0,
                  e1_sig0, e1_pi1, e1_sig1, d_r_ae, plr, lv_eff, full_A_t, k0,
                  k_tot);
        }
        double* signs_t = (k_len == k_tot) ? signs_k : arena.alloc<double>(M_tile);
        double* logdets_t = (k_len == k_tot) ? logdets_k : arena.alloc<double>(M_tile);
        launch_nf_slogdet_and_inv<T>(ctx, arena, M_tile, ne, full_A_t, signs_t, logdets_t, nullptr);
        if (k_len < k_tot) {
          scatter_det_primal_tile_kernel
              <<<static_cast<unsigned int>((M_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, k_tot, k0, k_len, signs_t, logdets_t, signs_k, logdets_k);
        }
      }
    } else {
      T* full_A = arena.alloc<T>(B_c * k_tot * ne * ne);
      {
        DeviceArenaScope orb_scope(arena);
        const T* P_env = build_eff_params_if_needed<T>(ctx, arena, cfg_, lay_, num_params_, P);
        T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
        for (std::size_t ch = 0; ch < n_ch; ++ch) {
          DeviceArenaScope ch_scope(arena);
          const std::size_t ns = lay_.active_spin_counts[ch];
          const std::size_t s0 = lay_.active_spin_offsets[ch];
          const std::size_t m1 = k_tot * ne;
          const std::size_t mr = k_tot * rank;

          DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
          gather_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_g, g.data(), g_ch.data());
          DeviceMatrixView<T> o1_ch = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          const auto& o1 = lay_.orbital_1e[ch];
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_ch);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          detail::cuda_eval_envelope_channel_primal_batch<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env, d_kpoints_.data(), d_ae, d_r_ae, env1);
          scatter_orb_env_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, ne, o1_ch.data(), o1.has_bias ? (P + o1.off_b) : nullptr,
                  env1.data(), nullptr, full_A);

          DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          gather_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_a, a.data(), a_ch.data());
          DeviceMatrixView<T> olr_ch = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          const auto& olr = lay_.orbital_lr[ch];
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P_env + olr.off_w, d_a, mr), olr_ch);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          detail::cuda_eval_envelope_channel_primal_batch<T>(
              ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env, d_kpoints_.data(), d_ae, d_r_ae, envr);
          scatter_orb_env_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, rank, olr_ch.data(), nullptr, envr.data(), nullptr, plr);
        }
        assemble_lowrank_A_kernel<T>
            <<<static_cast<unsigned int>((B_c * k_tot * ne * ne + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, k_tot, ne, rank, nullptr, plr, P_env + lay_.off_lowrank_v, full_A);
      }
      launch_nf_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k, nullptr);
    }
  }  // `pre_jastrow_scope` freed before Step 5 Jastrow!

  const bool fuse_simple_ee =
      (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !lay_.jas_spec.pbc_enabled &&
       n_upairs > 0 && d_log_abs_c != nullptr);
  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_neural = nullptr;
  if (lay_.nj.enabled && n_upairs > 0) {
    j_neural = arena.alloc<T>(B_c);
    DeviceArenaScope nj_scope(arena);
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);
    DeviceMatrixView<T> u_ctx = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
    blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), u_ctx);
    DeviceMatrixView<T> z_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, 1);

    constexpr std::size_t kPairTile = 8192;
    for (std::size_t up0 = 0; up0 < n_upairs; up0 += kPairTile) {
      DeviceArenaScope tile_scope(arena);
      const std::size_t u_len = std::min(kPairTile, n_upairs - up0);
      DeviceMatrixView<T> pair_f_t =
          make_device_arena_matrix<T>(arena, B_c * u_len, kPairFeatDim);
      launch_build_upair_rbf_primal<T>(ctx, B_c, ne, u_len, d_R_c, d_spins_.data(),
                                       pair_f_t.data(), nullptr, up0, cfg_.use_core_rbf());
      DeviceMatrixView<T> pctx_t = make_device_arena_matrix<T>(arena, B_c * u_len, pair_in);
      build_nj_pctx_upair_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * u_len * pair_in + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, ne, u_len, d_u, pair_f_t.data(), u_ctx.data(), pctx_t.data(),
                             up0);
      DeviceMatrixView<T> h_t = make_device_arena_matrix<T>(arena, B_c * u_len, d_h);
      blas::gemm<T>(ctx, pctx_t, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), h_t);
      tanh_bias_nf_kernel<T>
          <<<static_cast<unsigned int>((h_t.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              h_t.data(), P + lay_.nj.off_b1, h_t.data(), B_c * u_len, d_h);
      DeviceMatrixView<T> z_t =
          (u_len == n_upairs) ? z_u : make_device_arena_matrix<T>(arena, B_c * u_len, 1);
      blas::gemm<T>(ctx, h_t, ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), z_t);
      if (u_len < n_upairs) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
            z_u.data() + up0, n_upairs * sizeof(T), z_t.data(), u_len * sizeof(T),
            u_len * sizeof(T), B_c, cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    }
    nf_jastrow_fast::launch_nj_damped_tanh_sum_upair_fast<T>(
        ctx, B_c, ne, n_upairs, static_cast<T>(cfg_.pair_jastrow_scale), damping, d_R_c, z_u.data(),
        j_neural, nullptr, fuse_simple_ee, jp.n_alpha,
        fuse_simple_ee ? (P + jp.off_ee_par) : nullptr,
        fuse_simple_ee ? (P + jp.off_ee_anti) : nullptr);
  } else if (fuse_simple_ee) {
    j_neural = arena.alloc<T>(B_c);
    nf_jastrow_fast::launch_nj_damped_tanh_sum_upair_fast<T>(
        ctx, B_c, ne, n_upairs, T(0), net::PairDamping<T>(1.0, 0.0), d_R_c, nullptr,
        j_neural, nullptr, true, jp.n_alpha,
        P + jp.off_ee_par, P + jp.off_ee_anti);
  }

  const T* det_log_w = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
  if (!all_states) {
    const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
    const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
    combine_logsumexp_primal_vjp_warp_kernel<T>
        <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, nullptr, nullptr, j_neural,
            s_scale, nullptr, d_sign_c, d_log_abs_c, nullptr, s_idx, det_log_w);
    if (j_mb != nullptr) {
      blas::axpy<T>(ctx, B_c, T(1), j_mb, d_log_abs_c);
    }

    if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && d_log_abs_c != nullptr &&
        !fuse_simple_ee) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, nullptr, d_log_abs_c,
                                                   nullptr, nullptr);
    }
    if (lay_.has_en_jastrow && d_log_abs_c != nullptr && na > 0) {
      eval_en_jastrow_primal_accum_kernel<T>
          <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae, d_log_abs_c);
    }
  } else {
    const bool need_j_extra =
        (d_log_abs_c != nullptr) &&
        (j_mb != nullptr ||
         (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee) ||
         (lay_.has_en_jastrow && na > 0));
    T* j_extra = need_j_extra ? arena.alloc_zero<T>(B_c, ctx.stream()) : nullptr;
    if (j_extra != nullptr) {
      if (j_mb != nullptr) {
        blas::axpy<T>(ctx, B_c, T(1), j_mb, j_extra);
      }
      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, nullptr, j_extra,
                                                     nullptr, nullptr);
      }
      if (lay_.has_en_jastrow && na > 0) {
        eval_en_jastrow_primal_accum_kernel<T>
            <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae, j_extra);
      }
    }
    for (std::size_t s = 0; s < lay_.num_states; ++s) {
      const double s_scale = (s < cfg_.state_scale.size()) ? cfg_.state_scale[s] : 0.0;
      T* s_out = (d_sign_c != nullptr) ? (d_sign_c + s * state_stride) : nullptr;
      T* l_out = (d_log_abs_c != nullptr) ? (d_log_abs_c + s * state_stride) : nullptr;
      combine_logsumexp_primal_vjp_warp_kernel<T>
          <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, nullptr, j_extra, j_neural,
              s_scale, nullptr, s_out, l_out, nullptr, s, det_log_w);
    }
  }
}

namespace {

/// RAII guard for CUDA stream capture: guarantees `cudaStreamEndCapture` + `cudaGraphDestroy`
/// on stack unwinding so an exception inside capture never leaves `ctx.stream()` poisoned.
class ScopedStreamCapture {
 public:
  explicit ScopedStreamCapture(cudaStream_t s) : stream_(s), active_(true) {
    FERMINET_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  }

  cudaGraph_t finish() {
    cudaGraph_t graph = nullptr;
    active_ = false;
    FERMINET_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
    return graph;
  }

  ~ScopedStreamCapture() noexcept {
    if (active_ && stream_ != nullptr) {
      cudaGraph_t abandoned = nullptr;
      (void)cudaStreamEndCapture(stream_, &abandoned);
      if (abandoned != nullptr) {
        (void)cudaGraphDestroy(abandoned);
      }
    }
  }

  ScopedStreamCapture(const ScopedStreamCapture&) = delete;
  ScopedStreamCapture& operator=(const ScopedStreamCapture&) = delete;

 private:
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

}  // namespace

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_chunk(CudaContext& ctx,
                                           std::size_t B_c,
                                           const T* d_R_c,
                                           T* d_sign_c,
                                           T* d_log_abs_c) const {
  if (B_c == 0) return;
  ctx.bind_device();

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();

  int b_idx = -1;
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    const auto& bk = log_psi_buckets_[b];
    if (bk.bc == B_c && bk.stream == ctx.stream() && bk.prec == prec && bk.state == s_idx &&
        bk.scale == s_scale) {
      b_idx = b;
      break;
    }
  }

  // Call #1 for a new `(B_c, stream, prec, state)` key: claim free/LRU bucket & warm up arena eagerly!
  if (b_idx < 0) {
    int victim = 0;
    for (int b = 0; b < kNumLogPsiBuckets; ++b) {
      if (log_psi_buckets_[b].bc == 0) {
        victim = b;
        break;
      }
      if (log_psi_buckets_[b].last_use < log_psi_buckets_[victim].last_use) {
        victim = b;
      }
    }
    auto& bk = log_psi_buckets_[victim];
    // The walker scheduler includes reusable slabs from the main arena. A new
    // graph needs its own storage, which may not fit during an optimizer step.
    const auto bytes_per_walker = this->walker_bytes_[this->Forward][0];
    const auto graph_budget = bk.arena.reusable_bytes() + ctx.free_and_total_vram().first / 2;
    if (bytes_per_walker && B_c > graph_budget / bytes_per_walker) {
      DeviceArenaScope scope(ctx.arena());
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
      return;
    }
    if (bk.bc != 0 && bk.stream != nullptr && bk.stream != ctx.stream()) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (bk.direct_slots[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(bk.direct_slots[i].exec);
        bk.direct_slots[i].exec = nullptr;
      }
      bk.direct_slots[i].r_ptr = nullptr;
      bk.direct_slots[i].s_ptr = nullptr;
      bk.direct_slots[i].l_ptr = nullptr;
    }
    if (bk.staging_exec != nullptr) {
      (void)cudaGraphExecDestroy(bk.staging_exec);
      bk.staging_exec = nullptr;
    }
    bk.bc = 0;
    // Warm all optional output paths (`d_sign_c` & `d_log_abs_c` non-null) so later captures
    // never trigger a new `bk.arena` slab `cudaMalloc` inside `cudaStreamBeginCapture`.
    DeviceArenaScope warm_io_scope(ctx.arena());
    T* warm_sign = (d_sign_c != nullptr) ? d_sign_c : ctx.arena().template alloc<T>(B_c);
    T* warm_log = (d_log_abs_c != nullptr) ? d_log_abs_c : ctx.arena().template alloc<T>(B_c);
    eval_log_psi_chunk_impl(ctx, bk.arena, B_c, d_R_c, warm_sign, warm_log);
    bk.stream = ctx.stream();
    bk.prec = prec;
    bk.bc = B_c;
    bk.state = s_idx;
    bk.scale = s_scale;
    bk.last_use = ++log_psi_lru_tick_;
    return;
  }

  auto& bk = log_psi_buckets_[b_idx];
  bk.last_use = ++log_psi_lru_tick_;

  // Fast path #1: hit one of the zero-copy direct pointer CUDA Graph slots (`0` `cudaMemcpyAsync`!)
  for (int i = 0; i < kNumDirectSlots; ++i) {
    const auto& slot = bk.direct_slots[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  // Fast path #2: populate an empty zero-copy direct slot and launch immediately!
  for (int i = 0; i < kNumDirectSlots; ++i) {
    auto& slot = bk.direct_slots[i];
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      {
        ScopedStreamCapture cap(ctx.stream());
        eval_log_psi_chunk_impl(ctx, bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
        graph = cap.finish();
      }
      const cudaError_t inst_err = cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0);
      (void)cudaGraphDestroy(graph);
      FERMINET_CUDA_CHECK(inst_err);
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  // Fallback path #3 (distinct pointer triple beyond direct slots with identical `B_c`):
  if (bk.staging_exec == nullptr) {
    bk.staging_R.resize(B_c * D, false);
    bk.staging_sign.resize(B_c, false);
    bk.staging_log.resize(B_c, false);
    cudaGraph_t graph = nullptr;
    {
      ScopedStreamCapture cap(ctx.stream());
      eval_log_psi_chunk_impl(ctx, bk.arena, B_c, bk.staging_R.data(), bk.staging_sign.data(),
                              bk.staging_log.data());
      graph = cap.finish();
    }
    const cudaError_t inst_err = cudaGraphInstantiate(&bk.staging_exec, graph, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(graph);
    FERMINET_CUDA_CHECK(inst_err);
  }

  FERMINET_CUDA_CHECK(cudaMemcpyAsync(bk.staging_R.data(), d_R_c, B_c * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaGraphLaunch(bk.staging_exec, ctx.stream()));
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, bk.staging_sign.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, bk.staging_log.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_batch(CudaContext& ctx,
                                           std::size_t B,
                                           const T* d_R,
                                           T* d_sign,
                                           T* d_log_abs) const {
  if (B == 0) return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t auto_cap =
      (ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 80) ? 1024 : this->log_psi_chunk_size_));
  std::size_t chunk =
      (this->log_psi_chunk_size_ > 0) ? std::min(this->log_psi_chunk_size_, auto_cap) : auto_cap;
  const std::size_t lp_bytes = this->walker_bytes_[this->Forward][0];
  const bool calibrating = (lp_bytes == 0);
  std::size_t reusable = 0;
  for (const auto& b : log_psi_buckets_) {
    if (b.bc == chunk) reusable = std::max(reusable, b.arena.reusable_bytes());
  }
  this->walker_chunks(ctx, B, chunk, this->Forward, 0,
                      [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
    T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
    if (calibrating || B_c < this->last_chunks_[this->Forward]) {
      DeviceArenaScope tail_scope(ctx.arena());
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c);
    } else {
      eval_log_psi_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c);
    }
  }, reusable);
}

template <typename T>
void GpuNodusFormer<T>::eval_states_log_psi_batch(CudaContext& ctx,
                                                  std::size_t B,
                                                  const T* d_R,
                                                  T* d_sign_s_x_b,
                                                  T* d_log_abs_s_x_b) const {
  if (B == 0) return;
  if (lay_.num_states <= 1) {
    eval_log_psi_batch(ctx, B, d_R, d_sign_s_x_b, d_log_abs_s_x_b);
    return;
  }
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t auto_cap =
      (ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 80) ? 1024 : this->log_psi_chunk_size_));
  std::size_t chunk =
      (this->log_psi_chunk_size_ > 0) ? std::min(this->log_psi_chunk_size_, auto_cap) : auto_cap;
  this->walker_chunks(ctx, B, chunk, this->Forward, 1,
                      [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign_s_x_b != nullptr) ? (d_sign_s_x_b + b0) : nullptr;
    T* l_c = (d_log_abs_s_x_b != nullptr) ? (d_log_abs_s_x_b + b0) : nullptr;
    DeviceArenaScope scope(ctx.arena());
    eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c,
                            /*all_states=*/true, /*state_stride=*/B);
  });
}

// =============================================================================
// 2. Fast O(1)-Plane Coordinate VJP (`eval_val_grad_batch`) for UNR-MALA / GHMC!
// =============================================================================

template <typename T>
void GpuNodusFormer<T>::eval_val_grad_chunk_impl(CudaContext& ctx,
                                                 DeviceArena& arena,
                                                 std::size_t B_c,
                                                 const T* d_R_c,
                                                 T* d_sign_c,
                                                 T* d_log_abs_c,
                                                 T* d_grad_c,
                                                 const T* d_metric_c) const {
  DeviceArenaScope scope(arena);
  nf_valgrad_fast::VgStageProfiler prof(ctx);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t npairs = ne * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d1_in = lay_.feat_spec.d1_in;
  const std::size_t d_in = d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const auto fp = detail::GpuFeatureParams::from_spec(lay_.feat_spec);
  const std::size_t def_smem = ctx.props().shared_mem_per_block;

  const bool fast_obc = (d_metric_c == nullptr) && (fp.kind == 0);
  const bool env1_iso_or_null =
      (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
       lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool envr_iso_or_null =
      (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
       lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t n_tiles_iso =
      (n_ch >= 1) ? ((B_c * lay_.active_spin_counts[0] + 3) / 4 +
                     ((n_ch == 2) ? ((B_c * lay_.active_spin_counts[1] + 3) / 4) : 0))
                  : 0;
  const bool fast_iso_orb =
      fast_obc && env1_iso_or_null && envr_iso_or_null && n_ch >= 1 && n_ch <= 2 &&
      lay_.active_spin_offsets[0] == 0 && n_tiles_iso <= 65535 &&
      ((16 * na + 4 * k_tot * rank) * sizeof(T) <= def_smem);
  const bool use_fast_coord_vjp =
      fast_obc && fast_iso_orb && ((7 * ne) * sizeof(T) + 256 <= def_smem);
  const bool fuse_simple_ee_in_coord =
      use_fast_coord_vjp && (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) &&
      !lay_.jas_spec.pbc_enabled;
  const bool use_attn_fwd_fast =
      nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool use_attn_bwd_fast =
      nf_valgrad_fast::can_use_attn_bwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool use_bias_hm_fwd = use_attn_fwd_fast;
  const bool use_bias_hm_bwd = use_attn_bwd_fast;
  const bool use_fast_slater_inplace =
      nf_valgrad_fast::can_use_block_slogdet_invT_inplace<T>(ctx, ne);

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  T* d_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  DeviceJetView<T> feat_5p;
  DeviceJetView<T> ae_loc_5p;
  DeviceJetView<T> rae_loc_5p;
  const bool use_lean_1e = fast_obc && fast_iso_orb && use_fast_coord_vjp;
  if (!use_lean_1e) {
    feat_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_in);
    const auto needs_ae_grad = [](net::EnvelopeKind kind) {
      return kind != net::EnvelopeKind::kNull && kind != net::EnvelopeKind::kIsotropic;
    };
    if (needs_ae_grad(lay_.env_1e_spec.cfg.kind) || needs_ae_grad(lay_.env_lr_spec.cfg.kind)) {
      ae_loc_5p = make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3);
    }
    rae_loc_5p = make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1);
  }
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  const auto atom_slots = std::max<std::size_t>(1, na);
  {
    DeviceArenaScope feat_scope(arena);
    DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
    if (use_lean_1e) {
      nf_valgrad_fast::build_1e_feat_valgrad_obc_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * atom_slots + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, ne, na, fp, d_R_c, d_atoms_.data(),
                             d_spins_.data(), feat.data(), d_ae, d_r_ae);
    } else {
      build_1e_feat_with_spin_5p_jet_kernel<T, true>
          <<<static_cast<unsigned int>((B_c * ne * atom_slots + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, fp, d_R_c, d_atoms_.data(), d_spins_.data(), d_metric_c, feat_5p, ae_loc_5p,
              rae_loc_5p, feat.data(), d_ae, d_r_ae);
    }
    blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }
  prof.mark("1. 1e_feat + embed");

  std::size_t h_tot = 0;
  const T* pair_w_cat = nullptr;
  T* pair_f_u_ptr = nullptr;
  T* pair_d1_u_ptr = nullptr;
  if (n_upairs > 0) {
    DeviceMatrixView<T> pair_f_u =
        make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
    pair_d1_u_ptr = arena.alloc<T>(B_c * n_upairs * kNumRbfPerSpin);
    const std::size_t rbf_smem = (4 * ne) * sizeof(T);
    if (rbf_smem <= def_smem && B_c <= 65535) {
      const std::size_t rbf_pb = std::min<std::size_t>(
          std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
          std::max<std::size_t>(1, (ne + 15) / 16));
      const dim3 rbf_grid(static_cast<unsigned int>(rbf_pb), static_cast<unsigned int>(B_c));
      if (cfg_.use_core_rbf()) {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, true, true>
            <<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), d_R_c,
                d_spins_.data(), pair_f_u.data(), pair_d1_u_ptr);
      } else {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, true, false>
            <<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), d_R_c,
                d_spins_.data(), pair_f_u.data(), pair_d1_u_ptr);
      }
    } else {
      launch_build_upair_rbf_primal<T>(ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(),
                                       pair_f_u.data(), pair_d1_u_ptr, 0, cfg_.use_core_rbf());
    }
    pair_f_u_ptr = pair_f_u.data();
    pair_w_cat = build_packed_pair_weights<T>(ctx, arena, lay_, H, P, h_tot);
  }
  prof.mark("2. upair_rbf + pack_w");

  // Pack wide `[q_w*inv_sqrt_qk | k_w | v_w]` (L0) and `[q_w*inv_sqrt_qk | k_w | v_w | w_ga]` (dense)
  // to fuse 11 skinny GEMMs -> 3 wide GEMMs in BOTH forward AND backward!
  const std::size_t l0_cols = 2 * d_qk + d_a;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  T* w_l0_qkv = nullptr;
  if (cfg_.num_layers > 0) {
    const auto& a0 = lay_.attn_l0;
    w_l0_qkv = arena.alloc<T>(d_g * l0_cols);
    pack_qkv_weights_kernel<T>
        <<<static_cast<unsigned int>((d_g * l0_cols + 255) / 256), 256, 0, ctx.stream()>>>(
            d_g, d_qk, d_qk, d_a, 0, P + a0.q_w.off_w, inv_sqrt_qk, P + a0.k_w.off_w,
            P + a0.v_w.off_w, nullptr, w_l0_qkv);
  }
  std::vector<T*> w_dn_qkvga(n_dense, nullptr);
  for (std::size_t d = 0; d < n_dense; ++d) {
    const auto& da = lay_.dense_attn[d];
    const auto& dm = lay_.dense_mlp[d];
    w_dn_qkvga[d] = arena.alloc<T>(d_g * dn_cols);
    pack_qkv_weights_kernel<T>
        <<<static_cast<unsigned int>((d_g * dn_cols + 255) / 256), 256, 0, ctx.stream()>>>(
            d_g, d_qk, d_qk, d_a, d_a, P + da.q_w.off_w, inv_sqrt_qk, P + da.k_w.off_w,
            P + da.v_w.off_w, P + dm.w_ga.off_w, w_dn_qkvga[d]);
  }

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(cfg_.num_layers);
  std::vector<DeviceMatrixView<T>> g_prenorm(cfg_.num_layers), g_post(cfg_.num_layers);

  T* qkv_l0 = nullptr;
  T* p0_probs = nullptr;
  DeviceMatrixView<T> a0_prenorm;
  if (cfg_.num_layers > 0) {
    qkv_l0 = arena.alloc<T>(B_c * ne * l0_cols);
    p0_probs = arena.alloc<T>(B_c * H * npairs);
    a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  }
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<T*> qkv_dn(n_dense, nullptr);
  std::vector<T*> dp_probs(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    qkv_dn[d] = arena.alloc<T>(B_c * ne * dn_cols);
    dp_probs[d] = arena.alloc<T>(B_c * H * npairs);
    dm_tanh[d] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    da_prenorm[d] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  }
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g)
                                    : g_prenorm[t];
    for (std::size_t p = 0; p < n_mlp; ++p) {
      mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, lay_.mlp[t][p].out_dim);
    }
  }

  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
  const std::size_t smem_attn_p = 4 * ne * sizeof(T);

  DeviceMatrixView<T> g_cur = g0;
  {
    DeviceArenaScope fwd_tmp_scope(arena);
    T* b_u_all_ptr = nullptr;
    if (n_upairs > 0 && cfg_.num_layers > 0) {
      if (use_bias_hm_fwd) {
        b_u_all_ptr = arena.alloc<T>(B_c * h_tot * n_upairs);
        blas::gemm_strided_batched<T>(
            ctx, blas::Transpose::kTrans, blas::Transpose::kTrans, h_tot, n_upairs, kPairFeatDim,
            T(1), pair_w_cat, h_tot, 0LL, pair_f_u_ptr, kPairFeatDim,
            static_cast<long long>(n_upairs * kPairFeatDim), T(0), b_u_all_ptr, n_upairs,
            static_cast<long long>(h_tot * n_upairs), B_c);
      } else {
        DeviceMatrixView<T> b_u_all = make_device_arena_matrix<T>(arena, B_c * n_upairs, h_tot);
        blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_u_ptr, B_c * n_upairs, kPairFeatDim),
                      ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, h_tot), b_u_all);
        b_u_all_ptr = b_u_all.data();
      }
    }

    const bool any_out_proj_vg =
        (cfg_.num_layers > 0) &&
        (lay_.attn_l0.has_out_proj ||
         std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                     [](const auto& da) { return da.has_out_proj; }));
    DeviceMatrixView<T> tmp_o_vg =
        any_out_proj_vg ? make_device_arena_matrix<T>(arena, B_c * ne, d_a)
                        : DeviceMatrixView<T>{};

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      const std::size_t n_mlp = lay_.mlp[t].size();
      DeviceMatrixView<T> z = g_cur;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        DeviceMatrixView<T> zn = mlp_y[t][p];
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
        if (p + 1 < n_mlp) {
          if (!nf_valgrad_fast::launch_tanh_bias_vec<T>(ctx, zn.data(), P + mr.off_b, B_c * ne,
                                                        mr.out_dim)) {
            tanh_bias_nf_kernel<T>
                <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
          }
          z = zn;
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          nf_valgrad_fast::launch_fused_tanh_res_g0_rmsnorm<T>(
              ctx, g_cur.data(), zn.data(), d_g, P + mr.off_b, g0.data(), gs_ptr, ns_ptr, zn.data(),
              g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
      g_cur = g_post[t];

      if (t == 0) {
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols),
                      DeviceMatrixView<T>(qkv_l0, B_c * ne, l0_cols));
        T* l0_dst = lay_.attn_l0.has_out_proj ? tmp_o_vg.data() : a0_prenorm.data();
        if (use_attn_fwd_fast) {
          nf_valgrad_fast::launch_attn_fwd_smem<T>(
              ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_l0, qkv_l0 + d_qk,
              qkv_l0 + 2 * d_qk, l0_cols, l0_cols, l0_cols, b_u_all_ptr, h_tot, 0, l0_dst, false,
              p0_probs, use_bias_hm_fwd);
        } else {
          biased_attention_primal_strided_kernel<T, true>
              <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                  B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_l0, qkv_l0 + d_qk,
                  qkv_l0 + 2 * d_qk, b_u_all_ptr, h_tot, 0, l0_dst, false, p0_probs, l0_cols,
                  l0_cols, l0_cols);
        }
        if (lay_.attn_l0.has_out_proj) {
          blas::gemm<T>(ctx, tmp_o_vg,
                        ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a), a0_prenorm);
        }
        if (cfg_.use_l0_residual) {
          if (lay_.attn_l0.has_res_proj) {
            blas::gemm<T>(ctx, g_cur,
                          ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a),
                          a0_prenorm, T(1), T(1));
          } else {
            blas::axpy<T>(ctx, a0_prenorm.size(), T(1), g_cur.data(), a0_prenorm.data());
          }
        }
        if (cfg_.use_layer_norm) {
          rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                              a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        const auto& dm = lay_.dense_mlp[d_idx];
        T* qkv_d = qkv_dn[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols),
                      DeviceMatrixView<T>(qkv_d, B_c * ne, dn_cols));
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a,
                        d_a, T(1), a_cur.data(), d_a, P + da.v_w_a.off_w, d_a, T(1),
                        qkv_d + 2 * d_qk, dn_cols);
        } else {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_qk,
                        d_a, inv_sqrt_qk, a_cur.data(), d_a, P + da.q_w_a.off_w, d_qk, T(1), qkv_d,
                        dn_cols);
        }
        T* dn_dst = da.has_out_proj ? tmp_o_vg.data() : a_cur.data();
        const bool dn_acc = !da.has_out_proj;
        if (use_attn_fwd_fast) {
          nf_valgrad_fast::launch_attn_fwd_smem<T>(
              ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_d, qkv_d + d_qk, qkv_d + 2 * d_qk,
              dn_cols, dn_cols, dn_cols, b_u_all_ptr, h_tot, (1 + d_idx) * H, dn_dst, dn_acc,
              dp_probs[d_idx], use_bias_hm_fwd);
        } else {
          biased_attention_primal_strided_kernel<T, true>
              <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                  B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_d, qkv_d + d_qk, qkv_d + 2 * d_qk,
                  b_u_all_ptr, h_tot, (1 + d_idx) * H, dn_dst, dn_acc, dp_probs[d_idx], dn_cols,
                  dn_cols, dn_cols);
        }
        if (da.has_out_proj) {
          blas::gemm<T>(ctx, tmp_o_vg, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), a_cur,
                        T(1), T(1));
        }

        T* ga_slice = qkv_d + 2 * d_qk + d_a;
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a, d_a,
                      T(1), a_cur.data(), d_a, P + dm.w_aa.off_w, d_a, T(1), ga_slice, dn_cols);
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        nf_valgrad_fast::launch_fused_tanh_res_g0_rmsnorm<T>(
            ctx, a_cur.data(), ga_slice, dn_cols, P + dm.off_b_a, nullptr, nullptr, ns_a,
            dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }
  prof.mark("3. backbone_fwd (mlp+attn)");

  // Activation-only backward accumulators:
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  if (!fast_iso_orb) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));
  }

  T* d_pair_f_u_ptr = nullptr;
  std::size_t dpf_ld = kPairFeatDim;
  bool d_pair_f_initialized = false;
  DeviceMatrixView<T> nj_z_u;
  T* nj_du_coeff_ptr = nullptr;
  T* j_neural =
      (lay_.nj.enabled && n_upairs > 0 && d_log_abs_c != nullptr) ? arena.alloc<T>(B_c) : nullptr;
  const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);
  bool dg_cur_initialized = false;

  // Branch A: Neural Pair Jastrow forward + VJP (mega-fused activation+W2+sum+bwd & zero `copy_dpctx_pair_f`!)
  if (n_upairs > 0) {
    if (lay_.nj.enabled) {
      const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
      const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
      const std::size_t pair_in = kPairFeatDim + 2 * d_u;
      const std::size_t nj_smem = (2 * d_h + 3 * ne) * sizeof(T);
      const bool use_fast_nj =
          use_fast_coord_vjp && (nj_smem + 256 <= def_smem) && (B_c <= 65535);
      const std::size_t du_smem = (2 * ne * d_u) * sizeof(T);
      const bool use_fast_du = (du_smem <= def_smem);
      const std::size_t pctx_smem = (ne * d_u) * sizeof(T);
      const bool use_fast_pctx = (pctx_smem <= def_smem) && (B_c <= 65535);

      if (use_fast_nj) {
        nj_du_coeff_ptr = arena.alloc<T>(B_c * n_upairs);
        // Keep `dpctx_u` directly as `d_pair_f_u` with stride `pair_in` (zero copy kernel!).
        DeviceMatrixView<T> dpctx_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, pair_in);
        {
          DeviceArenaScope nj_scope(arena);
          DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u),
                        nj_u);
          if (use_fast_pctx) {
            const std::size_t pctx_pb = std::min<std::size_t>(
                std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
                std::max<std::size_t>(1, (ne + 15) / 16));
            const dim3 pctx_grid(static_cast<unsigned int>(pctx_pb),
                                 static_cast<unsigned int>(B_c));
            nf_valgrad_fast::valgrad_build_nj_pctx_upair_smem_kernel<T>
                <<<pctx_grid, 256, pctx_smem, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs),
                    static_cast<unsigned int>(d_u), pair_f_u_ptr, nj_u.data(), dpctx_u.data());
          } else {
            build_nj_pctx_upair_primal_kernel<T>
                <<<static_cast<unsigned int>((B_c * n_upairs * pair_in + 255) / 256), 256, 0,
                   ctx.stream()>>>(B_c, ne, n_upairs, d_u, pair_f_u_ptr, nj_u.data(),
                                   dpctx_u.data());
          }
          prof.mark("4a. nj_pctx");
          DeviceMatrixView<T> nj_h_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, dpctx_u, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h),
                        nj_h_u);
          prof.mark("4b. nj_w1_gemm");
          const std::size_t n_pb = std::min<std::size_t>(
              std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
              std::max<std::size_t>(1, (ne + 15) / 16));
          if (n_pb > 1 && j_neural != nullptr) {
            FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural, 0, B_c * sizeof(T), ctx.stream()));
          }
          const dim3 nj_grid(static_cast<unsigned int>(n_pb), static_cast<unsigned int>(B_c));
          nf_valgrad_fast::launch_nj_fused_act_w2_sum_bwd_upair<T>(
              ctx, nj_grid, B_c, ne, n_upairs, d_h, static_cast<T>(cfg_.pair_jastrow_scale),
              damping, d_R_c, P + lay_.nj.off_b1, P + lay_.nj.w2.off_w, nj_h_u.data(), j_neural,
              nj_du_coeff_ptr);
          prof.mark("4c. nj_fused_act_w2_sum_bwd");
          blas::gemm<T>(ctx, nj_h_u, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h),
                        dpctx_u, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          prof.mark("4d. nj_w1T_gemm");

          DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          if (use_fast_du) {
            nf_valgrad_fast::nj_dpctx_upair_to_du_smem_kernel<T>
                <<<static_cast<unsigned int>(B_c), 256, du_smem, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs),
                    static_cast<unsigned int>(d_u), nj_u.data(), dpctx_u.data(), du.data());
          } else {
            nj_dpctx_upair_to_du_kernel<T>
                <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, n_upairs, d_u, nj_u.data(), dpctx_u.data(), du.data());
          }
          prof.mark("4e. nj_dpctx_to_du");
          blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), dg_cur,
                        T(1), fast_iso_orb ? T(0) : T(1), blas::Transpose::kNoTrans,
                        blas::Transpose::kTrans);
        }
        d_pair_f_u_ptr = dpctx_u.data();
        dpf_ld = pair_in;
        d_pair_f_initialized = true;
        dg_cur_initialized = true;
      } else {
        DeviceMatrixView<T> d_pair_f_u =
            make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
        nj_z_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, 1);
        {
          DeviceArenaScope nj_scope(arena);
          DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u),
                        nj_u);
          DeviceMatrixView<T> nj_pctx_u =
              make_device_arena_matrix<T>(arena, B_c * n_upairs, pair_in);
          build_nj_pctx_upair_primal_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * pair_in + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, n_upairs, d_u, pair_f_u_ptr, nj_u.data(),
                                 nj_pctx_u.data());
          DeviceMatrixView<T> nj_h_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, nj_pctx_u,
                        ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), nj_h_u);
          tanh_bias_nf_kernel<T>
              <<<static_cast<unsigned int>((nj_h_u.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  nj_h_u.data(), P + lay_.nj.off_b1, nj_h_u.data(), B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, nj_h_u, ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1),
                        nj_z_u);
          T* nj_dz_u = arena.alloc<T>(B_c * n_upairs);
          nf_jastrow_fast::launch_nj_damped_tanh_sum_upair_fast<T>(
              ctx, B_c, ne, n_upairs, static_cast<T>(cfg_.pair_jastrow_scale), damping, d_R_c,
              nj_z_u.data(), j_neural, nj_dz_u);

          DeviceMatrixView<T> dh_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(nj_dz_u, B_c * n_upairs, 1),
                        ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), dh_u, T(1), T(0),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          cuda_tanh_vjp_from_output<T>(ctx, nj_h_u.data(), dh_u.data(), dh_u.data(), dh_u.size(),
                                       false);

          DeviceMatrixView<T> dpctx_u = nj_pctx_u;
          blas::gemm<T>(ctx, dh_u, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h),
                        dpctx_u, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          copy_dpctx_pair_f_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * kPairFeatDim + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c * n_upairs, pair_in, dpctx_u.data(), d_pair_f_u.data());

          DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          if (use_fast_du) {
            nf_valgrad_fast::nj_dpctx_upair_to_du_smem_kernel<T>
                <<<static_cast<unsigned int>(B_c), 256, du_smem, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs),
                    static_cast<unsigned int>(d_u), nj_u.data(), dpctx_u.data(), du.data());
          } else {
            nj_dpctx_upair_to_du_kernel<T>
                <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, n_upairs, d_u, nj_u.data(), dpctx_u.data(), du.data());
          }
          blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), dg_cur,
                        T(1), fast_iso_orb ? T(0) : T(1), blas::Transpose::kNoTrans,
                        blas::Transpose::kTrans);
        }
        d_pair_f_u_ptr = d_pair_f_u.data();
        dpf_ld = kPairFeatDim;
        d_pair_f_initialized = true;
        dg_cur_initialized = true;
      }
    } else if (cfg_.num_layers > 0) {
      DeviceMatrixView<T> d_pair_f_u =
          make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
      d_pair_f_u_ptr = d_pair_f_u.data();
      dpf_ld = kPairFeatDim;
      d_pair_f_initialized = false;
    }
  }
  prof.mark("4. neural_jastrow fwd+bwd");

  // Branch B: Scoped Determinants + Envelopes forward + VJP
  {
    DeviceArenaScope det_all_scope(arena);
    const std::size_t M_mats = B_c * k_tot;

    if (fast_iso_orb) {
      const std::size_t ns0 = lay_.active_spin_counts[0];
      const std::size_t s1 = (n_ch == 2) ? lay_.active_spin_offsets[1] : ne;
      const std::size_t ns1 = (n_ch == 2) ? lay_.active_spin_counts[1] : 0;
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const bool null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
      const bool null_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
      T* o1_spin = arena.alloc<T>(B_c * ne * m1);
      T* olr_spin = arena.alloc<T>(B_c * ne * mr);
      T* env1_v = (!null_1e) ? arena.alloc<T>(B_c * ne * m1) : nullptr;
      T* env1_coord = (!null_1e) ? arena.alloc<T>(B_c * ne * 3 * m1) : nullptr;
      T* envr_v = (!null_lr) ? arena.alloc<T>(B_c * ne * mr) : nullptr;
      T* envr_coord = (!null_lr) ? arena.alloc<T>(B_c * ne * 3 * mr) : nullptr;
      T* full_A_or_dA = arena.alloc<T>(M_mats * ne * ne);
      const T* olr_w0 = nullptr;
      const T* olr_w1 = nullptr;
      long long olr_stride = -1LL;
      get_eff_olr_ptrs<T>(ctx, arena, cfg_, lay_, P, olr_w0, olr_w1, olr_stride);
      const T* lv_eff = get_eff_lv_ptr<T>(ctx, arena, cfg_, lay_, P);

      {
        DeviceArenaScope orb_fwd_scope(arena);
        T* g_spin = arena.alloc<T>(B_c * ne * d_g);
        T* a_spin = arena.alloc<T>(B_c * ne * d_a);
        deinterleave_spins_ga_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * (d_g + d_a) + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, ns0, s1, ns1, d_g, d_a, g_cur.data(), a_cur.data(), g_spin,
                               a_spin);

        ScopedHighPrecisionMatmul hp_guard(ctx);
        if (n_ch == 2 && ns0 == ns1 && olr_stride >= 0) {
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, mr, d_a, T(1),
              a_spin, d_a, static_cast<long long>(B_c * ns0 * d_a), olr_w0,
              mr, olr_stride, T(0),
              olr_spin, mr, static_cast<long long>(B_c * ns0 * mr), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_spin + r_off * d_a, B_c * ns, d_a),
                          ConstDeviceMatrixView<T>(w_lr_ch, d_a, mr),
                          DeviceMatrixView<T>(olr_spin + r_off * mr, B_c * ns, mr));
            r_off += B_c * ns;
          }
        }

        if (n_ch == 2 && ns0 == ns1 && lay_.orbital_1e[1].off_w >= lay_.orbital_1e[0].off_w) {
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, m1, d_g, T(1),
              g_spin, d_g, static_cast<long long>(B_c * ns0 * d_g), P + lay_.orbital_1e[0].off_w,
              m1, static_cast<long long>(lay_.orbital_1e[1].off_w - lay_.orbital_1e[0].off_w), T(0),
              o1_spin, m1, static_cast<long long>(B_c * ns0 * m1), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(g_spin + r_off * d_g, B_c * ns, d_g),
                          ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                          DeviceMatrixView<T>(o1_spin + r_off * m1, B_c * ns, m1));
            r_off += B_c * ns;
          }
        }
        prof.mark("5a1. orb_gemms_fwd");

        T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
        const T* lr_pi0 =
            null_lr ? nullptr : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_sig0 =
            null_lr ? nullptr : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_pi1 =
            (null_lr || n_ch < 2)
                ? nullptr
                : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        const T* lr_sig1 =
            (null_lr || n_ch < 2)
                ? nullptr
                : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        nf_valgrad_fast::launch_iso_env_lr_fwd<T>(
            ctx, B_c, ne, na, ns0, s1, ns1, k_tot, rank, null_lr, lr_pi0, lr_sig0, lr_pi1, lr_sig1,
            d_ae, d_r_ae, olr_spin, envr_v, envr_coord, plr);
        prof.mark("5a2. env_lr_fwd");

        const T* e1_pi0 =
            null_1e ? nullptr : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
        const T* e1_sig0 =
            null_1e ? nullptr : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
        const T* e1_pi1 =
            (null_1e || n_ch < 2)
                ? nullptr
                : get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
        const T* e1_sig1 =
            (null_1e || n_ch < 2)
                ? nullptr
                : get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
        const T* b0 = lay_.orbital_1e[0].has_bias ? (P + lay_.orbital_1e[0].off_b) : nullptr;
        const T* b1 =
            (n_ch == 2 && lay_.orbital_1e[1].has_bias) ? (P + lay_.orbital_1e[1].off_b) : nullptr;
        nf_valgrad_fast::launch_iso_env_1e_and_lowrank_A<T>(
            ctx, B_c, ne, na, ns0, s1, ns1, k_tot, rank, null_1e, o1_spin, b0, b1, e1_pi0, e1_sig0,
            e1_pi1, e1_sig1, d_ae, d_r_ae, plr, lv_eff, env1_v, env1_coord,
            full_A_or_dA);
      }
      prof.mark("5a3. env_1e_and_A_fwd");

      const bool use_fused_wk =
          use_fast_slater_inplace && (rank * (ne | std::size_t{1}) * sizeof(T) <= def_smem);
      double* wk_k = use_fused_wk ? arena.alloc<double>(M_mats) : nullptr;
      const T* det_log_w_vg = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
      {
        DeviceArenaScope inv_scope(arena);
        double* signs_k = arena.alloc<double>(M_mats);
        double* logdets_k = arena.alloc<double>(M_mats);
        const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
        const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
        if (use_fast_slater_inplace) {
          nf_valgrad_fast::launch_block_slogdet_invT_inplace<T>(
              ctx, M_mats, ne, full_A_or_dA, signs_k, logdets_k);
          prof.mark("5b. slogdet_and_inv");
          if (use_fused_wk) {
            nf_valgrad_fast::compute_logsumexp_weights_kernel<T>
                <<<static_cast<unsigned int>((B_c + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(k_tot),
                    static_cast<unsigned int>(cfg_.determinants), signs_k, logdets_k, j_neural,
                    s_scale, d_sign_c, d_log_abs_c, wk_k, static_cast<unsigned int>(s_idx),
                    det_log_w_vg);
          } else {
            nf_valgrad_fast::combine_logsumexp_inplace_scale_kernel<T>
                <<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(k_tot),
                    static_cast<unsigned int>(cfg_.determinants), static_cast<unsigned int>(ne),
                    signs_k, logdets_k, j_neural, s_scale, d_sign_c, d_log_abs_c, full_A_or_dA,
                    static_cast<unsigned int>(s_idx), det_log_w_vg);
          }
          prof.mark("5c. combine_logsumexp_dA");
        } else {
          T* ainv_k = arena.alloc<T>(M_mats * ne * ne);
          launch_nf_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A_or_dA, signs_k, logdets_k,
                                       ainv_k);
          prof.mark("5b. slogdet_and_inv");
          combine_logsumexp_primal_vjp_warp_kernel<T, true>
              <<<dim3(M_mats, (ne + 31) / 32, (ne + 31) / 32), 128, 0, ctx.stream()>>>(
                  B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, nullptr, j_neural,
                  s_scale, nullptr, d_sign_c, d_log_abs_c, full_A_or_dA, s_idx, det_log_w_vg);
          prof.mark("5c. combine_logsumexp_dA");
        }
      }

      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee_in_coord) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(
            ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_R_c, d_metric_c,
            d_log_abs_c, d_grad_c, nullptr);
      }
      prof.mark("5d. simple_ee_jastrow");

      T* dA = full_A_or_dA;
      T* dP = arena.alloc<T>(B_c * k_tot * ne * rank);
      if (!nf_valgrad_fast::launch_lowrank_dP_smem<T>(
              ctx, M_mats, k_tot, ne, rank, dA, wk_k, lv_eff, dP)) {
        lowrank_dP_kernel<T>
            <<<static_cast<unsigned int>((B_c * k_tot * ne * rank + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, k_tot, ne, rank, dA, lv_eff, dP);
      }
      prof.mark("5e. lowrank_dP");

      {
        DeviceArenaScope orb_bwd_scope(arena);
        // Safe in-place reuse of `env1_v` / `envr_v` (never read again after this kernel!).
        T* dX1_spin = (!null_1e && env1_v != nullptr) ? env1_v : arena.alloc<T>(B_c * ne * m1);
        T* dXr_spin = (!null_lr && envr_v != nullptr) ? envr_v : arena.alloc<T>(B_c * ne * mr);
        nf_valgrad_fast::valgrad_cached_iso_orb_bwd_kernel<T, 256>
            <<<static_cast<unsigned int>(B_c * ne), 256, 0, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0),
                static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1),
                static_cast<unsigned int>(k_tot), static_cast<unsigned int>(ne), null_1e, dA, wk_k,
                o1_spin, env1_v, env1_coord, dX1_spin, d_grad_c);
        if (std::is_same_v<T, float> && (rank & 3u) == 0u && mr <= 256u) {
          nf_valgrad_fast::valgrad_cached_iso_orb_bwd_kernel<T, 64>
              <<<static_cast<unsigned int>(B_c * ne), 64, 0, ctx.stream()>>>(
                  B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0),
                  static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1),
                  static_cast<unsigned int>(k_tot), static_cast<unsigned int>(rank), null_lr, dP,
                  nullptr, olr_spin, envr_v, envr_coord, dXr_spin, d_grad_c);
        } else {
          nf_valgrad_fast::valgrad_cached_iso_orb_bwd_kernel<T, 128>
              <<<static_cast<unsigned int>(B_c * ne), 128, 0, ctx.stream()>>>(
                  B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0),
                  static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1),
                  static_cast<unsigned int>(k_tot), static_cast<unsigned int>(rank), null_lr, dP,
                  nullptr, olr_spin, envr_v, envr_coord, dXr_spin, d_grad_c);
        }
        prof.mark("5f1. env_bwd_kernels");

        T* dg_spin = arena.alloc<T>(B_c * ne * d_g);
        T* da_spin = arena.alloc<T>(B_c * ne * d_a);
        if (n_ch == 2 && ns0 == ns1 && lay_.orbital_1e[1].off_w >= lay_.orbital_1e[0].off_w) {
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ns0, d_g, m1, T(1),
              dX1_spin, m1, static_cast<long long>(B_c * ns0 * m1), P + lay_.orbital_1e[0].off_w,
              m1, static_cast<long long>(lay_.orbital_1e[1].off_w - lay_.orbital_1e[0].off_w), T(0),
              dg_spin, d_g, static_cast<long long>(B_c * ns0 * d_g), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dX1_spin + r_off * m1, B_c * ns, m1),
                          ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                          DeviceMatrixView<T>(dg_spin + r_off * d_g, B_c * ns, d_g), T(1), T(0),
                          blas::Transpose::kNoTrans, blas::Transpose::kTrans);
            r_off += B_c * ns;
          }
        }
        if (n_ch == 2 && ns0 == ns1 && olr_stride >= 0) {
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ns0, d_a, mr, T(1),
              dXr_spin, mr, static_cast<long long>(B_c * ns0 * mr), olr_w0,
              mr, olr_stride, T(0),
              da_spin, d_a, static_cast<long long>(B_c * ns0 * d_a), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dXr_spin + r_off * mr, B_c * ns, mr),
                          ConstDeviceMatrixView<T>(w_lr_ch, d_a, mr),
                          DeviceMatrixView<T>(da_spin + r_off * d_a, B_c * ns, d_a), T(1), T(0),
                          blas::Transpose::kNoTrans, blas::Transpose::kTrans);
            r_off += B_c * ns;
          }
        }
        nf_valgrad_fast::interleave_spins_ga_bwd_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * (d_g + d_a) + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0),
                               static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1),
                               static_cast<unsigned int>(d_g), static_cast<unsigned int>(d_a),
                               dg_cur_initialized, dg_spin, da_spin, dg_cur.data(), da_cur.data());
      }
      prof.mark("5f. orb+env_bwd (1e+lr)");
    } else {
      const bool cache_fp64_iso_1e =
          std::is_same_v<T, double> && ne > 108 &&
          lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic;
      const bool cache_fp64_iso_lr =
          std::is_same_v<T, double> && ne > 108 &&
          lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic;
      std::vector<DeviceMatrixView<T>> o1_lin(n_ch), olr_lin(n_ch), env1_v(n_ch), envr_v(n_ch);
      std::vector<T*> env1_coord(n_ch, nullptr), envr_coord(n_ch, nullptr);
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        o1_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * ne);
        if (!env1_iso_or_null || cache_fp64_iso_1e) {
          env1_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * ne);
        }
        if (cache_fp64_iso_1e) {
          env1_coord[ch] = arena.alloc<T>(3 * B_c * ns * k_tot * ne);
        }
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * rank);
        envr_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * rank);
        if (cache_fp64_iso_lr) {
          envr_coord[ch] = arena.alloc<T>(3 * B_c * ns * k_tot * rank);
        }
      }

      const T* P_env = build_eff_params_if_needed<T>(ctx, arena, cfg_, lay_, num_params_, P);
      T* full_A_or_dA = arena.alloc<T>(M_mats * ne * ne);
      {
        DeviceArenaScope inv_scope(arena);
        T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
        {
          ScopedHighPrecisionMatmul hp_guard(ctx);
          auto project = [&](DeviceMatrixView<T> x, const T* w, DeviceMatrixView<T> y) {
            if constexpr (std::is_same_v<T, float>) {
              if (cfg_.envelope.kind == net::EnvelopeKind::kBottleneck && x.cols() <= 64) {
                bottleneck_orbital_projection<<<(y.size() + 255) / 256, 256, 0, ctx.stream()>>>(
                    x.data(), w, y.data(), y.size(), x.cols(), y.cols());
                return;
              }
            }
            blas::gemm<T>(ctx, x, ConstDeviceMatrixView<T>(w, x.cols(), y.cols()), y);
          };
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            DeviceArenaScope ch_fwd_scope(arena);
            const std::size_t ns = lay_.active_spin_counts[ch];
            const std::size_t s0 = lay_.active_spin_offsets[ch];
            const std::size_t m1 = k_tot * ne;
            const std::size_t mr = k_tot * rank;

            DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
            gather_spin_rows_kernel<T>
                <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
            const auto& o1 = lay_.orbital_1e[ch];
            project(g_ch, P + o1.off_w, o1_lin[ch]);
            DeviceMatrixView<T> env1_ch =
                (!cache_fp64_iso_1e && env1_iso_or_null)
                    ? make_device_arena_matrix<T>(arena, B_c * ns, m1)
                    : env1_v[ch];
            if (cache_fp64_iso_1e) {
              const auto& weights = lay_.env_1e_spec.channels[ch];
              const std::size_t rows = B_c * ns;
              iso_env_value_and_coord_kernel<T>
                  <<<static_cast<unsigned int>((env1_ch.size() + 255) / 256), 256, 0,
                     ctx.stream()>>>(rows, ne, s0, ns, na, m1, P_env + weights.off_pi,
                                     P_env + weights.off_sigma, rae_loc_5p, env1_ch.data(),
                                     env1_coord[ch]);
            } else {
              detail::cuda_eval_envelope_channel_primal_batch<T>(
                  ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env, d_kpoints_.data(), d_ae, d_r_ae,
                  env1_ch);
            }
            scatter_orb_env_kernel<T>
                <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(),
                    o1.has_bias ? (P + o1.off_b) : nullptr, env1_ch.data(), o1_lin[ch].data(),
                    full_A_or_dA);

            DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
            gather_spin_rows_kernel<T>
                <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
            const auto& olr = lay_.orbital_lr[ch];
            project(a_ch, P_env + olr.off_w, olr_lin[ch]);
            if (cache_fp64_iso_lr) {
              const auto& weights = lay_.env_lr_spec.channels[ch];
              const std::size_t rows = B_c * ns;
              iso_env_value_and_coord_kernel<T>
                  <<<static_cast<unsigned int>((envr_v[ch].size() + 255) / 256), 256, 0,
                     ctx.stream()>>>(rows, ne, s0, ns, na, mr, P_env + weights.off_pi,
                                     P_env + weights.off_sigma, rae_loc_5p, envr_v[ch].data(),
                                     envr_coord[ch]);
            } else {
              detail::cuda_eval_envelope_channel_primal_batch<T>(
                  ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env, d_kpoints_.data(), d_ae, d_r_ae,
                  envr_v[ch]);
            }
            scatter_orb_env_kernel<T>
                <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr, envr_v[ch].data(),
                    nullptr, plr);
          }
        }
        assemble_lowrank_A_kernel<T>
            <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, k_tot, ne, rank, nullptr, plr, P_env + lay_.off_lowrank_v, full_A_or_dA);
        prof.mark("5a. orb+env_fwd + assemble_A");

        double* signs_k = arena.alloc<double>(M_mats);
        double* logdets_k = arena.alloc<double>(M_mats);
        const std::size_t s_idx =
            (this->active_state() < lay_.num_states) ? this->active_state() : 0;
        const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
        const T* det_log_w_fb = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
        if (use_fast_slater_inplace) {
          nf_valgrad_fast::launch_block_slogdet_invT_inplace<T>(
              ctx, M_mats, ne, full_A_or_dA, signs_k, logdets_k);
          prof.mark("5b. slogdet_and_inv");
          nf_valgrad_fast::combine_logsumexp_inplace_scale_kernel<T>
              <<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
                  B_c, static_cast<unsigned int>(k_tot),
                  static_cast<unsigned int>(cfg_.determinants), static_cast<unsigned int>(ne),
                  signs_k, logdets_k, j_neural, s_scale, d_sign_c, d_log_abs_c, full_A_or_dA,
                  static_cast<unsigned int>(s_idx), det_log_w_fb);
          prof.mark("5c. combine_logsumexp_dA");
        } else {
          T* ainv_k = arena.alloc<T>(M_mats * ne * ne);
          launch_nf_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A_or_dA, signs_k, logdets_k,
                                       ainv_k);
          prof.mark("5b. slogdet_and_inv");
          combine_logsumexp_primal_vjp_warp_kernel<T, true>
              <<<dim3(M_mats, (ne + 31) / 32, (ne + 31) / 32), 128, 0, ctx.stream()>>>(
                  B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, nullptr, j_neural,
                  s_scale, nullptr, d_sign_c, d_log_abs_c, full_A_or_dA, s_idx, det_log_w_fb);
          prof.mark("5c. combine_logsumexp_dA");
        }
      }

      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee_in_coord) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(
            ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_R_c, d_metric_c,
            d_log_abs_c, d_grad_c, nullptr);
      }
      prof.mark("5d. simple_ee_jastrow");

      T* dA = full_A_or_dA;
      T* dP = arena.alloc<T>(B_c * k_tot * ne * rank);
      lowrank_dP_kernel<T>
          <<<static_cast<unsigned int>((B_c * k_tot * ne * rank + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, k_tot, ne, rank, dA, P_env + lay_.off_lowrank_v, dP);
      prof.mark("5e. lowrank_dP");

      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        DeviceArenaScope ch_bwd_scope(arena);
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        gather_dorb_channel_kernel<T>
            <<<static_cast<unsigned int>((dY1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, ne, dA, dY1.data());
        DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        if (env1_coord[ch] != nullptr) {
          apply_cached_iso_env_coord_kernel<T>
              <<<static_cast<unsigned int>(B_c * ns), 128, 0, ctx.stream()>>>(
                  ne, s0, ns, m1, o1_lin[ch].data(), env1_v[ch].data(), env1_coord[ch], dY1.data(),
                  dX1.data(), d_grad_c);
        } else if (env1_iso_or_null) {
          const bool null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
          const auto& cm1 = lay_.env_1e_spec.channels[ch];
          DeviceMatrixView<T> env1_ch = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          detail::cuda_eval_envelope_channel_primal_batch<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env, d_kpoints_.data(), d_ae, d_r_ae,
              env1_ch);
          launch_iso_env_coord_vjp<T>(
              ctx, arena, B_c, ne, s0, ns, na, m1, null_1e, o1_lin[ch].data(), env1_ch.data(),
              dY1.data(), dX1.data(), null_1e ? nullptr : (P_env + cm1.off_pi),
              null_1e ? nullptr : (P_env + cm1.off_sigma), rae_loc_5p, d_grad_c);
        } else {
          DeviceMatrixView<T> dEnv1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          cuda_mul_vjp<T>(ctx, o1_lin[ch].data(), env1_v[ch].data(), dY1.data(), dX1.data(),
                          dEnv1.data(), dY1.size(), false);
          detail::cuda_accum_envelope_coord_vjp_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                         P_env, d_kpoints_.data(), ae_loc_5p,
                                                         rae_loc_5p, dEnv1, d_grad_c);
        }
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                      dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        scatter_add_spin_dx_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

        DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        gather_dorb_channel_kernel<T>
            <<<static_cast<unsigned int>((dYr.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
        DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        if (envr_coord[ch] != nullptr) {
          apply_cached_iso_env_coord_kernel<T>
              <<<static_cast<unsigned int>(B_c * ns), 128, 0, ctx.stream()>>>(
                  ne, s0, ns, mr, olr_lin[ch].data(), envr_v[ch].data(), envr_coord[ch], dYr.data(),
                  dXr.data(), d_grad_c);
        } else if (envr_iso_or_null) {
          const bool null_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
          const auto& cmr = lay_.env_lr_spec.channels[ch];
          launch_iso_env_coord_vjp<T>(
              ctx, arena, B_c, ne, s0, ns, na, mr, null_lr, olr_lin[ch].data(), envr_v[ch].data(),
              dYr.data(), dXr.data(), null_lr ? nullptr : (P_env + cmr.off_pi),
              null_lr ? nullptr : (P_env + cmr.off_sigma), rae_loc_5p, d_grad_c);
        } else {
          DeviceMatrixView<T> dEnvr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          cuda_mul_vjp<T>(ctx, olr_lin[ch].data(), envr_v[ch].data(), dYr.data(), dXr.data(),
                          dEnvr.data(), dYr.size(), false);
          detail::cuda_accum_envelope_coord_vjp_batch<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                         P_env, d_kpoints_.data(), ae_loc_5p,
                                                         rae_loc_5p, dEnvr, d_grad_c);
        }
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P_env + lay_.orbital_lr[ch].off_w, d_a, mr),
                      da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        scatter_add_spin_dx_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
      prof.mark("5f. orb+env_bwd (1e+lr)");
    }
  }

  // Branch C: Many-Body Neural Jastrow forward + VJP into `d_log_abs_c` and `da_cur`
  if (lay_.mbj.enabled) {
    DeviceArenaScope mb_scope(arena);
    const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
    DeviceMatrixView<T> h_mb = make_device_arena_matrix<T>(arena, B_c * ne, d_h);
    blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), h_mb);
    mb_jastrow_fwd_bwd_valgrad_kernel<T><<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
        B_c, ne, d_h, h_mb.data(), P + lay_.mbj.off_b1, P + lay_.mbj.w2.off_w, d_log_abs_c);
    blas::gemm<T>(ctx, h_mb, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), da_cur,
                  T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  }

  DeviceMatrixView<T> dg0_acc =
      (cfg_.num_layers > 1) ? make_device_arena_matrix<T>(arena, B_c * ne, d_g)
                            : DeviceMatrixView<T>{};
  const std::size_t max_qkv_cols = (n_dense > 0) ? dn_cols : l0_cols;
  T* d_qkvga = (use_attn_bwd_fast && cfg_.num_layers > 0)
                   ? arena.alloc<T>(B_c * ne * max_qkv_cols)
                   : nullptr;
  DeviceMatrixView<T> dQ, dK, dV, dB;
  if (!use_attn_bwd_fast && cfg_.num_layers > 0) {
    dQ = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    dK = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    dV = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    dB = make_device_arena_matrix<T>(arena, B_c * npairs, H);
  }
  DeviceMatrixView<T> d_b_u_all =
      (n_upairs > 0 && cfg_.num_layers > 0)
          ? make_device_arena_matrix<T>(arena, B_c * n_upairs, h_tot)
          : DeviceMatrixView<T>{};
  DeviceMatrixView<T> d_tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> d_tmp_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> dz_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  bool dg0_initialized = false;
  for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
      const std::size_t d = --rev_d;
      const auto& dm = lay_.dense_mlp[d];
      const auto& da = lay_.dense_attn[d];
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d].off) : nullptr;
      if (use_attn_bwd_fast) {
        T* dz_a_slice = d_qkvga + 2 * d_qk + d_a;
        nf_valgrad_fast::launch_fused_rmsnorm_g0_tanh_vjp<T>(
            ctx, da_prenorm[d].data(), ns_a, da_cur.data(), nullptr, nullptr, false, false,
            dm_tanh[d].data(), d_tmp_a.data(), dz_a_slice, dn_cols, B_c * ne, d_a);
        std::swap(da_cur, d_tmp_a);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_a, d_a,
                      T(1), dz_a_slice, dn_cols, P + dm.w_aa.off_w, d_a, T(1), da_cur.data(), d_a);

        const T* d_attn_in = da_cur.data();
        if (da.has_out_proj) {
          blas::gemm<T>(ctx, da_cur, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), d_tmp_a,
                        T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          d_attn_in = d_tmp_a.data();
        }
        const T* qkv_d = qkv_dn[d];
        nf_valgrad_fast::launch_attn_bwd_smem<T>(
            ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_d, qkv_d + d_qk, qkv_d + 2 * d_qk,
            dn_cols, dn_cols, dn_cols, dp_probs[d], d_attn_in, T(1), d_qkvga, d_qkvga + d_qk,
            d_qkvga + 2 * d_qk, dn_cols, dn_cols, dn_cols,
            (n_upairs > 0) ? d_b_u_all.data() : nullptr, h_tot, (1 + d) * H, use_bias_hm_bwd);
        prof.mark("6. dn_attn_bwd");

        // Single fused wide GEMM: `dg_cur += [dQ_unsc | dK | dV | dz_a] @ [q_w*s | k_w | v_w | w_ga]^T`!
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_g,
                      dn_cols, T(1), d_qkvga, dn_cols, w_dn_qkvga[d], dn_cols, T(1), dg_cur.data(),
                      d_g);
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_a, d_a,
                        T(1), d_qkvga + 2 * d_qk, dn_cols, P + da.v_w_a.off_w, d_a, T(1),
                        da_cur.data(), d_a);
        } else {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_a,
                        d_qk, inv_sqrt_qk, d_qkvga, dn_cols, P + da.q_w_a.off_w, d_qk, T(1),
                        da_cur.data(), d_a);
        }
        prof.mark("6. dn_proj_gemms");
      } else {
        if (cfg_.use_layer_norm) {
          rmsnorm_vjp_tokens_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              da_prenorm[d].data(), ns_a, da_cur.data(), d_tmp_a.data(), nullptr, B_c * ne, d_a);
          std::swap(da_cur, d_tmp_a);
        }
        cuda_tanh_vjp_from_output<T>(ctx, dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(),
                                     d_tmp_a.size(), false);
        blas::gemm<T>(ctx, d_tmp_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, d_tmp_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        const T* d_attn_in = da_cur.data();
        if (da.has_out_proj) {
          blas::gemm<T>(ctx, da_cur, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), d_tmp_a,
                        T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          d_attn_in = d_tmp_a.data();
        }

        // Extract compact Q, K, V from packed `qkv_dn[d]` for legacy fallback (`ne > 80`).
        DeviceArenaScope fb_scope(arena);
        DeviceMatrixView<T> q_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> k_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> v_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(q_fb.data(), d_qk * sizeof(T), qkv_dn[d],
                                              dn_cols * sizeof(T), d_qk * sizeof(T), B_c * ne,
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(k_fb.data(), d_qk * sizeof(T), qkv_dn[d] + d_qk,
                                              dn_cols * sizeof(T), d_qk * sizeof(T), B_c * ne,
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(v_fb.data(), d_a * sizeof(T), qkv_dn[d] + 2 * d_qk,
                                              dn_cols * sizeof(T), d_a * sizeof(T), B_c * ne,
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        launch_biased_attention_vjp<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_fb.data(),
                                       k_fb.data(), v_fb.data(), dp_probs[d], d_attn_in,
                                       inv_sqrt_qk, dB.data(), dQ.data(), dK.data(), dV.data());
        blas::gemm<T>(ctx, dQ, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur, T(1),
                      T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, dV, ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), da_cur,
                        T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          blas::gemm<T>(ctx, dQ, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur,
                        T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        blas::gemm<T>(ctx, dK, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur, T(1),
                      T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dV, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur, T(1),
                      T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        if (n_upairs > 0) {
          pack_dbias_to_upair_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * H + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, n_upairs, H, dB.data(), d_b_u_all.data(), h_tot,
                                 (1 + d) * H);
        }
      }
    } else if (ti == 0) {
      if (cfg_.use_layer_norm) {
        nf_valgrad_fast::launch_fused_rmsnorm_g0_tanh_vjp<T>(
            ctx, a0_prenorm.data(), P + lay_.norm_a0.off, da_cur.data(), nullptr, nullptr, false,
            false, nullptr, d_tmp_a.data(), nullptr, d_a, B_c * ne, d_a);
        std::swap(da_cur, d_tmp_a);
      }
      if (cfg_.use_l0_residual) {
        if (lay_.attn_l0.has_res_proj) {
          blas::gemm<T>(ctx, da_cur,
                        ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), dg_cur,
                        T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          blas::axpy<T>(ctx, dg_cur.size(), T(1), da_cur.data(), dg_cur.data());
        }
      }
      if (lay_.attn_l0.has_out_proj) {
        blas::gemm<T>(ctx, da_cur, ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a),
                      d_tmp_a, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        std::swap(da_cur, d_tmp_a);
      }
      if (use_attn_bwd_fast) {
        nf_valgrad_fast::launch_attn_bwd_smem<T>(
            ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_l0, qkv_l0 + d_qk, qkv_l0 + 2 * d_qk,
            l0_cols, l0_cols, l0_cols, p0_probs, da_cur.data(), T(1), d_qkvga, d_qkvga + d_qk,
            d_qkvga + 2 * d_qk, l0_cols, l0_cols, l0_cols,
            (n_upairs > 0) ? d_b_u_all.data() : nullptr, h_tot, 0, use_bias_hm_bwd);
        prof.mark("6. l0_attn_bwd");
        // Single fused wide GEMM: `dg_cur += [dQ_unsc | dK | dV] @ [q_w*s | k_w | v_w]^T`!
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_g,
                      l0_cols, T(1), d_qkvga, l0_cols, w_l0_qkv, l0_cols, T(1), dg_cur.data(), d_g);
        prof.mark("6. l0_proj_gemm");
      } else {
        DeviceArenaScope fb_scope(arena);
        DeviceMatrixView<T> q_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> k_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> v_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(q_fb.data(), d_qk * sizeof(T), qkv_l0,
                                              l0_cols * sizeof(T), d_qk * sizeof(T), B_c * ne,
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(k_fb.data(), d_qk * sizeof(T), qkv_l0 + d_qk,
                                              l0_cols * sizeof(T), d_qk * sizeof(T), B_c * ne,
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(v_fb.data(), d_a * sizeof(T), qkv_l0 + 2 * d_qk,
                                              l0_cols * sizeof(T), d_a * sizeof(T), B_c * ne,
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        launch_biased_attention_vjp<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_fb.data(),
                                       k_fb.data(), v_fb.data(), p0_probs, da_cur.data(),
                                       inv_sqrt_qk, dB.data(), dQ.data(), dK.data(), dV.data());
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, dQ, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur, T(1),
                      T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur, T(1),
                      T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dV, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur, T(1),
                      T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        if (n_upairs > 0) {
          pack_dbias_to_upair_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * H + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, n_upairs, H, dB.data(), d_b_u_all.data(), h_tot, 0);
        }
      }
    }

    const std::size_t n_mlp = lay_.mlp[ti].size();
    const T* ns_g = cfg_.use_layer_norm ? (P + lay_.norm_g[ti].off) : nullptr;
    const T* gs_ptr = (ti > 0) ? (P + lay_.g0_scale[ti - 1].off) : nullptr;
    const bool init_dg0 = (ti > 0) && !dg0_initialized;
    if (ti > 0) dg0_initialized = true;
    const bool add_dg0 = (ti == 0) && dg0_initialized;

    // Fused RMSNorm VJP + g0_scale VJP (+ final dg0_acc add on ti==0) + last MLP layer tanh VJP!
    // Zero `cudaMemcpyAsync`, zero `cudaMemsetAsync(dg0_acc)`, zero `blas::axpy`!
    nf_valgrad_fast::launch_fused_rmsnorm_g0_tanh_vjp<T>(
        ctx, g_prenorm[ti].data(), ns_g, dg_cur.data(), gs_ptr,
        (cfg_.num_layers > 1) ? dg0_acc.data() : nullptr, init_dg0, add_dg0,
        (n_mlp > 0) ? mlp_y[ti][n_mlp - 1].data() : nullptr, d_tmp_g.data(),
        (n_mlp > 0) ? dz_g.data() : nullptr, d_g, B_c * ne, d_g);
    std::swap(dg_cur, d_tmp_g);

    if (n_mlp > 0) {
      DeviceArenaScope mlp_bwd_scope(arena);
      DeviceMatrixView<T> dz = dz_g;
      for (std::size_t pi = n_mlp; pi-- > 0;) {
        const auto& mr = lay_.mlp[ti][pi];
        if (pi + 1 < n_mlp) {
          if (!nf_valgrad_fast::launch_tanh_vjp_vec<T>(ctx, mlp_y[ti][pi].data(), dz.data(),
                                                       dz.size())) {
            cuda_tanh_vjp_from_output<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.data(),
                                         dz.size(), false);
          }
        }
        DeviceMatrixView<T> dz_prev =
            (pi == 0) ? dg_cur : make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      dz_prev, T(1), (pi == 0) ? T(1) : T(0), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
        dz = dz_prev;
      }
    }
    prof.mark("6. mlp_bwd_layer");
  }
  prof.mark("6. backbone_bwd (attn+mlp)");

  // Single fused unordered-pair bias VJP GEMM directly into `d_pair_f_u` (with `ldc = dpf_ld`!)
  if (n_upairs > 0 && cfg_.num_layers > 0 && d_pair_f_u_ptr != nullptr) {
    if (use_bias_hm_bwd) {
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kTrans, blas::Transpose::kTrans, n_upairs, kPairFeatDim, h_tot,
          T(1), d_b_u_all.data(), n_upairs, static_cast<long long>(h_tot * n_upairs), pair_w_cat,
          h_tot, 0LL, d_pair_f_initialized ? T(1) : T(0), d_pair_f_u_ptr, dpf_ld,
          static_cast<long long>(n_upairs * dpf_ld), B_c);
    } else {
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * n_upairs,
                    kPairFeatDim, h_tot, T(1), d_b_u_all.data(), h_tot, pair_w_cat, h_tot,
                    d_pair_f_initialized ? T(1) : T(0), d_pair_f_u_ptr, dpf_ld);
    }
    d_pair_f_initialized = true;
  }

  T* d_feat_ptr = nullptr;
  if (d1_in > 0) {
    DeviceMatrixView<T> d_feat = make_device_arena_matrix<T>(arena, B_c * ne, d1_in);
    blas::gemm<T>(ctx, dg_cur, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d1_in, d_g, d_g),
                  d_feat, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    d_feat_ptr = d_feat.data();
  }
  prof.mark("7. pair_b_gemm + embed_bwd");

  if (use_fast_coord_vjp && fast_iso_orb) {
    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    const std::size_t coord_smem = (7 * ne) * sizeof(T);
    nf_valgrad_fast::valgrad_accum_coord_vjp_obc_smem_kernel<T>
        <<<static_cast<unsigned int>(B_c), 256, coord_smem, ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(na),
            static_cast<unsigned int>(n_upairs), fp, d_R_c, d_spins_.data(), d_ae,
            d_r_ae, d_feat_ptr, pair_d1_u_ptr, d_pair_f_initialized ? d_pair_f_u_ptr : nullptr,
            static_cast<unsigned int>(dpf_ld), nj_du_coeff_ptr, fuse_simple_ee_in_coord, jp.n_alpha,
            fuse_simple_ee_in_coord ? (P + jp.off_ee_par) : nullptr,
            fuse_simple_ee_in_coord ? (P + jp.off_ee_anti) : nullptr, d_log_abs_c, d_grad_c);
  } else {
    accum_nf_coord_vjp_upair_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, n_upairs, d1_in, d_R_c, d_spins_.data(), d_metric_c, feat_5p, d_feat_ptr,
        pair_d1_u_ptr, (n_upairs > 0 && d_pair_f_initialized) ? d_pair_f_u_ptr : nullptr,
        lay_.nj.enabled, static_cast<T>(cfg_.pair_jastrow_scale), damping,
        (lay_.nj.enabled && n_upairs > 0 && !nj_z_u.empty()) ? nj_z_u.data() : nullptr, d_grad_c);
  }
  if (lay_.has_en_jastrow && na > 0) {
    const unsigned int en_blks = static_cast<unsigned int>((B_c * 32 + 127) / 128);
    if (d_metric_c == nullptr) {
      eval_en_jastrow_valgrad_obc_accum_kernel<T><<<en_blks, 128, 0, ctx.stream()>>>(
          B_c, ne, na, P + lay_.off_en_jastrow, d_ae, d_r_ae, d_log_abs_c, d_grad_c);
    } else {
      eval_en_jastrow_jet_accum_kernel<T><<<en_blks, 128, 0, ctx.stream()>>>(
          B_c, ne, na, P + lay_.off_en_jastrow, rae_loc_5p, /*has_metric=*/true, d_log_abs_c,
          d_grad_c, nullptr);
    }
  }
  prof.mark("8. accum_coord_vjp");
}

template <typename T>
void GpuNodusFormer<T>::eval_val_grad_chunk(CudaContext& ctx,
                                            std::size_t B_c,
                                            const T* d_R_c,
                                            T* d_sign_c,
                                            T* d_log_abs_c,
                                            T* d_grad_c,
                                            const T* d_metric_c) const {
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk(ctx, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }
  if (B_c == 0) return;
  ctx.bind_device();

  const bool iso_or_null_envs =
      (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
       lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull) &&
      (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
       lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone || d_metric_c != nullptr || !iso_or_null_envs ||
      nf_valgrad_fast::profile_vg_enabled()) {
    eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                             d_metric_c);
    return;
  }

  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();

  int b_idx = -1;
  for (int b = 0; b < kNumValGradBuckets; ++b) {
    const auto& bk = val_grad_buckets_[b];
    if (bk.bc == B_c && bk.stream == ctx.stream() && bk.prec == prec && bk.state == s_idx &&
        bk.scale == s_scale) {
      b_idx = b;
      break;
    }
  }

  if (b_idx < 0) {
    int victim = 0;
    for (int b = 0; b < kNumValGradBuckets; ++b) {
      if (val_grad_buckets_[b].bc == 0) {
        victim = b;
        break;
      }
      if (val_grad_buckets_[b].last_use < val_grad_buckets_[victim].last_use) {
        victim = b;
      }
    }
    auto& bk = val_grad_buckets_[victim];
    const auto bytes_per_walker = this->walker_bytes_[this->Jet][2];
    const auto graph_budget = bk.arena.reusable_bytes() + ctx.free_and_total_vram().first / 2;
    if (bytes_per_walker && B_c > graph_budget / bytes_per_walker) {
      DeviceArenaScope scope(ctx.arena());
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                               nullptr);
      return;
    }
    if (bk.bc != 0 && bk.stream != nullptr && bk.stream != ctx.stream()) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (bk.direct_slots[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(bk.direct_slots[i].exec);
        bk.direct_slots[i].exec = nullptr;
      }
      bk.direct_slots[i].r_ptr = nullptr;
      bk.direct_slots[i].s_ptr = nullptr;
      bk.direct_slots[i].l_ptr = nullptr;
      bk.direct_slots[i].g_ptr = nullptr;
    }
    bk.bc = 0;
    DeviceArenaScope warm_io_scope(ctx.arena());
    T* warm_sign = (d_sign_c != nullptr) ? d_sign_c : ctx.arena().template alloc<T>(B_c);
    T* warm_log = (d_log_abs_c != nullptr) ? d_log_abs_c : ctx.arena().template alloc<T>(B_c);
    eval_val_grad_chunk_impl(ctx, bk.arena, B_c, d_R_c, warm_sign, warm_log, d_grad_c, nullptr);
    bk.stream = ctx.stream();
    bk.prec = prec;
    bk.bc = B_c;
    bk.state = s_idx;
    bk.scale = s_scale;
    bk.last_use = ++val_grad_lru_tick_;
    return;
  }

  auto& bk = val_grad_buckets_[b_idx];
  bk.last_use = ++val_grad_lru_tick_;

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    const auto& slot = bk.direct_slots[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c && slot.g_ptr == d_grad_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    auto& slot = bk.direct_slots[i];
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      {
        ScopedStreamCapture cap(ctx.stream());
        eval_val_grad_chunk_impl(ctx, bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                                 nullptr);
        graph = cap.finish();
      }
      const cudaError_t inst_err = cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0);
      (void)cudaGraphDestroy(graph);
      FERMINET_CUDA_CHECK(inst_err);
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      slot.g_ptr = d_grad_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  // Use the last slot for the rest of the walker chunks. Its graph sees stable
  // I/O addresses even when the caller advances to the next set of walkers.
  auto& slot = bk.direct_slots[kNumDirectSlots - 1];
  DeviceArenaScope staging_scope(bk.arena);
  const std::size_t coords = B_c * sys_.coord_dim();
  T* r = bk.arena.template alloc<T>(2 * coords + 2 * B_c);
  T* grad = r + coords;
  T* sign = grad + coords;
  T* log_abs = sign + B_c;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(r, d_R_c, coords * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));
  if (slot.r_ptr == nullptr) {
    // Warm the new arena layout before capture, including both optional outputs.
    eval_val_grad_chunk_impl(ctx, bk.arena, B_c, r, sign, log_abs, grad, nullptr);
    slot.r_ptr = r;
  } else {
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      {
        ScopedStreamCapture cap(ctx.stream());
        eval_val_grad_chunk_impl(ctx, bk.arena, B_c, r, sign, log_abs, grad, nullptr);
        graph = cap.finish();
      }
      const cudaError_t inst_err = cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0);
      (void)cudaGraphDestroy(graph);
      FERMINET_CUDA_CHECK(inst_err);
    }
    FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
  }
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, sign, B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, log_abs, B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_grad_c, grad, coords * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));
}

template <typename T>
void GpuNodusFormer<T>::eval_val_grad_batch(CudaContext& ctx,
                                            std::size_t B,
                                            const T* d_R,
                                            T* d_sign,
                                            T* d_log_abs,
                                            T* d_grad_r,
                                            const T* d_metric_chol_LT) const {
  if (B == 0) return;
  if (d_grad_r == nullptr) {
    eval_log_psi_batch(ctx, B, d_R, d_sign, d_log_abs);
    return;
  }
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t coord_cap = this->coordinate_chunk_size();
  const std::size_t default_coord_cap = (ne >= 48) ? 256 : 1024;
  const std::size_t tuned_cap =
      (ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : 1024));
  std::size_t chunk = (coord_cap == default_coord_cap)
                          ? tuned_cap
                          : ((coord_cap > 0) ? std::min(coord_cap, tuned_cap) : tuned_cap);
  const unsigned vg_mode = 2 + (d_metric_chol_LT != nullptr);
  const std::size_t vg_bytes = this->walker_bytes_[this->Jet][vg_mode];
  const bool calibrating = (vg_bytes == 0);
  std::size_t reusable = 0;
  for (const auto& b : val_grad_buckets_) {
    if (b.bc == chunk) reusable = std::max(reusable, b.arena.reusable_bytes());
  }
  this->walker_chunks(ctx, B, chunk, this->Jet, vg_mode,
                      [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
    T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
    T* g_c = d_grad_r + b0 * D;
    const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
    if (calibrating || B_c < this->last_chunks_[this->Jet]) {
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
    } else {
      eval_val_grad_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
    }
  }, reusable, /*uniform_power_of_two=*/true);
}

// =============================================================================
// 3. Batched Analytical Forward-Laplacian (`eval_jet_batch`)
// =============================================================================

namespace {
template <typename T>
__global__ void copy_orbital_tile_values(DeviceJetView<T> jet,
                                         std::size_t pitch,
                                         std::size_t column,
                                         T* output) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= jet.batch_size() * jet.flat_dim()) return;
  output[(i / jet.channels()) * pitch + column + i % jet.channels()] =
      jet.val_ptr(i / jet.flat_dim())[i % jet.flat_dim()];
}

template <typename T>
void save_plane(CudaContext& ctx,
                DeviceBuffer<T>& buffer,
                std::size_t offset,
                DeviceJetView<T> jet) {
  const auto width = jet.flat_dim();
  if (width == 0 || jet.batch_size() == 0) return;
  FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
      buffer.data() + offset * width, width * sizeof(T), jet.data(),
      jet.walker_stride() * sizeof(T), width * sizeof(T), jet.batch_size(),
      cudaMemcpyDeviceToDevice, ctx.stream()));
}

template <typename T>
__global__ void checkpoint_slater_adjoint(std::size_t ne,
                                          std::size_t K,
                                          std::size_t count,
                                          const T* inverse,
                                          const double* weights,
                                          const T* walker_weights,
                                          T* dA) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto m = i / (ne * ne);
  const auto ij = i % (ne * ne);
  const double w = weights[m] * (walker_weights ? static_cast<double>(walker_weights[m / K]) : 1.0);
  dA[i] = (w == 0.0)
              ? T(0)
              : static_cast<T>(w * static_cast<double>(
                                       inverse[m * ne * ne + (ij % ne) * ne + ij / ne]));
}
}  // namespace

template <typename T>
bool GpuNodusFormer<T>::prepare_tape(CudaContext& ctx, std::size_t batch, const T* R) const {
  ctx.bind_device();
  auto& tape = tape_;
  tape.batch = 0;
  if (batch == 0) return false;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone) return false;
  if (tape.stream != nullptr && tape.stream != ctx.stream()) {
    FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
  }

  const std::size_t ne = sys_.num_electrons();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;

  const std::size_t g = ne * d_g;
  const std::size_t a = ne * d_a;
  const std::size_t q = ne * d_qk;
  const std::size_t probs = ne * ne * H;
  const std::size_t feature = ne * d_in;
  const std::size_t inv = k_tot * ne * ne;
  const std::size_t plr_width = k_tot * ne * rank;

  std::size_t t_per_walker = 3 * ne + feature + g + inv + 2 + inv + 2 * plr_width;
  for (const auto& mlp : lay_.mlp) {
    t_per_walker += (cfg_.use_layer_norm ? 2 : 1) * g;
    for (const auto& layer : mlp) t_per_walker += ne * layer.out_dim;
  }
  if (cfg_.num_layers > 0) {
    // L0: q, k, v, probs, [attn_out if o_w], [attended if LN], post (no input/tanh/pre).
    t_per_walker +=
        2 * q + probs + (cfg_.use_layer_norm ? 3 : 2) * a + (lay_.attn_l0.has_out_proj ? a : 0);
    // Dense steps: q, k, v, probs, [attn_out if o_w], attended, tanh, [pre if LN], post.
    for (std::size_t d = 0; d < n_dense; ++d) {
      t_per_walker += 2 * q + probs + (cfg_.use_layer_norm ? 5 : 4) * a +
                      (lay_.dense_attn[d].has_out_proj ? a : 0);
    }
  }
  if (lay_.nj.enabled && n_upairs > 0) {
    t_per_walker += ne * cfg_.pair_jastrow_ctx_dim;
  }

  const std::size_t need_bytes =
      (batch * t_per_walker + num_params_) * sizeof(T) + batch * k_tot * sizeof(double) +
      sizeof(int);
  const std::size_t free_vram = ctx.free_and_total_vram().first;
  const std::size_t avail = free_vram + tape.reusable_bytes();
  constexpr std::size_t kTapeMinHeadroom = 4ULL << 30;
  const bool fits_tape_budget =
      (need_bytes <= avail / 3) ||
      (avail >= 2 * kTapeMinHeadroom && need_bytes <= avail / 2 &&
       need_bytes + kTapeMinHeadroom <= avail);
  if (!fits_tape_budget) {
    tape.release();
    return false;
  }
  if (tape.reusable_bytes() > 0 && need_bytes > free_vram &&
      tape.positions.capacity() < batch * 3 * ne) {
    tape.release();
  }

  tape.layers.resize(lay_.mlp.size());
  for (std::size_t t = 0; t < tape.layers.size(); ++t) {
    auto& layer = tape.layers[t];
    if (cfg_.use_layer_norm) {
      layer.pre.resize(batch * g);
    } else {
      layer.pre = DeviceBuffer<T>{};
    }
    layer.post.resize(batch * g);
    layer.mlp.resize(lay_.mlp[t].size());
    for (std::size_t p = 0; p < layer.mlp.size(); ++p) {
      layer.mlp[p].resize(batch * ne * lay_.mlp[t][p].out_dim);
    }
  }
  tape.attention.resize((cfg_.num_layers > 0) ? (1 + n_dense) : 0);
  for (std::size_t idx = 0; idx < tape.attention.size(); ++idx) {
    auto& att = tape.attention[idx];
    const bool has_op =
        (idx == 0) ? lay_.attn_l0.has_out_proj : lay_.dense_attn[idx - 1].has_out_proj;
    att.q.resize(batch * q);
    att.k.resize(batch * q);
    att.v.resize(batch * a);
    att.probabilities.resize(batch * probs);
    if (has_op) {
      att.attn_out.resize(batch * a);
    } else {
      att.attn_out = DeviceBuffer<T>{};
    }
    if (idx == 0) {
      if (cfg_.use_layer_norm) {
        att.attended.resize(batch * a);
      } else {
        att.attended = DeviceBuffer<T>{};
      }
      att.tanh = DeviceBuffer<T>{};
      att.pre = DeviceBuffer<T>{};
      att.post.resize(batch * a);
    } else {
      att.attended.resize(batch * a);
      att.tanh.resize(batch * a);
      if (cfg_.use_layer_norm) {
        att.pre.resize(batch * a);
      } else {
        att.pre = DeviceBuffer<T>{};
      }
      att.post.resize(batch * a);
    }
  }
  if (rank > 0) {
    tape.plr.resize(batch * plr_width);
  } else {
    tape.plr = DeviceBuffer<T>{};
  }
  tape.orbitals.resize(lay_.active_spin_counts.size());
  tape.lowrank.resize(lay_.active_spin_counts.size());
  for (std::size_t ch = 0; ch < tape.orbitals.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    tape.orbitals[ch].resize(batch * ns * k_tot * ne);
    if (rank > 0) {
      tape.lowrank[ch].resize(batch * ns * k_tot * rank);
    } else {
      tape.lowrank[ch] = DeviceBuffer<T>{};
    }
  }
  if (lay_.nj.enabled && n_upairs > 0) {
    tape.nj_u.resize(batch * ne * cfg_.pair_jastrow_ctx_dim);
  } else {
    tape.nj_u = DeviceBuffer<T>{};
  }
  tape.g0.resize(batch * g);
  tape.features.resize(batch * feature);
  tape.inverse.resize(batch * inv);
  tape.weights.resize(batch * k_tot);
  tape.slater_sign.resize(batch);
  tape.slater_log.resize(batch);
  tape.positions.resize(batch * 3 * ne);
  tape.params.resize(num_params_);
  tape.mismatch.resize(1);
  if (tape.positions.bytes() > 0) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape.positions.data(), R, tape.positions.bytes(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (tape.params.bytes() > 0) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape.params.data(), d_params_.data(), tape.params.bytes(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  tape.stream = ctx.stream();
  tape.precision = ctx.matmul_precision();
  tape.state = this->active_state();
  return true;
}

template <typename T>
bool GpuNodusFormer<T>::matches_tape(CudaContext& ctx, std::size_t batch, const T* R) const {
  ctx.bind_device();
  auto& tape = tape_;
  if (tape.batch != batch || tape.state != this->active_state() ||
      tape.precision != ctx.matmul_precision()) {
    return false;
  }
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone) return false;
  if (tape.stream != ctx.stream()) {
    FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    tape.stream = ctx.stream();
  }
  return detail::tape_inputs_match(ctx, tape.positions, R, tape.params, d_params_.data(),
                                   tape.mismatch);
}

template <typename T>
void GpuNodusFormer<T>::eval_jet_chunk(CudaContext& ctx,
                                       std::size_t B_c,
                                       const T* d_R_c,
                                       T* d_sign_c,
                                       T* d_log_abs_c,
                                       T* d_grad_c,
                                       T* d_lap_c,
                                       const T* d_metric_c,
                                       bool record,
                                       std::size_t offset,
                                       bool all_states,
                                       std::size_t state_stride) const {
  if (d_lap_c == nullptr) {
    eval_val_grad_chunk(ctx, B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c, d_metric_c);
    return;
  }

  // Enable IEEE-754 FP64 Tensor Cores (DMMA) on Ampere+ when running T == double under default
  // `kPedanticFp32` context mode (`CUBLAS_DEFAULT_MATH` is still strict IEEE-754 double!).
  struct ScopedFp64Dmma {
    CudaContext& ctx_;
    MatmulPrecision prev_;
    bool changed_ = false;
    explicit ScopedFp64Dmma(CudaContext& c) : ctx_(c), prev_(c.matmul_precision()) {
      if constexpr (std::is_same_v<T, double>) {
        if (prev_ == MatmulPrecision::kPedanticFp32 && c.props().major >= 8) {
          c.set_matmul_precision(MatmulPrecision::kDefaultFp32);
          changed_ = true;
        }
      }
    }
    ~ScopedFp64Dmma() {
      if (changed_) ctx_.set_matmul_precision(prev_);
    }
  };
  ScopedFp64Dmma fp64_dmma_guard(ctx);

  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  // Large orbital matrices amplify changes in cuBLAS's reduction order. Keep
  // FP32 projection shapes fixed per walker via stream-capture-safe `strideW = 0`
  // strided-batched GEMM so chunking (`B_c = 1` vs `B_c > 1`) and graph capture agree bitwise!
  const auto aligned4 = [](const T* p, std::size_t stride) {
    return reinterpret_cast<std::uintptr_t>(p) % 16 == 0 && stride % 4 == 0;
  };
  auto linear = [&](ConstDeviceJetView<T> x, ConstDeviceMatrixView<T> w, const T* bias,
                    DeviceJetView<T> y) {
    if (x.empty() || y.empty()) return;
    if (std::is_same_v<T, float> && x.channels() >= 128 &&
        ctx.matmul_precision() == MatmulPrecision::kPedanticFp32) {
      // Keep the cuBLAS reduction shape fixed across walkers and derivative planes.
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, x.num_tokens(), y.channels(),
          x.channels(), T(1), x.data(), x.channels(), static_cast<long long>(x.flat_dim()),
          w.data(), w.ld(), 0LL, T(0), y.data(), y.channels(), static_cast<long long>(y.flat_dim()),
          x.batch_size() * (x.coord_dim() + 2));
      if (bias != nullptr) cuda_add_bias_jet<T>(ctx, bias, y);
      return;
    }
    if (x.channels() == w.rows() &&
        nf_attn_fast::linear_tc<T>(ctx, x.batch_size() * (x.coord_dim() + 2) * x.num_tokens(),
                                   y.channels(), x.channels(), x.data(), x.channels(), w.data(),
                                   w.ld(), y.data(), y.channels())) {
      if (bias != nullptr) cuda_add_bias_jet<T>(ctx, bias, y);
      return;
    }
    cuda_linear_jet<T>(ctx, x, w, bias, y);
  };
  auto apply_rmsnorm_inplace = [&](DeviceJetView<T>& jet, const T* scale) {
    if (jet.channels() <= 512) {
      launch_rmsnorm_jet<T>(ctx, jet, scale, jet);
    } else {
      DeviceArenaScope tmp_scope(ctx.arena());
      DeviceJetView<T> tmp = make_device_arena_jet<T>(
          ctx.arena(), jet.batch_size(), jet.coord_dim(), jet.num_tokens(), jet.channels());
      launch_rmsnorm_jet<T>(ctx, jet, scale, tmp);
      cuda_copy_jet<T>(ctx, tmp, jet);
    }
  };

  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t scr_l0 = 12 * ne + cfg_.heads_dim;
  const std::size_t scr_dn = 11 * ne + cfg_.heads_dim + 3 * cfg_.qk_dim +
                             cfg_.qk_dim * cfg_.heads_dim + cfg_.qk_dim * cfg_.qk_dim;
  const std::size_t scr_stride = std::max(scr_l0, scr_dn);
  const std::size_t smem_attn = 4 * scr_stride * sizeof(T);
  const bool any_dense_v = std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                                       [](const auto& da) { return da.is_dense_v; });
  const bool any_out_proj =
      (cfg_.num_layers > 0) &&
      (lay_.attn_l0.has_out_proj ||
       std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                   [](const auto& da) { return da.has_out_proj; }));
  const bool coop_fp64_attn =
      !any_dense_v && !any_out_proj &&
      use_cooperative_dense_jet<T>(ne, cfg_.qk_dim, cfg_.heads_dim) &&
      ctx.props().major >= 8 && smem_attn <= max_smem;
  const std::size_t smem_dense = smem_attn / 4;
  if (coop_fp64_attn) {
    if (smem_attn > def_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          sparse_qk_bias_attention_jet_upair_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_attn)));
    }
    if (smem_dense > def_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          dense_jet_attention_kernel<T>(ne, cfg_.qk_dim, cfg_.heads_dim),
          cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_dense)));
    }
  }
  const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);

  const auto needs_ae_grad = [](net::EnvelopeKind kind) {
    return kind != net::EnvelopeKind::kNull && kind != net::EnvelopeKind::kIsotropic;
  };
  DeviceJetView<T> ae_loc_5p;
  if (needs_ae_grad(lay_.env_1e_spec.cfg.kind) || needs_ae_grad(lay_.env_lr_spec.cfg.kind)) {
    ae_loc_5p = make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na, 3);
  }
  DeviceJetView<T> rae_loc_5p = make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na, 1);
  DeviceJetView<T> g_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_g);

  const bool lr_iso_or_null =
      (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
       lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const T* olr_w0_eff = nullptr;
  const T* olr_w1_eff = nullptr;
  long long olr_stride_eff = -1LL;
  get_eff_olr_ptrs<T>(ctx, ctx.arena(), cfg_, lay_, P, olr_w0_eff, olr_w1_eff, olr_stride_eff);
  (void)olr_stride_eff;
  const T* lv_eff_jet = get_eff_lv_ptr<T>(ctx, ctx.arena(), cfg_, lay_, P);
  const bool use_token_major_a = !coop_fp64_attn && lr_iso_or_null && (cfg_.num_layers > 0);
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t ns0 = (n_ch >= 1) ? lay_.active_spin_counts[0] : 0;
  const std::size_t ns1 = (n_ch == 2) ? lay_.active_spin_counts[1] : 0;
  const bool spin_partition_ok =
      (n_ch == 1 && lay_.active_spin_offsets[0] == 0 && ns0 == ne) ||
      (n_ch == 2 && lay_.active_spin_offsets[0] == 0 && lay_.active_spin_offsets[1] == ns0 &&
       ns0 + ns1 == ne);
  const std::size_t smem_r16_traces = (2 * ne * 16 + 2048) * sizeof(T);
  const bool r16_traces_fit_smem = (smem_r16_traces + 256 <= max_smem);
  const std::size_t smem_r24_traces =
      nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 24>(ne);
  const std::size_t smem_r32_traces =
      nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 32>(ne);
  const bool use_spin_ec_r24_32 =
      use_token_major_a && spin_partition_ok && (ne >= 8) &&
      ((rank == 24 && smem_r24_traces + 256 <= max_smem) ||
       (rank == 32 && smem_r32_traces + 256 <= max_smem));
  const bool zero_scatter_lr_tm =
      use_spin_ec_r24_32 ||
      (use_token_major_a && (rank > 0) &&
       ((ne <= 32) ? (rank <= 16) : (rank == 16 && (r16_traces_fit_smem || k_tot <= 8))));
  const bool use_tm_r16_slater =
      use_spin_ec_r24_32 ||
      (zero_scatter_lr_tm && (rank == 16) && (r16_traces_fit_smem || k_tot <= 8) && (ne >= 8));
  const bool use_spin_ec_lr =
      use_spin_ec_r24_32 || (use_tm_r16_slater && spin_partition_ok && r16_traces_fit_smem);
  const bool use_fused_olr_traces_fp32 =
      std::is_same_v<T, float> && use_spin_ec_lr && (ne > 32) && (d_a == 64) && (rank == 16) &&
      (nf_slater::detail::kFusedOlrTracesSmemBytes + 256 <= max_smem);
  const bool dense_steps_valid =
      (n_dense > 0) && (lay_.dense_steps[0] >= 1) &&
      (lay_.dense_steps[n_dense - 1] < cfg_.num_layers);
  const bool use_head_major_a_fp32 =
      !any_dense_v && !any_out_proj && !cfg_.use_l0_residual && !lay_.mbj.enabled &&
      std::is_same_v<T, float> && use_spin_ec_lr && (ne > 32) && dense_steps_valid &&
      (H == 4) && (cfg_.qk_dim == 8) && (cfg_.heads_dim == 64 ? false : (cfg_.heads_dim == 16)) &&
      (d_a == 64) && (nf_attn_fast::detail_attn::kFusedWaaHmSmemWithQ <= max_smem);
  const bool use_compact_l0_c256 =
      !cfg_.use_l0_residual && !lay_.mbj.enabled &&
      use_token_major_a && (H == 4) && (cfg_.qk_dim == 8) && (cfg_.heads_dim == 64) &&
      (d_a == 256) && (ne >= 8) && (B_c <= 65535) &&
      (nf_attn_fast::compact_c256_attn_smem_bytes<T>(ne) <= max_smem) &&
      nf_attn_fast::can_use_exact_tc_c256<T>(ctx);
  const bool use_factored_l0_d0_c256 =
      use_compact_l0_c256 && dense_steps_valid && (lay_.dense_steps[0] == 1) &&
      !lay_.attn_l0.has_out_proj && !lay_.dense_attn[0].is_dense_v &&
      !lay_.dense_attn[0].has_out_proj;
  const bool use_compact_l0_wo_c256 =
      use_compact_l0_c256 && lay_.attn_l0.has_out_proj;
  const bool use_tm_c256 =
      use_token_major_a && (d_a == 256) && (ne >= 8) && (B_c <= 65535);
  const bool use_tc_c256_general = use_tm_c256 && nf_attn_fast::can_use_exact_tc_c256<T>(ctx);
  // QK64 L0 uses native FMA and cuBLAS in the requested precision, not the split TC GEMM.
  const bool use_compact_l0_dv_c256 =
      !cfg_.use_l0_residual && !lay_.mbj.enabled &&
      dense_steps_valid && !lay_.attn_l0.has_out_proj && lay_.dense_attn[0].is_dense_v &&
      (use_compact_l0_c256 || (use_tm_c256 && H == 4 && cfg_.qk_dim == 64 &&
                               nf_attn_fast::compact_l0_smem_bytes<T, 64>(ne) <= max_smem));
  const bool use_tc_c256 =
      use_factored_l0_d0_c256 && nf_attn_fast::can_use_exact_tc_c256<T>(ctx);
  const bool compact_projected_q =
      std::is_same_v<T, float> && ne <= 32 && ctx.matmul_precision() == MatmulPrecision::kDefaultFp32 &&
      nf_attn_fast::detail_tc::kFusedWaaWo3xFp16V2SmemBytes + 1024 <= max_smem;
  const bool use_fp64_large_rank16 =
      std::is_same_v<T, double> && ne > 108 && rank == 16;
  const std::size_t K_tile =
      (!lr_iso_or_null || ne <= 32 || use_fp64_large_rank16 || use_fused_olr_traces_fp32)
          ? k_tot
          : (zero_scatter_lr_tm && rank == 16 && ne <= 64
                 ? k_tot
                 : (zero_scatter_lr_tm && rank == 16 && ne <= 108 ? std::min<std::size_t>(8, k_tot)
                                                                  : std::min<std::size_t>(4, k_tot)));
  const std::size_t n_olr_total = k_tot * rank;
  const bool narrow_olr = n_olr_total == 64 && any_dense_v && cfg_.use_attn_out_proj &&
                          compact_projected_q && H == 4 && cfg_.qk_dim == 8;
  const bool fuse_olr_into_last_dense =
      !lay_.mbj.enabled &&
      std::is_same_v<T, float> &&
      (use_tc_c256 || (use_tc_c256_general && dense_steps_valid)) &&
      use_spin_ec_lr && (rank == 16) &&
      (narrow_olr || (n_olr_total >= 128 && n_olr_total % 128 == 0)) &&
      (K_tile == k_tot);
  // Exact 8x FLOP-reduced factored `d0` `W_aa` on DMMA GPUs (A100/H100 FP64); on exact TC paths
  // (`3x-FP16` / `Ozaki-II`), the fused TC mega-kernel + `FuseWqa` beats SIMT `d0` by ~1.8-2x!
  const bool use_factored_d0_waa =
      !use_tc_c256 && use_factored_l0_d0_c256 && (32 * 256 * sizeof(T) <= max_smem) &&
      (n_dense >= 2 || !fuse_olr_into_last_dense);

  T* j_mb_val = lay_.mbj.enabled ? ctx.arena().alloc<T>(B_c) : nullptr;
  T* j_mb_grad = lay_.mbj.enabled ? ctx.arena().alloc<T>(B_c * D) : nullptr;
  T* j_mb_lap = lay_.mbj.enabled ? ctx.arena().alloc<T>(B_c) : nullptr;

  // `pre_jastrow_scope` releases `a_full`/`a_spin_ec` and ALL backbone/determinant buffers before Step 6!
  {
    DeviceArenaScope pre_jastrow_scope(ctx.arena());
    T* p_raw_tm_fused =
        fuse_olr_into_last_dense ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * n_olr_total) : nullptr;
    T* a_spin_ec =
        (use_spin_ec_lr && !fuse_olr_into_last_dense)
            ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * d_a)
            : nullptr;
    DeviceJetView<T> a_full =
        use_spin_ec_lr ? DeviceJetView<T>{} : make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
    T* a_tm = use_spin_ec_lr ? nullptr : a_full.data();

    // Steps 1-3 (`backbone_scope`): releases `a_tm` (when `use_spin_ec_lr`), `b_hm_all`, `work_full`,
    // `qkv_5p`, `g0_5p` before Step 4!
    {
      DeviceArenaScope backbone_scope(ctx.arena());
      if (use_spin_ec_lr) {
        a_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
        a_tm = a_full.data();
      }
      bool wrote_a_spin_ec = false;
      DeviceJetView<T> g0_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_g);
      {
        DeviceArenaScope feat_scope(ctx.arena());
        DeviceJetView<T> feat_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_in);
        build_1e_feat_with_spin_5p_jet_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_R_c, d_atoms_.data(),
                d_spins_.data(), d_metric_c, feat_5p, ae_loc_5p, rae_loc_5p);
        if (record) save_plane(ctx, tape_.features, offset, feat_5p);
        if (any_dense_v && use_tc_c256_general && d_in < 32 && d_g == 256 &&
            std::is_same_v<T, float> && (ctx.props().major > 8 ||
                                        nf_attn_fast::is_non_dmma_sm80_plus<double>(ctx))) {
          nf_attn_fast::project_jet_planes(ctx, B_c, 5 * ne, feat_5p.data(), P + lay_.embed.off_w,
                                           g0_5p.data(), d_in, d_g);
        } else {
          linear(feat_5p, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), nullptr, g0_5p);
        }
      }
      if (record) save_plane(ctx, tape_.g0, offset, g0_5p);
      cuda_copy_jet<T>(ctx, g0_5p, g_5p);

      // 2. Unordered-pair 8-plane smooth RBFs -> fused projection -> head-major `[B_c, h_tot, 8, ne, ne]`
      // symmetrized bias (`pair_rbf_8p_u` & `b_8p_u_all` both freed immediately before `work_full`!)
      std::size_t h_tot = 0;
      T* b_hm_all = nullptr;
      DeviceJetView<T> b_8p_u_coop{};
      if (cfg_.num_layers > 0) {
        h_tot = H * (1 + n_dense);
        if (coop_fp64_attn) {
          if (n_upairs > 0) {
            b_8p_u_coop = make_device_arena_jet<T>(ctx.arena(), B_c, 6, n_upairs, h_tot);
            DeviceArenaScope rbf_scope(ctx.arena());
            DeviceJetView<T> pair_rbf_8p_u =
                make_device_arena_jet<T>(ctx.arena(), B_c, 6, n_upairs, kPairFeatDim);
            if (cfg_.use_core_rbf()) {
              build_upair_rbf_8p_kernel<T, true>
                  <<<static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, n_upairs, d_R_c, d_spins_.data(), d_metric_c,
                                     pair_rbf_8p_u);
            } else {
              build_upair_rbf_8p_kernel<T, false>
                  <<<static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, n_upairs, d_R_c, d_spins_.data(), d_metric_c,
                                     pair_rbf_8p_u);
            }
            std::size_t packed_h_tot = 0;
            const T* pair_w_cat =
                build_packed_pair_weights<T>(ctx, ctx.arena(), lay_, H, P, packed_h_tot);
            linear(pair_rbf_8p_u,
                   ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, packed_h_tot), nullptr,
                   b_8p_u_coop);
          }
        } else {
          b_hm_all = ctx.arena().alloc<T>(B_c * h_tot * 8 * ne * ne);
          DeviceArenaScope bias_build_scope(ctx.arena());
          if (n_upairs > 0) {
            std::size_t packed_h_tot = 0;
            const T* pair_w_cat =
                build_packed_pair_weights<T>(ctx, ctx.arena(), lay_, H, P, packed_h_tot);
            nf_attn_fast::launch_build_fused_bias_8p_head_major<T>(
                ctx, B_c, ne, packed_h_tot, d_R_c, d_spins_.data(), d_metric_c, pair_w_cat,
                b_hm_all, cfg_.use_core_rbf());
          } else {
            FERMINET_CUDA_CHECK(cudaMemsetAsync(
                b_hm_all, 0, B_c * h_tot * 8 * ne * ne * sizeof(T), ctx.stream()));
          }
        }
      }

      const std::size_t l0_cols = 2 * d_qk + d_a;
      const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
      T* w_l0_qkv = nullptr;
      if (cfg_.num_layers > 0) {
        const auto& a0 = lay_.attn_l0;
        w_l0_qkv = ctx.arena().alloc<T>(d_g * l0_cols);
        pack_qkv_weights_kernel<T>
            <<<static_cast<unsigned int>((d_g * l0_cols + 255) / 256), 256, 0, ctx.stream()>>>(
                d_g, d_qk, d_qk, d_a, 0, P + a0.q_w.off_w, inv_sqrt_qk, P + a0.k_w.off_w,
                P + a0.v_w.off_w, nullptr, w_l0_qkv);
      }
      std::vector<T*> w_dn_qkvga(n_dense, nullptr), qwa_sc(n_dense, nullptr);
      for (std::size_t d = 0; d < n_dense; ++d) {
        const auto& da = lay_.dense_attn[d];
        const auto& dm = lay_.dense_mlp[d];
        w_dn_qkvga[d] = ctx.arena().alloc<T>(d_g * dn_cols);
        pack_qkv_weights_kernel<T>
            <<<static_cast<unsigned int>((d_g * dn_cols + 255) / 256), 256, 0, ctx.stream()>>>(
                d_g, d_qk, d_qk, d_a, d_a, P + da.q_w.off_w, inv_sqrt_qk, P + da.k_w.off_w,
                P + da.v_w.off_w, P + dm.w_ga.off_w, w_dn_qkvga[d]);
        if (!da.is_dense_v) {
          qwa_sc[d] = ctx.arena().alloc<T>(d_a * d_qk);
          scale_copy_weights_kernel<T>
              <<<static_cast<unsigned int>((d_a * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
                  P + da.q_w_a.off_w, inv_sqrt_qk, d_a * d_qk, qwa_sc[d]);
        }
      }

      // 3. Fast-1e / Slow-many-body Loop Transformer (`q_full` & `ha_full` share `work_full_ptr`;
      // coalesced high-occupancy `nf_attn_fast` kernels cut CTA SMEM to `17 KB` @300e!)
      DeviceJetView<T> q_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_qk);
      DeviceJetView<T> k_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_qk);
      DeviceJetView<T> v_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
      DeviceJetView<T> hg_5p = (n_dense > 0)
                                   ? make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a)
                                   : DeviceJetView<T>{};
      const std::size_t max_full_work_cols =
          ((n_dense > 0) || (cfg_.num_layers > 0 && lay_.attn_l0.has_out_proj))
              ? std::max(d_qk, d_a)
              : 0;
      T* work_full_ptr = (max_full_work_cols > 0)
                             ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * max_full_work_cols)
                             : nullptr;
      DeviceJetView<T> q_full(work_full_ptr, B_c, D, ne, d_qk);
      DeviceJetView<T> ha_full(work_full_ptr, B_c, D, ne, d_a);
      const bool mixed_qv = any_dense_v && std::any_of(
          lay_.dense_attn.begin(), lay_.dense_attn.end(), [](const auto& da) { return !da.is_dense_v; });
      T* q_tm_sep =
          (mixed_qv && use_token_major_a)
              ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * d_qk)
              : nullptr;
      T* q_tm = q_tm_sep ? q_tm_sep : work_full_ptr;
      T* q_tm_alt =
          q_tm_sep
              ? q_tm_sep
              : (((use_tc_c256 || use_tc_c256_general) && n_dense >= 2 &&
                  work_full_ptr != nullptr && d_a >= 2 * d_qk)
                     ? (work_full_ptr + B_c * (D + 2) * ne * d_qk)
                     : nullptr);
      T* ha_tm = work_full_ptr;
      bool q_precomputed = false;
      bool v_precomputed = false;
      auto save_tm_val = [&](T* dst, const T* src_tm) {
        if (dst == nullptr) return;
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
            dst, d_a * sizeof(T), src_tm, (D + 2) * d_a * sizeof(T), d_a * sizeof(T), B_c * ne,
            cudaMemcpyDeviceToDevice, ctx.stream()));
      };
      auto project_tm_da = [&](const T* src_tm, const T* w_mat, T* dst_tm, T beta = T(0)) {
        const std::size_t m_rows = B_c * ne * (D + 2);
        if (beta == T(0) && d_a == 256 &&
            nf_attn_fast::linear_tc_c256<T>(ctx, m_rows, d_a, src_tm, w_mat, d_a, dst_tm)) {
          return;
        }
        if (d_a >= 96 &&
            nf_attn_fast::linear_tc<T>(ctx, m_rows, d_a, d_a, src_tm, d_a, w_mat, d_a, dst_tm,
                                       d_a, beta)) {
          return;
        }
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m_rows, d_a, d_a,
                      T(1), src_tm, d_a, w_mat, d_a, beta, dst_tm, d_a);
      };
      const std::size_t max_qkv_cols = (n_dense > 0) ? dn_cols : l0_cols;
      DeviceJetView<T> qkv_5p =
          (cfg_.num_layers > 0) ? make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, max_qkv_cols)
                                : DeviceJetView<T>{};
      const std::size_t rows_5p = B_c * 5 * ne;

      nf_attn_fast::CompactL0State<T> l0_compact{};
      std::size_t d_idx = 0;
      for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
        const std::size_t n_mlp = lay_.mlp[t].size();
        if (n_mlp == 0) {
          if (t > 0) {
            add_g0_scale_jet_5p_kernel<T>
                <<<static_cast<unsigned int>((B_c * 5 * ne * d_g + 255) / 256), 256, 0,
                   ctx.stream()>>>(B_c, ne, d_g, P + lay_.g0_scale[t - 1].off, g0_5p, g_5p);
          }
        } else {
          DeviceArenaScope mlp_scope(ctx.arena());
          DeviceJetView<T> z_5p = g_5p;
          for (std::size_t p = 0; p < n_mlp; ++p) {
            const auto& mr = lay_.mlp[t][p];
            DeviceJetView<T> zn = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, mr.out_dim);
            linear(z_5p, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), nullptr,
                   zn);
            if (p + 1 < n_mlp) {
              launch_nf_tanh_jet<T>(ctx, zn, zn, P + mr.off_b);
              if (record) save_plane(ctx, tape_.layers[t].mlp[p], offset, zn);
              z_5p = zn;
            } else {
              const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
              fused_mlp_out_tanh_res_g0_jet_5p_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, d_g, zn, P + mr.off_b, gs_ptr, g0_5p, g_5p,
                                     record ? (tape_.layers[t].mlp[p].data() + offset * ne * d_g)
                                            : nullptr);
            }
          }
        }
        if (record && cfg_.use_layer_norm) save_plane(ctx, tape_.layers[t].pre, offset, g_5p);
        if (cfg_.use_layer_norm) {
          apply_rmsnorm_inplace(g_5p, P + lay_.norm_g[t].off);
        }
        if (record) save_plane(ctx, tape_.layers[t].post, offset, g_5p);

        if (t == 0) {
          DeviceJetView<T> qkv_l0(qkv_5p.data(), B_c, 3, ne, l0_cols);
          linear(g_5p, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols), nullptr, qkv_l0);
          unpack_qkv_jet_5p_kernel<T>
              <<<static_cast<unsigned int>(rows_5p), 128, 0, ctx.stream()>>>(
                  ne, d_qk, d_qk, d_a, 0, qkv_l0.data(), q_5p.data(), k_5p.data(),
                  v_5p.data(), nullptr,
                  record ? tape_.attention[0].q.data() + offset * ne * d_qk : nullptr,
                  record ? tape_.attention[0].k.data() + offset * ne * d_qk : nullptr,
                  record ? tape_.attention[0].v.data() + offset * ne * d_a : nullptr);
          T* saved_p0 =
              record ? (tape_.attention[0].probabilities.data() + offset * H * ne * ne) : nullptr;
          T* saved_attn_out0 = (record && lay_.attn_l0.has_out_proj)
                                   ? (tape_.attention[0].attn_out.data() + offset * ne * d_a)
                                   : nullptr;
          T* saved_a0_att = (record && cfg_.use_layer_norm)
                                ? (tape_.attention[0].attended.data() + offset * ne * d_a)
                                : nullptr;
          T* saved_a0_post =
              record ? (tape_.attention[0].post.data() + offset * ne * d_a) : nullptr;
          if (coop_fp64_attn) {
            sparse_qk_bias_attention_jet_upair_kernel<T>
                <<<attn_warp_blks, 128, smem_attn, ctx.stream()>>>(
                    B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_8p_u_coop, h_tot,
                    0, a_full, scr_stride, saved_p0);
            if (cfg_.use_l0_residual) {
              DeviceArenaScope res_scope(ctx.arena());
              DeviceJetView<T> res_5p = g_5p;
              if (lay_.attn_l0.has_res_proj) {
                res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a),
                       nullptr, res_5p);
              }
              sparse_dense_add_jet_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, d_a, res_5p, a_full, nullptr);
            }
            if (record && cfg_.use_layer_norm) {
              save_plane(ctx, tape_.attention[0].attended, offset, a_full);
            }
            if (cfg_.use_layer_norm) {
              apply_rmsnorm_inplace(a_full, P + lay_.norm_a0.off);
            }
            if (record) save_plane(ctx, tape_.attention[0].post, offset, a_full);
          } else if (use_factored_l0_d0_c256 || use_compact_l0_dv_c256) {
            const auto launch_l0 = cfg_.qk_dim == 64
                ? nf_attn_fast::launch_sparse_qk_compact_l0_c256<T, 64>
                : nf_attn_fast::launch_sparse_qk_compact_l0_c256<T, 8>;
            launch_l0(
                ctx, B_c, ne, q_5p, k_5p, v_5p, b_hm_all, h_tot, 0,
                cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, l0_compact, saved_p0,
                saved_a0_att, saved_a0_post);
          } else if (use_compact_l0_wo_c256) {
            nf_attn_fast::launch_sparse_qk_compact_l0_wo_c256<T>(
                ctx, B_c, ne, q_5p, k_5p, v_5p, b_hm_all, h_tot, 0, P + lay_.attn_l0.o_w.off_w,
                cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, l0_compact, a_tm, saved_p0,
                saved_attn_out0, saved_a0_att, saved_a0_post);
          } else if (use_token_major_a) {
            if (lay_.attn_l0.has_out_proj) {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_tm<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot,
                  0, work_full_ptr, false, saved_p0, saved_attn_out0);
              project_tm_da(work_full_ptr, P + lay_.attn_l0.o_w.off_w, a_tm);
              if (cfg_.use_l0_residual) {
                DeviceArenaScope res_scope(ctx.arena());
                DeviceJetView<T> res_5p = g_5p;
                if (lay_.attn_l0.has_res_proj) {
                  res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                  linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a),
                         nullptr, res_5p);
                }
                nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(
                    ctx, B_c, ne, d_a, res_5p, a_tm,
                    (!cfg_.use_layer_norm) ? saved_a0_post : nullptr);
              }
              if (cfg_.use_layer_norm) {
                nf_attn_fast::launch_rmsnorm_jet_tm<T>(ctx, B_c, ne, D, d_a, P + lay_.norm_a0.off,
                                                       a_tm, saved_a0_att, saved_a0_post);
              } else if (!cfg_.use_l0_residual) {
                save_tm_val(saved_a0_post, a_tm);
              }
            } else {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_tm<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot,
                  0, a_tm, use_head_major_a_fp32, saved_p0,
                  (!use_head_major_a_fp32 && !cfg_.use_layer_norm && !cfg_.use_l0_residual)
                      ? saved_a0_post
                      : nullptr);
              if (cfg_.use_l0_residual) {
                DeviceArenaScope res_scope(ctx.arena());
                DeviceJetView<T> res_5p = g_5p;
                if (lay_.attn_l0.has_res_proj) {
                  res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                  linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a),
                         nullptr, res_5p);
                }
                nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(
                    ctx, B_c, ne, d_a, res_5p, a_tm,
                    (!cfg_.use_layer_norm) ? saved_a0_post : nullptr);
              }
              if (use_head_major_a_fp32) {
                if constexpr (std::is_same_v<T, float>) {
                  nf_attn_fast::launch_rmsnorm_qproj_jet_hm_c64_fp32(
                      ctx, B_c, ne, D, cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr,
                      qwa_sc[0], a_tm, q_tm, saved_a0_att, saved_a0_post);
                }
              } else if (cfg_.use_layer_norm) {
                nf_attn_fast::launch_rmsnorm_jet_tm<T>(ctx, B_c, ne, D, d_a, P + lay_.norm_a0.off,
                                                       a_tm, saved_a0_att, saved_a0_post);
              }
            }
          } else {
            if (lay_.attn_l0.has_out_proj) {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_fast<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot,
                  0, ha_full, saved_p0);
              if (record) save_plane(ctx, tape_.attention[0].attn_out, offset, ha_full);
              linear(ha_full, ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a),
                     nullptr, a_full);
            } else {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_fast<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot,
                  0, a_full, saved_p0);
            }
            if (cfg_.use_l0_residual) {
              DeviceArenaScope res_scope(ctx.arena());
              DeviceJetView<T> res_5p = g_5p;
              if (lay_.attn_l0.has_res_proj) {
                res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a),
                       nullptr, res_5p);
              }
              sparse_dense_add_jet_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, d_a, res_5p, a_full, nullptr);
            }
            if (record && cfg_.use_layer_norm) {
              save_plane(ctx, tape_.attention[0].attended, offset, a_full);
            }
            if (cfg_.use_layer_norm) {
              apply_rmsnorm_inplace(a_full, P + lay_.norm_a0.off);
            }
            if (record) save_plane(ctx, tape_.attention[0].post, offset, a_full);
          }
        } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
          const auto& da = lay_.dense_attn[d_idx];
          const auto& dm = lay_.dense_mlp[d_idx];
          DeviceJetView<T> qkv_dn(qkv_5p.data(), B_c, 3, ne, dn_cols);
          linear(g_5p, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols), nullptr, qkv_dn);
          unpack_qkv_jet_5p_kernel<T>
              <<<static_cast<unsigned int>(rows_5p), 128, 0, ctx.stream()>>>(
                  ne, d_qk, d_qk, d_a, d_a, qkv_dn.data(), q_5p.data(), k_5p.data(),
                  v_5p.data(), hg_5p.data(),
                  (record && da.is_dense_v) ? tape_.attention[d_idx + 1].q.data() + offset * ne * d_qk : nullptr,
                  record ? tape_.attention[d_idx + 1].k.data() + offset * ne * d_qk : nullptr,
                  (record && !da.is_dense_v) ? tape_.attention[d_idx + 1].v.data() + offset * ne * d_a : nullptr);
          T* saved_qd = (record && !da.is_dense_v)
                            ? (tape_.attention[d_idx + 1].q.data() + offset * ne * d_qk)
                            : nullptr;
          T* saved_vd = (record && da.is_dense_v)
                            ? (tape_.attention[d_idx + 1].v.data() + offset * ne * d_a)
                            : nullptr;
          T* saved_pd = record
                            ? (tape_.attention[d_idx + 1].probabilities.data() +
                               offset * H * ne * ne)
                            : nullptr;
          T* saved_attn_outd = (record && da.has_out_proj)
                                   ? (tape_.attention[d_idx + 1].attn_out.data() +
                                      offset * ne * d_a)
                                   : nullptr;
          T* saved_attd =
              record ? (tape_.attention[d_idx + 1].attended.data() + offset * ne * d_a) : nullptr;
          T* saved_tanhd =
              record ? (tape_.attention[d_idx + 1].tanh.data() + offset * ne * d_a) : nullptr;
          T* saved_pred = (record && cfg_.use_layer_norm)
                              ? (tape_.attention[d_idx + 1].pre.data() + offset * ne * d_a)
                              : nullptr;
          T* saved_postd =
              record ? (tape_.attention[d_idx + 1].post.data() + offset * ne * d_a) : nullptr;

          const bool is_last_dense = (d_idx + 1 == n_dense);
          const bool fuse_olr_now = is_last_dense && fuse_olr_into_last_dense;
          const bool write_spin_ec_now =
              is_last_dense && use_spin_ec_lr && !fuse_olr_now && !lay_.mbj.enabled;
          const bool next_is_dense_q =
              !is_last_dense && !lay_.dense_attn[d_idx + 1].is_dense_v && (d_qk == 32);
          const T* w_olr0 = fuse_olr_now ? olr_w0_eff : nullptr;
          const T* w_olr1 = (fuse_olr_now && ns1 > 0) ? olr_w1_eff : nullptr;
          const T* b_olr0 = (fuse_olr_now && lay_.orbital_lr[0].has_bias)
                                ? (P + lay_.orbital_lr[0].off_b)
                                : nullptr;
          const T* b_olr1 = (fuse_olr_now && ns1 > 0 && lay_.orbital_lr[1].has_bias)
                                ? (P + lay_.orbital_lr[1].off_b)
                                : nullptr;

          if (da.is_dense_v) {
            if (use_token_major_a) {
              nf_attn_fast::ProjectedV<T> factors{};
              if (!v_precomputed) {
                if (d_idx == 0 && use_compact_l0_dv_c256) {
                  nf_attn_fast::launch_assemble_a0_and_v0_compact_c256<T>(
                      ctx, B_c, ne, l0_compact,
                      cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, P + da.v_w_a.off_w,
                      a_tm, work_full_ptr);
                } else if (d_idx == 0 && use_compact_l0_wo_c256) {
                  const bool structured = std::is_same_v<T, float> && cfg_.use_layer_norm &&
                      da.has_out_proj && D + 2 >= 34 && ne <= 24 &&
                      ctx.matmul_precision() == MatmulPrecision::kDefaultFp32;
                  nf_attn_fast::launch_assemble_v0_from_l0_wo_compact_c256<T>(
                      ctx, B_c, ne, l0_compact, P + lay_.attn_l0.o_w.off_w,
                      cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, P + da.v_w_a.off_w,
                      work_full_ptr, structured ? &factors : nullptr);
                } else {
                  project_tm_da(a_tm, P + da.v_w_a.off_w, work_full_ptr);
                }
              }
              v_precomputed = false;
              const bool fuse_wqa_now =
                  std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
              const bool next_is_dense_v = !is_last_dense && lay_.dense_attn[d_idx + 1].is_dense_v;
              const bool fuse_vwa_now =
                  std::is_same_v<T, float> && (!fuse_olr_now) && (!fuse_wqa_now) &&
                  next_is_dense_v && (d_a == 256) && (ne <= 32);
              const bool fused_dv_ok =
                  use_tc_c256_general &&
                  nf_attn_fast::launch_fused_dense_v_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all,
                      h_tot, (1 + d_idx) * H, work_full_ptr,
                      da.has_out_proj ? (P + da.o_w.off_w) : nullptr, P + dm.w_aa.off_w, hg_5p,
                      P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr,
                      fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr, fuse_wqa_now ? q_tm_alt : nullptr,
                      fuse_vwa_now ? (P + lay_.dense_attn[d_idx + 1].v_w_a.off_w) : nullptr,
                      fuse_vwa_now ? work_full_ptr : nullptr, w_olr0, w_olr1, b_olr0, b_olr1,
                      fuse_olr_now ? n_olr_total : 0, fuse_olr_now ? p_raw_tm_fused : nullptr, ns0,
                      ns1, saved_pd, saved_vd, saved_attn_outd, saved_attd, saved_tanhd, saved_pred,
                      saved_postd, factors);
              if (fused_dv_ok) {
                if (fuse_wqa_now) {
                  q_tm = q_tm_alt;
                  q_precomputed = true;
                }
                if (fuse_vwa_now) v_precomputed = true;
                if (write_spin_ec_now || fuse_olr_now) wrote_a_spin_ec = true;
              } else if (da.has_out_proj) {
                const bool direct_o_add = !use_tc_c256_general;
                {
                  DeviceArenaScope op_scope(ctx.arena());
                  T* o_tm = ctx.arena().alloc<T>(B_c * ne * (D + 2) * d_a);
                  nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, true, false>(
                      ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all,
                      h_tot, (1 + d_idx) * H, work_full_ptr, o_tm, saved_pd, saved_vd,
                      saved_attn_outd, nullptr);
                  if (direct_o_add) {
                    project_tm_da(o_tm, P + da.o_w.off_w, a_tm, T(1));
                  } else {
                    project_tm_da(o_tm, P + da.o_w.off_w, work_full_ptr);
                  }
                }
                if (use_tc_c256_general) {
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, nullptr,
                      work_full_ptr, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr,
                      fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr, fuse_wqa_now ? q_tm_alt : nullptr,
                      w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                      fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd,
                      saved_pred, saved_postd);
                  if (fuse_wqa_now) {
                    q_tm = q_tm_alt;
                    q_precomputed = true;
                  }
                  if (write_spin_ec_now || fuse_olr_now) wrote_a_spin_ec = true;
                } else {
                  if (!direct_o_add) {
                    blas::axpy<T>(ctx, B_c * ne * (D + 2) * d_a, T(1), work_full_ptr, a_tm);
                  }
                  if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                          ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                          cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                          ha_tm, write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd,
                          saved_tanhd, saved_pred, saved_postd)) {
                    wrote_a_spin_ec = true;
                  }
                }
              } else {
                nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, true, true>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot,
                    (1 + d_idx) * H, work_full_ptr, a_tm, saved_pd, saved_vd, nullptr, nullptr);
                if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                        ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                        cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                        ha_tm, write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd,
                        saved_tanhd, saved_pred, saved_postd)) {
                  wrote_a_spin_ec = true;
                }
              }
            } else {
              linear(a_full, ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), nullptr,
                     ha_full);
              if (da.has_out_proj) {
                DeviceArenaScope op_scope(ctx.arena());
                DeviceJetView<T> o_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
                nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, false, false>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot,
                    (1 + d_idx) * H, work_full_ptr, o_full.data(), saved_pd, saved_vd,
                    saved_attn_outd, nullptr);
                linear(o_full, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), nullptr,
                       ha_full);
                cuda_add_jet<T>(ctx, a_full, ha_full, a_full);
              } else {
                nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, false, true>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot,
                    (1 + d_idx) * H, work_full_ptr, a_full.data(), saved_pd, saved_vd, nullptr,
                    nullptr);
              }
              if (record) save_plane(ctx, tape_.attention[d_idx + 1].attended, offset, a_full);
              linear(a_full, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), nullptr,
                     ha_full);
              fused_sparse_add_tanh_res_jet_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, d_a, hg_5p, P + dm.off_b_a, ha_full, a_full,
                                     saved_tanhd);
              if (record && cfg_.use_layer_norm) {
                save_plane(ctx, tape_.attention[d_idx + 1].pre, offset, a_full);
              }
              if (cfg_.use_layer_norm) {
                apply_rmsnorm_inplace(a_full, P + lay_.dense_norm_a[d_idx].off);
              }
              if (record) save_plane(ctx, tape_.attention[d_idx + 1].post, offset, a_full);
            }
          } else if (use_factored_l0_d0_c256 && d_idx == 0) {
            DeviceArenaScope d0_compact_scope(ctx.arena());
            nf_attn_fast::launch_assemble_q1_compact_c256<T>(
                ctx, B_c, ne, l0_compact, cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr,
                qwa_sc[0], q_5p, q_tm, saved_qd);
            nf_attn_fast::CompactDenseState<T> d0_compact{};
            nf_attn_fast::launch_factored_dense_q_compact_c256<T>(
                ctx, B_c, ne, q_tm, k_5p, v_5p, b_hm_all, h_tot, H, d0_compact, saved_pd);
            if (use_factored_d0_waa) {
              if (nf_attn_fast::launch_fused_d0_factored_waa_tanh_rmsnorm_c256<T>(
                      ctx, B_c, ne, l0_compact, d0_compact, v_5p, q_tm,
                      cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, P + dm.w_aa.off_w,
                      hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[0].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd,
                      saved_pred, saved_postd)) {
                wrote_a_spin_ec = true;
              }
            } else {
              const bool fuse_wqa_now =
                  std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
              nf_attn_fast::launch_fused_compact_waa_tanh_rmsnorm_tc_c256<T>(
                  ctx, B_c, ne, &l0_compact, d0_compact, v_5p, q_tm,
                  cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, P + dm.w_aa.off_w,
                  hg_5p, P + dm.off_b_a,
                  cfg_.use_layer_norm ? (P + lay_.dense_norm_a[0].off) : nullptr, a_tm,
                  write_spin_ec_now ? a_spin_ec : nullptr,
                  fuse_wqa_now ? qwa_sc[1] : nullptr, fuse_wqa_now ? q_tm_alt : nullptr,
                  w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                  fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd,
                  saved_pred, saved_postd);
              if (fuse_wqa_now) {
                std::swap(q_tm, q_tm_alt);
                q_precomputed = true;
              }
              if (write_spin_ec_now || fuse_olr_now) wrote_a_spin_ec = true;
            }
          } else if ((use_factored_l0_d0_c256 && d_idx >= 1) ||
                     (use_tc_c256_general && (!da.has_out_proj || compact_projected_q) &&
                      H == 4 && cfg_.qk_dim == 8 &&
                      cfg_.heads_dim == 64 &&
                      nf_attn_fast::compact_c256_attn_smem_bytes<T>(ne) <= max_smem)) {
            DeviceArenaScope dn_compact_scope(ctx.arena());
            const std::size_t m_q = B_c * ne * (D + 2);
            if (!q_precomputed) {
              if (!nf_attn_fast::linear_tc_c256<T>(ctx, m_q, d_qk, a_tm, qwa_sc[d_idx], d_qk,
                                                   q_tm)) {
                blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m_q, d_qk,
                              d_a, T(1), a_tm, d_a, qwa_sc[d_idx], d_qk, T(0), q_tm, d_qk);
              }
            }
            q_precomputed = false;
            nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(ctx, B_c, ne, d_qk, q_5p, q_tm,
                                                            saved_qd);
            nf_attn_fast::CompactDenseState<T> dn_compact{};
            nf_attn_fast::launch_factored_dense_q_compact_c256<T>(
                ctx, B_c, ne, q_tm, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H, dn_compact,
                saved_pd);
            if (use_tc_c256 || use_tc_c256_general) {
              const bool fuse_wqa_now =
                  std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
              if (da.has_out_proj) {
                if constexpr (std::is_same_v<T, float>) {
                  const auto bn = B_c * ne;
                  if (saved_attn_outd) {
                    FERMINET_CUDA_CHECK(cudaMemcpyAsync(saved_attn_outd, dn_compact.o_d, bn * 256 * sizeof(T),
                                                        cudaMemcpyDeviceToDevice, ctx.stream()));
                  }
                  // Reconstruct directly into the spin-grouped input of the W_o + W_aa kernel.
                  auto* hi = ctx.arena().alloc<__half>(bn * D * 256);
                  auto* lo = ctx.arena().alloc<__half>(bn * D * 256);
                  T* sc = ctx.arena().alloc<T>(bn * D);
                  nf_attn_fast::detail_tc::reconstruct_grad_and_encode_c256_kernel<T, false, true>
                      <<<dim3(ne, B_c), 128, 0, ctx.stream()>>>(
                          B_c, ne, spin_partition_ok ? ns0 : ne, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, nullptr, nullptr, nullptr, dn_compact.s_d, dn_compact.gamma_d, dn_compact.o_d,
                          dn_compact.d_d, dn_compact.M_hm, v_5p, q_tm, a_tm, hi, lo, sc);
                  auto* wh = ctx.arena().alloc<__half>(256 * 256);
                  auto* wl = ctx.arena().alloc<__half>(256 * 256);
                  T* ws = ctx.arena().alloc<T>(256);
                  nf_attn_fast::detail_tc::split_weights_3xfp16_kernel<<<64, 128, 0, ctx.stream()>>>(
                      256, 256, 256, P + da.o_w.off_w, 256, wh, wl, ws);
                  T* vl = ctx.arena().alloc<T>(2 * bn * 256);
                  T* avl = ctx.arena().alloc<T>(2 * bn * 256);
                  if (!nf_attn_fast::linear_tc_c256<T>(ctx, 2 * bn, 256, dn_compact.o_d,
                                                        P + da.o_w.off_w, 256, vl)) {
                    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * bn,
                                  256, 256, T(1), dn_compact.o_d, 256, P + da.o_w.off_w, 256, T(0), vl, 256);
                  }
                  nf_attn_fast::detail_dense_v::dense_v_tm_val_lap_finish_c256_kernel
                      <<<bn, 256, 0, ctx.stream()>>>(B_c, ne, vl, a_tm, avl, saved_attd);
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, avl,
                      nullptr, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr,
                      fuse_wqa_now ? q_tm_alt : nullptr, w_olr0, w_olr1, b_olr0, b_olr1,
                      fuse_olr_now ? n_olr_total : 0, fuse_olr_now ? p_raw_tm_fused : nullptr, ns0,
                      ns1, saved_attd, saved_tanhd, saved_pred, saved_postd, hi, lo, sc, nullptr,
                      nullptr, wh, wl, ws);
                }
              } else {
                nf_attn_fast::launch_fused_compact_waa_tanh_rmsnorm_tc_c256<T>(
                    ctx, B_c, ne, nullptr, dn_compact, v_5p, q_tm, nullptr, P + dm.w_aa.off_w, hg_5p,
                    P + dm.off_b_a, cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr,
                    a_tm, write_spin_ec_now ? a_spin_ec : nullptr,
                    fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr, fuse_wqa_now ? q_tm_alt : nullptr,
                    w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                    fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd,
                    saved_pred, saved_postd);
              }
              if (fuse_wqa_now) {
                if (q_tm_sep == nullptr) std::swap(q_tm, q_tm_alt);
                else q_tm = q_tm_alt;
                q_precomputed = true;
              }
              if (write_spin_ec_now || fuse_olr_now) wrote_a_spin_ec = true;
            } else {
              // DMMA datacenter FP64 path (A100/H100): Compact Dense Attention v2 + in-place
              // hoisted-`M_hm` reconstruct + native DMMA `W_aa` + `Vec2` fused `tanh_res_rmsnorm`!
              nf_attn_fast::launch_reconstruct_dense_attn_inplace_c256<T>(
                  ctx, B_c, ne, ns0, dn_compact, v_5p, q_tm, a_tm);
              if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                      ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      ha_tm, write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd,
                      saved_pred, saved_postd)) {
                wrote_a_spin_ec = true;
              }
            }
          } else if (use_token_major_a) {
            if (use_head_major_a_fp32) {
              if constexpr (std::is_same_v<T, float>) {
                nf_attn_fast::launch_sparse_dense_add_jet_hm_fp32(ctx, B_c, ne, H, cfg_.qk_dim,
                                                                  q_5p, q_tm, saved_qd);
                nf_attn_fast::launch_factored_dense_q_bias_attention_jet_tm<float>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot,
                    (1 + d_idx) * H, a_tm, /*head_major=*/true, saved_pd);
                nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32(
                    ctx, B_c, ne, D, P + dm.w_aa.off_w, is_last_dense ? nullptr : qwa_sc[d_idx + 1],
                    hg_5p, P + dm.off_b_a,
                    cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                    is_last_dense ? nullptr : q_tm, is_last_dense ? a_spin_ec : nullptr, ns0,
                    saved_attd, saved_tanhd, saved_pred, saved_postd);
                if (is_last_dense) wrote_a_spin_ec = true;
              }
            } else {
              if (!q_precomputed) {
                const std::size_t m_q = B_c * ne * (D + 2);
                if (!nf_attn_fast::linear_tc<T>(ctx, m_q, d_qk, d_a, a_tm, d_a, qwa_sc[d_idx],
                                                d_qk, q_tm, d_qk)) {
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m_q,
                                d_qk, d_a, T(1), a_tm, d_a, qwa_sc[d_idx], d_qk, T(0), q_tm, d_qk);
                }
              }
              q_precomputed = false;
              nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(ctx, B_c, ne, d_qk, q_5p, q_tm,
                                                              saved_qd);
              if (da.has_out_proj) {
                const bool direct_o_add = !use_tc_c256_general;
                {
                  DeviceArenaScope op_scope(ctx.arena());
                  T* o_tm = ctx.arena().alloc<T>(B_c * ne * (D + 2) * d_a);
                  nf_attn_fast::launch_factored_dense_q_bias_attention_jet_tm<T>(
                      ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_tm, k_5p, v_5p, b_hm_all,
                      h_tot, (1 + d_idx) * H, o_tm, /*head_major=*/false, saved_pd,
                      /*overwrite=*/true);
                  save_tm_val(saved_attn_outd, o_tm);
                  if (direct_o_add) {
                    project_tm_da(o_tm, P + da.o_w.off_w, a_tm, T(1));
                  } else {
                    project_tm_da(o_tm, P + da.o_w.off_w, work_full_ptr);
                  }
                }
                if (use_tc_c256_general) {
                  const bool fuse_wqa_now =
                      std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr) &&
                      (q_tm_alt != work_full_ptr);
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, nullptr,
                      work_full_ptr, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr,
                      fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr, fuse_wqa_now ? q_tm_alt : nullptr,
                      w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                      fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd,
                      saved_pred, saved_postd);
                  if (fuse_wqa_now) {
                    if (q_tm_sep == nullptr) std::swap(q_tm, q_tm_alt);
                    else q_tm = q_tm_alt;
                    q_precomputed = true;
                  }
                  if (write_spin_ec_now || fuse_olr_now) wrote_a_spin_ec = true;
                } else {
                  if (!direct_o_add) {
                    blas::axpy<T>(ctx, B_c * ne * (D + 2) * d_a, T(1), work_full_ptr, a_tm);
                  }
                  if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                          ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                          cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                          ha_tm, write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd,
                          saved_tanhd, saved_pred, saved_postd)) {
                    wrote_a_spin_ec = true;
                  }
                }
              } else {
                nf_attn_fast::launch_factored_dense_q_bias_attention_jet_tm<T>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot,
                    (1 + d_idx) * H, a_tm, /*head_major=*/false, saved_pd);
                if (use_tc_c256_general) {
                  const bool fuse_wqa_now =
                      std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr,
                      fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr, fuse_wqa_now ? q_tm_alt : nullptr,
                      w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                      fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd,
                      saved_pred, saved_postd);
                  if (fuse_wqa_now) {
                    if (q_tm_sep == nullptr) std::swap(q_tm, q_tm_alt);
                    else q_tm = q_tm_alt;
                    q_precomputed = true;
                  }
                  if (write_spin_ec_now || fuse_olr_now) wrote_a_spin_ec = true;
                } else {
                  if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                          ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                          cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                          ha_tm, write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd,
                          saved_tanhd, saved_pred, saved_postd)) {
                    wrote_a_spin_ec = true;
                  }
                }
              }
            }
          } else {
            linear(a_full, ConstDeviceMatrixView<T>(qwa_sc[d_idx], d_a, d_qk), nullptr, q_full);
            sparse_dense_add_jet_kernel<T>
                <<<static_cast<unsigned int>((B_c * ne * d_qk + 255) / 256), 256, 0,
                   ctx.stream()>>>(B_c, ne, d_qk, q_5p, q_full, saved_qd);
            if (da.has_out_proj) {
              DeviceArenaScope op_scope(ctx.arena());
              DeviceJetView<T> o_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
              FERMINET_CUDA_CHECK(cudaMemsetAsync(
                  o_full.data(), 0, o_full.total_size() * sizeof(T), ctx.stream()));
              nf_attn_fast::launch_factored_dense_q_bias_attention_jet_fast<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_full, k_5p, v_5p, b_hm_all, h_tot,
                  (1 + d_idx) * H, o_full, saved_pd);
              if (record) save_plane(ctx, tape_.attention[d_idx + 1].attn_out, offset, o_full);
              linear(o_full, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), nullptr,
                     ha_full);
              cuda_add_jet<T>(ctx, a_full, ha_full, a_full);
            } else if (coop_fp64_attn) {
              dense_jet_attention_kernel<T>(ne, cfg_.qk_dim, cfg_.heads_dim)
                  <<<static_cast<unsigned int>(B_c * H * ne), 128, smem_dense, ctx.stream()>>>(
                      B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_full, k_5p, v_5p, b_8p_u_coop,
                      h_tot, (1 + d_idx) * H, a_full, scr_stride, saved_pd);
            } else {
              nf_attn_fast::launch_factored_dense_q_bias_attention_jet_fast<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_full, k_5p, v_5p, b_hm_all, h_tot,
                  (1 + d_idx) * H, a_full, saved_pd);
            }
            if (record) save_plane(ctx, tape_.attention[d_idx + 1].attended, offset, a_full);

            linear(a_full, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), nullptr, ha_full);
            fused_sparse_add_tanh_res_jet_kernel<T>
                <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0,
                   ctx.stream()>>>(B_c, ne, d_a, hg_5p, P + dm.off_b_a, ha_full, a_full,
                                   saved_tanhd);
            if (record && cfg_.use_layer_norm) {
              save_plane(ctx, tape_.attention[d_idx + 1].pre, offset, a_full);
            }
            if (cfg_.use_layer_norm) {
              apply_rmsnorm_inplace(a_full, P + lay_.dense_norm_a[d_idx].off);
            }
            if (record) save_plane(ctx, tape_.attention[d_idx + 1].post, offset, a_full);
          }
          ++d_idx;
        }
      }
      if (lay_.mbj.enabled) {
        if (use_token_major_a) {
          launch_mb_jastrow_jet<T, true>(
              ctx, ctx.arena(), B_c, ne, d_a, cfg_.mb_jastrow_hidden_dim, a_tm,
              P + lay_.mbj.w1.off_w, P + lay_.mbj.off_b1, P + lay_.mbj.w2.off_w,
              j_mb_val, j_mb_grad, j_mb_lap);
        } else {
          launch_mb_jastrow_jet<T, false>(
              ctx, ctx.arena(), B_c, ne, d_a, cfg_.mb_jastrow_hidden_dim, a_full.data(),
              P + lay_.mbj.w1.off_w, P + lay_.mbj.off_b1, P + lay_.mbj.w2.off_w,
              j_mb_val, j_mb_grad, j_mb_lap);
        }
      }
      if (use_spin_ec_lr && !fuse_olr_into_last_dense && !wrote_a_spin_ec) {
        if (((d_a * sizeof(T)) % 16u == 0u) &&
            (reinterpret_cast<std::uintptr_t>(a_tm) % 16u == 0u) &&
            (reinterpret_cast<std::uintptr_t>(a_spin_ec) % 16u == 0u)) {
          constexpr std::size_t kMaxGridY = 32768;
          const std::size_t bn = B_c * ne;
          for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
            const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
            const dim3 grid(static_cast<unsigned int>(D + 2), static_cast<unsigned int>(tok_sub));
            transpose_a_tm_to_spin_ec_vec_kernel<T><<<grid, 64, 0, ctx.stream()>>>(
                tok0, tok_sub, B_c, ne, D + 2, d_a, ns0, a_tm, a_spin_ec);
          }
        } else {
          const std::size_t n_elems = B_c * ne * (D + 2) * d_a;
          transpose_a_tm_to_spin_ec_kernel<T>
              <<<static_cast<unsigned int>((n_elems + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, D + 2, d_a, ns0, a_tm, a_spin_ec);
        }
      }
    }  // `backbone_scope` freed!

    // 4 & 5. Determinant-Tiled Zero-Copy Strided Orbital Projection + Low-Rank `slogdet` Jet!
    const std::size_t M_mats = B_c * k_tot;
    double* signs_k = ctx.arena().alloc<double>(M_mats);
    double* logdets_k = ctx.arena().alloc<double>(M_mats);
    double* dlog_k = ctx.arena().alloc<double>(M_mats * D);
    double* llog_k = ctx.arena().alloc<double>(M_mats);

    const bool spin_layout =
        use_fp64_large_rank16 && !use_token_major_a &&
        lay_.active_spin_counts.size() == 2 && lr_iso_or_null;

    // Pack `g_5p` once into spin-channel contiguous `[B_c * 5 * ns, d_g]` so `orbital_1e` runs
    // as a giant flat GEMM instead of tiny `M=ns` strided-batched waves!
    T* g_5p_spin_packed = nullptr;
    if (lay_.active_spin_counts.size() > 1) {
      g_5p_spin_packed = ctx.arena().alloc<T>(B_c * 5 * ne * d_g);
      for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        if (ns == 0) continue;
        const std::size_t n_elems = B_c * 5 * ns * d_g;
        pack_g5p_spin_kernel<T>
            <<<static_cast<unsigned int>((n_elems + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c * 5, ne, ns, s0, d_g, g_5p.data(), g_5p_spin_packed + s0 * B_c * 5 * d_g);
      }
    }

    auto project_channel_strided = [&](const T* src_jet_data, std::size_t n_planes,
                                       std::size_t s0, std::size_t ns, std::size_t in_cols,
                                       ConstDeviceMatrixView<T> w_view, const T* bias_opt,
                                       DeviceJetView<T> dst_jet) {
      if (ns == 0 || w_view.cols() == 0) return;
      DeviceArenaScope aligned(ctx.arena());
      if constexpr (std::is_same_v<T, float>) {
        if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && w_view.size() >= 128 &&
            aligned4(src_jet_data + s0 * in_cols, in_cols) &&
            aligned4(dst_jet.data(), dst_jet.channels()) &&
            !aligned4(w_view.data(), w_view.ld())) {
          const std::size_t width_bytes = w_view.cols() * sizeof(float);
          float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
          FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                w_view.ld() * sizeof(float), width_bytes,
                                                w_view.rows(), cudaMemcpyDeviceToDevice,
                                                ctx.stream()));
          w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
        }
      }
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ns, dst_jet.channels(),
          in_cols, T(1), src_jet_data + s0 * in_cols, in_cols,
          static_cast<long long>(ne * in_cols), w_view.data(), w_view.ld(), 0LL, T(0),
          dst_jet.data(), dst_jet.channels(), static_cast<long long>(ns * dst_jet.channels()),
          B_c * n_planes);
      if (bias_opt != nullptr) {
        cuda_add_bias_jet<T>(ctx, bias_opt, dst_jet);
      }
    };

    auto save_orbitals = [&](DeviceBuffer<T>& dst, DeviceJetView<T> jet, std::size_t k0,
                             std::size_t columns_per_det) {
      const auto ns = jet.num_tokens();
      const auto pitch = k_tot * columns_per_det;
      if (jet.channels() == pitch) {
        save_plane(ctx, dst, offset, jet);
        return;
      }
      copy_orbital_tile_values<T>
          <<<static_cast<unsigned int>((B_c * jet.flat_dim() + 255) / 256), 256, 0, ctx.stream()>>>(
              jet, pitch, k0 * columns_per_det, dst.data() + offset * ns * pitch);
    };

    for (std::size_t k0 = 0; k0 < k_tot; k0 += K_tile) {
      DeviceArenaScope det_tile_scope(ctx.arena());
      const std::size_t k_len = std::min(K_tile, k_tot - k0);
      const std::size_t M_tile = B_c * k_len;
      const std::size_t mr_tile = k_len * rank;

      T* a1e_val = ctx.arena().alloc<T>(M_tile * ne * ne);
      T* a1e_grad = ctx.arena().alloc<T>(B_c * 3 * k_len * ne * ne);
      T* a1e_lap = ctx.arena().alloc<T>(M_tile * ne * ne);
      T* plr_val = (record && k_len == k_tot && rank > 0)
                       ? (tape_.plr.data() + offset * k_tot * ne * rank)
                       : ctx.arena().alloc<T>(M_tile * ne * rank);
      T* plr_lap = ctx.arena().alloc<T>(M_tile * ne * rank);
      T* plr_grad = zero_scatter_lr_tm
                        ? nullptr
                        : ctx.arena().alloc<T>(B_c * (spin_layout ? D + 2 : D) * k_len * ne * rank);
      T* p_raw_tm =
          fuse_olr_into_last_dense
              ? p_raw_tm_fused
              : ((zero_scatter_lr_tm && !use_fused_olr_traces_fp32)
                     ? ctx.arena().alloc<T>(B_c * ne * (D + 2) * mr_tile)
                     : nullptr);
      T* env_lr_val = zero_scatter_lr_tm ? ctx.arena().alloc<T>(M_tile * ne * rank) : nullptr;
      T* env_lr_self_g = zero_scatter_lr_tm ? ctx.arena().alloc<T>(M_tile * D * rank) : nullptr;

      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        const std::size_t m1_full = k_tot * ne;
        const std::size_t mr_full = k_tot * rank;
        const std::size_t m1_tile = k_len * ne;
        for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
          const std::size_t ns = lay_.active_spin_counts[ch];
          const std::size_t s0 = lay_.active_spin_offsets[ch];
          if (ns == 0) continue;

          {
            DeviceArenaScope o1_scope(ctx.arena());
            const auto& o1 = lay_.orbital_1e[ch];
            DeviceJetView<T> o1_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, m1_tile);
            ConstDeviceMatrixView<T> w_view(P + o1.off_w + k0 * ne, d_g, m1_tile, m1_full);
            const T* g_src =
                (g_5p_spin_packed != nullptr) ? (g_5p_spin_packed + s0 * B_c * 5 * d_g) : g_5p.data();
            const bool o1_done = nf_attn_fast::linear_tc<T>(
                ctx, B_c * 5 * ns, m1_tile, d_g, g_src, d_g, w_view.data(), w_view.ld(),
                o1_5p.data(), m1_tile);
            if (!o1_done) {
              DeviceArenaScope aligned(ctx.arena());
              if constexpr (std::is_same_v<T, float>) {
                if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 &&
                    w_view.size() >= 128 && aligned4(g_src, d_g) &&
                    aligned4(o1_5p.data(), m1_tile) && !aligned4(w_view.data(), w_view.ld())) {
                  const std::size_t width_bytes = w_view.cols() * sizeof(float);
                  float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                  FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                        w_view.ld() * sizeof(float), width_bytes,
                                                        w_view.rows(), cudaMemcpyDeviceToDevice,
                                                        ctx.stream()));
                  w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                }
              }
              blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                            B_c * 5 * ns, m1_tile, d_g, T(1), g_src, d_g, w_view.data(),
                            w_view.ld(), T(0), o1_5p.data(), m1_tile);
            }
            if (o1.has_bias) {
              cuda_add_bias_jet<T>(ctx, P + o1.off_b + k0 * ne, o1_5p);
            }

            const bool is_null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
            const bool env1e_iso_or_null =
                (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic || is_null_1e);
            const auto& cm1 = lay_.env_1e_spec.channels[ch];
            T* saved_o1 =
                record ? (tape_.orbitals[ch].data() + offset * ns * m1_full) : nullptr;
            if (!env1e_iso_or_null) {
              if (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kBottleneck) {
                const std::size_t nenv = lay_.env_1e_spec.cfg.bottleneck_nenv;
                const T* pi1_eff =
                    get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec, ch, P);
                const T* sig1_eff =
                    get_eff_iso_sigma_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec, ch, P);
                DeviceJetView<T> bn_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, nenv);
                nf_env_iso_5p_jet_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * nenv + 255) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ne, na, ns, s0, nenv, pi1_eff, sig1_eff,
                                       rae_loc_5p, bn_5p);
                DeviceJetView<T> env_5p =
                    make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, m1_full);
                cuda_linear_jet<T>(ctx, bn_5p,
                                   ConstDeviceMatrixView<T>(P + cm1.off_w, nenv, m1_full), nullptr,
                                   env_5p);
                nf_mul_env_5p_scatter_a1e_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ne, ns, s0, k_len, o1_5p, env_5p, a1e_val, a1e_grad,
                                       a1e_lap, k0 * ne, m1_full, saved_o1);
              } else {
                if (record) save_orbitals(tape_.orbitals[ch], o1_5p, k0, ne);
                const T* P_env_1e =
                    build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
                DeviceJetView<T> o1_full =
                    make_device_arena_jet<T>(ctx.arena(), B_c, D, ns, m1_tile);
                FERMINET_CUDA_CHECK(cudaMemsetAsync(
                    o1_full.data(), 0, B_c * (D + 2) * ns * m1_tile * sizeof(T), ctx.stream()));
                nf_lift_o1_5p_to_full_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ns, s0, m1_tile, o1_5p, o1_full);
                detail::cuda_fuse_envelope_jet_sparse_batch<T>(
                    ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env_1e, d_kpoints_.data(), ae_loc_5p,
                    rae_loc_5p, o1_full);
                nf_scatter_o1_full_to_a1e_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ne, ns, s0, k_len, o1_full, a1e_val, a1e_grad, a1e_lap);
              }
            } else {
              const T* pi1_eff =
                  is_null_1e ? nullptr
                             : get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec,
                                                     ch, P);
              const T* sig1_eff =
                  is_null_1e ? nullptr
                             : get_eff_iso_sigma_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec,
                                                        ch, P);
              const std::size_t env1e_smem = 4 * na * 6 * sizeof(T);
              const bool use_batched_1e = (!is_null_1e) && (na > 0) && (na <= 64) &&
                                          (env1e_smem <= def_smem) && ((B_c * ns + 3) / 4 <= 65535);
              if (use_batched_1e) {
                const dim3 grid_1e(static_cast<unsigned int>((m1_tile + 127) / 128),
                                   static_cast<unsigned int>((B_c * ns + 3) / 4));
                if (use_tm_r16_slater) {
                  fuse_iso_env_1e_5p_scatter_batched_kernel<T, true, 4>
                      <<<grid_1e, 128, env1e_smem, ctx.stream()>>>(
                          B_c, ne, na, ns, s0, k_len, pi1_eff, sig1_eff, rae_loc_5p, o1_5p,
                          a1e_val, a1e_grad, a1e_lap, k0 * ne, m1_full, saved_o1);
                } else {
                  fuse_iso_env_1e_5p_scatter_batched_kernel<T, false, 4>
                      <<<grid_1e, 128, env1e_smem, ctx.stream()>>>(
                          B_c, ne, na, ns, s0, k_len, pi1_eff, sig1_eff, rae_loc_5p, o1_5p,
                          a1e_val, a1e_grad, a1e_lap, k0 * ne, m1_full, saved_o1);
                }
              } else if (use_tm_r16_slater) {
                fuse_iso_env_1e_5p_scatter_kernel<T, true>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ne, na, ns, s0, k_len, is_null_1e, pi1_eff, sig1_eff,
                                       rae_loc_5p, o1_5p, a1e_val, a1e_grad, a1e_lap, k0 * ne,
                                       m1_full, saved_o1);
              } else {
                fuse_iso_env_1e_5p_scatter_kernel<T, false>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ne, na, ns, s0, k_len, is_null_1e, pi1_eff, sig1_eff,
                                       rae_loc_5p, o1_5p, a1e_val, a1e_grad, a1e_lap, k0 * ne,
                                       m1_full, saved_o1);
              }
            }
          }

          {
            DeviceArenaScope olr_scope(ctx.arena());
            const auto& olr = lay_.orbital_lr[ch];
            (void)olr;
            const T* olr_w_ch = (ch == 0) ? olr_w0_eff : olr_w1_eff;
            const bool is_null_lr_ch = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
            const T* pir_eff =
                (lr_iso_or_null && !is_null_lr_ch)
                    ? get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_lr_spec, ch, P)
                    : nullptr;
            const T* sigr_eff =
                (lr_iso_or_null && !is_null_lr_ch)
                    ? get_eff_iso_sigma_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_lr_spec, ch, P)
                    : nullptr;
            T* saved_olr = (record && rank > 0)
                               ? (tape_.lowrank[ch].data() + offset * ns * mr_full)
                               : nullptr;
            if (use_fused_olr_traces_fp32) {
              const std::size_t n_pl = D + 2;
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              const T* a_ch = a_spin_ec + s0 * B_c * n_pl * d_a;
              T* a_lr_5p = ctx.arena().alloc<T>(B_c * ns * 5 * d_a);
              T* p_lr_5p = ctx.arena().alloc<T>(B_c * ns * 5 * mr_tile);
              gather_a_spin_ec_5p_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * 5 * d_a + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, ns, s0, d_a, a_ch, a_lr_5p);
              if (!nf_attn_fast::linear_tc<T>(ctx, B_c * ns * 5, mr_tile, d_a, a_lr_5p, d_a,
                                              w_view.data(), w_view.ld(), p_lr_5p, mr_tile)) {
                DeviceArenaScope aligned(ctx.arena());
                if constexpr (std::is_same_v<T, float>) {
                  if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 &&
                      w_view.size() >= 128 && aligned4(a_lr_5p, d_a) && aligned4(p_lr_5p, mr_tile) &&
                      !aligned4(w_view.data(), w_view.ld())) {
                    const std::size_t width_bytes = w_view.cols() * sizeof(float);
                    float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                          w_view.ld() * sizeof(float), width_bytes,
                                                          w_view.rows(), cudaMemcpyDeviceToDevice,
                                                          ctx.stream()));
                    w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                  }
                }
                blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                              B_c * ns * 5, mr_tile, d_a, T(1), a_lr_5p, d_a, w_view.data(),
                              w_view.ld(), T(0), p_lr_5p, mr_tile);
              }
              const bool is_null_lr = is_null_lr_ch;
              eval_iso_env_lr_5p_packed_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff,
                                     sigr_eff, rae_loc_5p, p_lr_5p, plr_val, plr_lap, env_lr_val,
                                     env_lr_self_g, k0 * rank, mr_full, saved_olr);
            } else if (use_spin_ec_lr) {
              const std::size_t n_pl = D + 2;
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              T* p_ch = p_raw_tm + s0 * B_c * n_pl * mr_tile;
              if (!fuse_olr_into_last_dense) {
                const T* a_ch = a_spin_ec + s0 * B_c * n_pl * d_a;
                const bool olr_done = nf_attn_fast::linear_tc<T>(
                    ctx, B_c * n_pl * ns, mr_tile, d_a, a_ch, d_a, w_view.data(), w_view.ld(), p_ch,
                    mr_tile);
                if (!olr_done) {
                  DeviceArenaScope aligned(ctx.arena());
                  if constexpr (std::is_same_v<T, float>) {
                    if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 &&
                        w_view.size() >= 128 && aligned4(a_ch, d_a) && aligned4(p_ch, mr_tile) &&
                        !aligned4(w_view.data(), w_view.ld())) {
                      const std::size_t width_bytes = w_view.cols() * sizeof(float);
                      float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                            w_view.ld() * sizeof(float), width_bytes,
                                                            w_view.rows(), cudaMemcpyDeviceToDevice,
                                                            ctx.stream()));
                      w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                    }
                  }
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                B_c * n_pl * ns, mr_tile, d_a, T(1), a_ch, d_a, w_view.data(),
                                w_view.ld(), T(0), p_ch, mr_tile);
                }
              }
              const bool is_null_lr = is_null_lr_ch;
              eval_iso_env_lr_5p_kernel<T, true>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff,
                                     sigr_eff, rae_loc_5p, p_ch, plr_val, plr_lap, env_lr_val,
                                     env_lr_self_g, k0 * rank, mr_full, saved_olr);
            } else if (zero_scatter_lr_tm) {
              const std::size_t n_pl = D + 2;
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              T* p_dst = p_raw_tm + s0 * n_pl * mr_tile;
              const bool olr_tm_done =
                  (lay_.active_spin_counts.size() == 1) &&
                  nf_attn_fast::linear_tc<T>(ctx, B_c * ns * n_pl, mr_tile, d_a, a_tm, d_a,
                                             w_view.data(), w_view.ld(), p_dst, mr_tile);
              if (!olr_tm_done) {
                DeviceArenaScope aligned(ctx.arena());
                if constexpr (std::is_same_v<T, float>) {
                  if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 &&
                      w_view.size() >= 128 && aligned4(a_tm + s0 * n_pl * d_a, d_a) &&
                      aligned4(p_dst, mr_tile) && !aligned4(w_view.data(), w_view.ld())) {
                    const std::size_t width_bytes = w_view.cols() * sizeof(float);
                    float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                          w_view.ld() * sizeof(float), width_bytes,
                                                          w_view.rows(), cudaMemcpyDeviceToDevice,
                                                          ctx.stream()));
                    w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                  }
                }
                if (lay_.active_spin_counts.size() == 1) {
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                B_c * ns * n_pl, mr_tile, d_a, T(1), a_tm, d_a, w_view.data(),
                                w_view.ld(), T(0), p_dst, mr_tile);
                } else {
                  blas::gemm_strided_batched<T>(
                      ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ns * n_pl, mr_tile,
                      d_a, T(1), a_tm + s0 * n_pl * d_a, d_a,
                      static_cast<long long>(ne * n_pl * d_a), w_view.data(), w_view.ld(), 0LL,
                      T(0), p_dst, mr_tile, static_cast<long long>(ne * n_pl * mr_tile), B_c);
                }
              }
              const bool is_null_lr = is_null_lr_ch;
              eval_iso_env_lr_5p_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff,
                                     sigr_eff, rae_loc_5p, p_raw_tm, plr_val, plr_lap, env_lr_val,
                                     env_lr_self_g, k0 * rank, mr_full, saved_olr);
            } else if (use_token_major_a) {
              const std::size_t n_pl = D + 2;
              T* p_ch_tm = ctx.arena().alloc<T>(B_c * ns * n_pl * mr_tile);
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              const bool olr_tm_done =
                  (lay_.active_spin_counts.size() == 1) &&
                  nf_attn_fast::linear_tc<T>(ctx, B_c * ns * n_pl, mr_tile, d_a, a_tm, d_a,
                                             w_view.data(), w_view.ld(), p_ch_tm, mr_tile);
              if (!olr_tm_done) {
                DeviceArenaScope aligned(ctx.arena());
                if constexpr (std::is_same_v<T, float>) {
                  if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 &&
                      w_view.size() >= 128 &&
                      aligned4(a_tm + s0 * n_pl * d_a, d_a) &&
                      aligned4(p_ch_tm, mr_tile) &&
                      !aligned4(w_view.data(), w_view.ld())) {
                    const std::size_t width_bytes = w_view.cols() * sizeof(float);
                    float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                          w_view.ld() * sizeof(float), width_bytes,
                                                          w_view.rows(), cudaMemcpyDeviceToDevice,
                                                          ctx.stream()));
                    w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                  }
                }
                if (lay_.active_spin_counts.size() == 1) {
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                                B_c * ns * n_pl, mr_tile, d_a, T(1), a_tm, d_a, w_view.data(),
                                w_view.ld(), T(0), p_ch_tm, mr_tile);
                } else {
                  blas::gemm_strided_batched<T>(
                      ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                      ns * n_pl, mr_tile, d_a, T(1), a_tm + s0 * n_pl * d_a, d_a,
                      static_cast<long long>(ne * n_pl * d_a), w_view.data(), w_view.ld(), 0LL, T(0),
                      p_ch_tm, mr_tile, static_cast<long long>(ns * n_pl * mr_tile), B_c);
                }
              }
              const bool is_null_lr = is_null_lr_ch;
              fuse_iso_env_lr_scatter_tm_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0,
                     ctx.stream()>>>(B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff,
                                     sigr_eff, rae_loc_5p, p_ch_tm, plr_val, plr_grad, plr_lap,
                                     k0 * rank, mr_full, saved_olr);
            } else {
              DeviceJetView<T> p_ch =
                  spin_layout ? DeviceJetView<T>(plr_grad + B_c * (D + 2) * s0 * mr_tile, B_c, D, ns,
                                                 mr_tile)
                              : make_device_arena_jet<T>(ctx.arena(), B_c, D, ns, mr_tile);
              project_channel_strided(
                  a_full.data(), D + 2, s0, ns, d_a,
                  ConstDeviceMatrixView<T>(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full),
                  nullptr, p_ch);

              if (lr_iso_or_null) {
                const bool is_null_lr = is_null_lr_ch;
                fuse_iso_env_lr_scatter_jet_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * mr_tile + 256 - 1) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff,
                                       sigr_eff, rae_loc_5p, p_ch, plr_val,
                                       spin_layout ? nullptr : plr_grad, plr_lap, k0 * rank,
                                       mr_full, saved_olr);
              } else {
                if (record && rank > 0) save_orbitals(tape_.lowrank[ch], p_ch, k0, rank);
                const T* P_env_lr =
                    build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
                detail::cuda_fuse_envelope_jet_sparse_batch<T>(
                    ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env_lr, d_kpoints_.data(), ae_loc_5p,
                    rae_loc_5p, p_ch);
                scatter_plr_jet_kernel<T>
                    <<<static_cast<unsigned int>((B_c * (D + 2) * ns * mr_tile + 255) / 256), 256, 0,
                       ctx.stream()>>>(B_c, ne, ns, s0, k_len, rank, p_ch, plr_val, plr_grad,
                                       plr_lap);
              }
            }
          }
        }
      }

      auto save_tile = [&](T* dst, const T* src, std::size_t matrix_size) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
            dst + (offset * k_tot + k0) * matrix_size, k_tot * matrix_size * sizeof(T), src,
            k_len * matrix_size * sizeof(T), k_len * matrix_size * sizeof(T), B_c,
            cudaMemcpyDeviceToDevice, ctx.stream()));
      };
      if (record && k_len < k_tot && rank > 0) save_tile(tape_.plr.data(), plr_val, ne * rank);
      T* saved_inv = nullptr;
      if (record && !use_tm_r16_slater) {
        saved_inv = (k_len == k_tot) ? (tape_.inverse.data() + offset * k_tot * ne * ne)
                                     : ctx.arena().alloc<T>(M_tile * ne * ne);
      }

      double* signs_t = (k_len == k_tot) ? signs_k : ctx.arena().alloc<double>(M_tile);
      double* logdets_t = (k_len == k_tot) ? logdets_k : ctx.arena().alloc<double>(M_tile);
      double* dlog_t = (k_len == k_tot) ? dlog_k : ctx.arena().alloc<double>(M_tile * D);
      double* llog_t = (k_len == k_tot) ? llog_k : ctx.arena().alloc<double>(M_tile);
      const T* v_tile = lv_eff_jet + k0 * rank * ne;

      if (!use_tm_r16_slater && ne <= 32 && rank <= 16) {
        constexpr int kW32 = std::is_same_v<T, float> ? 4 : 2;
        if (zero_scatter_lr_tm) {
          if (ne <= 8) {
            nf_warp_lowrank_slogdet_jet_kernel<T, 8, 4, true>
                <<<static_cast<unsigned int>((M_tile + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, p_raw_tm, plr_lap,
                    v_tile, signs_t, logdets_t, dlog_t, llog_t, env_lr_val, env_lr_self_g,
                    saved_inv);
          } else if (ne <= 16) {
            nf_warp_lowrank_slogdet_jet_kernel<T, 16, 4, true>
                <<<static_cast<unsigned int>((M_tile + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, p_raw_tm, plr_lap,
                    v_tile, signs_t, logdets_t, dlog_t, llog_t, env_lr_val, env_lr_self_g,
                    saved_inv);
          } else {
            nf_warp_lowrank_slogdet_jet_kernel<T, 32, kW32, true>
                <<<static_cast<unsigned int>((M_tile + kW32 - 1) / kW32), kW32 * 32, 0,
                   ctx.stream()>>>(B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val,
                                   p_raw_tm, plr_lap, v_tile, signs_t, logdets_t, dlog_t, llog_t,
                                   env_lr_val, env_lr_self_g, saved_inv);
          }
        } else {
          if (ne <= 8) {
            nf_warp_lowrank_slogdet_jet_kernel<T, 8, 4, false>
                <<<static_cast<unsigned int>((M_tile + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap,
                    v_tile, signs_t, logdets_t, dlog_t, llog_t, nullptr, nullptr, saved_inv);
          } else if (ne <= 16) {
            nf_warp_lowrank_slogdet_jet_kernel<T, 16, 4, false>
                <<<static_cast<unsigned int>((M_tile + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap,
                    v_tile, signs_t, logdets_t, dlog_t, llog_t, nullptr, nullptr, saved_inv);
          } else {
            nf_warp_lowrank_slogdet_jet_kernel<T, 32, kW32, false>
                <<<static_cast<unsigned int>((M_tile + kW32 - 1) / kW32), kW32 * 32, 0,
                   ctx.stream()>>>(B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val,
                                   plr_grad, plr_lap, v_tile, signs_t, logdets_t, dlog_t, llog_t,
                                   nullptr, nullptr, saved_inv);
          }
        }
      } else if (use_tm_r16_slater) {
        ScopedHighPrecisionMatmul hp_slater(ctx);
        const std::size_t nn = ne * ne;
        const std::size_t nr = ne * rank;
        const std::size_t smem_inv_inp = 640 + (128 + ne * (ne | 1)) * sizeof(T);
        const bool use_smem_inv_inp = (ne <= 108) && (smem_inv_inp <= max_smem);
        const std::size_t smem_inv_bt = 640 + (nn + std::max(nn, nr)) * sizeof(T);
        const bool use_smem_inv = !use_smem_inv_inp && (ne <= 108) && (smem_inv_bt <= max_smem);
        if (use_smem_inv_inp && smem_inv_inp > def_smem) {
          cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
          FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));
          if (cap_st == cudaStreamCaptureStatusNone) {
            FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
                block_slogdet_inv_bt_lap_inplace_kernel<T, 128>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_inv_inp)));
          }
        } else if (use_smem_inv && smem_inv_bt > def_smem) {
          cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
          FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));
          if (cap_st == cudaStreamCaptureStatusNone) {
            FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
                block_slogdet_inv_bt_lap_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_inv_bt)));
          }
        }
        // Keep `d_h + d_ainv + d_bt` bounded (~256 MiB) while running 1 single wave for `ne <= 80`!
        const std::size_t bytes_per_mat = (nn + nr + D * ne) * sizeof(T);
        const std::size_t target_mats =
            std::max<std::size_t>(k_len, (256ull * 1024ull * 1024ull) / std::max<std::size_t>(1, bytes_per_mat));
        std::size_t max_w_tile = std::max<std::size_t>(1, target_mats / k_len);
        if constexpr (std::is_same_v<T, float>) {
          if (use_fused_olr_traces_fp32) {
            // Keep `d_h + d_bt` L2-resident (~48 MiB on H200 for W_tile=64, ne=60) between
            // `H = G @ A^-1` and `fused_olr_traces_r16_fp32_kernel`, and reduce peak arena usage.
            const std::size_t l2_mats = std::max<std::size_t>(
                k_len, (60ull * 1024ull * 1024ull) / std::max<std::size_t>(1, bytes_per_mat));
            max_w_tile = std::min(max_w_tile, std::max<std::size_t>(1, l2_mats / k_len));
          }
        }

        for (std::size_t w0 = 0; w0 < B_c; w0 += max_w_tile) {
          const std::size_t W_tile = std::min(max_w_tile, B_c - w0);
          const std::size_t bk0 = w0 * k_len;
          const std::size_t M_wtile = W_tile * k_len;
          DeviceArenaScope w_scope(ctx.arena());

          T* d_ainv = (record && k_len == k_tot)
                          ? (tape_.inverse.data() + (offset + w0) * k_tot * nn)
                          : ctx.arena().alloc<T>(M_wtile * nn);
          T* d_bt = ctx.arena().alloc<T>(M_wtile * nr);

          if (use_smem_inv_inp) {
            block_slogdet_inv_bt_lap_inplace_kernel<T, 128>
                <<<static_cast<unsigned int>(M_wtile), 128, smem_inv_inp, ctx.stream()>>>(
                    bk0, M_wtile, k_len, ne, rank, a1e_val, a1e_lap, plr_val, plr_lap, v_tile,
                    signs_t, logdets_t, dlog_t, llog_t, d_ainv, d_bt);
          } else if (use_smem_inv) {
            block_slogdet_inv_bt_lap_kernel<T>
                <<<static_cast<unsigned int>(M_wtile), 256, smem_inv_bt, ctx.stream()>>>(
                    bk0, M_wtile, k_len, ne, rank, a1e_val, a1e_lap, plr_val, plr_lap, v_tile,
                    signs_t, logdets_t, dlog_t, llog_t, d_ainv, d_bt);
          } else {
            DeviceArenaScope lu_scope(ctx.arena());
            T* d_full_a = ctx.arena().alloc<T>(M_wtile * nn);
            const T** d_ainv_ptrs = ctx.arena().alloc<const T*>(M_wtile);
            const T** d_v_ptrs = ctx.arena().alloc<const T*>(M_wtile);
            T** d_bt_ptrs = ctx.arena().alloc<T*>(M_wtile);
            const dim3 grid_a(static_cast<unsigned int>((ne + 31) / 32),
                              static_cast<unsigned int>((ne + 31) / 32),
                              static_cast<unsigned int>(M_wtile));
            nf_slater::detail::assemble_lowrank_a_tiled_kernel<T>
                <<<grid_a, 256, 0, ctx.stream()>>>(
                    bk0, M_wtile, k_len, ne, rank, a1e_val, plr_val, v_tile, d_full_a, d_ainv_ptrs,
                    d_ainv, d_v_ptrs, d_bt_ptrs, d_bt);
            nf_slater::launch_slogdet_and_inv_large<T>(ctx, ctx.arena(), M_wtile, ne, d_full_a,
                                                       signs_t + bk0, logdets_t + bk0, d_ainv);
            nf_slater::detail::cublas_gemm_batched_tt(
                ctx, static_cast<int>(rank), static_cast<int>(ne), static_cast<int>(ne), d_v_ptrs,
                static_cast<int>(ne), d_ainv_ptrs, static_cast<int>(ne), d_bt_ptrs,
                static_cast<int>(rank), static_cast<int>(M_wtile));
            nf_slater::detail::init_lowrank_lap_trace_kernel<T>
                <<<static_cast<unsigned int>(M_wtile), 256, 0, ctx.stream()>>>(
                    bk0, M_wtile, ne, rank, signs_t, d_ainv, d_bt, a1e_lap, plr_lap, dlog_t,
                    llog_t);
          }
          if (record && k_len < k_tot) {
            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                tape_.inverse.data() + ((offset + w0) * k_tot + k0) * nn,
                k_tot * nn * sizeof(T), d_ainv, k_len * nn * sizeof(T),
                k_len * nn * sizeof(T), W_tile, cudaMemcpyDeviceToDevice, ctx.stream()));
          }

          // Single batched cuBLAS GEMM `H = G @ A^{-1}` directly from `DirectGLayout` `a1e_grad`!
          T* d_h = ctx.arena().alloc<T>(M_wtile * D * ne);
          nf_slater::detail::cublas_gemm_strided_batched_nn(
              ctx, static_cast<int>(ne), static_cast<int>(D), static_cast<int>(ne), d_ainv,
              static_cast<int>(ne), static_cast<long long>(nn), a1e_grad + bk0 * D * ne,
              static_cast<int>(ne), static_cast<long long>(D * ne), d_h, static_cast<int>(ne),
              static_cast<long long>(D * ne), static_cast<int>(M_wtile));

          auto run_spin_ec_traces = [&]() {
            const T* p_ch0 = p_raw_tm;
            const T* p_ch1 = (ns1 > 0) ? (p_raw_tm + ns0 * B_c * (D + 2) * mr_tile) : nullptr;
            if (rank == 16) {
              nf_slater::launch_fused_spin_ec_lowrank_traces_r16<T>(
                  ctx, ctx.arena(), w0, bk0, W_tile, k_len, ne, ns0, ns1, signs_t, d_h, d_bt,
                  p_ch0, p_ch1, env_lr_val, env_lr_self_g, dlog_t, llog_t);
            } else if (rank == 24) {
              nf_slater::launch_fused_spin_ec_lowrank_traces_r<T, 24>(
                  ctx, ctx.arena(), w0, bk0, W_tile, k_len, ne, ns0, ns1, signs_t, d_h, d_bt,
                  p_ch0, p_ch1, env_lr_val, env_lr_self_g, dlog_t, llog_t);
            } else {
              nf_slater::launch_fused_spin_ec_lowrank_traces_r<T, 32>(
                  ctx, ctx.arena(), w0, bk0, W_tile, k_len, ne, ns0, ns1, signs_t, d_h, d_bt,
                  p_ch0, p_ch1, env_lr_val, env_lr_self_g, dlog_t, llog_t);
            }
          };
          if constexpr (std::is_same_v<T, float>) {
            if (use_fused_olr_traces_fp32) {
              const float* a_ch0 = a_spin_ec;
              const float* a_ch1 =
                  (ns1 > 0) ? (a_spin_ec + ns0 * B_c * (D + 2) * d_a) : nullptr;
              const float* w_olr0 = olr_w0_eff + k0 * rank;
              const float* w_olr1 = (ns1 > 0) ? (olr_w1_eff + k0 * rank) : nullptr;
              nf_slater::launch_fused_olr_traces_r16_fp32(
                  ctx, ctx.arena(), w0, bk0, W_tile, k_len, k_tot * rank, ne, ns0, ns1, signs_t,
                  d_h, d_bt, a_ch0, a_ch1, w_olr0, w_olr1, env_lr_val, env_lr_self_g, dlog_t,
                  llog_t);
            } else if (use_spin_ec_lr) {
              run_spin_ec_traces();
            } else {
              nf_slater::launch_fused_tm_lowrank_traces_r16<float>(
                  ctx, ctx.arena(), w0, bk0, M_wtile, k_len, ne, signs_t, d_h, d_bt, p_raw_tm,
                  env_lr_val, env_lr_self_g, dlog_t, llog_t);
            }
          } else {
            if (use_spin_ec_lr) {
              run_spin_ec_traces();
            } else {
              nf_slater::launch_fused_tm_lowrank_traces_r16<T>(
                  ctx, ctx.arena(), w0, bk0, M_wtile, k_len, ne, signs_t, d_h, d_bt, p_raw_tm,
                  env_lr_val, env_lr_self_g, dlog_t, llog_t);
            }
          }
        }
      } else {
        const std::size_t work2_bytes = (rank * ne + 16 * ne + 8 * rank * rank) * sizeof(T);
        const std::size_t smem_jet =
            640 + ne * ne * sizeof(T) + std::max(ne * ne * sizeof(T), work2_bytes);
        const bool prefer_block_jet =
            (std::is_same_v<T, double> || !nf_slater::prefer_gemm_lowrank_jet<T>(ne, rank)) &&
            ne <= 108 && smem_jet <= max_smem;
        if (prefer_block_jet) {
          if (smem_jet > def_smem) {
            FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
                block_lowrank_jet_kernel<T>(rank), cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_jet)));
          }
          block_lowrank_jet_kernel<T>(rank)
              <<<static_cast<unsigned int>(M_tile), 256, smem_jet, ctx.stream()>>>(
                  B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap,
                  v_tile, signs_t, logdets_t, dlog_t, llog_t, saved_inv);
        } else if constexpr (std::is_same_v<T, double>) {
          if (use_fp64_large_rank16) {
            launch_large_lowrank_jet(ctx, B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap,
                                     plr_val, plr_grad, plr_lap, v_tile, signs_t, logdets_t,
                                     dlog_t, llog_t,
                                     spin_layout ? lay_.active_spin_counts[0] : 0, saved_inv);
          } else {
            nf_slater::launch_lowrank_slogdet_jet_gemm<T>(
                ctx, ctx.arena(), B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val,
                plr_grad, plr_lap, v_tile, signs_t, logdets_t, dlog_t, llog_t, saved_inv);
          }
        } else {
          nf_slater::launch_lowrank_slogdet_jet_gemm<T>(
              ctx, ctx.arena(), B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad,
              plr_lap, v_tile, signs_t, logdets_t, dlog_t, llog_t, saved_inv);
        }
      }

      if (record && !use_tm_r16_slater && k_len < k_tot) {
        save_tile(tape_.inverse.data(), saved_inv, ne * ne);
      }
      if (k_len < k_tot) {
        scatter_det_jet_tile_kernel
            <<<static_cast<unsigned int>((M_tile * (D + 3) + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, k_tot, k0, k_len, D, signs_t, logdets_t, dlog_t, llog_t, signs_k, logdets_k,
                dlog_k, llog_k);
      }
    }

    if (last_raw_logdets_.data() != nullptr && (offset + B_c) * k_tot <= last_raw_logdets_.size()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(
          last_raw_logdets_.data() + offset * k_tot, logdets_k,
          B_c * k_tot * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(
          last_signs_k_.data() + offset * k_tot, signs_k,
          B_c * k_tot * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    const T* det_log_w_jet = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
    if (!all_states) {
      const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
      const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
      combine_logsumexp_jet_warp_kernel<T>
          <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              B_c, k_tot, cfg_.determinants, D, d_R_c, signs_k, logdets_k, dlog_k, llog_k, s_scale, d_sign_c,
              d_log_abs_c, d_grad_c, d_lap_c, s_idx,
              record ? (tape_.weights.data() + offset * k_tot) : nullptr,
              record ? (tape_.slater_sign.data() + offset) : nullptr,
              record ? (tape_.slater_log.data() + offset) : nullptr, det_log_w_jet);
    } else {
      for (std::size_t s = 0; s < lay_.num_states; ++s) {
        const double s_scale = (s < cfg_.state_scale.size()) ? cfg_.state_scale[s] : 0.0;
        T* s_out = d_sign_c ? (d_sign_c + s * state_stride) : nullptr;
        T* l_out = d_log_abs_c ? (d_log_abs_c + s * state_stride) : nullptr;
        T* g_out = d_grad_c ? (d_grad_c + s * state_stride * D) : nullptr;
        T* lap_out = d_lap_c ? (d_lap_c + s * state_stride) : nullptr;
        combine_logsumexp_jet_warp_kernel<T>
            <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, k_tot, cfg_.determinants, D, d_R_c, signs_k, logdets_k, dlog_k, llog_k,
                s_scale, s_out, l_out, g_out, lap_out, s, nullptr, nullptr, nullptr, det_log_w_jet);
      }
    }
  }  // `pre_jastrow_scope` freed before Step 6!

  if (!all_states) {
    if (record && d_log_abs_c == nullptr) d_log_abs_c = tape_.slater_log.data() + offset;
    // 6. Post-det Jastrows (`simple_ee` + analytic 1e `en_jastrow` + pair-tiled neural pair Jastrow!)
    if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(
          ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_R_c, d_metric_c,
          d_log_abs_c, d_grad_c, d_lap_c);
    }
    if (lay_.mbj.enabled) {
      const std::size_t n_acc = std::max(B_c, B_c * D);
      add_mb_jastrow_jet_accum_kernel<T>
          <<<static_cast<unsigned int>((n_acc + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, D, j_mb_val, j_mb_grad, j_mb_lap, d_log_abs_c, d_grad_c, d_lap_c);
    }
    if (lay_.has_en_jastrow && na > 0) {
      eval_en_jastrow_jet_accum_kernel<T>
          <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              B_c, ne, na, P + lay_.off_en_jastrow, rae_loc_5p, d_metric_c != nullptr, d_log_abs_c,
              d_grad_c, d_lap_c);
    }
    if (lay_.nj.enabled && n_upairs > 0) {
      DeviceArenaScope nj_scope(ctx.arena());
      const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
      const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
      const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);

      DeviceJetView<T> u_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_u);
      linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), nullptr, u_5p);
      if (record) save_plane(ctx, tape_.nj_u, offset, u_5p);
      nf_jastrow_fast::launch_nj_tiled_jet_accum_fast<T>(
          ctx, ctx.arena(), B_c, ne, n_upairs, d_u, d_h, d_R_c, d_spins_.data(), d_metric_c, u_5p,
          P + lay_.nj.w1.off_w, P + lay_.nj.off_b1, P + lay_.nj.w2.off_w,
          static_cast<T>(cfg_.pair_jastrow_scale), damping, d_log_abs_c, d_grad_c, d_lap_c,
          cfg_.use_core_rbf());
    }
    if (record && d_log_abs_c != tape_.slater_log.data() + offset) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape_.slater_log.data() + offset, d_log_abs_c,
                                          B_c * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  } else {
    const bool any_post_jas = (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) ||
                              lay_.mbj.enabled || (lay_.has_en_jastrow && na > 0) ||
                              (lay_.nj.enabled && n_upairs > 0);
    if (any_post_jas && (d_log_abs_c != nullptr || d_grad_c != nullptr || d_lap_c != nullptr)) {
      DeviceArenaScope post_jas_scope(ctx.arena());
      T* j_val = (d_log_abs_c != nullptr) ? ctx.arena().alloc_zero<T>(B_c, ctx.stream()) : nullptr;
      T* j_grad = (d_grad_c != nullptr) ? ctx.arena().alloc_zero<T>(B_c * D, ctx.stream()) : nullptr;
      T* j_lap = (d_lap_c != nullptr) ? ctx.arena().alloc_zero<T>(B_c, ctx.stream()) : nullptr;
      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(
            ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P, d_R_c, d_metric_c,
            j_val, j_grad, j_lap);
      }
      if (lay_.mbj.enabled) {
        const std::size_t n_acc = std::max(B_c, B_c * D);
        add_mb_jastrow_jet_accum_kernel<T>
            <<<static_cast<unsigned int>((n_acc + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, D, j_mb_val, j_mb_grad, j_mb_lap, j_val, j_grad, j_lap);
      }
      if (lay_.has_en_jastrow && na > 0) {
        eval_en_jastrow_jet_accum_kernel<T>
            <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, na, P + lay_.off_en_jastrow, rae_loc_5p, d_metric_c != nullptr, j_val,
                j_grad, j_lap);
      }
      if (lay_.nj.enabled && n_upairs > 0) {
        DeviceArenaScope nj_scope(ctx.arena());
        const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
        const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
        const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);

        DeviceJetView<T> u_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_u);
        linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), nullptr, u_5p);
        nf_jastrow_fast::launch_nj_tiled_jet_accum_fast<T>(
            ctx, ctx.arena(), B_c, ne, n_upairs, d_u, d_h, d_R_c, d_spins_.data(), d_metric_c, u_5p,
            P + lay_.nj.w1.off_w, P + lay_.nj.off_b1, P + lay_.nj.w2.off_w,
            static_cast<T>(cfg_.pair_jastrow_scale), damping, j_val, j_grad, j_lap,
            cfg_.use_core_rbf());
      }
      const std::size_t n_acc = std::max(B_c, B_c * D);
      for (std::size_t s = 0; s < lay_.num_states; ++s) {
        T* l_out = d_log_abs_c ? (d_log_abs_c + s * state_stride) : nullptr;
        T* g_out = d_grad_c ? (d_grad_c + s * state_stride * D) : nullptr;
        T* lap_out = d_lap_c ? (d_lap_c + s * state_stride) : nullptr;
        add_mb_jastrow_jet_accum_kernel<T>
            <<<static_cast<unsigned int>((n_acc + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, D, j_val, j_grad, j_lap, l_out, g_out, lap_out);
      }
    }
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_jet_batch(CudaContext& ctx,
                                       std::size_t B,
                                       const T* d_R,
                                       T* d_sign,
                                       T* d_log_abs,
                                       T* d_grad_r,
                                       T* d_lap_r,
                                       const T* d_metric_chol_LT) const {
  if (B == 0) return;
  if (d_lap_r == nullptr) {
    eval_val_grad_batch(ctx, B, d_R, d_sign, d_log_abs, d_grad_r, d_metric_chol_LT);
    return;
  }
  eval_jet_batch_impl(ctx, B, d_R, d_sign, d_log_abs, d_grad_r, d_lap_r, d_metric_chol_LT, false);
}

template <typename T>
void GpuNodusFormer<T>::eval_states_jet_batch(CudaContext& ctx,
                                              std::size_t B,
                                              const T* d_R,
                                              T* d_sign_s_x_b,
                                              T* d_log_abs_s_x_b,
                                              T* d_grad_r_s_x_bd,
                                              T* d_lap_r_s_x_b,
                                              const T* d_metric_chol_LT) const {
  if (B == 0) return;
  if (lay_.num_states <= 1) {
    eval_jet_batch(ctx, B, d_R, d_sign_s_x_b, d_log_abs_s_x_b, d_grad_r_s_x_bd, d_lap_r_s_x_b,
                   d_metric_chol_LT);
    return;
  }
  if (d_lap_r_s_x_b == nullptr) {
    const std::size_t D = sys_.coord_dim();
    for (std::size_t s = 0; s < lay_.num_states; ++s) {
      typename GpuWavefunction<T>::ScopedActiveState guard(*this, s);
      eval_val_grad_batch(ctx, B, d_R,
                          d_sign_s_x_b ? (d_sign_s_x_b + s * B) : nullptr,
                          d_log_abs_s_x_b ? (d_log_abs_s_x_b + s * B) : nullptr,
                          d_grad_r_s_x_bd ? (d_grad_r_s_x_bd + s * B * D) : nullptr,
                          d_metric_chol_LT);
    }
    return;
  }
  eval_jet_batch_impl(ctx, B, d_R, d_sign_s_x_b, d_log_abs_s_x_b, d_grad_r_s_x_bd, d_lap_r_s_x_b,
                      d_metric_chol_LT, true);
}

template <typename T>
void GpuNodusFormer<T>::eval_jet_batch_impl(CudaContext& ctx,
                                            std::size_t B,
                                            const T* d_R,
                                            T* d_sign,
                                            T* d_log_abs,
                                            T* d_grad_r,
                                            T* d_lap_r,
                                            const T* d_metric_chol_LT,
                                            bool all_states) const {
  if (B == 0) return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  std::size_t chunk = this->jet_chunk_size_;
  // Keep `a_tm` L2-resident on wide `d_a >= 128` networks EVEN when caller (`GpuTrainer`) raises
  // `jet_chunk_size_` via `set_chunk_sizes(...)` — prevents 10x L2 thrashing!
  if (lay_.many_body_dim >= 128 && ne >= 8 && nf_attn_fast::is_non_dmma_sm80_plus<double>(ctx)) {
    int dev = 0;
    int l2_int = 0;
    (void)cudaGetDevice(&dev);
    (void)cudaDeviceGetAttribute(&l2_int, cudaDevAttrL2CacheSize, dev);
    const std::size_t l2_bytes =
        (l2_int > 0) ? static_cast<std::size_t>(l2_int) : (32ull * 1024ull * 1024ull);
    const bool any_dv_batch = std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                                          [](const auto& da) { return da.is_dense_v; });
    const std::size_t d_a_b = lay_.many_body_dim;
    const bool fast_fp32_dv_zero_trans =
        any_dv_batch && std::is_same_v<T, float> &&
        ((d_a_b == 256 && ne <= 32) ||
         ((d_a_b == 64 || d_a_b == 96 || d_a_b == 128) && ne <= 48 &&
          (cfg_.num_heads * ne * ne + 2 * cfg_.num_heads * ne) * sizeof(float) <=
              ctx.props().shared_mem_per_block));
    const std::size_t bytes_per_walker_a =
        ((any_dv_batch && !fast_fp32_dv_zero_trans) ? 2ull : 1ull) * ne * (D + 2) * d_a_b *
        sizeof(T);
    // Keep `a_tm` L2-resident (immune to caller `set_chunk_sizes(512)`!) while preserving full SM
    // saturation in 1e/QKV/Slater/NJ kernels:
    // - FP32 & DMMA FP64: `a_tm <= 0.65 * L2` (`ch=32` on L4 48 MB FP32, `ch=16` on A100 40 MB FP64).
    // - Non-DMMA FP64 (Ozaki-II compute-bound): `a_tm <= 1.25 * L2` (`ch=32` on L4 FP64 -> full SM waves!).
    const bool ozaki_fp64 =
        std::is_same_v<T, double> && nf_attn_fast::is_non_dmma_sm80_plus<double>(ctx);
    // The fused Dense-V path streams derivative tiles, so the entire Jet need not fit L2.
    const std::size_t target_l2 =
        ozaki_fp64 ? (l2_bytes * 5) / 4 : (l2_bytes * 13) / 20;
    const std::size_t raw_l2 =
        std::max<std::size_t>(2, target_l2 / std::max<std::size_t>(1, bytes_per_walker_a));
    std::size_t pow2_l2 = 1;
    while ((pow2_l2 << 1) <= raw_l2) pow2_l2 <<= 1;
    const std::size_t l2_cap = std::min<std::size_t>(pow2_l2, std::is_same_v<T, float> ? 128 : 64);
    chunk = std::min(chunk, l2_cap);
  }
  const bool record = all_states ? false : prepare_tape(ctx, B, d_R);
  const std::size_t need_ld = B * lay_.k_tot;
  if (last_raw_logdets_.size() < need_ld) {
    last_raw_logdets_.resize(need_ld, false, ctx.stream());
  }
  if (last_signs_k_.size() < need_ld) {
    last_signs_k_.resize(need_ld, false, ctx.stream());
  }
  last_raw_logdets_batch_ = B;
  const unsigned jet_mode =
      (all_states ? 4u : 0u) + ((d_metric_chol_LT != nullptr) ? 1u : 0u);
  // A graph hit bypasses walker_chunks. Apply the explicit budget before lookup
  // so shrinking the workspace cannot replay a larger, previously captured batch.
  const auto walker_bytes = this->walker_bytes_[this->Jet][jet_mode];
  if (walker_bytes && this->workspace_budget_) {
    const auto fit = std::max<std::size_t>(1, this->workspace_budget_ / walker_bytes);
    chunk = std::min(chunk, fit);
  }

  auto run_all_chunks = [&]() {
    this->walker_chunks(ctx, B, chunk, this->Jet, jet_mode,
                        [&](std::size_t b0, std::size_t B_c) {
      T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
      T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
      T* g_c = (d_grad_r != nullptr) ? (d_grad_r + b0 * D) : nullptr;
      T* lap_c = d_lap_r + b0;
      const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
      eval_jet_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c, g_c, lap_c, m_c, record, b0,
                     all_states, all_states ? B : 0);
    });
  };

  // CUDA Graph capture for steady-state `eval_jet_batch` (eliminates chunked host launch overhead
  // while remaining 100% parameter-update-safe because weights are read/split on-GPU inside the graph!).
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));
  const bool calibrated =
      (this->walker_bytes_[this->Jet][jet_mode] > 0) && (this->capture_chunks_[this->Jet][jet_mode] > 0);
  if (cap_st == cudaStreamCaptureStatusNone && calibrated) {
    const auto cp = ctx.arena().save();
    const void* probe_ptr = nullptr;
    {
      DeviceArenaScope probe_sc(ctx.arena());
      probe_ptr = ctx.arena().alloc<unsigned char>(1);
    }
    const std::size_t tot_before = ctx.arena().total_capacity_bytes();
    JetGraphKey key{};
    key.B = B;
    key.chunk = chunk;
    key.active_state = all_states ? 0 : this->active_state();
    key.all_states = all_states;
    if (!all_states) {
      const std::size_t s_idx =
          (this->active_state() < lay_.num_states) ? this->active_state() : 0;
      const double s_sc = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
      std::uint64_t sc_bits = 0;
      std::memcpy(&sc_bits, &s_sc, sizeof(sc_bits));
      key.state_scale_bits = sc_bits;
    } else {
      std::uint64_t sh = 14695981039346656037ULL;
      for (std::size_t s = 0; s < lay_.num_states; ++s) {
        const double s_sc = (s < cfg_.state_scale.size()) ? cfg_.state_scale[s] : 0.0;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &s_sc, sizeof(bits));
        sh ^= bits;
        sh *= 1099511628211ULL;
      }
      key.state_scale_bits = sh;
    }
    key.matmul_prec = static_cast<int>(ctx.matmul_precision());
    key.record = record;
    key.d_R = d_R;
    key.d_sign = d_sign;
    key.d_log_abs = d_log_abs;
    key.d_grad_r = d_grad_r;
    key.d_lap_r = d_lap_r;
    key.d_metric = d_metric_chol_LT;
    key.d_params = d_params_.data();
    {
      std::uint64_t h = 14695981039346656037ULL;
      auto mix_ptr = [&](const void* p) noexcept {
        std::uint64_t v = reinterpret_cast<std::uintptr_t>(p);
        h ^= v;
        h *= 1099511628211ULL;
      };
      mix_ptr(last_raw_logdets_.data());
      mix_ptr(last_signs_k_.data());
      if (record) {
        mix_ptr(tape_.features.data());
        mix_ptr(tape_.g0.data());
        mix_ptr(tape_.inverse.data());
        mix_ptr(tape_.weights.data());
        mix_ptr(tape_.slater_sign.data());
        mix_ptr(tape_.slater_log.data());
        mix_ptr(tape_.plr.data());
        mix_ptr(tape_.nj_u.data());
        for (const auto& b : tape_.orbitals) mix_ptr(b.data());
        for (const auto& b : tape_.lowrank) mix_ptr(b.data());
        for (const auto& l : tape_.layers) {
          mix_ptr(l.pre.data());
          mix_ptr(l.post.data());
          for (const auto& m : l.mlp) mix_ptr(m.data());
        }
        for (const auto& a : tape_.attention) {
          mix_ptr(a.q.data());
          mix_ptr(a.k.data());
          mix_ptr(a.v.data());
          mix_ptr(a.probabilities.data());
          mix_ptr(a.attn_out.data());
          mix_ptr(a.attended.data());
          mix_ptr(a.tanh.data());
          mix_ptr(a.pre.data());
          mix_ptr(a.post.data());
        }
      }
      key.tape_ptr_hash = h;
    }
    key.ctx_obj = &ctx;
    key.stream_ptr = reinterpret_cast<const void*>(ctx.stream());
    key.arena_obj = &ctx.arena();
    key.arena_probe = probe_ptr;
    key.arena_slab = cp.slab_idx;
    key.arena_off = cp.offset;

    cudaGraphExec_t hit_exec = nullptr;
    bool warmed_for_capture = false;
    {
      std::lock_guard<std::mutex> lk(jet_graph_mutex());
      auto& cache = jet_graph_registry()[this];
      for (int i = 0; i < JetGraphOwnerCache::kMaxSlots; ++i) {
        if (cache.slots[i].exec != nullptr && cache.slots[i].key == key &&
            tot_before >= cache.slots[i].arena_tot) {
          cache.slots[i].last_use = ++cache.tick;
          hit_exec = cache.slots[i].exec;
          this->last_chunks_[this->Jet] = cache.slots[i].actual_chunk;
          break;
        }
      }
      if (hit_exec == nullptr && cache.has_last_eager && cache.last_eager_key == key &&
          tot_before >= cache.last_eager_arena_tot) {
        warmed_for_capture = true;
      }
    }
    if (hit_exec != nullptr) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(hit_exec, ctx.stream()));
      if (record) tape_.batch = B;
      return;
    }

    if (warmed_for_capture) {
      // Arena slabs + cuBLAS workspaces + kernel attributes are already initialized from the
      // prior eager call with identical `key`, so capture executes with zero `cudaMalloc`.
      cudaGraph_t graph = nullptr;
      const cudaError_t beg_err =
          cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal);
      if (beg_err == cudaSuccess) {
        bool threw = false;
        try {
          run_all_chunks();
        } catch (...) {
          threw = true;
        }
        const cudaError_t end_err = cudaStreamEndCapture(ctx.stream(), &graph);
        const std::size_t tot_after = ctx.arena().total_capacity_bytes();
        if (!threw && end_err == cudaSuccess && graph != nullptr && tot_after == tot_before) {
          cudaGraphExec_t exec = nullptr;
          const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
          (void)cudaGraphDestroy(graph);
          if (inst_err == cudaSuccess && exec != nullptr) {
            {
              std::lock_guard<std::mutex> lk(jet_graph_mutex());
              auto& cache = jet_graph_registry()[this];
              int victim = 0;
              for (int i = 0; i < JetGraphOwnerCache::kMaxSlots; ++i) {
                if (cache.slots[i].exec == nullptr) {
                  victim = i;
                  break;
                }
                if (cache.slots[i].last_use < cache.slots[victim].last_use) victim = i;
              }
              if (cache.slots[victim].exec != nullptr) {
                (void)cudaGraphExecDestroy(cache.slots[victim].exec);
              }
              cache.slots[victim].key = key;
              cache.slots[victim].arena_tot = tot_after;
              cache.slots[victim].actual_chunk =
                  std::min({B, chunk, this->capture_chunks_[this->Jet][jet_mode]});
              this->last_chunks_[this->Jet] = cache.slots[victim].actual_chunk;
              cache.slots[victim].exec = exec;
              cache.slots[victim].last_use = ++cache.tick;
            }
            FERMINET_CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream()));
            if (record) tape_.batch = B;
            return;
          }
        } else {
          if (graph != nullptr) (void)cudaGraphDestroy(graph);
          (void)cudaGetLastError();
        }
      } else {
        (void)cudaGetLastError();
      }
    }

    run_all_chunks();
    {
      std::lock_guard<std::mutex> lk(jet_graph_mutex());
      auto& cache = jet_graph_registry()[this];
      cache.has_last_eager = true;
      cache.last_eager_key = key;
      cache.last_eager_arena_tot = ctx.arena().total_capacity_bytes();
    }
    if (record) tape_.batch = B;
    return;
  }

  run_all_chunks();
  if (record) tape_.batch = B;
}

// =============================================================================
// 4. Single-Pass Reverse-Mode VJP + Zero-`spring_buf` KFAC + SPRING (`eval_param_grad_batch_view`)
// =============================================================================

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_chunk(CudaContext& ctx,
                                              std::size_t B_c,
                                              std::size_t B_total,
                                              const T* d_R_c,
                                              const T* d_weights_c,
                                              T* d_grad_params_acc,
                                              bool first_chunk,
                                              DeviceMatrixView<T> d_spring_O_c,
                                              DeviceKfacStats<T>* kfac_stats,
                                              T* d_sign_c,
                                              T* d_log_abs_c,
                                              bool reuse,
                                              std::size_t offset,
                                              const T* d_state_coeffs_c,
                                              std::size_t state_coeff_stride) const {
  (void)first_chunk;
  struct ScopedFp64DmmaVjp {
    CudaContext& ctx_;
    MatmulPrecision prev_;
    bool changed_ = false;
    explicit ScopedFp64DmmaVjp(CudaContext& c) : ctx_(c), prev_(c.matmul_precision()) {
      if constexpr (std::is_same_v<T, double>) {
        if (prev_ == MatmulPrecision::kPedanticFp32 && c.props().major >= 8) {
          c.set_matmul_precision(MatmulPrecision::kDefaultFp32);
          changed_ = true;
        }
      }
    }
    ~ScopedFp64DmmaVjp() {
      if (changed_) ctx_.set_matmul_precision(prev_);
    }
  };
  ScopedFp64DmmaVjp fp64_dmma_vjp_guard(ctx);
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const bool use_pg_attn_fwd_fast =
      ((cfg_.qk_dim == 32 && cfg_.heads_dim == 32) ||
       (cfg_.qk_dim == 48 && cfg_.heads_dim == 48) ||
       (cfg_.qk_dim == 64 && cfg_.heads_dim == 64)) &&
      nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  auto view = [&](DeviceBuffer<T>& buf, std::size_t rows, std::size_t cols) {
    return DeviceMatrixView<T>(buf.data() + offset * rows * cols, B_c * rows, cols);
  };

  const bool has_caller_spring = !d_spring_O_c.empty();
  DeviceMatrixView<T> spring_buf = d_spring_O_c;
  if (has_caller_spring) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(spring_buf.data(), 0, spring_buf.size() * sizeof(T), ctx.stream()));
  }

  const bool unit_seed_kfac_only = (!has_caller_spring && kfac_stats != nullptr);
  const bool use_unit_seed_then_contract = (has_caller_spring && d_weights_c != nullptr);
  const T* slater_weights =
      (has_caller_spring || unit_seed_kfac_only) ? nullptr : d_weights_c;
  const T* linear_walker_weights = unit_seed_kfac_only ? d_weights_c : nullptr;
  T* eff_grad_acc = use_unit_seed_then_contract ? nullptr : d_grad_params_acc;
  const bool multi_state_vjp = (d_state_coeffs_c != nullptr);
  T* d_ms_u_sum = nullptr;
  T* d_ms_uw_sum = nullptr;
  if (multi_state_vjp) {
    d_ms_u_sum = ctx.arena().alloc<T>(B_c);
    d_ms_uw_sum = ctx.arena().alloc<T>(B_c);
    reduce_state_coeffs_sum_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, lay_.num_states, d_state_coeffs_c, state_coeff_stride, d_weights_c,
            d_ms_u_sum, d_ms_uw_sum);
  }
  const T* jastrow_seed =
      multi_state_vjp ? ((has_caller_spring || unit_seed_kfac_only) ? d_ms_u_sum : d_ms_uw_sum)
                      : slater_weights;

  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    build_raw_ae_only_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  DeviceMatrixView<T> feat =
      reuse ? view(tape_.features, ne, d_in)
            : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
  if (!reuse) {
    build_1e_feat_with_spin_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_ae, d_r_ae, d_spins_.data(),
            feat.data());
  }

  DeviceMatrixView<T> pair_f_u =
      (n_upairs > 0) ? make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, kPairFeatDim)
                     : DeviceMatrixView<T>{};
  if (n_upairs > 0) {
    const std::size_t def_smem = ctx.props().shared_mem_per_block;
    const std::size_t rbf_smem = (4 * ne) * sizeof(T);
    if (rbf_smem <= def_smem && B_c <= 65535) {
      const std::size_t rbf_pb = std::min<std::size_t>(
          std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
          std::max<std::size_t>(1, (ne + 15) / 16));
      const dim3 rbf_grid(static_cast<unsigned int>(rbf_pb), static_cast<unsigned int>(B_c));
      if (cfg_.use_core_rbf()) {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, false, true>
            <<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), d_R_c,
                d_spins_.data(), pair_f_u.data(), nullptr);
      } else {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, false, false>
            <<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), d_R_c,
                d_spins_.data(), pair_f_u.data(), nullptr);
      }
    } else {
      nf_jastrow_fast::launch_build_upair_rbf_primal_fast<T>(
          ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(), pair_f_u.data(), nullptr,
          cfg_.use_core_rbf());
    }
  }

  DeviceMatrixView<T> g0 =
      reuse ? view(tape_.g0, ne, d_g) : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  if (!reuse) {
    blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }

  // Saved forward activations (reused zero-copy from `tape_` when `reuse == true`, else computed
  // in an inner arena scope so temporary `b_u_all` & `tmp_a` pop right after the forward pass).
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_x(cfg_.num_layers), mlp_y(cfg_.num_layers);
  std::vector<DeviceMatrixView<T>> g_prenorm(cfg_.num_layers), g_post(cfg_.num_layers);
  DeviceMatrixView<T> q0, k0, v0, a0_attn_out, a0_prenorm, a_cur;
  T* p0_probs = nullptr;
  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense),
      dv_mat(n_dense);
  std::vector<T*> dp_probs(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> da_attn_out(n_dense), da_after_attn(n_dense), dm_tanh(n_dense),
      da_prenorm(n_dense);

  DeviceMatrixView<T> g_cur = g0;
  if (reuse) {
    checkpoint_stats_.reused_walkers += B_c;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      auto& saved = tape_.layers[t];
      const std::size_t n_mlp = lay_.mlp[t].size();
      mlp_x[t].resize(n_mlp);
      mlp_y[t].resize(n_mlp);
      g_post[t] = view(saved.post, ne, d_g);
      g_prenorm[t] = cfg_.use_layer_norm ? view(saved.pre, ne, d_g) : g_post[t];
      DeviceMatrixView<T> z = g_cur;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        mlp_x[t][p] = z;
        mlp_y[t][p] = view(saved.mlp[p], ne, lay_.mlp[t][p].out_dim);
        z = mlp_y[t][p];
      }
      g_cur = g_post[t];
    }
    if (cfg_.num_layers > 0) {
      auto& l0 = tape_.attention[0];
      q0 = view(l0.q, ne, d_qk);
      k0 = view(l0.k, ne, d_qk);
      v0 = view(l0.v, ne, d_a);
      p0_probs = l0.probabilities.data() + offset * H * npairs;
      if (lay_.attn_l0.has_out_proj) a0_attn_out = view(l0.attn_out, ne, d_a);
      a0_prenorm = cfg_.use_layer_norm ? view(l0.attended, ne, d_a) : view(l0.post, ne, d_a);
      a_cur = view(tape_.attention.back().post, ne, d_a);
      for (std::size_t d = 0; d < n_dense; ++d) {
        auto& saved = tape_.attention[d + 1];
        da_in[d] = view(tape_.attention[d].post, ne, d_a);
        dq_mat[d] = view(saved.q, ne, d_qk);
        dk_mat[d] = view(saved.k, ne, d_qk);
        dv_mat[d] = view(saved.v, ne, d_a);
        dp_probs[d] = saved.probabilities.data() + offset * H * npairs;
        if (lay_.dense_attn[d].has_out_proj) da_attn_out[d] = view(saved.attn_out, ne, d_a);
        da_after_attn[d] = view(saved.attended, ne, d_a);
        dm_tanh[d] = view(saved.tanh, ne, d_a);
        da_prenorm[d] = cfg_.use_layer_norm ? view(saved.pre, ne, d_a) : view(saved.post, ne, d_a);
      }
    } else {
      a_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    }
  } else {
    checkpoint_stats_.replayed_backbones += B_c;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      const std::size_t n_mlp = lay_.mlp[t].size();
      mlp_x[t].resize(n_mlp);
      mlp_y[t].resize(n_mlp);
      g_prenorm[t] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
      g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g)
                                      : g_prenorm[t];
      for (std::size_t p = 0; p < n_mlp; ++p) {
        mlp_y[t][p] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, lay_.mlp[t][p].out_dim);
      }
    }

    q0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    k0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    v0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    p0_probs = (cfg_.num_layers > 0) ? ctx.arena().alloc<T>(B_c * H * npairs) : nullptr;
    if (cfg_.num_layers > 0 && lay_.attn_l0.has_out_proj) {
      a0_attn_out = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    }
    a0_prenorm = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    a_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);

    for (std::size_t d = 0; d < n_dense; ++d) {
      da_in[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      dq_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dk_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
      dv_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      dp_probs[d] = ctx.arena().alloc<T>(B_c * H * npairs);
      if (lay_.dense_attn[d].has_out_proj) {
        da_attn_out[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      }
      da_after_attn[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      dm_tanh[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
      da_prenorm[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    }

    const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
    const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
    const std::size_t smem_attn_p = 4 * ne * sizeof(T);

    DeviceArenaScope fwd_tmp_scope(ctx.arena());
    std::size_t h_tot = 0;
    const T* b_u_all_ptr = nullptr;
    if (n_upairs > 0 && cfg_.num_layers > 0) {
      const T* pair_w_cat = build_packed_pair_weights<T>(ctx, ctx.arena(), lay_, H, P, h_tot);
      DeviceMatrixView<T> b_u_all = make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, h_tot);
      blas::gemm<T>(ctx, pair_f_u, ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, h_tot),
                    b_u_all);
      b_u_all_ptr = b_u_all.data();
    } else if (cfg_.num_layers > 0) {
      h_tot = H * (1 + n_dense);
    }
    DeviceMatrixView<T> tmp_a =
        (n_dense > 0) ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a)
                      : DeviceMatrixView<T>{};

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      const std::size_t n_mlp = lay_.mlp[t].size();
      DeviceMatrixView<T> z = g_cur;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        mlp_x[t][p] = z;
        const auto& mr = lay_.mlp[t][p];
        DeviceMatrixView<T> zn = mlp_y[t][p];
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
        if (p + 1 < n_mlp) {
          tanh_bias_nf_kernel<T>
              <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
          z = zn;
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              g_cur.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, zn.data(),
              g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
      g_cur = g_post[t];

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
        T* l0_dst = a0.has_out_proj ? a0_attn_out.data() : a0_prenorm.data();
        if (use_pg_attn_fwd_fast) {
          nf_valgrad_fast::launch_attn_fwd_smem<T>(
              ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q0.data(), k0.data(), v0.data(), d_qk,
              d_qk, d_a, b_u_all_ptr, h_tot, 0, l0_dst, false, p0_probs,
              /*bias_head_major=*/false);
        } else {
          biased_attention_primal_strided_kernel<T, true>
              <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                  B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q0.data(), k0.data(), v0.data(),
                  b_u_all_ptr, h_tot, 0, l0_dst, false, p0_probs);
        }
        if (a0.has_out_proj) {
          blas::gemm<T>(ctx, a0_attn_out, ConstDeviceMatrixView<T>(P + a0.o_w.off_w, d_a, d_a),
                        a0_prenorm);
        }
        if (cfg_.use_l0_residual) {
          if (a0.has_res_proj) {
            blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.res_w.off_w, d_g, d_a),
                          a0_prenorm, T(1), T(1));
          } else {
            blas::axpy<T>(ctx, a0_prenorm.size(), T(1), g_cur.data(), a0_prenorm.data());
          }
        }
        if (cfg_.use_layer_norm) {
          rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                              a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        const auto& da = lay_.dense_attn[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                      dq_mat[d_idx], inv_sqrt_qk, T(0));
        if (!da.is_dense_v) {
          blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                        dq_mat[d_idx], inv_sqrt_qk, T(1));
        }
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                      dk_mat[d_idx]);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                      dv_mat[d_idx]);
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a),
                        dv_mat[d_idx], T(1), T(1));
        }

        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        if (da.has_out_proj) {
          if (use_pg_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(
                ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                dk_mat[d_idx].data(), dv_mat[d_idx].data(), d_qk, d_qk, d_a, b_u_all_ptr, h_tot,
                (1 + d_idx) * H, da_attn_out[d_idx].data(), false, dp_probs[d_idx],
                /*bias_head_major=*/false);
          } else {
            biased_attention_primal_strided_kernel<T, true>
                <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                    B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                    dk_mat[d_idx].data(), dv_mat[d_idx].data(), b_u_all_ptr, h_tot,
                    (1 + d_idx) * H, da_attn_out[d_idx].data(), false, dp_probs[d_idx]);
          }
          blas::gemm<T>(ctx, da_attn_out[d_idx],
                        ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a),
                        da_after_attn[d_idx], T(1), T(1));
        } else {
          if (use_pg_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(
                ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                dk_mat[d_idx].data(), dv_mat[d_idx].data(), d_qk, d_qk, d_a, b_u_all_ptr, h_tot,
                (1 + d_idx) * H, da_after_attn[d_idx].data(), true, dp_probs[d_idx],
                /*bias_head_major=*/false);
          } else {
            biased_attention_primal_strided_kernel<T, true>
                <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                    B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                    dk_mat[d_idx].data(), dv_mat[d_idx].data(), b_u_all_ptr, h_tot,
                    (1 + d_idx) * H, da_after_attn[d_idx].data(), true, dp_probs[d_idx]);
          }
        }

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                      tmp_a, T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            da_after_attn[d_idx].data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
            dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  // Allocate `dg_cur` & `da_cur` before scoped Jastrow & Determinant forward+VJP blocks!
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  T* j_simple = nullptr;
  if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
    if (!reuse && d_log_abs_c != nullptr) j_simple = ctx.arena().alloc<T>(B_c);
    const auto jp_vjp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    const T* jas_w =
        multi_state_vjp ? d_ms_uw_sum : (unit_seed_kfac_only ? d_weights_c : slater_weights);
    nf_jastrow_fast::launch_simple_jastrow_upair_primal_and_vjp_fast<T>(
        ctx, ctx.arena(), B_c, B_total, jp_vjp, P,
        d_R_c, j_simple, /*do_vjp=*/true, jas_w, eff_grad_acc, spring_buf, kfac_stats);
    if (multi_state_vjp && !spring_buf.empty()) {
      scale_simple_jastrow_spring_O_kernel<T>
          <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, jp_vjp.enabled == 2, jp_vjp.off_ee_iso, jp_vjp.off_ee_anti, jp_vjp.off_ee_par,
              d_ms_u_sum, spring_buf);
    }
  }
  if (lay_.has_en_jastrow && na > 0) {
    DeviceArenaScope en_vjp_scope(ctx.arena());
    T* d_en_b = ctx.arena().alloc<T>(B_c * 2 * na);
    eval_en_jastrow_vjp_per_walker_kernel<T>
        <<<static_cast<unsigned int>((B_c * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae, d_en_b);
    if (multi_state_vjp) {
      scale_rows_by_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * 2 * na + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, 2 * na, d_ms_u_sum, d_en_b);
    }
    detail::commit_per_walker_param_block<T>(
        ctx, B_c, B_total, d_en_b, lay_.off_en_jastrow, 2 * na,
        use_unit_seed_then_contract ? nullptr : d_weights_c, eff_grad_acc, spring_buf, kfac_stats,
        lay_.blk_en_jastrow);
  }

  T* j_mb = (!reuse && lay_.mbj.enabled && d_log_abs_c != nullptr)
                ? ctx.arena().alloc<T>(B_c)
                : nullptr;
  if (lay_.mbj.enabled) {
    DeviceArenaScope mb_vjp_scope(ctx.arena());
    const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
    DeviceMatrixView<T> h_mb = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_h);
    blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), h_mb);
    tanh_bias_nf_kernel<T>
        <<<static_cast<unsigned int>((h_mb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            h_mb.data(), P + lay_.mbj.off_b1, h_mb.data(), B_c * ne, d_h);
    if (j_mb != nullptr) {
      mb_jastrow_sum_primal_kernel<T, true>
          <<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
              B_c, ne, d_h, h_mb.data(), nullptr, P + lay_.mbj.w2.off_w, j_mb);
    }
    DeviceMatrixView<T> dz_mb = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, 1);
    fill_mb_dz_kernel<T><<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, jastrow_seed, dz_mb.data());
    DeviceMatrixView<T> dh_mb = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_h);
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ne, h_mb, ConstDeviceMatrixView<T>(P + lay_.mbj.w2.off_w, d_h, 1),
        dz_mb, dh_mb,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.mbj.w2.off_w, d_h, 1)
                     : DeviceMatrixView<T>{},
        nullptr, true, false, kfac_stats, lay_.mbj.w2.blk_idx, false, spring_buf,
        lay_.mbj.w2.off_w, 0, linear_walker_weights);
    cuda_tanh_vjp_from_output<T>(ctx, h_mb.data(), dh_mb.data(), dh_mb.data(), dh_mb.size(), false);
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ne, a_cur, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h),
        dh_mb, da_cur,
        eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.mbj.w1.off_w, d_a, d_h)
                     : DeviceMatrixView<T>{},
        eff_grad_acc ? (eff_grad_acc + lay_.mbj.off_b1) : nullptr, true, /*accum_dx=*/true,
        kfac_stats, lay_.mbj.w1.blk_idx, true, spring_buf, lay_.mbj.w1.off_w, lay_.mbj.off_b1,
        linear_walker_weights);
  }

  T* j_neural = (!reuse && lay_.nj.enabled && d_log_abs_c != nullptr)
                    ? ctx.arena().alloc<T>(B_c)
                    : nullptr;
  if (lay_.nj.enabled) {
    DeviceArenaScope nj_vjp_scope(ctx.arena());
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);
    DeviceMatrixView<T> nj_u, nj_pctx_u, nj_h_u;
    T* j_neural_tmp = nullptr;
    T* nj_dz_u = nullptr;
    DeviceMatrixView<T> precomp_nj_u =
        (reuse && n_upairs > 0) ? view(tape_.nj_u, ne, d_u) : DeviceMatrixView<T>{};
    nf_jastrow_fast::launch_nj_upair_forward_for_vjp_fast<T>(
        ctx, ctx.arena(), B_c, ne, n_upairs, d_g, d_u, d_h,
        static_cast<T>(cfg_.pair_jastrow_scale), damping, d_R_c, pair_f_u, g_cur, P,
        lay_.nj.w_u.off_w, lay_.nj.w1.off_w, lay_.nj.off_b1, lay_.nj.w2.off_w, jastrow_seed,
        nj_u, nj_pctx_u, nj_h_u, j_neural_tmp, nj_dz_u, precomp_nj_u,
        /*need_j_out=*/(j_neural != nullptr));
    if (j_neural != nullptr && j_neural_tmp != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(j_neural, j_neural_tmp, B_c * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    nf_jastrow_fast::launch_nj_upair_vjp_kfac_fast<T>(
        ctx, ctx.arena(), B_c, B_total, ne, n_upairs, d_g, d_u, d_h, g_cur, nj_u, nj_pctx_u,
        nj_h_u, nj_dz_u, P, lay_.nj.w1.off_w, lay_.nj.off_b1, lay_.nj.w1.blk_idx,
        lay_.nj.w2.off_w, lay_.nj.w2.blk_idx, lay_.nj.w_u.off_w, lay_.nj.w_u.blk_idx, eff_grad_acc,
        dg_cur, kfac_stats, spring_buf, linear_walker_weights);
  }

  // Scoped Orbital + Low-Rank Determinant Forward & Backward (`full_A`, `ainv_k`, `o1_lin`, etc.
  // all freed right after `dg_cur`/`da_cur` receive orbital gradients!)
  {
    DeviceArenaScope det_vjp_scope(ctx.arena());
    const std::size_t n_ch = lay_.active_spin_counts.size();
    std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_lin(n_ch), olr_lin(n_ch);
    T* full_A = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
    T* plr = (reuse && rank > 0) ? (tape_.plr.data() + offset * k_tot * ne * rank)
                                 : ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
    const T* P_env_vjp =
        reuse ? P : build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
    const bool use_lr_norm = needs_nf_lr_head_norm(cfg_, lay_);
    double* d_lv_inv_r = nullptr;
    const T* v_eff_vjp = get_eff_lv_ptr<T>(ctx, ctx.arena(), cfg_, lay_, P, &d_lv_inv_r);
    std::vector<const T*> w_olr_eff(n_ch, nullptr);
    std::vector<double*> d_olr_inv_r(n_ch, nullptr);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      w_olr_eff[ch] = get_eff_olr_ptr<T>(ctx, ctx.arena(), cfg_, lay_, ch, P, &d_olr_inv_r[ch]);
    }
    {
      ScopedHighPrecisionMatmul hp_guard(ctx);
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        g_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
        gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_cur.data(), g_ch_v[ch].data());
        a_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
        gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
        if (reuse) {
          o1_lin[ch] = view(tape_.orbitals[ch], ns, m1);
          olr_lin[ch] = (rank > 0) ? view(tape_.lowrank[ch], ns, mr) : DeviceMatrixView<T>{};
          continue;
        }
        o1_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
        const auto& o1 = lay_.orbital_1e[ch];
        blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_lin[ch]);
        {
          DeviceArenaScope env_scope(ctx.arena());
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
          detail::cuda_eval_envelope_channel_primal_batch<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env_vjp, d_kpoints_.data(), d_ae, d_r_ae,
              env1);
          scatter_orb_env_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(),
                  o1.has_bias ? (P + o1.off_b) : nullptr, env1.data(), o1_lin[ch].data(), full_A);
        }

        olr_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
        blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(w_olr_eff[ch], d_a, mr),
                      olr_lin[ch]);
        {
          DeviceArenaScope env_scope(ctx.arena());
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
          detail::cuda_eval_envelope_channel_primal_batch<T>(
              ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env_vjp, d_kpoints_.data(), d_ae, d_r_ae,
              envr);
          scatter_orb_env_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(), nullptr,
                  plr);
        }
      }
    }

    if (!reuse) {
      assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((B_c * k_tot * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, ne, rank, nullptr, plr, v_eff_vjp, full_A);
    }

    const std::size_t M_mats = B_c * k_tot;
    const std::size_t s_idx_vjp =
        (this->active_state() < lay_.num_states) ? this->active_state() : 0;
    const T* det_log_w_vjp = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
    T* d_det_w_b = lay_.has_det_weights ? ctx.arena().alloc<T>(M_mats) : nullptr;
    T* dA = full_A;  // Reuse `full_A` in-place after `ainv_k` is computed!
    if (reuse) {
      const std::size_t count = M_mats * ne * ne;
      if (count > 0) {
        checkpoint_slater_adjoint<T>
            <<<static_cast<unsigned int>((count + 255) / 256), 256, 0, ctx.stream()>>>(
                ne, k_tot, count, tape_.inverse.data() + offset * k_tot * ne * ne,
                tape_.weights.data() + offset * k_tot, slater_weights, dA);
      }
      if (lay_.has_det_weights) {
        det_weights_vjp_from_tape_kernel<T>
            <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, k_tot, cfg_.determinants, s_idx_vjp, tape_.weights.data() + offset * k_tot,
                d_det_w_b);
      }
      if (d_sign_c != nullptr) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, tape_.slater_sign.data() + offset,
                                            B_c * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
      if (d_log_abs_c != nullptr) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, tape_.slater_log.data() + offset,
                                            B_c * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else {
      checkpoint_stats_.refactored_matrices += M_mats;
      DeviceArenaScope inv_scope(ctx.arena());
      double* signs_k = ctx.arena().alloc<double>(M_mats);
      double* logdets_k = ctx.arena().alloc<double>(M_mats);
      T* ainv_k = ctx.arena().alloc<T>(M_mats * ne * ne);
      launch_nf_slogdet_and_inv<T>(ctx, ctx.arena(), M_mats, ne, full_A, signs_k, logdets_k,
                                   ainv_k);

      const double s_scale =
          (s_idx_vjp < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx_vjp] : 0.0;
      if (multi_state_vjp) {
        combine_logsumexp_multistate_vjp_warp_kernel<T>
            <<<dim3(M_mats, (ne + 31) / 32, (ne + 31) / 32), 128, 0, ctx.stream()>>>(
                B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, d_state_coeffs_c,
                state_coeff_stride, slater_weights, dA, det_log_w_vjp, d_det_w_b);
      } else {
        combine_logsumexp_primal_vjp_warp_kernel<T, true>
            <<<dim3(M_mats, (ne + 31) / 32, (ne + 31) / 32), 128, 0, ctx.stream()>>>(
                B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, j_simple, j_neural,
                s_scale, slater_weights, d_sign_c, d_log_abs_c, dA, s_idx_vjp, det_log_w_vjp,
                d_det_w_b);
        if (j_mb != nullptr) {
          blas::axpy<T>(ctx, B_c, T(1), j_mb, d_log_abs_c);
        }
        if (lay_.has_en_jastrow && d_log_abs_c != nullptr && na > 0) {
          eval_en_jastrow_primal_accum_kernel<T>
              <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                  B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae, d_log_abs_c);
        }
      }
    }
    if (lay_.has_det_weights) {
      detail::commit_per_walker_param_block<T>(
          ctx, B_c, B_total, d_det_w_b, lay_.off_det_log_weights, k_tot,
          use_unit_seed_then_contract ? nullptr : d_weights_c, eff_grad_acc, spring_buf,
          kfac_stats, lay_.blk_det_log_weights);
    }

    T* dP = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
    if (rank > 0) {
      if (!nf_valgrad_fast::launch_lowrank_dP_smem<T>(
              ctx, M_mats, k_tot, ne, rank, dA, nullptr, v_eff_vjp, dP)) {
        lowrank_dP_kernel<T>
            <<<static_cast<unsigned int>((B_c * k_tot * ne * rank + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, k_tot, ne, rank, dA, v_eff_vjp, dP);
      }
    }

    {
      DeviceArenaScope dv_scope(ctx.arena());
      const std::size_t sz_v = k_tot * rank * ne;
      T* dV_b = ctx.arena().alloc<T>(B_c * sz_v);
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr, rank,
          static_cast<long long>(ne * rank), dA, ne, static_cast<long long>(ne * ne), T(0), dV_b,
          ne, static_cast<long long>(rank * ne), M_mats);
      if (use_lr_norm) {
        apply_lv_det_rms_norm_vjp_per_walker_kernel<T>
            <<<static_cast<unsigned int>((M_mats + 3) / 4), 128, 0, ctx.stream()>>>(
                B_c, k_tot, rank, ne, P + lay_.off_lowrank_v, d_lv_inv_r, dV_b);
      }
      detail::commit_per_walker_param_block<T>(
          ctx, B_c, B_total, dV_b, lay_.off_lowrank_v, sz_v, linear_walker_weights, eff_grad_acc,
          spring_buf, lay_.lowrank_v_kronecker ? nullptr : kfac_stats, lay_.blk_lowrank_v);
    }
    if (lay_.lowrank_v_kronecker && kfac_stats != nullptr && rank > 0 && B_total > 0 && ne > 0 &&
        k_tot > 0) {
      bool any_lr_kron = false;
      for (std::size_t k = 0; k < k_tot; ++k) {
        const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
        if (blk_k < kfac_stats->num_blocks() && (*kfac_stats)[blk_k].has_kronecker()) {
          any_lr_kron = true;
          break;
        }
      }
      if (any_lr_kron) {
        const T inv_bn = static_cast<T>(1.0 / static_cast<double>(B_total * ne));
        const T two_inv_bn = static_cast<T>(2.0 / static_cast<double>(B_total * ne));
        {
          DeviceArenaScope a_scope(ctx.arena());
          const std::size_t p_tot = B_c * k_tot * ne * rank;
          T* p_k_all = ctx.arena().alloc<T>(p_tot);
          T* a_all = ctx.arena().alloc<T>(k_tot * rank * rank);
          transpose_bkm_to_kbm_kernel<T>
              <<<static_cast<unsigned int>((p_tot + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, k_tot, ne * rank, plr, p_k_all);
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, rank, B_c * ne,
              inv_bn, p_k_all, rank, static_cast<long long>(B_c * ne * rank), p_k_all, rank,
              static_cast<long long>(B_c * ne * rank), T(0), a_all, rank,
              static_cast<long long>(rank * rank), k_tot);
          for (std::size_t k = 0; k < k_tot; ++k) {
            const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
            if (blk_k >= kfac_stats->num_blocks() || !(*kfac_stats)[blk_k].has_kronecker()) {
              continue;
            }
            blas::axpy<T>(ctx, rank * rank, T(1), a_all + k * rank * rank,
                          (*kfac_stats)[blk_k].d_A_ptr(0));
          }
        }
        {
          DeviceArenaScope g_scope(ctx.arena());
          const std::size_t da_tot = B_c * k_tot * ne * ne;
          T* da_k_all = ctx.arena().alloc<T>(da_tot);
          T* g_all = ctx.arena().alloc<T>(k_tot * ne * ne);
          transpose_bkm_to_kbm_kernel<T>
              <<<static_cast<unsigned int>((da_tot + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, k_tot, ne * ne, dA, da_k_all);
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, ne, B_c * ne,
              two_inv_bn, da_k_all, ne, static_cast<long long>(B_c * ne * ne), da_k_all, ne,
              static_cast<long long>(B_c * ne * ne), T(0), g_all, ne,
              static_cast<long long>(ne * ne), k_tot);
          for (std::size_t k = 0; k < k_tot; ++k) {
            const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
            if (blk_k >= kfac_stats->num_blocks() || !(*kfac_stats)[blk_k].has_kronecker()) {
              continue;
            }
            blas::axpy<T>(ctx, ne * ne, T(1), g_all + k * ne * ne,
                          (*kfac_stats)[blk_k].d_G_ptr(0));
          }
        }
      }
    }

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      DeviceArenaScope ch_bwd_scope(ctx.arena());
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      gather_dorb_channel_kernel<T>
          <<<static_cast<unsigned int>((dY1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, ne, dA, dY1.data());
      DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      eval_nf_envelope_channel_vjp<T>(
          ctx, B_c, B_total, ne, s0, cfg_, lay_.env_1e_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
          o1_lin[ch], dY1, dX1, eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
      DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
      const auto& o1 = lay_.orbital_1e[ch];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ns, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), dX1,
          dg_ch,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + o1.off_w, d_g, m1)
                       : DeviceMatrixView<T>{},
          (eff_grad_acc && o1.has_bias) ? (eff_grad_acc + o1.off_b) : nullptr, true, false,
          kfac_stats, o1.blk_idx, o1.has_bias, spring_buf, o1.off_w, o1.off_b,
          linear_walker_weights);
      scatter_add_spin_dx_kernel<T>
          <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

      DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      gather_dorb_channel_kernel<T>
          <<<static_cast<unsigned int>((dYr.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
      DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      eval_nf_envelope_channel_vjp<T>(
          ctx, B_c, B_total, ne, s0, cfg_, lay_.env_lr_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
          olr_lin[ch], dYr, dXr, eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
      DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
      const auto& olr = lay_.orbital_lr[ch];
      if (use_lr_norm) {
        DeviceArenaScope olr_bwd_scope(ctx.arena());
        DeviceMatrixView<T> dW_eff =
            eff_grad_acc ? make_device_arena_matrix<T>(ctx.arena(), d_a, mr)
                         : DeviceMatrixView<T>{};
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ns, a_ch_v[ch], ConstDeviceMatrixView<T>(w_olr_eff[ch], d_a, mr),
            dXr, da_ch, dW_eff, nullptr, /*accumulate_params=*/false, /*accumulate_dx=*/false,
            kfac_stats, olr.blk_idx, false, spring_buf, olr.off_w, 0, linear_walker_weights);
        if (eff_grad_acc != nullptr) {
          apply_olr_det_rms_norm_vjp_accum_kernel<T>
              <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
                  d_a, k_tot, rank, P + olr.off_w, d_olr_inv_r[ch], dW_eff.data(),
                  eff_grad_acc + olr.off_w);
        }
        if (!spring_buf.empty()) {
          apply_olr_det_rms_norm_vjp_per_walker_kernel<T>
              <<<static_cast<unsigned int>((B_c * k_tot + 3) / 4), 128, 0, ctx.stream()>>>(
                  B_c, d_a, k_tot, rank, P + olr.off_w, d_olr_inv_r[ch],
                  spring_buf.data() + olr.off_w, spring_buf.ld());
        }
      } else {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ns, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr),
            dXr, da_ch,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + olr.off_w, d_a, mr)
                         : DeviceMatrixView<T>{},
            nullptr, true, false, kfac_stats, olr.blk_idx, false, spring_buf, olr.off_w, 0,
            linear_walker_weights);
      }
      scatter_add_spin_dx_kernel<T>
          <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
    }
  }

  DeviceMatrixView<T> dg0_acc = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0_acc.data(), 0, dg0_acc.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  const bool use_fast_attn_bwd =
      nf_valgrad_fast::can_use_attn_bwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool use_wide_attn_bwd =
      !use_fast_attn_bwd &&
      nf_attn_fast::can_use_attn_bwd_wide_c64<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool need_dB_ordered =
      (!use_fast_attn_bwd && !use_wide_attn_bwd) || (kfac_stats != nullptr);
  DeviceMatrixView<T> dB =
      need_dB_ordered ? make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, H)
                      : DeviceMatrixView<T>{};
  DeviceMatrixView<T> dB_sym_u =
      ((use_fast_attn_bwd || use_wide_attn_bwd) && n_upairs > 0)
          ? make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, H)
          : DeviceMatrixView<T>{};
  DeviceMatrixView<T> d_tmp_a = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> d_tmp_g = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  auto run_attn_bwd = [&](ConstDeviceMatrixView<T> Q_m, ConstDeviceMatrixView<T> K_m,
                          ConstDeviceMatrixView<T> V_m, const T* probs_m,
                          ConstDeviceMatrixView<T> dO_m) {
    if (use_fast_attn_bwd) {
      nf_valgrad_fast::launch_attn_bwd_smem<T>(
          ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, Q_m.data(), K_m.data(), V_m.data(), d_qk,
          d_qk, d_a, probs_m, dO_m.data(), inv_sqrt_qk, dQ.data(), dK.data(), dV.data(), d_qk, d_qk,
          d_a, (n_upairs > 0) ? dB_sym_u.data() : nullptr, H, 0, /*bias_head_major=*/false,
          need_dB_ordered ? dB.data() : nullptr);
    } else if (use_wide_attn_bwd) {
      nf_attn_fast::launch_attn_bwd_wide_c64<T>(
          ctx, B_c, ne, H, cfg_.qk_dim, Q_m.data(), K_m.data(), V_m.data(), probs_m, dO_m.data(),
          inv_sqrt_qk, dQ.data(), dK.data(), dV.data(), (n_upairs > 0) ? dB_sym_u.data() : nullptr,
          need_dB_ordered ? dB.data() : nullptr);
    } else {
      launch_biased_attention_vjp<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, Q_m.data(),
                                     K_m.data(), V_m.data(), probs_m, dO_m.data(), inv_sqrt_qk,
                                     dB.data(), dQ.data(), dK.data(), dV.data());
    }
  };

  // Precompute exact shared KFAC input Gram from unordered `pair_f_u` ONCE across all attention layers (`2x` faster!):
  const T kfac_scale_chunk =
      (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total)) : T(1);
  DeviceMatrixView<T> pair_f_gram{};
  if (kfac_stats != nullptr && B_total > 0 && npairs > 0) {
    pair_f_gram = make_device_arena_matrix<T>(ctx.arena(), kPairFeatDim, kPairFeatDim);
    nf_jastrow_fast::launch_pair_rbf_upair_kfac_gram_fast<T>(ctx, B_c, B_total, ne, n_upairs,
                                                             pair_f_u, pair_f_gram);
  }
  auto linear_vjp_precomp_A = [&](std::size_t num_tokens, ConstDeviceMatrixView<T> X,
                                  ConstDeviceMatrixView<T> W, ConstDeviceMatrixView<T> dY,
                                  DeviceMatrixView<T> dX, DeviceMatrixView<T> dW, bool accum_dx,
                                  std::size_t blk_idx, std::size_t off_w,
                                  ConstDeviceMatrixView<T> shared_A) {
    if (kfac_stats != nullptr && !shared_A.empty() && blk_idx < kfac_stats->num_blocks() &&
        (*kfac_stats)[blk_idx].has_kronecker()) {
      auto& kp = (*kfac_stats)[blk_idx].kron[0];
      blas::axpy<T>(ctx, shared_A.size(), T(1), shared_A.data(), kp.A_view().data());
      cuda_linear_vjp_batched<T>(ctx, X, B_c, num_tokens, W, dY, dX, dW, nullptr, true, accum_dx,
                                 {}, kp.G_view(), false, spring_buf, off_w, false, 0,
                                 kfac_scale_chunk, linear_walker_weights);
    } else {
      detail::linear_vjp_chunked<T>(ctx, B_c, B_total, num_tokens, X, W, dY, dX, dW, nullptr, true,
                                    accum_dx, kfac_stats, blk_idx, false, spring_buf, off_w, 0,
                                    linear_walker_weights);
    }
  };

  std::size_t rev_d = n_dense;
  for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
      DeviceArenaScope attn_bwd_scope(ctx.arena());
      const std::size_t d = --rev_d;
      DeviceMatrixView<T> g_post_gram{};
      if (kfac_stats != nullptr && B_total > 0 && ne > 0) {
        g_post_gram = make_device_arena_matrix<T>(ctx.arena(), d_g, d_g);
        const T inv_bn = kfac_scale_chunk / static_cast<T>(B_c * ne);
        blas::gemm<T>(ctx, g_post[ti], g_post[ti], g_post_gram, inv_bn, T(0),
                      blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      }
      if (cfg_.use_layer_norm) {
        eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_a, lay_.dense_norm_a[d], P,
                                   da_prenorm[d], da_cur, d_tmp_a, linear_walker_weights,
                                   eff_grad_acc, spring_buf, kfac_stats);
        std::swap(da_cur, d_tmp_a);
      }
      cuda_tanh_vjp_from_output<T>(ctx, dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(),
                                   d_tmp_a.size(), false);
      const auto& dm = lay_.dense_mlp[d];
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, g_post[ti],
          ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), d_tmp_a, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_ga.off_w, d_g, d_a)
                       : DeviceMatrixView<T>{},
          eff_grad_acc ? (eff_grad_acc + dm.off_b_a) : nullptr, true, true, kfac_stats,
          dm.w_ga.blk_idx, true, spring_buf, dm.w_ga.off_w, dm.off_b_a, linear_walker_weights);
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, da_after_attn[d],
          ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), d_tmp_a, da_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_aa.off_w, d_a, d_a)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, dm.w_aa.blk_idx, false, spring_buf, dm.w_aa.off_w, 0,
          linear_walker_weights);

      const auto& da = lay_.dense_attn[d];
      if (da.has_out_proj) {
        DeviceMatrixView<T> d_attn_o = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_attn_out[d],
            ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), da_cur, d_attn_o,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.o_w.off_w, d_a, d_a)
                         : DeviceMatrixView<T>{},
            nullptr, true, false, kfac_stats, da.o_w.blk_idx, false, spring_buf, da.o_w.off_w, 0,
            linear_walker_weights);
        run_attn_bwd(dq_mat[d], dk_mat[d], dv_mat[d], dp_probs[d], d_attn_o);
      } else {
        run_attn_bwd(dq_mat[d], dk_mat[d], dv_mat[d], dp_probs[d], da_cur);
      }

      linear_vjp_precomp_A(
          ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dQ, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          true, da.q_w.blk_idx, da.q_w.off_w, g_post_gram);
      if (!da.is_dense_v) {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in[d],
            ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ, da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0,
            linear_walker_weights);
      }
      linear_vjp_precomp_A(
          ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dK, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.k_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          true, da.k_w.blk_idx, da.k_w.off_w, g_post_gram);
      linear_vjp_precomp_A(
          ne, g_post[ti], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dV, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w.off_w, d_g, d_a)
                       : DeviceMatrixView<T>{},
          true, da.v_w.blk_idx, da.v_w.off_w, g_post_gram);
      if (da.is_dense_v) {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in[d],
            ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), dV, da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w_a.off_w, d_a, d_a)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.v_w_a.blk_idx, false, spring_buf, da.v_w_a.off_w, 0,
            linear_walker_weights);
      }
      nf_jastrow_fast::launch_pair_w_upair_vjp_kfac_fast<T>(
          ctx, ctx.arena(), B_c, B_total, ne, n_upairs, H, pair_f_u,
          ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, H), dB,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.pair_w.off_w, kPairFeatDim, H)
                       : DeviceMatrixView<T>{},
          kfac_stats, da.pair_w.blk_idx, pair_f_gram, spring_buf, da.pair_w.off_w,
          linear_walker_weights, dB_sym_u);
    } else if (ti == 0) {
      DeviceArenaScope attn_bwd_scope(ctx.arena());
      DeviceMatrixView<T> g_post_gram{};
      if (kfac_stats != nullptr && B_total > 0 && ne > 0) {
        g_post_gram = make_device_arena_matrix<T>(ctx.arena(), d_g, d_g);
        const T inv_bn = kfac_scale_chunk / static_cast<T>(B_c * ne);
        blas::gemm<T>(ctx, g_post[0], g_post[0], g_post_gram, inv_bn, T(0),
                      blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      }
      if (cfg_.use_layer_norm) {
        eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_a, lay_.norm_a0, P, a0_prenorm, da_cur,
                                   d_tmp_a, linear_walker_weights, eff_grad_acc, spring_buf,
                                   kfac_stats);
        std::swap(da_cur, d_tmp_a);
      }
      const auto& a0 = lay_.attn_l0;
      if (cfg_.use_l0_residual) {
        if (a0.has_res_proj) {
          linear_vjp_precomp_A(
              ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.res_w.off_w, d_g, d_a), da_cur, dg_cur,
              eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.res_w.off_w, d_g, d_a)
                           : DeviceMatrixView<T>{},
              true, a0.res_w.blk_idx, a0.res_w.off_w, g_post_gram);
        } else {
          blas::axpy<T>(ctx, dg_cur.size(), T(1), da_cur.data(), dg_cur.data());
        }
      }
      if (a0.has_out_proj) {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, a0_attn_out,
            ConstDeviceMatrixView<T>(P + a0.o_w.off_w, d_a, d_a), da_cur, d_tmp_a,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.o_w.off_w, d_a, d_a)
                         : DeviceMatrixView<T>{},
            nullptr, true, false, kfac_stats, a0.o_w.blk_idx, false, spring_buf, a0.o_w.off_w, 0,
            linear_walker_weights);
        std::swap(da_cur, d_tmp_a);
      }
      run_attn_bwd(q0, k0, v0, p0_probs, da_cur);
      linear_vjp_precomp_A(
          ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dQ, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.q_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          true, a0.q_w.blk_idx, a0.q_w.off_w, g_post_gram);
      linear_vjp_precomp_A(
          ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dK, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.k_w.off_w, d_g, d_qk)
                       : DeviceMatrixView<T>{},
          true, a0.k_w.blk_idx, a0.k_w.off_w, g_post_gram);
      linear_vjp_precomp_A(
          ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dV, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.v_w.off_w, d_g, d_a)
                       : DeviceMatrixView<T>{},
          true, a0.v_w.blk_idx, a0.v_w.off_w, g_post_gram);
      nf_jastrow_fast::launch_pair_w_upair_vjp_kfac_fast<T>(
          ctx, ctx.arena(), B_c, B_total, ne, n_upairs, H, pair_f_u,
          ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, H), dB,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.pair_w.off_w, kPairFeatDim, H)
                       : DeviceMatrixView<T>{},
          kfac_stats, a0.pair_w.blk_idx, pair_f_gram, spring_buf, a0.pair_w.off_w,
          linear_walker_weights, dB_sym_u);
    }

    if (cfg_.use_layer_norm) {
      eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_g, lay_.norm_g[ti], P, g_prenorm[ti],
                                 dg_cur, d_tmp_g, linear_walker_weights, eff_grad_acc, spring_buf,
                                 kfac_stats);
      std::swap(dg_cur, d_tmp_g);
    }

    if (ti > 0) {
      DeviceArenaScope gs_scope(ctx.arena());
      const auto& gsr = lay_.g0_scale[ti - 1];
      T* dgs_tok = ctx.arena().alloc<T>(B_c * ne * d_g);
      g0_scale_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, g0.data(), P + gsr.off, dg_cur.data(), dg0_acc.data(), dgs_tok);
      T* dgs_b = ctx.arena().alloc<T>(B_c * d_g);
      reduce_scale_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_g, dgs_tok, dgs_b);
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dgs_b, gsr.off, d_g,
                                               linear_walker_weights, eff_grad_acc, spring_buf,
                                               kfac_stats, gsr.blk_idx);
    }

    {
      DeviceArenaScope mlp_bwd_scope(ctx.arena());
      DeviceMatrixView<T> dz = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dz.data(), dg_cur.data(), dg_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      for (std::size_t pi = lay_.mlp[ti].size(); pi-- > 0;) {
        const auto& mr = lay_.mlp[ti][pi];
        cuda_tanh_vjp_from_output<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.data(), dz.size(),
                                     false);
        DeviceMatrixView<T> dz_prev =
            (pi == 0) ? dg_cur : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.in_dim);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, mlp_x[ti][pi],
            ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dz_prev,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + mr.off_w, mr.in_dim, mr.out_dim)
                         : DeviceMatrixView<T>{},
            eff_grad_acc ? (eff_grad_acc + mr.off_b) : nullptr, true, (pi == 0), kfac_stats,
            mr.blk_idx, true, spring_buf, mr.off_w, mr.off_b, linear_walker_weights);
        dz = dz_prev;
      }
    }
  }

  blas::axpy<T>(ctx, dg_cur.size(), T(1), dg0_acc.data(), dg_cur.data());
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g),
      dg_cur, {},
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.embed.off_w, d_in, d_g)
                   : DeviceMatrixView<T>{},
      nullptr, true, false, kfac_stats, lay_.embed.blk_idx, false, spring_buf,
      lay_.embed.off_w, 0, linear_walker_weights);

  if (kfac_stats != nullptr && !spring_buf.empty()) {
    detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, spring_buf, *kfac_stats);
  }
  if (use_unit_seed_then_contract && d_grad_params_acc != nullptr) {
    blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1), spring_buf.data(),
                  spring_buf.ld(), d_weights_c, T(1), d_grad_params_acc);
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                   std::size_t B,
                                                   const T* d_R,
                                                   const T* d_walker_weights,
                                                   T* d_grad_params_out,
                                                   DeviceMatrixView<T> d_spring_O_out,
                                                   DeviceKfacStats<T>* kfac_stats,
                                                   T* d_sign_out,
                                                   T* d_log_abs_out) const {
  eval_param_grad_batch_view_impl(ctx, B, d_R, nullptr, d_walker_weights, d_grad_params_out,
                                  d_spring_O_out, kfac_stats, d_sign_out, d_log_abs_out);
}

template <typename T>
void GpuNodusFormer<T>::eval_states_param_grad_batch_view(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R,
                                                          const T* d_state_coeffs_s_x_b,
                                                          const T* d_walker_weights,
                                                          T* d_grad_params_out,
                                                          DeviceMatrixView<T> d_spring_O_out,
                                                          DeviceKfacStats<T>* kfac_stats) const {
  eval_param_grad_batch_view_impl(ctx, B, d_R, d_state_coeffs_s_x_b, d_walker_weights,
                                  d_grad_params_out, d_spring_O_out, kfac_stats, nullptr, nullptr);
}

template <typename T>
void GpuNodusFormer<T>::eval_param_grad_batch_view_impl(CudaContext& ctx,
                                                        std::size_t B,
                                                        const T* d_R,
                                                        const T* d_state_coeffs_s_x_b,
                                                        const T* d_walker_weights,
                                                        T* d_grad_params_out,
                                                        DeviceMatrixView<T> d_spring_O_out,
                                                        DeviceKfacStats<T>* kfac_stats,
                                                        T* d_sign_out,
                                                        T* d_log_abs_out) const {
  const bool multi_state = (d_state_coeffs_s_x_b != nullptr);
  const bool reuse = (!multi_state && B > 0) ? matches_tape(ctx, B, d_R) : false;
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (kfac_stats != nullptr) {
    kfac_stats->init(blocks_);
    kfac_stats->zero_async(ctx);
  }
  if (B == 0) return;

  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t chunk = this->vjp_chunk_size_;
  this->walker_chunks(ctx, B, chunk, this->Vjp,
                      this->vjp_mode(kfac_stats, d_spring_O_out, d_grad_params_out, reuse),
                      [&](std::size_t b0, std::size_t B_c) {
    const T* w_c = d_walker_weights ? (d_walker_weights + b0) : nullptr;
    T* s_c = d_sign_out ? (d_sign_out + b0) : nullptr;
    T* l_c = d_log_abs_out ? (d_log_abs_out + b0) : nullptr;
    DeviceMatrixView<T> sp_c =
        d_spring_O_out.empty()
            ? DeviceMatrixView<T>{}
            : DeviceMatrixView<T>(d_spring_O_out.data() + b0 * d_spring_O_out.ld(), B_c,
                                  d_spring_O_out.cols(), d_spring_O_out.ld());
    eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D, w_c, d_grad_params_out, b0 == 0, sp_c,
                          kfac_stats, s_c, l_c, reuse, b0,
                          multi_state ? (d_state_coeffs_s_x_b + b0) : nullptr,
                          multi_state ? B : 0);
  });

  if (kfac_stats != nullptr && needs_nf_lr_head_norm(cfg_, lay_)) {
    DeviceArenaScope kfac_lr_scope(ctx.arena());
    const std::size_t k_tot = lay_.k_tot;
    const std::size_t rank = cfg_.lowrank_rank;
    const std::size_t d_a = lay_.many_body_dim;
    const std::size_t ne = sys_.num_electrons();
    const std::size_t mr = k_tot * rank;
    const T* P = d_params_.data();
    double* d_inv_r = ctx.arena().alloc<double>(k_tot);
    for (std::size_t ch = 0; ch < lay_.orbital_lr.size(); ++ch) {
      const auto& olr = lay_.orbital_lr[ch];
      if (olr.blk_idx >= kfac_stats->num_blocks() || !(*kfac_stats)[olr.blk_idx].has_kronecker()) {
        continue;
      }
      transform_olr_det_rms_norm_kernel<T>
          <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
              d_a, k_tot, rank, P + olr.off_w, nullptr, d_inv_r);
      auto g_view = (*kfac_stats)[olr.blk_idx].kron[0].G_view();
      scale_olr_kfac_g_kernel<T>
          <<<static_cast<unsigned int>((mr * mr + 255) / 256), 256, 0, ctx.stream()>>>(
              d_a, k_tot, rank, d_inv_r, g_view.data(), g_view.ld());
    }
    if (lay_.lowrank_v_kronecker) {
      bool any_lv_kron = false;
      for (std::size_t k = 0; k < k_tot; ++k) {
        const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
        if (blk_k < kfac_stats->num_blocks() && (*kfac_stats)[blk_k].has_kronecker()) {
          any_lv_kron = true;
          break;
        }
      }
      if (any_lv_kron) {
        transform_lv_det_rms_norm_kernel<T>
            <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
                k_tot, rank, ne, P + lay_.off_lowrank_v, nullptr, d_inv_r);
        for (std::size_t k = 0; k < k_tot; ++k) {
          const std::size_t blk_k = lay_.blk_lowrank_v_kron[k];
          if (blk_k >= kfac_stats->num_blocks() || !(*kfac_stats)[blk_k].has_kronecker()) {
            continue;
          }
          auto g_view = (*kfac_stats)[blk_k].kron[0].G_view();
          scale_lv_kron_kfac_g_kernel<T>
              <<<static_cast<unsigned int>((ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  k, rank, ne, d_inv_r, g_view.data(), g_view.ld());
        }
      }
    }
  }
}

// =============================================================================
// 5. HF Orbital-MSE Pretraining VJP (`eval_orbitals_mse_grad_batch`)
// =============================================================================

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                       std::size_t B_c,
                                                       std::size_t B_total,
                                                       const T* d_R_c,
                                                       const T* d_target_alpha_c,
                                                       const T* d_target_beta_c,
                                                       T* d_grad_params_acc,
                                                       std::size_t kdet_scf) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);
  const bool use_pg_attn_fwd_fast =
      ((cfg_.qk_dim == 32 && cfg_.heads_dim == 32) ||
       (cfg_.qk_dim == 48 && cfg_.heads_dim == 48) ||
       (cfg_.qk_dim == 64 && cfg_.heads_dim == 64)) &&
      nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);

  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    build_raw_ae_only_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
  build_1e_feat_with_spin_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec), d_ae, d_r_ae, d_spins_.data(),
          feat.data());

  DeviceMatrixView<T> pair_f_u =
      (n_upairs > 0) ? make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, kPairFeatDim)
                     : DeviceMatrixView<T>{};
  if (n_upairs > 0) {
    nf_jastrow_fast::launch_build_upair_rbf_primal_fast<T>(
        ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(), pair_f_u.data(), nullptr,
        cfg_.use_core_rbf());
  }

  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
  blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_x(cfg_.num_layers), mlp_y(cfg_.num_layers);
  std::vector<DeviceMatrixView<T>> g_prenorm(cfg_.num_layers), g_post(cfg_.num_layers);
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_x[t].resize(n_mlp);
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g)
                                    : g_prenorm[t];
    for (std::size_t p = 0; p < n_mlp; ++p) {
      mlp_y[t][p] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, lay_.mlp[t][p].out_dim);
    }
  }
  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  T* p0_probs = (cfg_.num_layers > 0) ? ctx.arena().alloc<T>(B_c * H * npairs) : nullptr;
  DeviceMatrixView<T> a0_attn_out =
      (cfg_.num_layers > 0 && lay_.attn_l0.has_out_proj)
          ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a)
          : DeviceMatrixView<T>{};
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense),
      dv_mat(n_dense);
  std::vector<T*> dp_probs(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> da_attn_out(n_dense), da_after_attn(n_dense), dm_tanh(n_dense),
      da_prenorm(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    da_in[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    dq_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    dk_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    dv_mat[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    dp_probs[d] = ctx.arena().alloc<T>(B_c * H * npairs);
    if (lay_.dense_attn[d].has_out_proj) {
      da_attn_out[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    }
    da_after_attn[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    dm_tanh[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    da_prenorm[d] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
  }

  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
  const std::size_t smem_attn_p = 4 * ne * sizeof(T);

  DeviceMatrixView<T> g_cur = g0;
  {
    DeviceArenaScope fwd_tmp_scope(ctx.arena());
    std::size_t h_tot = 0;
    const T* b_u_all_ptr = nullptr;
    if (n_upairs > 0 && cfg_.num_layers > 0) {
      const T* pair_w_cat = build_packed_pair_weights<T>(ctx, ctx.arena(), lay_, H, P, h_tot);
      DeviceMatrixView<T> b_u_all = make_device_arena_matrix<T>(ctx.arena(), B_c * n_upairs, h_tot);
      blas::gemm<T>(ctx, pair_f_u, ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, h_tot),
                    b_u_all);
      b_u_all_ptr = b_u_all.data();
    } else if (cfg_.num_layers > 0) {
      h_tot = H * (1 + n_dense);
    }
    DeviceMatrixView<T> tmp_a =
        (n_dense > 0) ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a)
                      : DeviceMatrixView<T>{};

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      const std::size_t n_mlp = lay_.mlp[t].size();
      DeviceMatrixView<T> z = g_cur;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        mlp_x[t][p] = z;
        const auto& mr = lay_.mlp[t][p];
        DeviceMatrixView<T> zn = mlp_y[t][p];
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
        if (p + 1 < n_mlp) {
          tanh_bias_nf_kernel<T>
              <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
          z = zn;
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              g_cur.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, zn.data(),
              g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
      g_cur = g_post[t];

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
        T* l0_dst = a0.has_out_proj ? a0_attn_out.data() : a0_prenorm.data();
        if (use_pg_attn_fwd_fast) {
          nf_valgrad_fast::launch_attn_fwd_smem<T>(
              ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q0.data(), k0.data(), v0.data(), d_qk,
              d_qk, d_a, b_u_all_ptr, h_tot, 0, l0_dst, false, p0_probs,
              /*bias_head_major=*/false);
        } else {
          biased_attention_primal_strided_kernel<T, true>
              <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                  B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q0.data(), k0.data(), v0.data(),
                  b_u_all_ptr, h_tot, 0, l0_dst, false, p0_probs);
        }
        if (a0.has_out_proj) {
          blas::gemm<T>(ctx, a0_attn_out, ConstDeviceMatrixView<T>(P + a0.o_w.off_w, d_a, d_a),
                        a0_prenorm);
        }
        if (cfg_.use_l0_residual) {
          if (a0.has_res_proj) {
            blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.res_w.off_w, d_g, d_a),
                          a0_prenorm, T(1), T(1));
          } else {
            blas::axpy<T>(ctx, a0_prenorm.size(), T(1), g_cur.data(), a0_prenorm.data());
          }
        }
        if (cfg_.use_layer_norm) {
          rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
              a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                              a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        const auto& da = lay_.dense_attn[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                      dq_mat[d_idx], inv_sqrt_qk, T(0));
        if (!da.is_dense_v) {
          blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                        dq_mat[d_idx], inv_sqrt_qk, T(1));
        }
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                      dk_mat[d_idx]);
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                      dv_mat[d_idx]);
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a),
                        dv_mat[d_idx], T(1), T(1));
        }

        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        if (da.has_out_proj) {
          if (use_pg_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(
                ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                dk_mat[d_idx].data(), dv_mat[d_idx].data(), d_qk, d_qk, d_a, b_u_all_ptr, h_tot,
                (1 + d_idx) * H, da_attn_out[d_idx].data(), false, dp_probs[d_idx],
                /*bias_head_major=*/false);
          } else {
            biased_attention_primal_strided_kernel<T, true>
                <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                    B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                    dk_mat[d_idx].data(), dv_mat[d_idx].data(), b_u_all_ptr, h_tot,
                    (1 + d_idx) * H, da_attn_out[d_idx].data(), false, dp_probs[d_idx]);
          }
          blas::gemm<T>(ctx, da_attn_out[d_idx],
                        ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a),
                        da_after_attn[d_idx], T(1), T(1));
        } else {
          if (use_pg_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(
                ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                dk_mat[d_idx].data(), dv_mat[d_idx].data(), d_qk, d_qk, d_a, b_u_all_ptr, h_tot,
                (1 + d_idx) * H, da_after_attn[d_idx].data(), true, dp_probs[d_idx],
                /*bias_head_major=*/false);
          } else {
            biased_attention_primal_strided_kernel<T, true>
                <<<attn_warp_blks, 128, smem_attn_p, ctx.stream()>>>(
                    B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d_idx].data(),
                    dk_mat[d_idx].data(), dv_mat[d_idx].data(), b_u_all_ptr, h_tot,
                    (1 + d_idx) * H, da_after_attn[d_idx].data(), true, dp_probs[d_idx]);
          }
        }

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                      tmp_a, T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
            da_after_attn[d_idx].data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
            dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  const std::size_t n_ch = lay_.active_spin_counts.size();
  std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_lin(n_ch), olr_lin(n_ch);
  T* full_A = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
  T* plr = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
  const T* P_env_mse = build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
  const bool use_lr_norm_mse = needs_nf_lr_head_norm(cfg_, lay_);
  double* d_lv_inv_r_mse = nullptr;
  std::vector<double*> d_olr_inv_r_mse(n_ch, nullptr);
  if (use_lr_norm_mse && need_grad) {
    d_lv_inv_r_mse = ctx.arena().alloc<double>(k_tot);
    transform_lv_det_rms_norm_kernel<T>
        <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
            k_tot, rank, ne, P + lay_.off_lowrank_v, nullptr, d_lv_inv_r_mse);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      d_olr_inv_r_mse[ch] = ctx.arena().alloc<double>(k_tot);
      transform_olr_det_rms_norm_kernel<T>
          <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
              d_a, k_tot, rank, P + lay_.orbital_lr[ch].off_w, nullptr, d_olr_inv_r_mse[ch]);
    }
  }
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      g_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
      gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, g_cur.data(), g_ch_v[ch].data());
      o1_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      const auto& o1 = lay_.orbital_1e[ch];
      blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_lin[ch]);
      DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      detail::cuda_eval_envelope_channel_primal_batch<T>(
          ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env_mse, d_kpoints_.data(), d_ae, d_r_ae, env1);
      scatter_orb_env_kernel<T>
          <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(), o1.has_bias ? (P + o1.off_b) : nullptr,
              env1.data(), o1_lin[ch].data(), full_A);

      a_ch_v[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
      gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
      olr_lin[ch] = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      const auto& olr = lay_.orbital_lr[ch];
      blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P_env_mse + olr.off_w, d_a, mr),
                    olr_lin[ch]);
      DeviceMatrixView<T> envr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      detail::cuda_eval_envelope_channel_primal_batch<T>(
          ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env_mse, d_kpoints_.data(), d_ae, d_r_ae, envr);
      scatter_orb_env_kernel<T>
          <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(), nullptr, plr);
    }
  }

  assemble_lowrank_A_kernel<T>
      <<<static_cast<unsigned int>((B_c * k_tot * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, k_tot, ne, rank, nullptr, plr, P_env_mse + lay_.off_lowrank_v, full_A);

  const double inv_denom =
      1.0 / static_cast<double>(B_total * lay_.num_states * cfg_.determinants * ne * ne);
  T* cot_A = need_grad ? ctx.arena().alloc<T>(B_c * k_tot * ne * ne) : nullptr;
  double* d_loss_b = ctx.arena().alloc<double>(B_c);
  nf_orb_mse_loss_cot_warp_kernel<T>
      <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, lay_.num_states, cfg_.determinants, ne, sys_.n_alpha(), sys_.n_beta(), inv_denom,
          full_A, d_target_alpha_c, d_target_beta_c, cot_A, d_loss_b, kdet_scf);

  if (need_grad) {
    DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

    T* dP = ctx.arena().alloc<T>(B_c * k_tot * ne * rank);
    lowrank_dP_kernel<T>
        <<<static_cast<unsigned int>((B_c * k_tot * ne * rank + 255) / 256), 256, 0,
           ctx.stream()>>>(B_c, k_tot, ne, rank, cot_A, P_env_mse + lay_.off_lowrank_v, dP);

    const std::size_t M_mats = B_c * k_tot;
    const std::size_t sz_v = k_tot * rank * ne;
    T* dV_b = ctx.arena().alloc<T>(B_c * sz_v);
    blas::gemm_strided_batched<T>(
        ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr, rank,
        static_cast<long long>(ne * rank), cot_A, ne, static_cast<long long>(ne * ne), T(0), dV_b,
        ne, static_cast<long long>(rank * ne), M_mats);
    if (use_lr_norm_mse) {
      apply_lv_det_rms_norm_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((M_mats + 3) / 4), 128, 0, ctx.stream()>>>(
              B_c, k_tot, rank, ne, P + lay_.off_lowrank_v, d_lv_inv_r_mse, dV_b);
    }
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_b, lay_.off_lowrank_v, sz_v,
                                             nullptr, d_grad_params_acc, {}, nullptr,
                                             lay_.blk_lowrank_v);

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      gather_dorb_channel_kernel<T>
          <<<static_cast<unsigned int>((dY1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, ne, cot_A, dY1.data());
      DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, m1);
      eval_nf_envelope_channel_vjp<T>(
          ctx, B_c, B_total, ne, s0, cfg_, lay_.env_1e_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
          o1_lin[ch], dY1, dX1, d_grad_params_acc, {}, nullptr, nullptr);
      DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_g);
      const auto& o1 = lay_.orbital_1e[ch];
      cuda_linear_vjp_batched<T>(
          ctx, g_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), dX1, dg_ch,
          DeviceMatrixView<T>(d_grad_params_acc + o1.off_w, d_g, m1),
          o1.has_bias ? (d_grad_params_acc + o1.off_b) : nullptr, true, false);
      scatter_add_spin_dx_kernel<T>
          <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

      DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      gather_dorb_channel_kernel<T>
          <<<static_cast<unsigned int>((dYr.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
      DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, mr);
      eval_nf_envelope_channel_vjp<T>(
          ctx, B_c, B_total, ne, s0, cfg_, lay_.env_lr_spec, ch, P, d_kpoints_.data(), d_ae, d_r_ae,
          olr_lin[ch], dYr, dXr, d_grad_params_acc, {}, nullptr, nullptr);
      DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(ctx.arena(), B_c * ns, d_a);
      const auto& olr = lay_.orbital_lr[ch];
      if (use_lr_norm_mse) {
        DeviceArenaScope olr_mse_scope(ctx.arena());
        DeviceMatrixView<T> dW_eff = make_device_arena_matrix<T>(ctx.arena(), d_a, mr);
        cuda_linear_vjp_batched<T>(
            ctx, a_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P_env_mse + olr.off_w, d_a, mr), dXr,
            da_ch, dW_eff, nullptr, /*accumulate_params=*/false, false);
        apply_olr_det_rms_norm_vjp_accum_kernel<T>
            <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
                d_a, k_tot, rank, P + olr.off_w, d_olr_inv_r_mse[ch], dW_eff.data(),
                d_grad_params_acc + olr.off_w);
      } else {
        cuda_linear_vjp_batched<T>(
            ctx, a_ch_v[ch], B_c, ns, ConstDeviceMatrixView<T>(P + olr.off_w, d_a, mr), dXr, da_ch,
            DeviceMatrixView<T>(d_grad_params_acc + olr.off_w, d_a, mr), nullptr, true, false);
      }
      scatter_add_spin_dx_kernel<T>
          <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
    }

    DeviceMatrixView<T> dg0_acc = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dg0_acc.data(), 0, dg0_acc.size() * sizeof(T), ctx.stream()));
    DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_qk);
    DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    DeviceMatrixView<T> dB = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, H);
    DeviceMatrixView<T> d_tmp_a = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
    DeviceMatrixView<T> d_tmp_g = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);

    std::size_t rev_d = n_dense;
    for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
      if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
        const std::size_t d = --rev_d;
        if (cfg_.use_layer_norm) {
          eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_a, lay_.dense_norm_a[d], P,
                                     da_prenorm[d], da_cur, d_tmp_a, nullptr, d_grad_params_acc,
                                     {}, nullptr);
          std::swap(da_cur, d_tmp_a);
        }
        cuda_tanh_vjp_from_output<T>(ctx, dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(),
                                     d_tmp_a.size(), false);
        const auto& dm = lay_.dense_mlp[d];
        cuda_linear_vjp_batched<T>(
            ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
            d_tmp_a, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + dm.w_ga.off_w, d_g, d_a),
            d_grad_params_acc + dm.off_b_a, true, true);
        cuda_linear_vjp_batched<T>(
            ctx, da_after_attn[d], B_c, ne, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
            d_tmp_a, da_cur, DeviceMatrixView<T>(d_grad_params_acc + dm.w_aa.off_w, d_a, d_a),
            nullptr, true, true);

        const auto& da = lay_.dense_attn[d];
        if (da.has_out_proj) {
          DeviceArenaScope op_bwd_scope(ctx.arena());
          DeviceMatrixView<T> d_attn_o = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_a);
          cuda_linear_vjp_batched<T>(
              ctx, da_attn_out[d], B_c, ne, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a),
              da_cur, d_attn_o, DeviceMatrixView<T>(d_grad_params_acc + da.o_w.off_w, d_a, d_a),
              nullptr, true, false);
          launch_biased_attention_vjp<T>(
              ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d].data(), dk_mat[d].data(),
              dv_mat[d].data(), dp_probs[d], d_attn_o.data(), inv_sqrt_qk, dB.data(), dQ.data(),
              dK.data(), dV.data());
        } else {
          launch_biased_attention_vjp<T>(
              ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, dq_mat[d].data(), dk_mat[d].data(),
              dv_mat[d].data(), dp_probs[d], da_cur.data(), inv_sqrt_qk, dB.data(), dQ.data(),
              dK.data(), dV.data());
        }

        cuda_linear_vjp_batched<T>(
            ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dQ,
            dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.q_w.off_w, d_g, d_qk), nullptr, true,
            true);
        if (!da.is_dense_v) {
          cuda_linear_vjp_batched<T>(
              ctx, da_in[d], B_c, ne, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ,
              da_cur, DeviceMatrixView<T>(d_grad_params_acc + da.q_w_a.off_w, d_a, d_qk), nullptr,
              true, true);
        }
        cuda_linear_vjp_batched<T>(
            ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dK,
            dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.k_w.off_w, d_g, d_qk), nullptr, true,
            true);
        cuda_linear_vjp_batched<T>(
            ctx, g_post[ti], B_c, ne, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dV,
            dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.v_w.off_w, d_g, d_a), nullptr, true,
            true);
        if (da.is_dense_v) {
          cuda_linear_vjp_batched<T>(
              ctx, da_in[d], B_c, ne, ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), dV,
              da_cur, DeviceMatrixView<T>(d_grad_params_acc + da.v_w_a.off_w, d_a, d_a), nullptr,
              true, true);
        }
        nf_jastrow_fast::launch_pair_w_upair_vjp_kfac_fast<T>(
            ctx, ctx.arena(), B_c, B_total, ne, n_upairs, H, pair_f_u,
            ConstDeviceMatrixView<T>(P + da.pair_w.off_w, kPairFeatDim, H), dB,
            DeviceMatrixView<T>(d_grad_params_acc + da.pair_w.off_w, kPairFeatDim, H),
            nullptr, 0, {}, {}, 0, nullptr);
      } else if (ti == 0) {
        if (cfg_.use_layer_norm) {
          eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_a, lay_.norm_a0, P, a0_prenorm,
                                     da_cur, d_tmp_a, nullptr, d_grad_params_acc, {}, nullptr);
          std::swap(da_cur, d_tmp_a);
        }
        const auto& a0 = lay_.attn_l0;
        if (cfg_.use_l0_residual) {
          if (a0.has_res_proj) {
            cuda_linear_vjp_batched<T>(
                ctx, g_post[0], B_c, ne, ConstDeviceMatrixView<T>(P + a0.res_w.off_w, d_g, d_a),
                da_cur, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.res_w.off_w, d_g, d_a),
                nullptr, true, true);
          } else {
            blas::axpy<T>(ctx, dg_cur.size(), T(1), da_cur.data(), dg_cur.data());
          }
        }
        if (a0.has_out_proj) {
          cuda_linear_vjp_batched<T>(
              ctx, a0_attn_out, B_c, ne, ConstDeviceMatrixView<T>(P + a0.o_w.off_w, d_a, d_a),
              da_cur, d_tmp_a, DeviceMatrixView<T>(d_grad_params_acc + a0.o_w.off_w, d_a, d_a),
              nullptr, true, false);
          std::swap(da_cur, d_tmp_a);
        }
        launch_biased_attention_vjp<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q0.data(),
                                       k0.data(), v0.data(), p0_probs, da_cur.data(), inv_sqrt_qk,
                                       dB.data(), dQ.data(), dK.data(), dV.data());
        cuda_linear_vjp_batched<T>(
            ctx, g_post[0], B_c, ne, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dQ,
            dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.q_w.off_w, d_g, d_qk), nullptr, true,
            true);
        cuda_linear_vjp_batched<T>(
            ctx, g_post[0], B_c, ne, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dK,
            dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.k_w.off_w, d_g, d_qk), nullptr, true,
            true);
        cuda_linear_vjp_batched<T>(
            ctx, g_post[0], B_c, ne, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dV,
            dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.v_w.off_w, d_g, d_a), nullptr, true,
            true);
        nf_jastrow_fast::launch_pair_w_upair_vjp_kfac_fast<T>(
            ctx, ctx.arena(), B_c, B_total, ne, n_upairs, H, pair_f_u,
            ConstDeviceMatrixView<T>(P + a0.pair_w.off_w, kPairFeatDim, H), dB,
            DeviceMatrixView<T>(d_grad_params_acc + a0.pair_w.off_w, kPairFeatDim, H),
            nullptr, 0, {}, {}, 0, nullptr);
      }

      if (cfg_.use_layer_norm) {
        eval_rmsnorm_vjp_helper<T>(ctx, B_c, B_total, ne, d_g, lay_.norm_g[ti], P, g_prenorm[ti],
                                   dg_cur, d_tmp_g, nullptr, d_grad_params_acc, {}, nullptr);
        std::swap(dg_cur, d_tmp_g);
      }
      if (ti > 0) {
        const auto& gsr = lay_.g0_scale[ti - 1];
        T* dgs_tok = ctx.arena().alloc<T>(B_c * ne * d_g);
        g0_scale_vjp_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, d_g, g0.data(), P + gsr.off, dg_cur.data(), dg0_acc.data(), dgs_tok);
        T* dgs_b = ctx.arena().alloc<T>(B_c * d_g);
        reduce_scale_per_walker_kernel<T>
            <<<static_cast<unsigned int>((B_c * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, d_g, dgs_tok, dgs_b);
        detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dgs_b, gsr.off, d_g, nullptr,
                                                 d_grad_params_acc, {}, nullptr, gsr.blk_idx);
      }
      DeviceMatrixView<T> dz = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_g);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dz.data(), dg_cur.data(), dg_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      for (std::size_t pi = lay_.mlp[ti].size(); pi-- > 0;) {
        const auto& mr = lay_.mlp[ti][pi];
        cuda_tanh_vjp_from_output<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.data(), dz.size(),
                                     false);
        DeviceMatrixView<T> dz_prev =
            (pi == 0) ? dg_cur : make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.in_dim);
        cuda_linear_vjp_batched<T>(
            ctx, mlp_x[ti][pi], B_c, ne, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
            dz, dz_prev, DeviceMatrixView<T>(d_grad_params_acc + mr.off_w, mr.in_dim, mr.out_dim),
            d_grad_params_acc + mr.off_b, true, (pi == 0));
        dz = dz_prev;
      }
    }
    blas::axpy<T>(ctx, dg_cur.size(), T(1), dg0_acc.data(), dg_cur.data());
    cuda_linear_vjp_batched<T>(
        ctx, feat, B_c, ne, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg_cur, {},
        DeviceMatrixView<T>(d_grad_params_acc + lay_.embed.off_w, d_in, d_g), nullptr, true, false);
  }

  double* h_loss = ctx.staging_ptr<double>(B_c);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_loss, d_loss_b, B_c * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  double chunk_loss = 0.0;
  for (std::size_t b = 0; b < B_c; ++b) chunk_loss += h_loss[b];
  return chunk_loss;
}

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_multidet_batch(CudaContext& ctx,
                                                                std::size_t B,
                                                                const T* d_R,
                                                                std::size_t kdet_scf,
                                                                const T* d_target_alpha,
                                                                const T* d_target_beta,
                                                                T* d_grad_params_out) const {
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (B == 0) return 0.0;
  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t K_state = lay_.num_states;
  const std::size_t eff_kdet = (kdet_scf > 1) ? kdet_scf : 1;
  const std::size_t t_stride = K_state * eff_kdet;
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();
  const std::size_t chunk = this->vjp_chunk_size_;
  double total_loss = 0.0;
  this->walker_chunks(ctx, B, chunk, this->Pretrain, d_grad_params_out != nullptr,
                      [&](std::size_t b0, std::size_t B_c) {
    const T* ta_c =
        (d_target_alpha && na > 0) ? (d_target_alpha + b0 * t_stride * na * na) : nullptr;
    const T* tb_c =
        (d_target_beta && nb > 0) ? (d_target_beta + b0 * t_stride * nb * nb) : nullptr;
    total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c, tb_c,
                                               d_grad_params_out, eff_kdet);
  });
  return total_loss;
}

template <typename T>
double GpuNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                       std::size_t B,
                                                       const T* d_R,
                                                       const T* d_target_alpha,
                                                       const T* d_target_beta,
                                                       T* d_grad_params_out) const {
  return eval_orbitals_mse_grad_multidet_batch(ctx, B, d_R, 1, d_target_alpha, d_target_beta,
                                               d_grad_params_out);
}

template <typename T>
typename GpuNodusFormer<T>::DetDiagnostics GpuNodusFormer<T>::det_diagnostics(
    CudaContext& ctx) const {
  DetDiagnostics out;
  const std::size_t B = last_raw_logdets_batch_;
  const std::size_t K = cfg_.determinants;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_base = s_idx * K;
  out.num_walkers = B;
  out.num_dets = K;
  out.det_log_weights.assign(K, 0.0);
  out.det_mean_probs.assign(K, 0.0);
  out.det_median_logdets.assign(K, -std::numeric_limits<double>::infinity());
  if (B == 0 || K == 0 || last_raw_logdets_.size() < B * k_tot) return out;

  std::vector<double> h_ld(B * k_tot);
  std::vector<double> h_sgn(B * k_tot);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ld.data(), last_raw_logdets_.data(),
                                      B * k_tot * sizeof(double), cudaMemcpyDeviceToHost,
                                      ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sgn.data(), last_signs_k_.data(),
                                      B * k_tot * sizeof(double), cudaMemcpyDeviceToHost,
                                      ctx.stream()));
  if (lay_.has_det_weights) {
    std::vector<T> h_alpha(K);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_alpha.data(),
                                        d_params_.data() + lay_.off_det_log_weights + k_base,
                                        K * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t k = 0; k < K; ++k) out.det_log_weights[k] = static_cast<double>(h_alpha[k]);
  } else {
    ctx.synchronize();
  }

  std::vector<double> mean_p(K, 0.0);
  std::vector<std::vector<double>> raw_vals(K);
  std::vector<std::vector<double>> delta_vals(K);
  for (std::size_t k = 0; k < K; ++k) {
    raw_vals[k].reserve(B);
    delta_vals[k].reserve(B);
  }

  double sum_keff_w = 0.0;
  double sum_sign_cancel = 0.0;
  std::size_t valid_walkers = 0;
  std::vector<double> p_w(K);
  for (std::size_t b = 0; b < B; ++b) {
    const std::size_t k0 = b * k_tot + k_base;
    double max_eff = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      const double ld = h_ld[k0 + k];
      if (std::isfinite(ld)) {
        raw_vals[k].push_back(ld);
        const double eff = ld + out.det_log_weights[k];
        if (eff > max_eff) max_eff = eff;
      }
    }
    if (!std::isfinite(max_eff)) continue;
    double sum_abs = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      const double ld = h_ld[k0 + k];
      if (std::isfinite(ld)) {
        const double d = (ld + out.det_log_weights[k]) - max_eff;
        delta_vals[k].push_back(d);
        p_w[k] = std::exp(d);
        sum_abs += p_w[k];
      } else {
        p_w[k] = 0.0;
      }
    }
    if (!(sum_abs > 0.0)) continue;
    double sum_p2 = 0.0;
    double signed_sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      p_w[k] /= sum_abs;
      mean_p[k] += p_w[k];
      sum_p2 += p_w[k] * p_w[k];
      signed_sum += h_sgn[k0 + k] * p_w[k];
    }
    if (sum_p2 > 0.0) sum_keff_w += 1.0 / sum_p2;
    sum_sign_cancel += std::abs(signed_sum);
    ++valid_walkers;
  }

  if (valid_walkers > 0) {
    const double inv_v = 1.0 / static_cast<double>(valid_walkers);
    out.k_eff_walker = sum_keff_w * inv_v;
    out.sign_cancellation = sum_sign_cancel * inv_v;
    double sum_mp2 = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      out.det_mean_probs[k] = mean_p[k] * inv_v;
      sum_mp2 += out.det_mean_probs[k] * out.det_mean_probs[k];
      if (out.det_mean_probs[k] >= 0.01) ++out.active_dets;
    }
    out.k_eff_global = (sum_mp2 > 0.0) ? (1.0 / sum_mp2) : 0.0;
  }

  auto median_of = [](std::vector<double>& v) -> double {
    if (v.empty()) return -std::numeric_limits<double>::infinity();
    const std::size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if ((v.size() & 1u) == 0u) {
      const double lo = *std::max_element(v.begin(), v.begin() + m);
      return 0.5 * (lo + hi);
    }
    return hi;
  };
  double min_med_delta = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K; ++k) {
    out.det_median_logdets[k] = median_of(raw_vals[k]);
    const double md = median_of(delta_vals[k]);
    if (md < min_med_delta) min_med_delta = md;
    if (!std::isfinite(md) || md < -10.0) ++out.dead_dets;
  }
  out.min_delta_logdet = std::isfinite(min_med_delta) ? min_med_delta : -1e9;
  return out;
}

template <typename T>
typename GpuNodusFormer<T>::GaugeTransformPlan GpuNodusFormer<T>::compute_det_gauge_plan(
    CudaContext& ctx, double floor, bool hold_alpha_zero, double pull) const {
  GaugeTransformPlan plan;
  const std::size_t B = last_raw_logdets_batch_;
  const std::size_t K = cfg_.determinants;
  const std::size_t ne = sys_.num_electrons();
  if (lay_.num_states != 1 || K <= 1 || !lay_.has_det_weights || B == 0 ||
      last_raw_logdets_.size() < B * K || ne == 0) {
    return plan;
  }

  std::vector<double> h_ld(B * K);
  std::vector<T> h_alpha(K);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ld.data(), last_raw_logdets_.data(),
                                      B * K * sizeof(double), cudaMemcpyDeviceToHost,
                                      ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_alpha.data(),
                                      d_params_.data() + lay_.off_det_log_weights, K * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  for (std::size_t k = 0; k < K; ++k) {
    if (!std::isfinite(static_cast<double>(h_alpha[k]))) return plan;
  }

  std::vector<double> lbar(K, 0.0);
  std::vector<double> vals;
  vals.reserve(B);
  for (std::size_t k = 0; k < K; ++k) {
    vals.clear();
    for (std::size_t b = 0; b < B; ++b) {
      const double v = h_ld[b * K + k];
      if (std::isfinite(v)) vals.push_back(v);
    }
    if (vals.empty()) return plan;  // Abort if any det is completely non-finite
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    const std::size_t trim = (n >= 10) ? (n / 10) : 0;
    double acc = 0.0;
    for (std::size_t i = trim; i < n - trim; ++i) acc += vals[i];
    lbar[k] = acc / static_cast<double>(n - 2 * trim);
  }

  std::vector<double> lbar_sorted = lbar;
  std::sort(lbar_sorted.begin(), lbar_sorted.end());
  const double mbar = (K % 2 == 1)
                          ? lbar_sorted[K / 2]
                          : 0.5 * (lbar_sorted[K / 2 - 1] + lbar_sorted[K / 2]);
  std::vector<double> alpha_sorted(K);
  for (std::size_t k = 0; k < K; ++k) alpha_sorted[k] = static_cast<double>(h_alpha[k]);
  std::sort(alpha_sorted.begin(), alpha_sorted.end());
  const double alpha_med = (K % 2 == 1)
                               ? alpha_sorted[K / 2]
                               : 0.5 * (alpha_sorted[K / 2 - 1] + alpha_sorted[K / 2]);
  double eff_max = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K; ++k) {
    eff_max = std::max(eff_max, lbar[k] + static_cast<double>(h_alpha[k]));
  }

  auto is_linear_pi_env = [](const net::EnvelopeSpec& es) -> bool {
    const auto knd = es.cfg.kind;
    return es.natoms > 0 && es.stage == net::EnvelopeApplyStage::kPreDeterminant &&
           (knd == net::EnvelopeKind::kIsotropic || knd == net::EnvelopeKind::kDiagonal ||
            knd == net::EnvelopeKind::kFull);
  };
  plan.scale_env_1e = !needs_nf_pi_norm(cfg_, lay_.env_1e_spec) &&
                      is_linear_pi_env(lay_.env_1e_spec) &&
                      lay_.env_1e_spec.channels.size() == lay_.active_spin_counts.size();
  plan.scale_env_lr = !needs_nf_pi_norm(cfg_, lay_.env_lr_spec) &&
                      (cfg_.lowrank_rank > 0) && is_linear_pi_env(lay_.env_lr_spec) &&
                      lay_.env_lr_spec.channels.size() == lay_.active_spin_counts.size();
  plan.scale_lr_heads = !needs_nf_lr_head_norm(cfg_, lay_);
  if (cfg_.lowrank_rank > 0 && !plan.scale_lr_heads && !plan.scale_env_lr) {
    // Low-rank backflow branch has no gauge-scalable factor (`normalize_lowrank_heads` +
    // `normalize_envelope_pi` or non-linear `env_lr`), so `A_k = A_1e + P @ V` cannot be rescaled
    // without changing psi. Abort cleanly with `plan.applied = false`.
    return plan;
  }

  // Downward shrinking (`delta > 0`, `s_k < 1`) is unconditionally safe and allows a single
  // recenter call to collapse large positive scale outliers to the median (`s_k >= 0.25`).
  // Upward amplification (`delta < 0`, `s_k > 1`) in pure gauge mode (`floor == 0`, `!hold_alpha_zero`)
  // is capped smoothly at `|log_s| <= 0.08` and skipped entirely for collapsed/dead dets
  // (`raw_diff < -4.0` or `alpha < alpha_med - 5.0`), leaving them for `det_mitosis`.
  const double max_delta_shrink = static_cast<double>(ne) * std::log(4.0);
  const bool pure_gauge = (!hold_alpha_zero && floor == 0.0);
  const double max_delta_grow =
      pure_gauge ? (0.08 * static_cast<double>(ne)) : (static_cast<double>(ne) * std::log(2.0));
  plan.s_k.resize(K);
  plan.sqrt_s_k.resize(K);
  plan.cbrt_s_k.resize(K);
  plan.delta_k.resize(K);
  plan.alpha_new.resize(K);
  plan.alpha_vel_scale.assign(K, 1.0);
  plan.live_mask.assign(K, 0u);

  for (std::size_t k = 0; k < K; ++k) {
    if ((lbar[k] + static_cast<double>(h_alpha[k])) >= eff_max - 6.0) {
      plan.live_mask[k] = 1u;
    }
    double raw_diff = lbar[k] - mbar;
    if (pure_gauge && raw_diff < 0.0) {
      if (raw_diff < -4.0 || static_cast<double>(h_alpha[k]) < alpha_med - 5.0) {
        raw_diff = 0.0;
      }
    }
    const double delta = std::clamp(raw_diff, -max_delta_grow, max_delta_shrink);
    plan.delta_k[k] = delta;
    const double log_s = -delta / static_cast<double>(ne);
    plan.s_k[k] = std::exp(log_s);
    plan.sqrt_s_k[k] = std::exp(0.5 * log_s);
    plan.cbrt_s_k[k] = std::exp(log_s / 3.0);
  }

  if (hold_alpha_zero) {
    plan.alpha_max_shift = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      plan.alpha_new[k] = 0.0;
      plan.alpha_vel_scale[k] = 0.0;
    }
  } else {
    double amax = -std::numeric_limits<double>::infinity();
    double amean_all = 0.0;
    double amean_live = 0.0;
    std::size_t n_live = 0;
    for (std::size_t k = 0; k < K; ++k) {
      const double ak = static_cast<double>(h_alpha[k]) + plan.delta_k[k];
      plan.alpha_new[k] = ak;
      if (ak > amax) amax = ak;
      amean_all += ak;
      if (plan.live_mask[k] != 0u) {
        amean_live += ak;
        ++n_live;
      }
    }
    amean_all /= static_cast<double>(K);
    const double amean = (n_live > 0) ? (amean_live / static_cast<double>(n_live)) : amean_all;
    // When `floor == 0.0` (pure gauge recentering), zero-mean center live `alpha` so dead dets
    // cannot drag healthy weights upward; when `floor < 0.0`, anchor `max(alpha) = 0`.
    const double shift = (floor < 0.0) ? amax : amean;
    plan.alpha_max_shift = shift;
    for (std::size_t k = 0; k < K; ++k) {
      plan.alpha_new[k] -= shift;
    }
    if (floor < 0.0) {
      if (pull > 0.0) {
        double amax2 = -std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < K; ++k) {
          if (plan.alpha_new[k] < floor) {
            plan.alpha_new[k] += std::min(pull * (floor - plan.alpha_new[k]), 0.05);
            plan.alpha_vel_scale[k] = 1.0 - pull;
          }
          if (plan.alpha_new[k] > amax2) amax2 = plan.alpha_new[k];
        }
        for (std::size_t k = 0; k < K; ++k) plan.alpha_new[k] -= amax2;
      } else {
        for (std::size_t k = 0; k < K; ++k) {
          if (plan.alpha_new[k] < floor) {
            plan.alpha_new[k] = floor;
            plan.alpha_vel_scale[k] = 0.0;
          }
        }
      }
    }
  }
  plan.floor = floor;
  plan.pull = pull;
  plan.hold_alpha_zero = hold_alpha_zero;
  plan.applied = true;
  return plan;
}

template <typename BufT>
static void apply_det_gauge_impl(CudaContext& ctx,
                                 const SystemSpec& sys,
                                 const net::NodusFormerConfig& cfg,
                                 const net::NodusFormerWavefunction::Layout& lay,
                                 BufT* d_target_params,
                                 const typename GpuNodusFormer<float>::GaugeTransformPlan& plan,
                                 int mode) {
  if (!plan.applied || d_target_params == nullptr || lay.num_states != 1 || !lay.has_det_weights) {
    return;
  }
  const std::size_t K = cfg.determinants;
  const std::size_t ne = sys.num_electrons();
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;

  std::vector<double> h_s_use = plan.s_k;
  std::vector<double> h_sqrt_s_use = plan.sqrt_s_k;
  std::vector<double> h_cbrt_s_use = plan.cbrt_s_k;
  if (mode < 0) {
    const double exp_p = (mode == -1) ? -1.0 : -2.0;
    for (std::size_t k = 0; k < K; ++k) {
      const double sk = (plan.s_k[k] > 0.0 && std::isfinite(plan.s_k[k])) ? plan.s_k[k] : 1.0;
      h_s_use[k] = std::pow(sk, exp_p);
      h_sqrt_s_use[k] = std::pow(plan.sqrt_s_k[k], exp_p);
      h_cbrt_s_use[k] = std::pow(plan.cbrt_s_k[k], exp_p);
    }
  }
  const bool skip_joint_kron = (mode == -3);

  DeviceArenaScope scope(ctx.arena());
  double* d_s = ctx.arena().alloc<double>(K);
  double* d_sqrt_s = ctx.arena().alloc<double>(K);
  double* d_cbrt_s = ctx.arena().alloc<double>(K);
  double* d_alpha = ctx.arena().alloc<double>(K);
  double* d_delta = ctx.arena().alloc<double>(K);
  double* d_vscale = ctx.arena().alloc<double>(K);

  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, h_s_use.data(), K * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sqrt_s, h_sqrt_s_use.data(), K * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_cbrt_s, h_cbrt_s_use.data(), K * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_alpha, plan.alpha_new.data(), K * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_delta, plan.delta_k.data(), K * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_vscale, plan.alpha_vel_scale.data(), K * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));

  const double* d_orb1e_sc = plan.scale_env_1e ? d_sqrt_s : d_s;
  const double* d_env_lr_sc = plan.scale_lr_heads ? d_cbrt_s : d_s;
  const double* d_lr_sc = plan.scale_env_lr ? d_cbrt_s : d_sqrt_s;

  for (std::size_t ch = 0; ch < lay.active_spin_counts.size(); ++ch) {
    if (plan.scale_env_1e) {
      const std::size_t na = lay.env_1e_spec.natoms;
      const std::size_t sz_pi1 = na * K * ne;
      scale_matrix_det_cols_kernel<BufT>
          <<<static_cast<unsigned int>((sz_pi1 + 255) / 256), 256, 0, ctx.stream()>>>(
              na, K, ne, d_sqrt_s, d_target_params + lay.env_1e_spec.channels[ch].off_pi);
    }
    if (!skip_joint_kron) {
      const auto& o1 = lay.orbital_1e[ch];
      const std::size_t sz_w1 = d_g * K * ne;
      scale_matrix_det_cols_kernel<BufT>
          <<<static_cast<unsigned int>((sz_w1 + 255) / 256), 256, 0, ctx.stream()>>>(
              d_g, K, ne, d_orb1e_sc, d_target_params + o1.off_w);
      if (o1.has_bias) {
        scale_matrix_det_cols_kernel<BufT>
            <<<static_cast<unsigned int>((K * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                1, K, ne, d_orb1e_sc, d_target_params + o1.off_b);
      }
    }
    if (rank > 0) {
      if (plan.scale_env_lr) {
        const std::size_t na = lay.env_lr_spec.natoms;
        const std::size_t sz_pir = na * K * rank;
        scale_matrix_det_cols_kernel<BufT>
            <<<static_cast<unsigned int>((sz_pir + 255) / 256), 256, 0, ctx.stream()>>>(
                na, K, rank, d_env_lr_sc, d_target_params + lay.env_lr_spec.channels[ch].off_pi);
      }
      if (plan.scale_lr_heads && !skip_joint_kron) {
        const auto& olr = lay.orbital_lr[ch];
        const std::size_t sz_wr = d_a * K * rank;
        scale_matrix_det_cols_kernel<BufT>
            <<<static_cast<unsigned int>((sz_wr + 255) / 256), 256, 0, ctx.stream()>>>(
                d_a, K, rank, d_lr_sc, d_target_params + olr.off_w);
      }
    }
  }
  if (rank > 0 && plan.scale_lr_heads) {
    const std::size_t sz_v = K * rank * ne;
    scale_lowrank_v_det_kernel<BufT>
        <<<static_cast<unsigned int>((sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
            K, rank * ne, d_lr_sc, d_target_params + lay.off_lowrank_v);
  }
  if (mode == 1) {
    std::vector<double> alpha_ema_new(K, 0.0);
    if (!plan.hold_alpha_zero) {
      std::vector<BufT> h_alpha_ema(K);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_alpha_ema.data(),
                                          d_target_params + lay.off_det_log_weights,
                                          K * sizeof(BufT), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      double amax = -std::numeric_limits<double>::infinity();
      double amean_all = 0.0;
      double amean_live = 0.0;
      std::size_t n_live = 0;
      bool all_finite = true;
      for (std::size_t k = 0; k < K; ++k) {
        const double ak = static_cast<double>(h_alpha_ema[k]) + plan.delta_k[k];
        if (!std::isfinite(ak)) {
          all_finite = false;
          break;
        }
        alpha_ema_new[k] = ak;
        if (ak > amax) amax = ak;
        amean_all += ak;
        if (k < plan.live_mask.size() && plan.live_mask[k] != 0u) {
          amean_live += ak;
          ++n_live;
        }
      }
      if (all_finite && std::isfinite(amax)) {
        amean_all /= static_cast<double>(K);
        const double amean =
            (n_live > 0) ? (amean_live / static_cast<double>(n_live)) : amean_all;
        // Match `mode == 0` gauge convention: zero-mean center live `alpha` when `floor == 0.0`
        // (preserving exact `alpha - alpha_anchor` and EMA gauge parity); max-anchor when `floor < 0.0`.
        const double shift = (plan.floor < 0.0) ? amax : amean;
        for (std::size_t k = 0; k < K; ++k) alpha_ema_new[k] -= shift;
        if (plan.floor < 0.0) {
          if (plan.pull > 0.0) {
            double amax2 = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
              if (alpha_ema_new[k] < plan.floor) {
                alpha_ema_new[k] += std::min(plan.pull * (plan.floor - alpha_ema_new[k]), 0.05);
              }
              if (alpha_ema_new[k] > amax2) amax2 = alpha_ema_new[k];
            }
            for (std::size_t k = 0; k < K; ++k) alpha_ema_new[k] -= amax2;
          } else {
            for (std::size_t k = 0; k < K; ++k) {
              if (alpha_ema_new[k] < plan.floor) alpha_ema_new[k] = plan.floor;
            }
          }
        }
      } else {
        for (std::size_t k = 0; k < K; ++k) {
          alpha_ema_new[k] = static_cast<double>(h_alpha_ema[k]);
        }
      }
    }
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_alpha, alpha_ema_new.data(), K * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    update_det_log_weights_gauge_kernel<BufT>
        <<<static_cast<unsigned int>((K + 255) / 256), 256, 0, ctx.stream()>>>(
            K, d_alpha, d_delta, plan.alpha_max_shift, plan.floor, plan.pull, plan.hold_alpha_zero,
            d_vscale, /*mode=*/0, d_target_params + lay.off_det_log_weights);
  } else {
    update_det_log_weights_gauge_kernel<BufT>
        <<<static_cast<unsigned int>((K + 255) / 256), 256, 0, ctx.stream()>>>(
            K, d_alpha, d_delta, plan.alpha_max_shift, plan.floor, plan.pull, plan.hold_alpha_zero,
            d_vscale, mode, d_target_params + lay.off_det_log_weights);
  }
  ctx.synchronize();
}

template <typename T>
void GpuNodusFormer<T>::invalidate_eval_caches() noexcept {
  tape_.batch = 0;
  nf_se::evict_se_cache_for_params<T>(d_params_.data());
}

template <typename T>
void GpuNodusFormer<T>::apply_det_gauge_to_buffer(CudaContext& ctx,
                                                  T* d_target_params,
                                                  const GaugeTransformPlan& plan,
                                                  int mode) const {
  typename GpuNodusFormer<float>::GaugeTransformPlan p;
  p.applied = plan.applied;
  p.scale_env_1e = plan.scale_env_1e;
  p.scale_env_lr = plan.scale_env_lr;
  p.scale_lr_heads = plan.scale_lr_heads;
  p.alpha_max_shift = plan.alpha_max_shift;
  p.floor = plan.floor;
  p.pull = plan.pull;
  p.hold_alpha_zero = plan.hold_alpha_zero;
  p.s_k = plan.s_k;
  p.sqrt_s_k = plan.sqrt_s_k;
  p.cbrt_s_k = plan.cbrt_s_k;
  p.delta_k = plan.delta_k;
  p.alpha_new = plan.alpha_new;
  p.alpha_vel_scale = plan.alpha_vel_scale;
  p.live_mask = plan.live_mask;
  apply_det_gauge_impl<T>(ctx, sys_, cfg_, lay_, d_target_params, p, mode);
}

template <typename T>
void GpuNodusFormer<T>::apply_det_gauge_to_buffer_f64(CudaContext& ctx,
                                                      double* d_target_params,
                                                      const GaugeTransformPlan& plan,
                                                      int mode) const {
  typename GpuNodusFormer<float>::GaugeTransformPlan p;
  p.applied = plan.applied;
  p.scale_env_1e = plan.scale_env_1e;
  p.scale_env_lr = plan.scale_env_lr;
  p.scale_lr_heads = plan.scale_lr_heads;
  p.alpha_max_shift = plan.alpha_max_shift;
  p.floor = plan.floor;
  p.pull = plan.pull;
  p.hold_alpha_zero = plan.hold_alpha_zero;
  p.s_k = plan.s_k;
  p.sqrt_s_k = plan.sqrt_s_k;
  p.cbrt_s_k = plan.cbrt_s_k;
  p.delta_k = plan.delta_k;
  p.alpha_new = plan.alpha_new;
  p.alpha_vel_scale = plan.alpha_vel_scale;
  p.live_mask = plan.live_mask;
  apply_det_gauge_impl<double>(ctx, sys_, cfg_, lay_, d_target_params, p, mode);
}

template <typename T>
typename GpuNodusFormer<T>::GaugeTransformPlan GpuNodusFormer<T>::recenter_det_gauge(
    CudaContext& ctx, double floor, bool hold_alpha_zero, double pull) {
  GaugeTransformPlan plan = compute_det_gauge_plan(ctx, floor, hold_alpha_zero, pull);
  if (!plan.applied) return plan;
  apply_det_gauge_to_buffer(ctx, d_params_.data(), plan, /*mode=*/0);
  const std::size_t B_ld = last_raw_logdets_batch_;
  const std::size_t K_ld = cfg_.determinants;
  if (B_ld > 0 && K_ld > 0 && last_raw_logdets_.size() >= B_ld * K_ld) {
    DeviceArenaScope ld_scope(ctx.arena());
    double* d_delta = ctx.arena().alloc<double>(K_ld);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_delta, plan.delta_k.data(), K_ld * sizeof(double),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    const std::size_t total_ld = B_ld * K_ld;
    shift_raw_logdets_kernel
        <<<static_cast<unsigned int>((total_ld + 255) / 256), 256, 0, ctx.stream()>>>(
            B_ld, K_ld, d_delta, last_raw_logdets_.data());
    ctx.synchronize();
  }
  invalidate_eval_caches();
  return plan;
}

template <typename T>
void GpuNodusFormer<T>::apply_det_mitosis_to_buffer(CudaContext& ctx,
                                                    T* d_target_params,
                                                    const DetMitosisPlan& plan,
                                                    int mode) const {
  if (!plan.applied || d_target_params == nullptr || num_params_ == 0 ||
      lay_.num_states != 1 || !lay_.has_det_weights) {
    return;
  }
  std::vector<T> h_buf(num_params_);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_buf.data(), d_target_params, num_params_ * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  if constexpr (std::is_same_v<T, double>) {
    net::NodusFormerWavefunction::apply_det_mitosis_f64(
        sys_, cfg_, lay_, blocks_, h_buf.data(), plan, mode);
  } else {
    net::NodusFormerWavefunction::apply_det_mitosis_f32(
        sys_, cfg_, lay_, blocks_, h_buf.data(), plan, mode);
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_target_params, h_buf.data(), num_params_ * sizeof(T),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();
}

template <typename T>
void GpuNodusFormer<T>::apply_det_mitosis_to_buffer_f64(CudaContext& ctx,
                                                        double* d_target_params,
                                                        const DetMitosisPlan& plan,
                                                        int mode) const {
  if (!plan.applied || d_target_params == nullptr || num_params_ == 0 ||
      lay_.num_states != 1 || !lay_.has_det_weights) {
    return;
  }
  std::vector<double> h_buf(num_params_);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_buf.data(), d_target_params, num_params_ * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  net::NodusFormerWavefunction::apply_det_mitosis_f64(
      sys_, cfg_, lay_, blocks_, h_buf.data(), plan, mode);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_target_params, h_buf.data(), num_params_ * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();
}

template <typename T>
typename GpuNodusFormer<T>::DetMitosisPlan GpuNodusFormer<T>::mitosis_dead_dets(
    CudaContext& ctx,
    double min_prob,
    double noise_scale,
    int max_per_event,
    std::uint64_t rng_seed) {
  DetMitosisPlan plan;
  const std::size_t K = cfg_.determinants;
  if (lay_.num_states != 1 || !lay_.has_det_weights || K < 2) return plan;
  const auto diag = det_diagnostics(ctx);
  if (diag.num_walkers == 0 || diag.det_mean_probs.size() != K) return plan;
  plan = net::NodusFormerWavefunction::plan_det_mitosis(
      diag.det_mean_probs, min_prob, noise_scale, max_per_event, rng_seed);
  if (!plan.applied) return plan;

  apply_det_mitosis_to_buffer(ctx, d_params_.data(), plan, /*mode=*/0);

  // Clear stale pre-mitosis determinant diagnostic cache rather than copying unperturbed
  // parent logdets into perturbed parent/child slots.
  last_raw_logdets_batch_ = 0;
  invalidate_eval_caches();
  return plan;
}

template <typename T>
bool GpuNodusFormer<T>::supports_single_electron_batch() const noexcept {
  return nf_se::supports_single_electron_batch(sys_, cfg_, lay_);
}

template <typename T>
void GpuNodusFormer<T>::eval_single_electron_batch(CudaContext& ctx,
                                                   std::size_t B,
                                                   const T* d_R_base,
                                                   std::size_t num_groups,
                                                   std::size_t total_moves,
                                                   const int* d_group_walker,
                                                   const int* d_group_elec,
                                                   const int* d_group_q_offsets,
                                                   const int* d_move_group,
                                                   const T* d_move_pos_3,
                                                   T* d_sign_out,
                                                   T* d_log_abs_out) const {
  auto fallback_fn = [this](CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
    // Calibrate separately so the first fallback and subsequent full forwards
    // use the same GEMM shapes instead of splitting the first batch as 1 + (b-1).
    if (std::is_same_v<T, float> && b > 1 && !this->walker_bytes_[this->Forward][0]) {
      this->eval_log_psi_batch(c, 1, r, s, la);
    }
    this->eval_log_psi_batch(c, b, r, s, la);
  };
  DeviceArenaScope scope(ctx.arena());
  const auto sigma = [&](const net::EnvelopeSpec& spec, std::size_t ch) {
    return get_eff_iso_sigma_ptr(ctx, ctx.arena(), cfg_, spec, ch, d_params_.data());
  };
  const auto pi = [&](const net::EnvelopeSpec& spec, std::size_t ch) {
    return get_eff_iso_pi_ptr(ctx, ctx.arena(), cfg_, spec, ch, d_params_.data());
  };
  const T* olr_w0 = nullptr;
  const T* olr_w1 = nullptr;
  long long olr_stride = -1LL;
  get_eff_olr_ptrs<T>(ctx, ctx.arena(), cfg_, lay_, d_params_.data(), olr_w0, olr_w1, olr_stride);
  const T* lv_eff = get_eff_lv_ptr<T>(ctx, ctx.arena(), cfg_, lay_, d_params_.data());
  nf_se::eval_single_electron_batch_impl<T>(
      ctx, sys_, cfg_, lay_, d_params_.data(), d_atoms_.data(), d_spins_.data(),
      sigma(lay_.env_1e_spec, 0), sigma(lay_.env_1e_spec, 1),
      sigma(lay_.env_lr_spec, 0), sigma(lay_.env_lr_spec, 1),
      pi(lay_.env_1e_spec, 0), pi(lay_.env_1e_spec, 1),
      pi(lay_.env_lr_spec, 0), pi(lay_.env_lr_spec, 1),
      olr_w0, olr_w1, olr_stride, lv_eff, checkpoint_stats_,
      this->active_state(), this->workspace_budget_, fallback_fn,
      B, d_R_base, num_groups, total_moves,
      d_group_walker, d_group_elec, d_group_q_offsets, d_move_group, d_move_pos_3,
      d_sign_out, d_log_abs_out);
}

template class GpuNodusFormer<float>;
template class GpuNodusFormer<double>;

}  // namespace ferminet::cuda
