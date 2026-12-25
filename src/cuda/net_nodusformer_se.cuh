#pragma once

#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/pair_damping.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ferminet::cuda::nf_se {

namespace detail_se {

constexpr unsigned int kFullMask = 0xffffffffu;
constexpr double kRmsNormEps = 1e-5;
constexpr double kRbfCoreC = 0.3;
constexpr std::size_t kNumRbfShells = 12;
constexpr std::size_t kNumRbfInvPow = 3;
constexpr std::size_t kNumRbfPerSpin = 16;
constexpr std::size_t kPairFeatDim = 32;
constexpr double kCuspPar3D = 0.25;
constexpr double kCuspAnti3D = 0.50;

template <typename T>
__device__ __forceinline__ T se_fma(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>)
    return fmaf(a, b, c);
  else
    return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T se_exp(T x) {
  if constexpr (std::is_same_v<T, float>)
    return expf(x);
  else
    return exp(x);
}

template <typename T>
__device__ __forceinline__ T se_tanh(T x) {
  if constexpr (std::is_same_v<T, float>)
    return tanhf(x);
  else
    return tanh(x);
}

template <typename T>
__device__ __forceinline__ T se_sqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return sqrtf(x);
  else
    return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T se_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return rsqrtf(x);
  else
    return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T se_fabs(T x) {
  if constexpr (std::is_same_v<T, float>)
    return fabsf(x);
  else
    return fabs(x);
}

template <typename T>
__device__ __forceinline__ T se_log(T x) {
  if constexpr (std::is_same_v<T, float>)
    return logf(x);
  else
    return log(x);
}

template <typename T>
__device__ __forceinline__ T se_log1p(T x) {
  if constexpr (std::is_same_v<T, float>)
    return log1pf(x);
  else
    return log1p(x);
}

template <typename T>
__device__ __forceinline__ T se_fmax(T a, T b) {
  if constexpr (std::is_same_v<T, float>)
    return fmaxf(a, b);
  else
    return fmax(a, b);
}

template <typename T>
__device__ __forceinline__ T se_neg_inf() {
  return static_cast<T>(-INFINITY);
}

template <typename T>
__device__ __forceinline__ T warp_sum_se(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T warp_max_se(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const T other = __shfl_xor_sync(kFullMask, val, offset);
    if (other > val)
      val = other;
  }
  return val;
}

// =============================================================================
// Exact 48-bit Double-Float (`SeDf64`) for Non-DMMA GPUs (T4/L4/RTX)
// Provides ~3e-15 precision on 100% FP32 pipes (5-9x faster than FP64 on L4,
// 3-5x on T4) using strict IEEE-754 __f*_rn Dekker/Knuth transformations!
// =============================================================================
struct alignas(8) SeDf64 {
  float hi;
  float lo;
};

__device__ __forceinline__ SeDf64 df_make(float hi, float lo) {
  SeDf64 r;
  r.hi = hi;
  r.lo = lo;
  return r;
}

__device__ __forceinline__ SeDf64 df_from_f64(double x) {
  const float hi = static_cast<float>(x);
  const float lo = isfinite(hi) ? static_cast<float>(x - static_cast<double>(hi)) : 0.0f;
  return df_make(hi, lo);
}

__device__ __forceinline__ SeDf64 df_two_sum(float a, float b) {
  const float s = __fadd_rn(a, b);
  const float v = __fsub_rn(s, a);
  const float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
  return df_make(s, e);
}

__device__ __forceinline__ SeDf64 df_quick_two_sum(float a, float b) {
  const float s = __fadd_rn(a, b);
  const float e = __fsub_rn(b, __fsub_rn(s, a));
  return df_make(s, e);
}

__device__ __forceinline__ SeDf64 df_add(SeDf64 a, SeDf64 b) {
  const SeDf64 s = df_two_sum(a.hi, b.hi);
  const float t = __fadd_rn(a.lo, b.lo);
  return df_quick_two_sum(s.hi, __fadd_rn(s.lo, t));
}

__device__ __forceinline__ SeDf64 df_sub(SeDf64 a, SeDf64 b) {
  return df_add(a, df_make(-b.hi, -b.lo));
}

__device__ __forceinline__ SeDf64 df_mul(SeDf64 a, SeDf64 b) {
  const float p = __fmul_rn(a.hi, b.hi);
  float e = __fmaf_rn(a.hi, b.hi, -p);
  e = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, e));
  return df_quick_two_sum(p, e);
}

__device__ __forceinline__ SeDf64 df_mul_f(SeDf64 a, float b) {
  const float p = __fmul_rn(a.hi, b);
  float e = __fmaf_rn(a.hi, b, -p);
  e = __fmaf_rn(a.lo, b, e);
  return df_quick_two_sum(p, e);
}

__device__ __forceinline__ SeDf64 df_div(SeDf64 a, SeDf64 b) {
  const float q1 = __fdiv_rn(a.hi, b.hi);
  const SeDf64 r = df_sub(a, df_mul_f(b, q1));
  const float q2 = __fdiv_rn(r.hi, b.hi);
  return df_quick_two_sum(q1, q2);
}

template <typename InvT>
__device__ __forceinline__ InvT inv_zero() {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_make(0.0f, 0.0f);
  else
    return InvT(0);
}

template <typename InvT>
__device__ __forceinline__ InvT inv_one() {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_make(1.0f, 0.0f);
  else
    return InvT(1);
}

template <typename InvT>
__device__ __forceinline__ InvT inv_from_f64(double x) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_from_f64(x);
  else
    return static_cast<InvT>(x);
}

template <typename InvT, typename T>
__device__ __forceinline__ InvT inv_from_t(T x) {
  if constexpr (std::is_same_v<InvT, SeDf64>) {
    if constexpr (std::is_same_v<T, float>)
      return df_make(x, 0.0f);
    else
      return df_from_f64(static_cast<double>(x));
  } else {
    return static_cast<InvT>(x);
  }
}

template <typename InvT>
__device__ __forceinline__ double inv_to_f64(InvT x) {
  if constexpr (std::is_same_v<InvT, SeDf64>) {
    return static_cast<double>(x.hi) + static_cast<double>(x.lo);
  } else {
    return static_cast<double>(x);
  }
}

template <typename T, typename InvT>
__device__ __forceinline__ T inv_to_t(InvT x) {
  if constexpr (std::is_same_v<InvT, SeDf64>) {
    if constexpr (std::is_same_v<T, float>)
      return x.hi;
    else
      return static_cast<T>(static_cast<double>(x.hi) + static_cast<double>(x.lo));
  } else {
    return static_cast<T>(x);
  }
}

template <typename InvT>
__device__ __forceinline__ InvT inv_neg(InvT x) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_make(-x.hi, -x.lo);
  else
    return -x;
}

template <typename InvT>
__device__ __forceinline__ InvT inv_add(InvT a, InvT b) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_add(a, b);
  else
    return a + b;
}

template <typename InvT>
__device__ __forceinline__ InvT inv_sub(InvT a, InvT b) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_sub(a, b);
  else
    return a - b;
}

template <typename InvT>
__device__ __forceinline__ InvT inv_mul(InvT a, InvT b) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_mul(a, b);
  else
    return a * b;
}

template <typename InvT>
__device__ __forceinline__ InvT inv_div(InvT a, InvT b) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_div(a, b);
  else
    return a / b;
}

template <typename InvT>
__device__ __forceinline__ InvT inv_fma(InvT a, InvT b, InvT c) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return df_add(c, df_mul(a, b));
  else
    return fma(a, b, c);
}

template <typename InvT, typename T>
__device__ __forceinline__ InvT inv_fma_f(InvT a, T b, InvT c) {
  if constexpr (std::is_same_v<InvT, SeDf64>) {
    return df_add(c, df_mul_f(a, static_cast<float>(b)));
  } else {
    return fma(a, static_cast<InvT>(b), c);
  }
}

template <typename InvT>
__device__ __forceinline__ bool inv_isfinite(InvT x) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return isfinite(x.hi) && isfinite(x.lo);
  else
    return isfinite(x);
}

template <typename InvT>
__device__ __forceinline__ bool inv_is_neg(InvT x) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return (x.hi < 0.0f) || (x.hi == 0.0f && x.lo < 0.0f);
  else
    return x < InvT(0);
}

template <typename InvT>
__device__ __forceinline__ float inv_abs_f32(InvT x) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return fabsf(x.hi);
  else
    return static_cast<float>(fabs(x));
}

template <typename InvT>
__device__ __forceinline__ double inv_abs_f64(InvT x) {
  if constexpr (std::is_same_v<InvT, SeDf64>)
    return fabs(inv_to_f64(x));
  else
    return fabs(x);
}

template <typename InvT>
__device__ __forceinline__ InvT inv_shfl_xor(InvT v, int mask_lane) {
  if constexpr (std::is_same_v<InvT, SeDf64>) {
    return df_make(__shfl_xor_sync(kFullMask, v.hi, mask_lane), __shfl_xor_sync(kFullMask, v.lo, mask_lane));
  } else {
    return __shfl_xor_sync(kFullMask, v, mask_lane);
  }
}

template <typename InvT>
__device__ __forceinline__ InvT inv_warp_sum(InvT v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = inv_add(v, inv_shfl_xor(v, offset));
  }
  return v;
}

__device__ __forceinline__ void atomic_add_f64_se(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 600)
  atomicAdd(addr, val);
#else
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

__device__ __forceinline__ std::size_t upair_index_se(std::size_t a, std::size_t b, std::size_t ne) {
  return (a * (2 * ne - 1 - a)) / 2 + (b - a - 1);
}

__device__ __forceinline__ void unpack_upair_se(std::size_t p, std::size_t ne, std::size_t& i_out, std::size_t& j_out) {
  nf_attn_fast::unpack_upair_fast_dev(p, ne, i_out, j_out);
}

__host__ __device__ __forceinline__ std::size_t align_up_se(std::size_t x, std::size_t a = 8) {
  return (x + (a - 1)) & ~(a - 1);
}

template <int KernelTag, typename T, typename KernelFn>
inline bool configure_se_smem(const CudaContext& ctx, KernelFn kernel, std::size_t smem_bytes) {
  return configure_kernel_smem(ctx, kernel, smem_bytes, true);
}

template <typename T>
__device__ __forceinline__ void rbf_shell_params_se(int m, T& mu, T& inv_sig2) {
  switch (m) {
    case 0: {
      constexpr T s = T(0.25);
      mu = T(0.30);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 1: {
      constexpr T s = T(0.28);
      mu = T(0.50);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 2: {
      constexpr T s = T(0.32);
      mu = T(0.75);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 3: {
      constexpr T s = T(0.38);
      mu = T(1.05);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 4: {
      constexpr T s = T(0.45);
      mu = T(1.40);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 5: {
      constexpr T s = T(0.52);
      mu = T(1.80);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 6: {
      constexpr T s = T(0.62);
      mu = T(2.30);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 7: {
      constexpr T s = T(0.72);
      mu = T(2.90);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 8: {
      constexpr T s = T(0.85);
      mu = T(3.60);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 9: {
      constexpr T s = T(1.00);
      mu = T(4.40);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    case 10: {
      constexpr T s = T(1.15);
      mu = T(5.40);
      inv_sig2 = T(1) / (s * s);
      break;
    }
    default: {
      constexpr T s = T(1.35);
      mu = T(6.60);
      inv_sig2 = T(1) / (s * s);
      break;
    }
  }
}

template <typename T>
__device__ __forceinline__ T eval_rbf_single_se(int k, T u) {
  if (k == 0)
    return T(1);
  if (k <= static_cast<int>(kNumRbfShells)) {
    constexpr T kC2 = static_cast<T>(kRbfCoreC * kRbfCoreC);
    const T u_c2 = u + kC2;
    const T inv_s = se_rsqrt(u_c2);
    const T s = u_c2 * inv_s;
    T mu = T(0), inv_sig2 = T(0);
    rbf_shell_params_se<T>(k - 1, mu, inv_sig2);
    const T ds = s - mu;
    return se_exp(static_cast<T>(-0.5) * inv_sig2 * ds * ds);
  }
  const int m = k - 13;
  const T a = (m == 0) ? T(0.30) : ((m == 1) ? T(0.50) : T(1.00));
  const T q = u + a * a;
  if (m == 1)
    return T(1) / q;
  return se_rsqrt(q);
}

template <typename T>
__device__ __forceinline__ void eval_rbf16_se(T u, T out[16]) {
  out[0] = T(1);
  constexpr T kC2 = static_cast<T>(kRbfCoreC * kRbfCoreC);
  const T u_c2 = u + kC2;
  const T s = u_c2 * se_rsqrt(u_c2);
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    T mu = T(0), inv_sig2 = T(0);
    rbf_shell_params_se<T>(m, mu, inv_sig2);
    const T ds = s - mu;
    out[1 + m] = se_exp(static_cast<T>(-0.5) * inv_sig2 * ds * ds);
  }
  out[13] = se_rsqrt(u + static_cast<T>(0.09));
  out[14] = T(1) / (u + static_cast<T>(0.25));
  out[15] = se_rsqrt(u + static_cast<T>(1.00));
}

template <typename T>
__device__ __forceinline__ T se_rescale_s_dev(T r) {
  constexpr T kThresh = std::is_same_v<T, float> ? static_cast<T>(0.18) : static_cast<T>(1e-4);
  if (r < kThresh) {
    T s = static_cast<T>(1.0 / 11.0);
    s = static_cast<T>(-1.0 / 10.0) + r * s;
    s = static_cast<T>(1.0 / 9.0) + r * s;
    s = static_cast<T>(-1.0 / 8.0) + r * s;
    s = static_cast<T>(1.0 / 7.0) + r * s;
    s = static_cast<T>(-1.0 / 6.0) + r * s;
    s = static_cast<T>(1.0 / 5.0) + r * s;
    s = static_cast<T>(-1.0 / 4.0) + r * s;
    s = static_cast<T>(1.0 / 3.0) + r * s;
    s = static_cast<T>(-1.0 / 2.0) + r * s;
    return T(1) + r * s;
  }
  return se_log1p(r) / r;
}

// =============================================================================
// 1. Packing, 1e Backbone & Base Attention Kernels
// =============================================================================

struct SePairWeightOffsets {
  std::size_t off[16];
};

template <typename T>
__global__ void se_pack_pair_weights_kernel(const T* P,
                                            SePairWeightOffsets offs,
                                            std::size_t n_pair_layers,
                                            std::size_t H,
                                            T* dst_32_x_htot) {
  const std::size_t h_tot = n_pair_layers * H;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= kPairFeatDim * h_tot)
    return;
  const std::size_t m = idx / h_tot;
  const std::size_t col = idx % h_tot;
  const std::size_t l = col / H;
  const std::size_t h = col % H;
  dst_32_x_htot[idx] = P[offs.off[l] + m * H + h];
}

template <typename T>
__global__ void se_pack_qkv_weights_kernel(std::size_t rows,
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
  if (idx >= rows * total_cols)
    return;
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
__global__ void se_cast_to_f64_kernel(std::size_t n, const T* src, double* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = static_cast<double>(src[idx]);
}

template <typename T>
__global__ void se_build_1e_feat_rae_base_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t na,
                                                 bool rescale_inputs,
                                                 const T* d_R,
                                                 const T* d_atoms,
                                                 const T* d_spins,
                                                 T* r_ae_out,
                                                 T* feat_out) {
  const std::size_t d1 = 4 * na;
  const std::size_t d_in = d1 + 1;
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne)
    return;
  const std::size_t i = bi % ne;
  T* dst_row = feat_out + bi * d_in;
  dst_row[d1] = d_spins[i];
  if (na == 0)
    return;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  for (std::size_t I = 0; I < na; ++I) {
    const T* aI = d_atoms + I * 3;
    const T ux = rix - aI[0];
    const T uy = riy - aI[1];
    const T uz = riz - aI[2];
    const double ux_d = static_cast<double>(ux);
    const double uy_d = static_cast<double>(uy);
    const double uz_d = static_cast<double>(uz);
    const double r_d = sqrt(ux_d * ux_d + uy_d * uy_d + uz_d * uz_d);
    const T r = static_cast<T>(r_d);
    if (r_ae_out != nullptr)
      r_ae_out[bi * na + I] = r;
    T* dst = dst_row + I * 4;
    if (!rescale_inputs) {
      dst[0] = r;
      dst[1] = ux;
      dst[2] = uy;
      dst[3] = uz;
    } else {
      const double s_d = se_rescale_s_dev<double>(r_d);
      dst[0] = static_cast<T>(log1p(r_d));
      dst[1] = static_cast<T>(ux_d * s_d);
      dst[2] = static_cast<T>(uy_d * s_d);
      dst[3] = static_cast<T>(uz_d * s_d);
    }
  }
}

template <typename T>
__global__ void se_build_1e_feat_rae_moves_kernel(std::size_t Q_c,
                                                  std::size_t q0,
                                                  std::size_t na,
                                                  bool rescale_inputs,
                                                  const int* d_group_elec,
                                                  const int* d_move_group,
                                                  const T* d_move_pos_3,
                                                  const T* d_atoms,
                                                  const T* d_spins,
                                                  T* r_ae_out,
                                                  T* feat_out) {
  const std::size_t d1 = 4 * na;
  const std::size_t d_in = d1 + 1;
  const std::size_t ql = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ql >= Q_c)
    return;
  const std::size_t q = q0 + ql;
  const int g = d_move_group[q];
  const int e = d_group_elec[g];
  T* dst_row = feat_out + ql * d_in;
  dst_row[d1] = d_spins[e];
  if (na == 0)
    return;
  const T* ri = d_move_pos_3 + q * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  for (std::size_t I = 0; I < na; ++I) {
    const T* aI = d_atoms + I * 3;
    const T ux = rix - aI[0];
    const T uy = riy - aI[1];
    const T uz = riz - aI[2];
    const double ux_d = static_cast<double>(ux);
    const double uy_d = static_cast<double>(uy);
    const double uz_d = static_cast<double>(uz);
    const double r_d = sqrt(ux_d * ux_d + uy_d * uy_d + uz_d * uz_d);
    const T r = static_cast<T>(r_d);
    if (r_ae_out != nullptr)
      r_ae_out[ql * na + I] = r;
    T* dst = dst_row + I * 4;
    if (!rescale_inputs) {
      dst[0] = r;
      dst[1] = ux;
      dst[2] = uy;
      dst[3] = uz;
    } else {
      const double s_d = se_rescale_s_dev<double>(r_d);
      dst[0] = static_cast<T>(log1p(r_d));
      dst[1] = static_cast<T>(ux_d * s_d);
      dst[2] = static_cast<T>(uy_d * s_d);
      dst[3] = static_cast<T>(uz_d * s_d);
    }
  }
}

template <typename T>
__global__ void se_tanh_bias_kernel(const T* lin, const T* bias, T* out, std::size_t rows, std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  out[idx] = se_tanh(lin[idx] + bias[idx % cols]);
}

template <typename T>
__global__ void se_fused_tanh_res_g0_rmsnorm_kernel(const T* x_in,
                                                    const T* z_lin,
                                                    const T* z_bias,
                                                    const T* g0,
                                                    const T* g0_scale,
                                                    const T* norm_scale,
                                                    T* out,
                                                    std::size_t rows,
                                                    std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (row >= rows || C == 0)
    return;

  const std::size_t base = row * C;
  T ms = T(0);
  if (C <= 256) {
    T pre_r[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(k) * 32;
      if (c < C) {
        const T th = se_tanh(z_lin[base + c] + z_bias[c]);
        T pre = x_in[base + c] + th;
        if (g0_scale != nullptr && g0 != nullptr) {
          pre = se_fma(g0_scale[c], g0[base + c], pre);
        }
        pre_r[k] = pre;
        if (norm_scale == nullptr) {
          out[base + c] = pre;
        } else {
          ms = se_fma(pre, pre, ms);
        }
      }
    }
    if (norm_scale == nullptr)
      return;
    const T s = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(k) * 32;
      if (c < C) {
        out[base + c] = norm_scale[c] * pre_r[k] * s;
      }
    }
  } else {
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T th = se_tanh(z_lin[base + c] + z_bias[c]);
      T pre = x_in[base + c] + th;
      if (g0_scale != nullptr && g0 != nullptr) {
        pre = se_fma(g0_scale[c], g0[base + c], pre);
      }
      out[base + c] = pre;
      if (norm_scale != nullptr)
        ms = se_fma(pre, pre, ms);
    }
    if (norm_scale == nullptr)
      return;
    const T s = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      out[base + c] = norm_scale[c] * out[base + c] * s;
    }
  }
}

template <typename T>
__global__ void se_rmsnorm_warp_kernel(const T* X, const T* scale, T* Y, std::size_t rows, std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (row >= rows || C == 0)
    return;

  const T* xr = X + row * C;
  T* yr = Y + row * C;
  T ms = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T v = xr[c];
    ms = se_fma(v, v, ms);
  }
  const T s = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    yr[c] = scale[c] * xr[c] * s;
  }
}

template <typename T>
__global__ void se_build_upair_rbf_base_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t n_upairs,
                                               const T* d_R,
                                               const T* d_spins,
                                               T* pair_f_u_out,
                                               std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t up_tot = idx >> 5;
  if (up_tot >= B_c * n_upairs)
    return;
  const int m = static_cast<int>(idx & 31);
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_offset + (up_tot % n_upairs);
  std::size_t i = 0, j = 0;
  unpack_upair_se(up, ne, i, j);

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
  pair_f_u_out[idx] = eval_rbf_single_se<T>(k, u);
}

// Base attention kernel (1 warp per `(b, h, i)`), optionally writing exact logits `logits_out[b, h, i, j]`
// and unnormalized softmax state `(m_out, S_out, O_unnorm_out)` for O(ne * d_a) Stage B.3 updates!
template <typename T>
__global__ void se_base_biased_attn_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t H,
                                           std::size_t qk_dim,
                                           std::size_t v_dim,
                                           const T* Q,
                                           const T* K,
                                           const T* V,
                                           const T* b_u_all,
                                           std::size_t bias_ld,
                                           std::size_t bias_col0,
                                           T* out,
                                           bool accum_out,
                                           T* logits_out,
                                           std::size_t q_ld,
                                           std::size_t k_ld,
                                           std::size_t v_ld,
                                           T* m_out = nullptr,
                                           T* S_out = nullptr,
                                           T* O_unnorm_out = nullptr) {
  __shared__ T s_qi[4][64];
  extern __shared__ unsigned char smem_raw[];
  T* s_base = reinterpret_cast<T*>(smem_raw);

  const int w = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(w);
  if (idx >= B_c * H * ne)
    return;

  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_v = H * v_dim;
  const T* qi_g = Q + (b * ne + i) * q_ld + h * qk_dim;
  if (qk_dim <= 64) {
    for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
      s_qi[w][m] = qi_g[m];
    }
  }
  __syncwarp();

  T* s_w = s_base + static_cast<std::size_t>(w) * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t h_col = bias_col0 + h;

  T max_z = se_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kj = K + (b * ne + j) * k_ld + h * qk_dim;
    T z = T(0);
    if (j != i && b_u_all != nullptr) {
      const std::size_t a = (i < j) ? i : j;
      const std::size_t b_e = (i < j) ? j : i;
      const std::size_t up = upair_index_se(a, b_e, ne);
      z = b_u_all[(b * n_upairs + up) * bias_ld + h_col];
    }
    if (qk_dim <= 64) {
      for (std::size_t m = 0; m < qk_dim; ++m)
        z = se_fma(s_qi[w][m], kj[m], z);
    } else {
      for (std::size_t m = 0; m < qk_dim; ++m)
        z = se_fma(qi_g[m], kj[m], z);
    }
    if (logits_out != nullptr) {
      logits_out[((b * H + h) * ne + i) * ne + j] = z;
    }
    s_w[j] = z;
    if (z > max_z)
      max_z = z;
  }
  max_z = warp_max_se<T>(max_z);

  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = se_exp(s_w[j] - max_z);
    s_w[j] = e;
    sum_e += e;
  }
  const T s_tot = warp_sum_se<T>(sum_e);
  const T inv_s = T(1) / s_tot;
  if (lane == 0) {
    if (m_out != nullptr)
      m_out[(b * H + h) * ne + i] = max_z;
    if (S_out != nullptr)
      S_out[(b * H + h) * ne + i] = s_tot;
  }
  const bool save_unnorm = (O_unnorm_out != nullptr);
  if (!save_unnorm) {
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      s_w[j] *= inv_s;
    }
  }
  __syncwarp();

  T* oi = out + (b * ne + i) * d_v + h * v_dim;
  T* ou = save_unnorm ? (O_unnorm_out + (b * ne + i) * d_v + h * v_dim) : nullptr;
  const T post_sc = save_unnorm ? inv_s : T(1);
  if (v_dim <= 16) {
    const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
    const std::size_t sub_lane = static_cast<std::size_t>(lane & 15);
    T acc = T(0);
    if (sub_lane < v_dim) {
      for (std::size_t j = sub_id; j < ne; j += 2) {
        acc = se_fma(s_w[j], V[(b * ne + j) * v_ld + h * v_dim + sub_lane], acc);
      }
    }
    acc += __shfl_xor_sync(kFullMask, acc, 16);
    if (sub_id == 0 && sub_lane < v_dim) {
      if (ou != nullptr)
        ou[sub_lane] = acc;
      const T v = acc * post_sc;
      oi[sub_lane] = accum_out ? (oi[sub_lane] + v) : v;
    }
  } else if (v_dim == 64) {
    const std::size_t d0 = static_cast<std::size_t>(lane);
    const std::size_t d1 = d0 + 32;
    T acc0 = T(0), acc1 = T(0);
    const T* vh = V + (b * ne) * v_ld + h * 64;
    std::size_t j = 0;
    for (; j + 3 < ne; j += 4) {
      const T w0 = s_w[j + 0], w1 = s_w[j + 1], w2 = s_w[j + 2], w3 = s_w[j + 3];
      const T* v0 = vh + (j + 0) * v_ld;
      const T* v1 = vh + (j + 1) * v_ld;
      const T* v2 = vh + (j + 2) * v_ld;
      const T* v3 = vh + (j + 3) * v_ld;
      acc0 = se_fma(w0, v0[d0], se_fma(w1, v1[d0], se_fma(w2, v2[d0], se_fma(w3, v3[d0], acc0))));
      acc1 = se_fma(w0, v0[d1], se_fma(w1, v1[d1], se_fma(w2, v2[d1], se_fma(w3, v3[d1], acc1))));
    }
    for (; j < ne; ++j) {
      const T wj = s_w[j];
      const T* vj = vh + j * v_ld;
      acc0 = se_fma(wj, vj[d0], acc0);
      acc1 = se_fma(wj, vj[d1], acc1);
    }
    if (ou != nullptr) {
      ou[d0] = acc0;
      ou[d1] = acc1;
    }
    const T o0 = acc0 * post_sc;
    const T o1 = acc1 * post_sc;
    oi[d0] = accum_out ? (oi[d0] + o0) : o0;
    oi[d1] = accum_out ? (oi[d1] + o1) : o1;
  } else {
    for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
      T acc = T(0);
      for (std::size_t j = 0; j < ne; ++j) {
        acc = se_fma(s_w[j], V[(b * ne + j) * v_ld + h * v_dim + d], acc);
      }
      if (ou != nullptr)
        ou[d] = acc;
      const T v = acc * post_sc;
      oi[d] = accum_out ? (oi[d] + v) : v;
    }
  }
}

template <typename T>
__global__ void se_deinterleave_spins_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t ns0,
                                             std::size_t s1,
                                             std::size_t ns1,
                                             std::size_t d_in,
                                             const T* src,
                                             T* dst_spin) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_in)
    return;
  const std::size_t c = idx % d_in;
  const std::size_t bi = idx / d_in;
  const std::size_t b = bi / ne;
  const std::size_t ig = bi % ne;
  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t dst_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  dst_spin[dst_row * d_in + c] = src[idx];
}

// Compute base `env_lr_base[B_c, K, ne, rank]` and `P_base[B_c, K, ne, rank]` for active state `k_base`.
template <typename T>
__global__ void se_base_env_plr_kernel(std::size_t B_c,
                                       std::size_t ne,
                                       std::size_t na,
                                       std::size_t ns0,
                                       std::size_t s1,
                                       std::size_t ns1,
                                       std::size_t k_base,
                                       std::size_t K,
                                       std::size_t k_tot,
                                       std::size_t rank,
                                       bool null_lr,
                                       const T* pi0,
                                       const T* sig0,
                                       const T* pi1,
                                       const T* sig1,
                                       const T* r_ae_all,
                                       const T* olr_spin,
                                       T* env_lr_out,
                                       T* plr_out) {
  const std::size_t mr_act = K * rank;
  const std::size_t mr_full = k_tot * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * mr_act)
    return;
  const std::size_t col_act = idx % mr_act;
  const std::size_t bi = idx / mr_act;
  const std::size_t b = bi / ne;
  const std::size_t ig = bi % ne;
  const std::size_t k = col_act / rank;
  const std::size_t r = col_act % rank;
  const std::size_t col_full = (k_base + k) * rank + r;

  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t src_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  const T lv = olr_spin[src_row * mr_act + col_act];
  double ev = 1.0;
  if (!null_lr) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + bi * na;
    ev = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * mr_full + col_full;
      ev = fma(static_cast<double>(pi[pm]), exp(-static_cast<double>(sig[pm]) * static_cast<double>(r_ae[I])), ev);
    }
  }
  const std::size_t dst = ((b * K + k) * ne + ig) * rank + r;
  env_lr_out[dst] = static_cast<T>(ev);
  if (plr_out != nullptr)
    plr_out[dst] = static_cast<T>(static_cast<double>(lv) * ev);
}

// Compute base `A_1e_base[B_c, K, ne, ne]` (in `T`) and optionally `M_base_f64[B_c, K, ne, ne]`.
template <typename T>
__global__ void se_base_a1e_and_m_f64_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t na,
                                             std::size_t ns0,
                                             std::size_t s1,
                                             std::size_t ns1,
                                             std::size_t k_base,
                                             std::size_t K,
                                             std::size_t k_tot,
                                             std::size_t rank,
                                             bool null_1e,
                                             const T* o1_spin,
                                             const T* bias0,
                                             const T* bias1,
                                             const T* pi0,
                                             const T* sig0,
                                             const T* pi1,
                                             const T* sig1,
                                             const T* r_ae_all,
                                             const T* plr_in,
                                             const T* v_active,
                                             T* a1e_out,
                                             double* m_f64_out) {
  const std::size_t m1_act = K * ne;
  const std::size_t m1_full = k_tot * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * K * ne * ne)
    return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t ig = rem % ne;
  rem /= ne;
  const std::size_t k = rem % K;
  const std::size_t b = rem / K;

  const std::size_t col_act = k * ne + j;
  const std::size_t col_full = (k_base + k) * ne + j;
  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t src_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  const T* bias = ch1 ? bias1 : bias0;
  const double lv = static_cast<double>(o1_spin[src_row * m1_act + col_act]) +
                    (bias != nullptr ? static_cast<double>(bias[col_full]) : 0.0);
  double ev = 1.0;
  if (!null_1e) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + (b * ne + ig) * na;
    ev = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * m1_full + col_full;
      ev = fma(static_cast<double>(pi[pm]), exp(-static_cast<double>(sig[pm]) * static_cast<double>(r_ae[I])), ev);
    }
  }
  const T a1e_val = static_cast<T>(lv * ev);
  a1e_out[idx] = a1e_val;

  if (m_f64_out != nullptr) {
    double acc = static_cast<double>(a1e_val);
    const T* p_row = plr_in + ((b * K + k) * ne + ig) * rank;
    const T* v_k = v_active + k * rank * ne;
    for (std::size_t r = 0; r < rank; ++r) {
      acc = fma(static_cast<double>(p_row[r]), static_cast<double>(v_k[r * ne + j]), acc);
    }
    m_f64_out[idx] = acc;
  }
}

// =============================================================================
// 2. Exact FP64 Base Matrix Inversion + Condition Guard
// =============================================================================

static __global__ void se_block_slogdet_inv_cond_f64_kernel(std::size_t M_mats,
                                                            std::size_t N,
                                                            const double* A_mats,
                                                            double cond_limit,
                                                            double* signs_out,
                                                            double* logdets_out,
                                                            double* inv_out,
                                                            std::uint8_t* det_bad_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const std::size_t nn = N * N;

  extern __shared__ unsigned char smem_raw[];
  double* s_max = reinterpret_cast<double*>(smem_raw);
  int* s_idx = reinterpret_cast<int*>(s_max + 8);
  int* s_sign = s_idx + 8;
  int* s_sing = s_sign + 1;
  int* piv = s_sing + 1;
  double* lu = reinterpret_cast<double*>(smem_raw + 640);
  double* work = lu + nn;

  const double* src = A_mats + m * nn;
  double loc_max_a = 0.0;
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
    const double v = src[i];
    lu[i] = v;
    const double av = fabs(v);
    if (av > loc_max_a)
      loc_max_a = av;
  }
  loc_max_a = warp_max_se<double>(loc_max_a);
  if (lane == 0)
    s_max[warp_id] = loc_max_a;
  for (std::size_t i = static_cast<std::size_t>(tid); i < N; i += 256) {
    piv[i] = static_cast<int>(i);
  }
  if (tid == 0) {
    *s_sign = 1;
    *s_sing = 0;
  }
  __syncthreads();

  __shared__ double s_max_a_final;
  if (tid == 0) {
    double ma = s_max[0];
    for (int w = 1; w < 8; ++w) {
      if (s_max[w] > ma)
        ma = s_max[w];
    }
    s_max_a_final = ma;
  }
  __syncthreads();

  for (std::size_t k = 0; k < N; ++k) {
    double best_v = -1.0;
    int best_r = static_cast<int>(k);
    for (std::size_t r = k + static_cast<std::size_t>(tid); r < N; r += 256) {
      const double v = fabs(lu[r * N + k]);
      if (v > best_v) {
        best_v = v;
        best_r = static_cast<int>(r);
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const double ov = __shfl_xor_sync(kFullMask, best_v, off);
      const int orow = __shfl_xor_sync(kFullMask, best_r, off);
      if (ov > best_v || (ov == best_v && orow < best_r)) {
        best_v = ov;
        best_r = orow;
      }
    }
    if (lane == 0) {
      s_max[warp_id] = best_v;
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
      if (!(gmax >= 1.0e-300)) {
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

    if (*s_sing) {
      if (tid == 0) {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
        det_bad_out[m] = 1;
      }
      double* dst = inv_out + m * nn;
      for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256)
        dst[i] = 0.0;
      return;
    }

    const std::size_t p_row = static_cast<std::size_t>(s_idx[0]);
    if (p_row != k) {
      for (std::size_t c = static_cast<std::size_t>(tid); c < N; c += 256) {
        const double tmp = lu[k * N + c];
        lu[k * N + c] = lu[p_row * N + c];
        lu[p_row * N + c] = tmp;
      }
      __syncthreads();
    }

    const double diag = lu[k * N + k];
    if (tid == 0 && diag < 0.0)
      *s_sign = -(*s_sign);
    const double inv_d = 1.0 / diag;
    for (std::size_t r = k + 1 + static_cast<std::size_t>(tid); r < N; r += 256) {
      lu[r * N + k] *= inv_d;
    }
    __syncthreads();

    for (std::size_t r = k + 1 + static_cast<std::size_t>(warp_id); r < N; r += 8) {
      const double f = lu[r * N + k];
      for (std::size_t c = k + 1 + static_cast<std::size_t>(lane); c < N; c += 32) {
        lu[r * N + c] = fma(-f, lu[k * N + c], lu[r * N + c]);
      }
    }
    __syncthreads();
  }

  double ld_loc = 0.0;
  for (std::size_t k = static_cast<std::size_t>(tid); k < N; k += 256) {
    ld_loc += log(fabs(lu[k * N + k]));
  }
  ld_loc = warp_sum_se<double>(ld_loc);
  if (lane == 0)
    s_max[warp_id] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w)
      s += s_max[w];
    signs_out[m] = static_cast<double>(*s_sign);
    logdets_out[m] = s;
    s_max[0] = s;
  }

  // Solve L U X = I in parallel across all 256 threads (all 8 warps active!).
  // Step 1: Initialize `work = I`
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
    work[i] = ((i / N) == (i % N)) ? 1.0 : 0.0;
  }
  __syncthreads();
  // Step 2: Forward solve `L Y = I` (outer k = 0..N-2, inner parallel over r > k, c <= k)
  for (std::size_t k = 0; k + 1 < N; ++k) {
    for (std::size_t r = k + 1 + static_cast<std::size_t>(warp_id); r < N; r += 8) {
      const double f = lu[r * N + k];
      for (std::size_t c = static_cast<std::size_t>(lane); c <= k; c += 32) {
        work[r * N + c] = fma(-f, work[k * N + c], work[r * N + c]);
      }
    }
    __syncthreads();
  }
  // Step 3: Backward solve `U X = Y` (outer k = N-1..0, inner parallel over r < k, c in [0, N))
  for (std::size_t k = N; k-- > 0;) {
    const double inv_u = 1.0 / lu[k * N + k];
    for (std::size_t c = static_cast<std::size_t>(tid); c < N; c += 256) {
      work[k * N + c] *= inv_u;
    }
    __syncthreads();
    if (k > 0) {
      for (std::size_t r = static_cast<std::size_t>(warp_id); r < k; r += 8) {
        const double f = lu[r * N + k];
        for (std::size_t c = static_cast<std::size_t>(lane); c < N; c += 32) {
          work[r * N + c] = fma(-f, work[k * N + c], work[r * N + c]);
        }
      }
      __syncthreads();
    }
  }

  double* dst = inv_out + m * nn;
  double loc_max_inv = 0.0;
  int loc_bad_num = 0;
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
    const double v = work[i];
    dst[(i / N) * N + piv[i % N]] = v;
    if (!isfinite(v)) {
      loc_bad_num = 1;
    } else {
      const double av = fabs(v);
      if (av > loc_max_inv)
        loc_max_inv = av;
    }
  }
  loc_max_inv = warp_max_se<double>(loc_max_inv);
  const int warp_bad = (__ballot_sync(kFullMask, loc_bad_num != 0) != 0) ? 1 : 0;
  if (lane == 0) {
    s_max[warp_id] = loc_max_inv;
    s_idx[warp_id] = warp_bad;
  }
  __syncthreads();
  if (tid == 0) {
    double mi = s_max[0];
    int any_b = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_max[w] > mi)
        mi = s_max[w];
      any_b |= s_idx[w];
    }
    const double ld = logdets_out[m];
    const bool bad = (any_b != 0) || !isfinite(ld) || (s_max_a_final * mi > cond_limit);
    det_bad_out[m] = bad ? 1 : 0;
  }
}

// Large-matrix (`ne > 79`) cuBLAS FP64 LU + inverse helpers
static __global__ void se_transpose_f64_kernel(std::size_t n, const double* src, double* dst, const double* signs_opt) {
  __shared__ double tile[32][33];
  const std::size_t m = blockIdx.z;
  const std::size_t offset = m * n * n;
  const std::size_t x = blockIdx.x * 32 + threadIdx.x;
  const std::size_t y = blockIdx.y * 32 + threadIdx.y;
  const bool singular = (signs_opt != nullptr && signs_opt[m] == 0.0);
  for (int j = 0; j < 32; j += 8) {
    if (x < n && y + j < n) {
      tile[threadIdx.y + j][threadIdx.x] = singular ? 0.0 : src[offset + (y + j) * n + x];
    }
  }
  __syncthreads();
  const std::size_t ox = blockIdx.y * 32 + threadIdx.x;
  const std::size_t oy = blockIdx.x * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8) {
    if (ox < n && oy + j < n) {
      dst[offset + (oy + j) * n + ox] = tile[threadIdx.x][threadIdx.y + j];
    }
  }
}

static __global__ void se_make_ptrs_kernel(std::size_t count,
                                           std::size_t stride,
                                           double* lu,
                                           double** lu_ptrs,
                                           double* inv,
                                           double** inv_ptrs) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= count)
    return;
  lu_ptrs[m] = lu + m * stride;
  inv_ptrs[m] = inv + m * stride;
}

static __global__ void se_slogdet_from_cublas_lu_kernel(std::size_t count,
                                                        int n,
                                                        const double* lu,
                                                        const int* pivots,
                                                        const int* info,
                                                        double* signs,
                                                        double* logs) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= count)
    return;
  const double* a = lu + m * static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
  const int* pivot = pivots + m * static_cast<std::size_t>(n);
  double sign = (info[m] == 0) ? 1.0 : 0.0;
  double log_abs = 0.0;
  for (int i = 0; i < n && sign != 0.0; ++i) {
    const double diag = a[static_cast<std::size_t>(i) * n + i];
    const double mag = fabs(diag);
    if (!(mag >= 1.0e-300)) {
      sign = 0.0;
      break;
    }
    if ((pivot[i] != i + 1) != (diag < 0.0))
      sign = -sign;
    log_abs += log(mag);
  }
  signs[m] = sign;
  logs[m] = (sign == 0.0) ? -INFINITY : log_abs;
}

static __global__ void se_make_inv_rhs_kernel(int n,
                                              const int* pivots,
                                              const double* signs,
                                              int* permutation,
                                              double* rhs) {
  const std::size_t m = blockIdx.x;
  int* rows = permutation + m * static_cast<std::size_t>(n);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    rows[i] = i;
  __syncthreads();
  if (threadIdx.x == 0 && signs[m] != 0.0) {
    for (int i = 0; i < n; ++i) {
      const int target = pivots[m * static_cast<std::size_t>(n) + i] - 1;
      const int prev = rows[i];
      rows[i] = rows[target];
      rows[target] = prev;
    }
  }
  __syncthreads();
  const std::size_t nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
  for (std::size_t idx = threadIdx.x; idx < nn; idx += blockDim.x) {
    rhs[m * nn + idx] = (rows[idx % n] == static_cast<int>(idx / n)) ? 1.0 : 0.0;
  }
}

static __global__ void se_check_cond_f64_kernel(std::size_t M_mats,
                                                std::size_t nn,
                                                const double* A_orig,
                                                const double* A_inv,
                                                const double* signs,
                                                const double* logdets,
                                                double cond_limit,
                                                std::uint8_t* det_bad_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ double s_ma[8], s_mi[8];
  __shared__ int s_nb[8];
  double ma = 0.0, mi = 0.0;
  int nb = 0;
  const double* a = A_orig + m * nn;
  const double* iv = A_inv + m * nn;
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
    const double va = a[i];
    const double vi = iv[i];
    if (!isfinite(va) || !isfinite(vi))
      nb = 1;
    else {
      if (fabs(va) > ma)
        ma = fabs(va);
      if (fabs(vi) > mi)
        mi = fabs(vi);
    }
  }
  ma = warp_max_se<double>(ma);
  mi = warp_max_se<double>(mi);
  const int wb = (__ballot_sync(kFullMask, nb != 0) != 0) ? 1 : 0;
  if (lane == 0) {
    s_ma[wid] = ma;
    s_mi[wid] = mi;
    s_nb[wid] = wb;
  }
  __syncthreads();
  if (tid == 0) {
    double gma = s_ma[0], gmi = s_mi[0];
    int gb = s_nb[0];
    for (int w = 1; w < 8; ++w) {
      if (s_ma[w] > gma)
        gma = s_ma[w];
      if (s_mi[w] > gmi)
        gmi = s_mi[w];
      gb |= s_nb[w];
    }
    const bool bad = (signs[m] == 0.0) || !isfinite(logdets[m]) || (gb != 0) || (gma * gmi > cond_limit);
    det_bad_out[m] = bad ? 1 : 0;
  }
}

inline void launch_se_fp64_slogdet_inv_cond(CudaContext& ctx,
                                            DeviceArena& arena,
                                            std::size_t M_mats,
                                            std::size_t ne,
                                            const double* d_M_f64,
                                            double cond_limit,
                                            double* d_signs,
                                            double* d_logdets,
                                            double* d_Minv_f64,
                                            std::uint8_t* d_det_bad) {
  if (M_mats == 0)
    return;
  const std::size_t smem_need = 640 + 2 * ne * ne * sizeof(double);
  if (ne <= 79 && configure_se_smem<0, double>(ctx, se_block_slogdet_inv_cond_f64_kernel, smem_need)) {
    se_block_slogdet_inv_cond_f64_kernel<<<static_cast<unsigned int>(M_mats), 256, smem_need, ctx.stream()>>>(
        M_mats, ne, d_M_f64, cond_limit, d_signs, d_logdets, d_Minv_f64, d_det_bad);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  DeviceArenaScope scratch(arena);
  const std::size_t nn = ne * ne;
  double* lu = arena.alloc<double>(M_mats * nn);
  double* solved = arena.alloc<double>(M_mats * nn);
  double** lu_ptrs = arena.alloc<double*>(M_mats);
  double** inv_ptrs = arena.alloc<double*>(M_mats);
  int* pivots = arena.alloc<int>(M_mats * ne);
  int* info = arena.alloc<int>(M_mats);
  int* perm = arena.alloc<int>(M_mats * ne);
  const int dim = static_cast<int>(ne);

  const dim3 block(32, 8);
  const unsigned int tiles = static_cast<unsigned int>((ne + 31) / 32);
  auto transpose = [&](const double* src, double* dst, const double* s_mask) {
    for (std::size_t off = 0; off < M_mats; off += 65535) {
      const auto cnt = static_cast<unsigned int>(std::min<std::size_t>(M_mats - off, 65535));
      se_transpose_f64_kernel<<<dim3(tiles, tiles, cnt), block, 0, ctx.stream()>>>(ne, src + off * nn, dst + off * nn,
                                                                                   s_mask ? s_mask + off : nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };

  transpose(d_M_f64, lu, nullptr);
  const unsigned int blks = static_cast<unsigned int>((M_mats + 127) / 128);
  se_make_ptrs_kernel<<<blks, 128, 0, ctx.stream()>>>(M_mats, nn, lu, lu_ptrs, solved, inv_ptrs);
  FERMINET_CUDA_LAUNCH_CHECK();
  FERMINET_CUBLAS_CHECK(cublasDgetrfBatched(ctx.cublas(), dim, lu_ptrs, dim, pivots, info, static_cast<int>(M_mats)));
  se_slogdet_from_cublas_lu_kernel<<<blks, 128, 0, ctx.stream()>>>(M_mats, dim, lu, pivots, info, d_signs, d_logdets);
  FERMINET_CUDA_LAUNCH_CHECK();
  se_make_inv_rhs_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(dim, pivots, d_signs, perm,
                                                                                      solved);
  FERMINET_CUDA_LAUNCH_CHECK();
  const double one = 1.0;
  FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                           CUBLAS_DIAG_UNIT, dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim,
                                           static_cast<int>(M_mats)));
  FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                           CUBLAS_DIAG_NON_UNIT, dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim,
                                           static_cast<int>(M_mats)));
  transpose(solved, d_Minv_f64, d_signs);
  se_check_cond_f64_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
      M_mats, nn, d_M_f64, d_Minv_f64, d_signs, d_logdets, cond_limit, d_det_bad);
  FERMINET_CUDA_LAUNCH_CHECK();
}

static __global__ void se_reduce_walker_fallback_kernel(std::size_t B_c,
                                                        std::size_t K,
                                                        const std::uint8_t* det_bad,
                                                        std::uint8_t* walker_fb_out) {
  const std::size_t w = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (w >= B_c)
    return;
  std::uint8_t any = 0;
  for (std::size_t k = 0; k < K; ++k) {
    if (det_bad[w * K + k] != 0) {
      any = 1;
      break;
    }
  }
  walker_fb_out[w] = any;
}

// =============================================================================
// 3. Base Jastrow Per-Electron Cache (`j_tot_base[B_c]` & `j_e_base[B_c, ne]`)
// =============================================================================

template <typename T>
__global__ void se_build_nj_pctx_upair_base_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t n_upairs,
                                                   std::size_t d_u,
                                                   const T* pair_f_u,
                                                   const T* u_ctx,
                                                   T* pctx_u_out,
                                                   std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  if (idx >= B_c * n_upairs * pair_in)
    return;
  const std::size_t c = idx % pair_in;
  const std::size_t up_tot = idx / pair_in;
  if (c < kPairFeatDim) {
    pctx_u_out[idx] = pair_f_u[up_tot * kPairFeatDim + c];
    return;
  }
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_offset + (up_tot % n_upairs);
  std::size_t i = 0, j = 0;
  unpack_upair_se(up, ne, i, j);
  if (c < kPairFeatDim + d_u) {
    const std::size_t uc = c - kPairFeatDim;
    pctx_u_out[idx] = T(0.5) * (u_ctx[(b * ne + i) * d_u + uc] + u_ctx[(b * ne + j) * d_u + uc]);
  } else {
    const std::size_t uc = c - kPairFeatDim - d_u;
    const T diff = u_ctx[(b * ne + i) * d_u + uc] - u_ctx[(b * ne + j) * d_u + uc];
    pctx_u_out[idx] = T(0.5) * diff * diff;
  }
}

// 1 CTA per walker `b`: computes `j_tot_base[b]` and `j_e_base[b, 0..ne-1]` in exact FP64.
template <typename T>
__global__ void se_base_jastrow_per_elec_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t n_upairs,
                                                double nj_scale,
                                                net::PairDamping<T> damping,
                                                const T* d_R,
                                                const T* z_u_mat,
                                                bool add_simple_ee,
                                                int n_alpha,
                                                const T* p_ee_par,
                                                const T* p_ee_anti,
                                                double* j_tot_out,
                                                double* j_e_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const int tid = static_cast<int>(threadIdx.x);

  extern __shared__ double s_je[];
  __shared__ double s_w[4];
  const bool use_smem_je = (ne <= 256);
  if (use_smem_je) {
    for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128)
      s_je[e] = 0.0;
  } else {
    for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128)
      j_e_out[b * ne + e] = 0.0;
  }
  __syncthreads();

  const double a_par = (add_simple_ee && p_ee_par != nullptr) ? fabs(static_cast<double>(*p_ee_par)) : 0.0;
  const double a_anti = (add_simple_ee && p_ee_anti != nullptr) ? fabs(static_cast<double>(*p_ee_anti)) : 0.0;
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;

  double sum_tot = 0.0;
  for (std::size_t up = static_cast<std::size_t>(tid); up < n_upairs; up += 128) {
    std::size_t i = 0, j = 0;
    unpack_upair_se(up, ne, i, j);
    const T* ri = d_R + (b * ne + i) * 3;
    const T* rj = d_R + (b * ne + j) * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;
    double val = 0.0;
    if (z_u_mat != nullptr) {
      const T gd = damping.value(static_cast<T>(nj_scale), u_sq);
      const T tv = se_tanh(z_u_mat[b * n_upairs + up]);
      val += static_cast<double>(gd * tv);
    }
    if (add_simple_ee) {
      const double r = static_cast<double>(se_sqrt(u_sq));
      const bool same_sp = ((static_cast<int>(j) < n_alpha) == (static_cast<int>(i) < n_alpha));
      val += same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
    }
    sum_tot += val;
    if (use_smem_je) {
      atomic_add_f64_se(&s_je[i], val);
      atomic_add_f64_se(&s_je[j], val);
    } else {
      atomic_add_f64_se(&j_e_out[b * ne + i], val);
      atomic_add_f64_se(&j_e_out[b * ne + j], val);
    }
  }

  sum_tot = warp_sum_se<double>(sum_tot);
  if ((tid & 31) == 0)
    s_w[tid >> 5] = sum_tot;
  __syncthreads();
  if (tid == 0) {
    j_tot_out[b] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  }
  if (use_smem_je) {
    for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128) {
      j_e_out[b * ne + e] = s_je[e];
    }
  }
}

// =============================================================================
// 4. Move-Chunk Kernels: Stage B.1 (`da_e`, `env_lr_e`), Stage B.2 (Pair+NJ),
//    Stage B.3 (L0 Incr), Stage B.4 (Dense), Stage B.5 (Slater Lemma / Direct)
// =============================================================================

template <typename T>
__global__ void se_gather_rows_by_idx_kernel(std::size_t n_rows,
                                             std::size_t cols,
                                             const int* src_indices,
                                             const T* src,
                                             T* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_rows * cols)
    return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx % cols;
  dst[idx] = src[static_cast<std::size_t>(src_indices[r]) * cols + c];
}

template <typename T>
__global__ void se_build_da1e_and_envlr_e_kernel(std::size_t Q_c,
                                                 std::size_t q0,
                                                 std::size_t w0,
                                                 std::size_t ne,
                                                 std::size_t na,
                                                 std::size_t s1,
                                                 std::size_t ns1,
                                                 std::size_t k_base,
                                                 std::size_t K,
                                                 std::size_t k_tot,
                                                 std::size_t rank,
                                                 bool use_lemma,
                                                 bool null_1e,
                                                 bool null_lr,
                                                 const int* d_group_walker,
                                                 const int* d_group_elec,
                                                 const int* d_move_group,
                                                 const int* d_move_spin_slot,
                                                 const T* o1_ch0,
                                                 const T* o1_ch1,
                                                 const T* bias0,
                                                 const T* bias1,
                                                 const T* e1_pi0,
                                                 const T* e1_sig0,
                                                 const T* e1_pi1,
                                                 const T* e1_sig1,
                                                 const T* lr_pi0,
                                                 const T* lr_sig0,
                                                 const T* lr_pi1,
                                                 const T* lr_sig1,
                                                 const T* r_ae_q,
                                                 const T* a1e_base,
                                                 T* da1e_or_a1e_out,
                                                 T* env_lr_e_out) {
  const std::size_t m1_act = K * ne;
  const std::size_t m1_full = k_tot * ne;
  const std::size_t mr_act = K * rank;
  const std::size_t mr_full = k_tot * rank;
  const std::size_t total_per_q = m1_act + mr_act;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= Q_c * total_per_q)
    return;

  const std::size_t ql = idx / total_per_q;
  const std::size_t off = idx % total_per_q;
  const std::size_t q = q0 + ql;
  const int g = d_move_group[q];
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const bool ch1 = (ns1 > 0 && e >= s1);
  const T* r_ae = (na > 0) ? (r_ae_q + ql * na) : nullptr;

  if (off < m1_act) {
    const std::size_t k = off / ne;
    const std::size_t j = off % ne;
    const std::size_t col_full = (k_base + k) * ne + j;
    const std::size_t slot = static_cast<std::size_t>(d_move_spin_slot[ql]);
    const T* o1_src = ch1 ? o1_ch1 : o1_ch0;
    const T* bias = ch1 ? bias1 : bias0;
    const double lv = static_cast<double>(o1_src[slot * m1_act + off]) +
                      (bias != nullptr ? static_cast<double>(bias[col_full]) : 0.0);
    double ev = 1.0;
    if (!null_1e) {
      const T* pi = ch1 ? e1_pi1 : e1_pi0;
      const T* sig = ch1 ? e1_sig1 : e1_sig0;
      ev = 0.0;
      for (std::size_t I = 0; I < na; ++I) {
        const std::size_t pm = I * m1_full + col_full;
        ev = fma(static_cast<double>(pi[pm]), exp(-static_cast<double>(sig[pm]) * static_cast<double>(r_ae[I])), ev);
      }
    }
    const T val = static_cast<T>(lv * ev);
    da1e_or_a1e_out[ql * m1_act + off] = val;
  } else {
    const std::size_t roff = off - m1_act;
    const std::size_t k = roff / rank;
    const std::size_t r = roff % rank;
    const std::size_t col_full = (k_base + k) * rank + r;
    double ev = 1.0;
    if (!null_lr) {
      const T* pi = ch1 ? lr_pi1 : lr_pi0;
      const T* sig = ch1 ? lr_sig1 : lr_sig0;
      ev = 0.0;
      for (std::size_t I = 0; I < na; ++I) {
        const std::size_t pm = I * mr_full + col_full;
        ev = fma(static_cast<double>(pi[pm]), exp(-static_cast<double>(sig[pm]) * static_cast<double>(r_ae[I])), ev);
      }
    }
    env_lr_e_out[ql * mr_act + roff] = static_cast<T>(ev);
  }
}

// Stage B.2 Fast Fused Kernel: 1 CTA (4 warps = 128 threads) per group `g_loc`.
// Computes `b_e_q[q_loc, j, 0..h_tot-1]` AND `j_tot_q[q_loc]` (both `simple_ee` & Neural Jastrow)
// in a single pass with zero DRAM traffic for RBF / pctx / hidden layer!
template <typename T>
__global__ void se_pair_rbf_bias_jastrow_fused_kernel(std::size_t g0,
                                                      std::size_t G_c,
                                                      std::size_t q0,
                                                      std::size_t w0,
                                                      std::size_t ne,
                                                      std::size_t h_tot,
                                                      bool nj_enabled,
                                                      std::size_t d_u,
                                                      std::size_t d_h,
                                                      T nj_scale,
                                                      net::PairDamping<T> damping,
                                                      bool add_simple_ee,
                                                      int n_alpha,
                                                      const T* p_ee_par,
                                                      const T* p_ee_anti,
                                                      const int* d_group_walker,
                                                      const int* d_group_elec,
                                                      const int* d_group_q_offsets,
                                                      const T* d_R_c,
                                                      const T* d_spins,
                                                      const T* d_move_pos_3,
                                                      const T* d_w_pair_cat,
                                                      const T* d_u_ctx_base,
                                                      const T* d_u_ctx_q,
                                                      const T* d_nj_w1,
                                                      const T* d_nj_b1,
                                                      const T* d_nj_w2,
                                                      const double* d_j_tot_base,
                                                      const double* d_j_e_base,
                                                      T* b_e_q_out,
                                                      double* j_tot_q_out) {
  const std::size_t g_loc = static_cast<std::size_t>(blockIdx.x);
  if (g_loc >= G_c)
    return;
  const std::size_t g = g0 + g_loc;
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t q_start = static_cast<std::size_t>(d_group_q_offsets[g]) - q0;
  const std::size_t q_end = static_cast<std::size_t>(d_group_q_offsets[g + 1]) - q0;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t pair_in = kPairFeatDim + 2 * d_u;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_wpair = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + kPairFeatDim * h_tot * sizeof(T));
  T* s_R = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 3 * sizeof(T));
  T* s_sp = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * sizeof(T));

  T* s_w1 = nullptr;
  T* s_b1 = nullptr;
  T* s_w2 = nullptr;
  T* s_u_base = nullptr;
  T* s_u_move = nullptr;
  if (nj_enabled) {
    s_w1 = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + pair_in * d_h * sizeof(T));
    s_b1 = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + d_h * sizeof(T));
    s_w2 = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + d_h * sizeof(T));
    s_u_base = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + ne * d_u * sizeof(T));
    s_u_move = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + 4 * d_u * sizeof(T));
  }

  for (std::size_t i = static_cast<std::size_t>(tid); i < kPairFeatDim * h_tot; i += 128) {
    s_wpair[i] = d_w_pair_cat[i];
  }
  const T* R_w = d_R_c + w_loc * ne * 3;
  for (std::size_t i = static_cast<std::size_t>(tid); i < ne * 3; i += 128) {
    s_R[i] = R_w[i];
  }
  for (std::size_t i = static_cast<std::size_t>(tid); i < ne; i += 128) {
    s_sp[i] = d_spins[i];
  }
  if (nj_enabled) {
    for (std::size_t i = static_cast<std::size_t>(tid); i < pair_in * d_h; i += 128) {
      s_w1[i] = d_nj_w1[i];
    }
    for (std::size_t i = static_cast<std::size_t>(tid); i < d_h; i += 128) {
      s_b1[i] = d_nj_b1[i];
      s_w2[i] = d_nj_w2[i];
    }
    const T* u_w = d_u_ctx_base + w_loc * ne * d_u;
    for (std::size_t i = static_cast<std::size_t>(tid); i < ne * d_u; i += 128) {
      s_u_base[i] = u_w[i];
    }
  }
  __syncthreads();

  const T sp_e = s_sp[e];
  const bool e_up = (static_cast<int>(e) < n_alpha);
  const double a_par = (add_simple_ee && p_ee_par != nullptr) ? fabs(static_cast<double>(*p_ee_par)) : 0.0;
  const double a_anti = (add_simple_ee && p_ee_anti != nullptr) ? fabs(static_cast<double>(*p_ee_anti)) : 0.0;
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;
  const double j_base_excl = (d_j_tot_base != nullptr ? d_j_tot_base[w_loc] : 0.0) -
                             (d_j_e_base != nullptr ? d_j_e_base[w_loc * ne + e] : 0.0);

  auto eval_pair_j = [&](std::size_t ql, std::size_t j, T rex, T rey, T rez, const T* u_m_ptr) -> double {
    T* b_dst = (h_tot > 0) ? (b_e_q_out + (ql * ne + j) * h_tot) : nullptr;
    if (j == e) {
      for (std::size_t c = 0; c < h_tot; ++c)
        b_dst[c] = T(0);
      return 0.0;
    }
    const T vx = s_R[3 * j + 0] - rex;
    const T vy = s_R[3 * j + 1] - rey;
    const T vz = s_R[3 * j + 2] - rez;
    const T u_sq = vx * vx + vy * vy + vz * vz;

    const bool same_rbf = (sp_e * s_sp[j] > T(0));
    const std::size_t rbf_off = same_rbf ? 0 : kNumRbfPerSpin;
    T rbf[16];
    eval_rbf16_se<T>(u_sq, rbf);

    if (h_tot > 0) {
      for (std::size_t c = 0; c < h_tot; ++c) {
        T acc = T(0);
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          acc = se_fma(rbf[m], s_wpair[(rbf_off + static_cast<std::size_t>(m)) * h_tot + c], acc);
        }
        b_dst[c] = acc;
      }
    }

    double j_val = 0.0;
    if (nj_enabled) {
      const T* uj = s_u_base + j * d_u;
      T z = T(0);
      std::size_t k = 0;
      for (; k + 3 < d_h; k += 4) {
        T h0 = s_b1[k + 0], h1 = s_b1[k + 1], h2 = s_b1[k + 2], h3 = s_b1[k + 3];
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const T rm = rbf[m];
          const T* wr = s_w1 + (rbf_off + static_cast<std::size_t>(m)) * d_h + k;
          h0 = se_fma(rm, wr[0], h0);
          h1 = se_fma(rm, wr[1], h1);
          h2 = se_fma(rm, wr[2], h2);
          h3 = se_fma(rm, wr[3], h3);
        }
        for (std::size_t c = 0; c < d_u; ++c) {
          const T ue_c = u_m_ptr[c];
          const T uj_c = uj[c];
          const T us = T(0.5) * (ue_c + uj_c);
          const T df = ue_c - uj_c;
          const T ud = T(0.5) * df * df;
          const T* ws = s_w1 + (kPairFeatDim + c) * d_h + k;
          const T* wd = s_w1 + (kPairFeatDim + d_u + c) * d_h + k;
          h0 = se_fma(us, ws[0], se_fma(ud, wd[0], h0));
          h1 = se_fma(us, ws[1], se_fma(ud, wd[1], h1));
          h2 = se_fma(us, ws[2], se_fma(ud, wd[2], h2));
          h3 = se_fma(us, ws[3], se_fma(ud, wd[3], h3));
        }
        z = se_fma(se_tanh(h0), s_w2[k + 0], z);
        z = se_fma(se_tanh(h1), s_w2[k + 1], z);
        z = se_fma(se_tanh(h2), s_w2[k + 2], z);
        z = se_fma(se_tanh(h3), s_w2[k + 3], z);
      }
      for (; k < d_h; ++k) {
        T h_acc = s_b1[k];
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          h_acc = se_fma(rbf[m], s_w1[(rbf_off + static_cast<std::size_t>(m)) * d_h + k], h_acc);
        }
        for (std::size_t c = 0; c < d_u; ++c) {
          const T ue_c = u_m_ptr[c];
          const T uj_c = uj[c];
          const T us = T(0.5) * (ue_c + uj_c);
          const T df = ue_c - uj_c;
          const T ud = T(0.5) * df * df;
          h_acc = se_fma(us, s_w1[(kPairFeatDim + c) * d_h + k], h_acc);
          h_acc = se_fma(ud, s_w1[(kPairFeatDim + d_u + c) * d_h + k], h_acc);
        }
        z = se_fma(se_tanh(h_acc), s_w2[k], z);
      }
      const T gd = damping.value(static_cast<T>(nj_scale), u_sq);
      j_val += static_cast<double>(gd * se_tanh(z));
    }
    if (add_simple_ee) {
      const double r = static_cast<double>(se_sqrt(u_sq));
      const bool same_sp = ((static_cast<int>(j) < n_alpha) == e_up);
      j_val += same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
    }
    return j_val;
  };

  // Single-move-per-group fast path (SE-MH `K=1`): engage ALL 128 threads across `j = 0..ne-1`!
  if (q_end == q_start + 1) {
    __shared__ double s_j4[4];
    const std::size_t ql = q_start;
    const T* re = d_move_pos_3 + (q0 + ql) * 3;
    const T rex = re[0], rey = re[1], rez = re[2];
    if (nj_enabled) {
      const T* uq = d_u_ctx_q + ql * d_u;
      for (std::size_t c = static_cast<std::size_t>(tid); c < d_u; c += 128) {
        s_u_move[c] = uq[c];
      }
      __syncthreads();
    }
    double j_lane = 0.0;
    for (std::size_t j = static_cast<std::size_t>(tid); j < ne; j += 128) {
      j_lane += eval_pair_j(ql, j, rex, rey, rez, s_u_move);
    }
    j_lane = warp_sum_se<double>(j_lane);
    if (lane == 0)
      s_j4[wid] = j_lane;
    __syncthreads();
    if (tid == 0 && j_tot_q_out != nullptr) {
      j_tot_q_out[ql] = j_base_excl + (s_j4[0] + s_j4[1] + s_j4[2] + s_j4[3]);
    }
    return;
  }

  T* u_m = nj_enabled ? (s_u_move + static_cast<std::size_t>(wid) * d_u) : nullptr;
  for (std::size_t ql = q_start + static_cast<std::size_t>(wid); ql < q_end; ql += 4) {
    const T* re = d_move_pos_3 + (q0 + ql) * 3;
    const T rex = re[0], rey = re[1], rez = re[2];
    if (nj_enabled) {
      const T* uq = d_u_ctx_q + ql * d_u;
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_u; c += 32) {
        u_m[c] = uq[c];
      }
      __syncwarp();
    }
    double j_lane = 0.0;
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      j_lane += eval_pair_j(ql, j, rex, rey, rez, u_m);
    }
    j_lane = warp_sum_se<double>(j_lane);
    if (lane == 0 && j_tot_q_out != nullptr) {
      j_tot_q_out[ql] = j_base_excl + j_lane;
    }
  }
}

// General fallback kernels for Stage B.2 when `d_u / d_h` exceed smem budget
template <typename T>
__global__ void se_build_move_pair_rbf_pctx_kernel(std::size_t Q_c,
                                                   std::size_t q0,
                                                   std::size_t w0,
                                                   std::size_t ne,
                                                   bool nj_enabled,
                                                   std::size_t d_u,
                                                   const int* d_group_walker,
                                                   const int* d_group_elec,
                                                   const int* d_move_group,
                                                   const T* d_R_c,
                                                   const T* d_spins,
                                                   const T* d_move_pos_3,
                                                   const T* d_u_ctx_base,
                                                   const T* d_u_ctx_q,
                                                   T* pair_f_e_out,
                                                   T* pctx_e_out) {
  const std::size_t qj = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (qj >= Q_c * ne)
    return;
  const std::size_t ql = qj / ne;
  const std::size_t j = qj % ne;
  const std::size_t q = q0 + ql;
  const int g = d_move_group[q];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);

  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  T* pf_dst = pair_f_e_out + qj * kPairFeatDim;
  T* pc_dst = nj_enabled ? (pctx_e_out + qj * pair_in) : nullptr;
  if (j == e) {
    for (std::size_t c = 0; c < kPairFeatDim; ++c)
      pf_dst[c] = T(0);
    if (pc_dst != nullptr) {
      for (std::size_t c = 0; c < pair_in; ++c)
        pc_dst[c] = T(0);
    }
    return;
  }
  const T* re = d_move_pos_3 + q * 3;
  const T* rj = d_R_c + (w_loc * ne + j) * 3;
  const T vx = rj[0] - re[0];
  const T vy = rj[1] - re[1];
  const T vz = rj[2] - re[2];
  const T u_sq = vx * vx + vy * vy + vz * vz;
  const bool same = (d_spins[e] * d_spins[j] > T(0));
  const std::size_t off = same ? 0 : kNumRbfPerSpin;
  T rbf[16];
  eval_rbf16_se<T>(u_sq, rbf);
  for (std::size_t c = 0; c < kPairFeatDim; ++c)
    pf_dst[c] = T(0);
  for (int m = 0; m < 16; ++m)
    pf_dst[off + static_cast<std::size_t>(m)] = rbf[m];
  if (pc_dst != nullptr) {
    for (std::size_t c = 0; c < kPairFeatDim; ++c)
      pc_dst[c] = pf_dst[c];
    const T* ue = d_u_ctx_q + ql * d_u;
    const T* uj = d_u_ctx_base + (w_loc * ne + j) * d_u;
    for (std::size_t c = 0; c < d_u; ++c) {
      pc_dst[kPairFeatDim + c] = T(0.5) * (ue[c] + uj[c]);
      const T df = ue[c] - uj[c];
      pc_dst[kPairFeatDim + d_u + c] = T(0.5) * df * df;
    }
  }
}

template <typename T>
__global__ void se_reduce_move_jastrow_kernel(std::size_t Q_c,
                                              std::size_t q0,
                                              std::size_t w0,
                                              std::size_t ne,
                                              T nj_scale,
                                              net::PairDamping<T> damping,
                                              const T* z_e_mat,
                                              bool add_simple_ee,
                                              int n_alpha,
                                              const T* p_ee_par,
                                              const T* p_ee_anti,
                                              const int* d_group_walker,
                                              const int* d_group_elec,
                                              const int* d_move_group,
                                              const T* d_R_c,
                                              const T* d_move_pos_3,
                                              const double* d_j_tot_base,
                                              const double* d_j_e_base,
                                              double* j_tot_q_out) {
  const std::size_t ql = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (ql >= Q_c)
    return;
  const std::size_t q = q0 + ql;
  const int g = d_move_group[q];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const T* re = d_move_pos_3 + q * 3;
  const T rex = re[0], rey = re[1], rez = re[2];

  const bool e_up = (static_cast<int>(e) < n_alpha);
  const double a_par = (add_simple_ee && p_ee_par != nullptr) ? fabs(static_cast<double>(*p_ee_par)) : 0.0;
  const double a_anti = (add_simple_ee && p_ee_anti != nullptr) ? fabs(static_cast<double>(*p_ee_anti)) : 0.0;
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;

  double j_lane = 0.0;
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    if (j == e)
      continue;
    const T* rj = d_R_c + (w_loc * ne + j) * 3;
    const T vx = rj[0] - rex;
    const T vy = rj[1] - rey;
    const T vz = rj[2] - rez;
    const T u_sq = vx * vx + vy * vy + vz * vz;
    if (z_e_mat != nullptr) {
      const T gd = damping.value(static_cast<T>(nj_scale), u_sq);
      j_lane += static_cast<double>(gd * se_tanh(z_e_mat[ql * ne + j]));
    }
    if (add_simple_ee) {
      const double r = static_cast<double>(se_sqrt(u_sq));
      const bool same_sp = ((static_cast<int>(j) < n_alpha) == e_up);
      j_lane += same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
    }
  }
  j_lane = warp_sum_se<double>(j_lane);
  if (lane == 0) {
    const double base_excl = (d_j_tot_base != nullptr ? d_j_tot_base[w_loc] : 0.0) -
                             (d_j_e_base != nullptr ? d_j_e_base[w_loc * ne + e] : 0.0);
    j_tot_q_out[ql] = base_excl + j_lane;
  }
}

// =============================================================================
// 5. Stage B.3: L0 Zero-Cancellation Incremental Attention + Fused RMSNorm
// =============================================================================

template <typename T, bool kCacheKV>
__global__ void se_l0_incr_attn_rmsnorm_kernel(std::size_t g0,
                                               std::size_t G_c,
                                               std::size_t q0,
                                               std::size_t w0,
                                               std::size_t ne,
                                               std::size_t H,
                                               std::size_t qk_dim,
                                               std::size_t v_dim,
                                               std::size_t h_tot,
                                               const int* d_group_walker,
                                               const int* d_group_elec,
                                               const int* d_group_q_offsets,
                                               const T* d_l0_qkv_base,
                                               const T* d_l0_logits_base,
                                               const T* d_l0_qkv_q,
                                               const T* d_b_e_q,
                                               const T* d_norm_a0_opt,
                                               T* a_out,
                                               const T* d_l0_m_base = nullptr,
                                               const T* d_l0_S_base = nullptr,
                                               const T* d_l0_O_base = nullptr) {
  const std::size_t g_loc = static_cast<std::size_t>(blockIdx.x);
  if (g_loc >= G_c)
    return;
  const std::size_t g = g0 + g_loc;
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t q_start = static_cast<std::size_t>(d_group_q_offsets[g]) - q0;
  const std::size_t q_end = static_cast<std::size_t>(d_group_q_offsets[g + 1]) - q0;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_a = H * v_dim;
  const std::size_t l0_cols = 2 * d_qk + d_a;
  const T* qkv_w = d_l0_qkv_base + w_loc * ne * l0_cols;
  const T* logits_w = d_l0_logits_base + w_loc * H * ne * ne;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_O_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * d_a * sizeof(T));
  T* s_w_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * ne * sizeof(T));
  T* s_qi_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * d_qk * sizeof(T));
  T* s_m_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * H * sizeof(T));
  T* s_S_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * H * sizeof(T));
  T* s_zn_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * H * sizeof(T));
  T* s_norm = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + d_a * sizeof(T));

  T* s_V = nullptr;
  T* s_K = nullptr;
  if constexpr (kCacheKV) {
    s_V = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + ne * d_a * sizeof(T));
    s_K = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + ne * d_qk * sizeof(T));
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * d_a; idx += 128) {
      const std::size_t j = idx / d_a;
      const std::size_t c = idx % d_a;
      s_V[idx] = qkv_w[j * l0_cols + 2 * d_qk + c];
    }
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * d_qk; idx += 128) {
      const std::size_t j = idx / d_qk;
      const std::size_t c = idx % d_qk;
      s_K[idx] = qkv_w[j * l0_cols + d_qk + c];
    }
  }
  if (d_norm_a0_opt != nullptr) {
    for (std::size_t c = static_cast<std::size_t>(tid); c < d_a; c += 128) {
      s_norm[c] = d_norm_a0_opt[c];
    }
  }
  __syncthreads();

  T* s_O = s_O_all + static_cast<std::size_t>(wid) * d_a;
  T* s_w = s_w_all + static_cast<std::size_t>(wid) * ne;
  T* s_qi = s_qi_all + static_cast<std::size_t>(wid) * d_qk;
  T* s_m = s_m_all + static_cast<std::size_t>(wid) * H;
  T* s_S = s_S_all + static_cast<std::size_t>(wid) * H;
  T* s_zn = s_zn_all + static_cast<std::size_t>(wid) * H;

  auto get_V = [&](std::size_t j, std::size_t c) -> T {
    if constexpr (kCacheKV)
      return s_V[j * d_a + c];
    else
      return qkv_w[j * l0_cols + 2 * d_qk + c];
  };
  auto get_K = [&](std::size_t j, std::size_t c) -> T {
    if constexpr (kCacheKV)
      return s_K[j * d_qk + c];
    else
      return qkv_w[j * l0_cols + d_qk + c];
  };

  for (std::size_t i = static_cast<std::size_t>(wid); i < ne; i += 4) {
    if (i != e) {
      // Load Q_0[w_loc, i] ONCE for this row
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_qk; c += 32) {
        s_qi[c] = qkv_w[i * l0_cols + c];
      }
      __syncwarp();

      // Precompute exact zero-cancellation (m_excl, S_excl, O_excl) over j != e ONCE for all moves in group!
      // Fast O(1) downdate from cached `(m_base, S_base, O_base)` whenever `w_old <= 0.5 * S_base` (99%+ rows,
      // condition number <= 2 -> zero cancellation!), with exact `j != e` fallback for rare `w_old > 0.5 * S_base`!
      const T* o_base_i = (d_l0_O_base != nullptr) ? (d_l0_O_base + (w_loc * ne + i) * d_a) : nullptr;
      for (std::size_t h = 0; h < H; ++h) {
        const T* z_row = logits_w + (h * ne + i) * ne;
        bool did_fast = false;
        if (o_base_i != nullptr && d_l0_m_base != nullptr && d_l0_S_base != nullptr) {
          const T m_tot = d_l0_m_base[(w_loc * H + h) * ne + i];
          const T S_tot = d_l0_S_base[(w_loc * H + h) * ne + i];
          const T w_old = se_exp(z_row[e] - m_tot);
          const T S_rem = S_tot - w_old;
          if (w_old <= T(0.25) * S_tot && S_rem >= T(0.5)) {
            if (lane == 0) {
              s_m[h] = m_tot;
              s_S[h] = S_rem;
            }
            const std::size_t h_off = h * v_dim;
            if (v_dim == 64) {
              const std::size_t vc0 = h_off + static_cast<std::size_t>(lane);
              const std::size_t vc1 = vc0 + 32;
              s_O[vc0] = se_fma(-w_old, get_V(e, vc0), o_base_i[vc0]);
              s_O[vc1] = se_fma(-w_old, get_V(e, vc1), o_base_i[vc1]);
            } else {
              for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
                const std::size_t vc = h_off + d;
                s_O[vc] = se_fma(-w_old, get_V(e, vc), o_base_i[vc]);
              }
            }
            did_fast = true;
          }
        }
        if (!did_fast) {
          T m_ex = se_neg_inf<T>();
          for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
            if (j != e) {
              const T z = z_row[j];
              if (z > m_ex)
                m_ex = z;
            }
          }
          m_ex = warp_max_se<T>(m_ex);
          T sum_e = T(0);
          for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
            if (j != e) {
              const T ew = se_exp(z_row[j] - m_ex);
              s_w[j] = ew;
              sum_e += ew;
            } else {
              s_w[j] = T(0);
            }
          }
          sum_e = warp_sum_se<T>(sum_e);
          if (lane == 0) {
            s_m[h] = m_ex;
            s_S[h] = sum_e;
          }
          __syncwarp();

          if (v_dim <= 16) {
            const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
            const std::size_t sub_lane = static_cast<std::size_t>(lane & 15);
            T acc = T(0);
            if (sub_lane < v_dim) {
              const std::size_t vc = h * v_dim + sub_lane;
              for (std::size_t j = sub_id; j < ne; j += 2) {
                if (j != e)
                  acc = se_fma(s_w[j], get_V(j, vc), acc);
              }
            }
            acc += __shfl_xor_sync(kFullMask, acc, 16);
            if (sub_id == 0 && sub_lane < v_dim)
              s_O[h * v_dim + sub_lane] = acc;
          } else if (v_dim == 64) {
            const std::size_t vc0 = h * 64 + static_cast<std::size_t>(lane);
            const std::size_t vc1 = vc0 + 32;
            T acc0 = T(0), acc1 = T(0);
            for (std::size_t j = 0; j < ne; ++j) {
              if (j != e) {
                const T wj = s_w[j];
                acc0 = se_fma(wj, get_V(j, vc0), acc0);
                acc1 = se_fma(wj, get_V(j, vc1), acc1);
              }
            }
            s_O[vc0] = acc0;
            s_O[vc1] = acc1;
          } else {
            for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
              const std::size_t vc = h * v_dim + d;
              T acc = T(0);
              for (std::size_t j = 0; j < ne; ++j) {
                if (j != e)
                  acc = se_fma(s_w[j], get_V(j, vc), acc);
              }
              s_O[vc] = acc;
            }
          }
        }
        __syncwarp();
      }

      // Now update row i across ALL moves q_loc in group g_loc in O(H * (qk_dim + v_dim))!
      for (std::size_t ql = q_start; ql < q_end; ++ql) {
        const T* qkv_q = d_l0_qkv_q + ql * l0_cols;
        const T* k_q = qkv_q + d_qk;
        const T* v_q = qkv_q + 2 * d_qk;
        const T* b_qi = (h_tot > 0) ? (d_b_e_q + (ql * ne + i) * h_tot) : nullptr;

        for (std::size_t h = static_cast<std::size_t>(lane); h < H; h += 32) {
          T z = (b_qi != nullptr) ? b_qi[h] : T(0);
          const std::size_t hq = h * qk_dim;
          for (std::size_t m = 0; m < qk_dim; ++m) {
            z = se_fma(s_qi[hq + m], k_q[hq + m], z);
          }
          s_zn[h] = z;
        }
        __syncwarp();

        T* dst = a_out + (ql * ne + i) * d_a;
        if (d_a <= 256) {
          T a_reg[8];
          T ms = T(0);
#pragma unroll
          for (int rk = 0; rk < 8; ++rk) {
            const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(rk) * 32;
            if (c < d_a) {
              const std::size_t h = c / v_dim;
              const T me = s_m[h];
              const T zn = s_zn[h];
              const T mn = se_fmax(me, zn);
              const T al = se_exp(me - mn);
              const T be = se_exp(zn - mn);
              const T av = se_fma(al, s_O[c], be * v_q[c]) / (al * s_S[h] + be);
              a_reg[rk] = av;
              if (d_norm_a0_opt != nullptr)
                ms = se_fma(av, av, ms);
              else
                dst[c] = av;
            }
          }
          if (d_norm_a0_opt != nullptr) {
            const T sc = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(d_a) + static_cast<T>(kRmsNormEps));
#pragma unroll
            for (int rk = 0; rk < 8; ++rk) {
              const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(rk) * 32;
              if (c < d_a) {
                dst[c] = s_norm[c] * a_reg[rk] * sc;
              }
            }
          }
        } else {
          T ms = T(0);
          for (std::size_t c = static_cast<std::size_t>(lane); c < d_a; c += 32) {
            const std::size_t h = c / v_dim;
            const T me = s_m[h];
            const T zn = s_zn[h];
            const T mn = se_fmax(me, zn);
            const T al = se_exp(me - mn);
            const T be = se_exp(zn - mn);
            const T av = se_fma(al, s_O[c], be * v_q[c]) / (al * s_S[h] + be);
            dst[c] = av;
            if (d_norm_a0_opt != nullptr)
              ms = se_fma(av, av, ms);
          }
          if (d_norm_a0_opt != nullptr) {
            const T sc = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(d_a) + static_cast<T>(kRmsNormEps));
            for (std::size_t c = static_cast<std::size_t>(lane); c < d_a; c += 32) {
              dst[c] = s_norm[c] * dst[c] * sc;
            }
          }
        }
      }
    } else {
      // Row i == e: full softmax attention for moved row e across all moves in group!
      for (std::size_t ql = q_start; ql < q_end; ++ql) {
        const T* qkv_q = d_l0_qkv_q + ql * l0_cols;
        const T* q_q = qkv_q;
        const T* k_q = qkv_q + d_qk;
        const T* v_q = qkv_q + 2 * d_qk;

        for (std::size_t c = static_cast<std::size_t>(lane); c < d_qk; c += 32) {
          s_qi[c] = q_q[c];
        }
        __syncwarp();

        for (std::size_t h = 0; h < H; ++h) {
          const std::size_t hq = h * qk_dim;
          T max_z = se_neg_inf<T>();
          for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
            T z = (j != e && h_tot > 0) ? d_b_e_q[(ql * ne + j) * h_tot + h] : T(0);
            if (j == e) {
              for (std::size_t m = 0; m < qk_dim; ++m)
                z = se_fma(s_qi[hq + m], k_q[hq + m], z);
            } else {
              for (std::size_t m = 0; m < qk_dim; ++m)
                z = se_fma(s_qi[hq + m], get_K(j, hq + m), z);
            }
            s_w[j] = z;
            if (z > max_z)
              max_z = z;
          }
          max_z = warp_max_se<T>(max_z);
          T sum_e = T(0);
          for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
            const T ew = se_exp(s_w[j] - max_z);
            s_w[j] = ew;
            sum_e += ew;
          }
          const T inv_s = T(1) / warp_sum_se<T>(sum_e);
          for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
            s_w[j] *= inv_s;
          }
          __syncwarp();

          if (v_dim <= 16) {
            const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
            const std::size_t sub_lane = static_cast<std::size_t>(lane & 15);
            T acc = T(0);
            if (sub_lane < v_dim) {
              const std::size_t vc = h * v_dim + sub_lane;
              for (std::size_t j = sub_id; j < ne; j += 2) {
                const T vj = (j == e) ? v_q[vc] : get_V(j, vc);
                acc = se_fma(s_w[j], vj, acc);
              }
            }
            acc += __shfl_xor_sync(kFullMask, acc, 16);
            if (sub_id == 0 && sub_lane < v_dim)
              s_O[h * v_dim + sub_lane] = acc;
          } else {
            for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
              const std::size_t vc = h * v_dim + d;
              T acc = T(0);
              for (std::size_t j = 0; j < ne; ++j) {
                const T vj = (j == e) ? v_q[vc] : get_V(j, vc);
                acc = se_fma(s_w[j], vj, acc);
              }
              s_O[vc] = acc;
            }
          }
          __syncwarp();
        }

        T* dst = a_out + (ql * ne + e) * d_a;
        if (d_norm_a0_opt == nullptr) {
          for (std::size_t c = static_cast<std::size_t>(lane); c < d_a; c += 32) {
            dst[c] = s_O[c];
          }
        } else {
          T ms = T(0);
          for (std::size_t c = static_cast<std::size_t>(lane); c < d_a; c += 32) {
            const T av = s_O[c];
            ms = se_fma(av, av, ms);
          }
          const T sc = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(d_a) + static_cast<T>(kRmsNormEps));
          for (std::size_t c = static_cast<std::size_t>(lane); c < d_a; c += 32) {
            dst[c] = s_norm[c] * s_O[c] * sc;
          }
        }
      }
    }
  }
}

// =============================================================================
// 6. Stage B.4: Grouped `(g_loc, h)` Shared-Memory Dense Attention + Dense MLP
// =============================================================================

template <typename T, int kQkSpec, int kVSpec, bool kSmemB>
__global__ void se_dense_attn_grouped_kernel(std::size_t g0,
                                             std::size_t G_c,
                                             std::size_t q0,
                                             std::size_t w0,
                                             std::size_t ne,
                                             std::size_t H,
                                             std::size_t qk_dim_rt,
                                             std::size_t v_dim_rt,
                                             std::size_t h_tot,
                                             std::size_t bias_col0,
                                             const int* d_group_walker,
                                             const int* d_group_elec,
                                             const int* d_group_q_offsets,
                                             const T* d_dn_qkvga_base,
                                             const T* d_b_u_all_base,
                                             const T* d_dn_qkvga_q,
                                             const T* d_b_e_q,
                                             const T* d_qa_q,
                                             const T* d_va_q,
                                             T* a_inout) {
  const std::size_t g_loc = static_cast<std::size_t>(blockIdx.x);
  const std::size_t h = static_cast<std::size_t>(blockIdx.y);
  if (g_loc >= G_c || h >= H)
    return;

  const std::size_t qk_dim = (kQkSpec > 0) ? static_cast<std::size_t>(kQkSpec) : qk_dim_rt;
  const std::size_t v_dim = (kVSpec > 0) ? static_cast<std::size_t>(kVSpec) : v_dim_rt;
  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_a = H * v_dim;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;

  const std::size_t g = g0 + g_loc;
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t q_start = static_cast<std::size_t>(d_group_q_offsets[g]) - q0;
  const std::size_t q_end = static_cast<std::size_t>(d_group_q_offsets[g + 1]) - q0;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_gWq = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * qk_dim * sizeof(T));
  T* s_K = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * qk_dim * sizeof(T));
  T* s_V = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * v_dim * sizeof(T));
  T* s_w_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * ne * sizeof(T));
  T* s_B = nullptr;
  if constexpr (kSmemB) {
    s_B = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + ne * ne * sizeof(T));
  }

  // Load base walker (w_loc, h) projections ONCE!
  const T* base_w = d_dn_qkvga_base + w_loc * ne * dn_cols;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * qk_dim; idx += 128) {
    const std::size_t j = idx / qk_dim;
    const std::size_t m = idx % qk_dim;
    s_gWq[idx] = base_w[j * dn_cols + h * qk_dim + m];
    s_K[idx] = base_w[j * dn_cols + d_qk + h * qk_dim + m];
  }
  if (!d_va_q) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * v_dim; idx += 128) {
      const std::size_t j = idx / v_dim;
      const std::size_t d = idx % v_dim;
      s_V[idx] = base_w[j * dn_cols + 2 * d_qk + h * v_dim + d];
    }
  }
  const std::size_t h_col = bias_col0 + h;
  if constexpr (kSmemB) {
    for (std::size_t i = static_cast<std::size_t>(tid); i < ne; i += 128) {
      s_B[i * ne + i] = T(0);
    }
    if (d_b_u_all_base != nullptr) {
      const T* bu_w = d_b_u_all_base + w_loc * n_upairs * h_tot;
      for (std::size_t up = static_cast<std::size_t>(tid); up < n_upairs; up += 128) {
        std::size_t i = 0, j = 0;
        unpack_upair_se(up, ne, i, j);
        const T bv = bu_w[up * h_tot + h_col];
        s_B[i * ne + j] = bv;
        s_B[j * ne + i] = bv;
      }
    }
  }
  __syncthreads();

  T* s_w = s_w_all + static_cast<std::size_t>(wid) * ne;
  const T* bu_w_glob = (d_b_u_all_base != nullptr) ? (d_b_u_all_base + w_loc * n_upairs * h_tot) : nullptr;

  for (std::size_t ql = q_start; ql < q_end; ++ql) {
    // Update ONLY row e of s_gWq, s_K, s_V and row/col e of s_B!
    const T* q_row = d_dn_qkvga_q + ql * dn_cols;
    for (std::size_t m = static_cast<std::size_t>(tid); m < qk_dim; m += 128) {
      s_gWq[e * qk_dim + m] = q_row[h * qk_dim + m];
      s_K[e * qk_dim + m] = q_row[d_qk + h * qk_dim + m];
    }
    // The local V projection changes only at e. The global contribution
    // depends on the proposal for every row, so never write it to the cache.
    if (d_va_q) {
      for (std::size_t idx = tid; idx < ne * v_dim; idx += 128) {
        const std::size_t j = idx / v_dim;
        const std::size_t c = h * v_dim + idx % v_dim;
        const T* row = (j == e) ? q_row : base_w + j * dn_cols;
        s_V[idx] = row[2 * d_qk + c] + d_va_q[(ql * ne + j) * d_a + c];
      }
    } else {
      for (std::size_t d = static_cast<std::size_t>(tid); d < v_dim; d += 128) {
        s_V[e * v_dim + d] = q_row[2 * d_qk + h * v_dim + d];
      }
    }
    if constexpr (kSmemB) {
      if (d_b_e_q != nullptr) {
        const T* bq = d_b_e_q + ql * ne * h_tot;
        for (std::size_t j = static_cast<std::size_t>(tid); j < ne; j += 128) {
          const T bv = (j == e) ? T(0) : bq[j * h_tot + h_col];
          s_B[e * ne + j] = bv;
          s_B[j * ne + e] = bv;
        }
      }
    }
    __syncthreads();

    const T* bq_glob = (d_b_e_q != nullptr) ? (d_b_e_q + ql * ne * h_tot) : nullptr;
    for (std::size_t i = static_cast<std::size_t>(wid); i < ne; i += 4) {
      const T* qa_i = d_qa_q ? d_qa_q + (ql * ne + i) * d_qk + h * qk_dim : nullptr;
      const T* gwq_i = s_gWq + i * qk_dim;

      T qi_r[kQkSpec > 0 ? kQkSpec : 1];
      if constexpr (kQkSpec > 0) {
#pragma unroll
        for (int m = 0; m < kQkSpec; ++m)
          qi_r[m] = qa_i ? qa_i[m] + gwq_i[m] : gwq_i[m];
      }

      T max_z = se_neg_inf<T>();
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
        T z = T(0);
        if constexpr (kSmemB) {
          z = s_B[i * ne + j];
        } else if (j != i) {
          if (i == e)
            z = bq_glob ? bq_glob[j * h_tot + h_col] : T(0);
          else if (j == e)
            z = bq_glob ? bq_glob[i * h_tot + h_col] : T(0);
          else if (bu_w_glob != nullptr) {
            const std::size_t a = (i < j) ? i : j;
            const std::size_t b_e = (i < j) ? j : i;
            z = bu_w_glob[upair_index_se(a, b_e, ne) * h_tot + h_col];
          }
        }
        const T* kj = s_K + j * qk_dim;
        if constexpr (kQkSpec > 0) {
#pragma unroll
          for (int m = 0; m < kQkSpec; ++m)
            z = se_fma(qi_r[m], kj[m], z);
        } else {
          for (std::size_t m = 0; m < qk_dim; ++m)
            z = se_fma(qa_i ? qa_i[m] + gwq_i[m] : gwq_i[m], kj[m], z);
        }
        s_w[j] = z;
        if (z > max_z)
          max_z = z;
      }
      max_z = warp_max_se<T>(max_z);

      T sum_e = T(0);
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
        const T ew = se_exp(s_w[j] - max_z);
        s_w[j] = ew;
        sum_e += ew;
      }
      const T inv_s = T(1) / warp_sum_se<T>(sum_e);
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
        s_w[j] *= inv_s;
      }
      __syncwarp();

      T* a_dst = a_inout + (ql * ne + i) * d_a + h * v_dim;
      if constexpr (kVSpec == 64) {
        const std::size_t d0 = static_cast<std::size_t>(lane);
        const std::size_t d1 = d0 + 32;
        T acc0 = T(0), acc1 = T(0);
        std::size_t j = 0;
        for (; j + 3 < ne; j += 4) {
          const T w0 = s_w[j + 0], w1 = s_w[j + 1], w2 = s_w[j + 2], w3 = s_w[j + 3];
          acc0 = se_fma(w0, s_V[(j + 0) * 64 + d0],
                        se_fma(w1, s_V[(j + 1) * 64 + d0],
                               se_fma(w2, s_V[(j + 2) * 64 + d0], se_fma(w3, s_V[(j + 3) * 64 + d0], acc0))));
          acc1 = se_fma(w0, s_V[(j + 0) * 64 + d1],
                        se_fma(w1, s_V[(j + 1) * 64 + d1],
                               se_fma(w2, s_V[(j + 2) * 64 + d1], se_fma(w3, s_V[(j + 3) * 64 + d1], acc1))));
        }
        for (; j < ne; ++j) {
          const T wj = s_w[j];
          acc0 = se_fma(wj, s_V[j * 64 + d0], acc0);
          acc1 = se_fma(wj, s_V[j * 64 + d1], acc1);
        }
        a_dst[d0] += acc0;
        a_dst[d1] += acc1;
      } else if constexpr (kVSpec > 0 && kVSpec <= 16) {
        const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
        const std::size_t sub_lane = static_cast<std::size_t>(lane & 15);
        T acc = T(0);
        if (sub_lane < static_cast<std::size_t>(kVSpec)) {
          for (std::size_t j = sub_id; j < ne; j += 2) {
            acc = se_fma(s_w[j], s_V[j * kVSpec + sub_lane], acc);
          }
        }
        acc += __shfl_xor_sync(kFullMask, acc, 16);
        if (sub_id == 0 && sub_lane < static_cast<std::size_t>(kVSpec)) {
          a_dst[sub_lane] += acc;
        }
      } else {
        if (v_dim <= 16) {
          const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
          const std::size_t sub_lane = static_cast<std::size_t>(lane & 15);
          T acc = T(0);
          if (sub_lane < v_dim) {
            for (std::size_t j = sub_id; j < ne; j += 2) {
              acc = se_fma(s_w[j], s_V[j * v_dim + sub_lane], acc);
            }
          }
          acc += __shfl_xor_sync(kFullMask, acc, 16);
          if (sub_id == 0 && sub_lane < v_dim) {
            a_dst[sub_lane] += acc;
          }
        } else {
          for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
            T acc = T(0);
            for (std::size_t j = 0; j < ne; ++j) {
              acc = se_fma(s_w[j], s_V[j * v_dim + d], acc);
            }
            a_dst[d] += acc;
          }
        }
      }
      __syncwarp();
    }
    if (ql + 1 < q_end)
      __syncthreads();
  }
}

// Fast Walker-Tiled Dense Attention (`ne <= 64, qk_dim == 8, v_dim == 16`):
// Grid: `dim3(H, N_wtiles)` (`h` fast-varying for 4x L2 reuse across heads!), Block: `256` (8 warps).
// Uses padded `s_B[ne, 64]`, register-cached `K` & `qi`, SMEM `s_w` with vectorized `float4`
// loads (ZERO `__shfl_sync` inside `P @ V`!), coalesced `qa` load, and 4-row (FP32) / 2-row (FP64) `P @ V`!
template <typename T>
__global__ __launch_bounds__(256, std::is_same_v<T, float> ? 4 : 2) void se_dense_attn_walker_8x16_kernel(
    std::size_t N_wtiles,
    std::size_t q0,
    std::size_t ne,
    std::size_t H,
    std::size_t h_tot,
    std::size_t bias_col0,
    const int* d_wt_wloc,
    const int* d_wt_qstart,
    const int* d_wt_qend,
    const int* d_group_elec,
    const int* d_move_group,
    const T* d_dn_qkvga_base,
    const T* d_b_u_all_base,
    const T* d_dn_qkvga_q,
    const T* d_b_e_q,
    const T* d_qa_q,
    T* a_inout) {
  const std::size_t h = static_cast<std::size_t>(blockIdx.x);
  const std::size_t wt = static_cast<std::size_t>(blockIdx.y);
  if (wt >= N_wtiles || h >= H)
    return;

  constexpr int kRows = std::is_same_v<T, float> ? 4 : 2;
  const std::size_t w_loc = static_cast<std::size_t>(d_wt_wloc[wt]);
  const std::size_t q_start = static_cast<std::size_t>(d_wt_qstart[wt]);
  const std::size_t q_end = static_cast<std::size_t>(d_wt_qend[wt]);
  const std::size_t d_qk = H * 8;
  const std::size_t d_a = H * 16;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t h_col = bias_col0 + h;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_gWq = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 8 * sizeof(T), 16);
  T* s_K = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 8 * sizeof(T), 16);
  // Pad `s_V` to `64 * 16` with trailing zero rows so `P @ V` runs branchless with ZERO tail loop!
  T* s_V = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 64 * 16 * sizeof(T), 16);
  T* s_B = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 64 * sizeof(T), 16);
  T* s_q_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * kRows * 8 * sizeof(T), 16);
  T* s_we_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * kRows * sizeof(T), 16);
  T* s_w_all = reinterpret_cast<T*>(smem_raw + off_b);

  const T* base_w = d_dn_qkvga_base + w_loc * ne * dn_cols;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * 8; idx += 256) {
    const std::size_t j = idx >> 3;
    const std::size_t m = idx & 7;
    s_gWq[idx] = base_w[j * dn_cols + h * 8 + m];
    s_K[idx] = base_w[j * dn_cols + d_qk + h * 8 + m];
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < 64 * 16; idx += 256) {
    const std::size_t j = idx >> 4;
    const std::size_t d = idx & 15;
    s_V[idx] = (j < ne) ? base_w[j * dn_cols + 2 * d_qk + h * 16 + d] : T(0);
  }
  for (std::size_t i = static_cast<std::size_t>(tid); i < ne; i += 256) {
    s_B[(i << 6) + i] = T(0);
  }
  if (d_b_u_all_base != nullptr) {
    const T* bu_w = d_b_u_all_base + w_loc * n_upairs * h_tot;
    for (std::size_t up = static_cast<std::size_t>(tid); up < n_upairs; up += 256) {
      std::size_t i = 0, j = 0;
      unpack_upair_se(up, ne, i, j);
      const T bv = bu_w[up * h_tot + h_col];
      s_B[(i << 6) + j] = bv;
      s_B[(j << 6) + i] = bv;
    }
  }
  __syncthreads();

  T* s_q = s_q_all + static_cast<std::size_t>(wid) * (kRows * 8);
  T* s_we = s_we_all + static_cast<std::size_t>(wid) * kRows;
  T* s_w = s_w_all + static_cast<std::size_t>(wid) * (kRows * 64);

  const std::size_t j0 = static_cast<std::size_t>(lane);
  const std::size_t j1 = static_cast<std::size_t>(lane + 32);
  const bool v0 = (j0 < ne);
  const bool v1 = (j1 < ne);
  const int sub_id = lane >> 4;
  const int d_lane = lane & 15;
  const std::size_t ne_r8 = (ne + 7u) & ~std::size_t(7);
  const std::size_t ne_r4 = (ne + 3u) & ~std::size_t(3);

  for (std::size_t ql = q_start + static_cast<std::size_t>(wid); ql < q_end; ql += 8) {
    const int g = d_move_group[q0 + ql];
    const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
    const T* q_row = d_dn_qkvga_q + ql * dn_cols;
    const T* bq = (d_b_e_q != nullptr) ? (d_b_e_q + ql * ne * h_tot) : nullptr;

    T kj0[8], kj1[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const T ke_m = q_row[d_qk + h * 8 + m];
      kj0[m] = v0 ? ((j0 == e) ? ke_m : s_K[j0 * 8 + m]) : T(0);
      kj1[m] = v1 ? ((j1 == e) ? ke_m : s_K[j1 * 8 + m]) : T(0);
    }
    const T v_e_d = q_row[2 * d_qk + h * 16 + d_lane];
    const T bq_j0 = (v0 && j0 != e && bq != nullptr) ? bq[j0 * h_tot + h_col] : T(0);
    const T bq_j1 = (v1 && j1 != e && bq != nullptr) ? bq[j1 * h_tot + h_col] : T(0);

    const T* qa_ql = d_qa_q + ql * ne * d_qk + h * 8;
    T* a_ql = a_inout + ql * ne * d_a + h * 16;

    for (std::size_t i0 = 0; i0 < ne; i0 += static_cast<std::size_t>(kRows)) {
      const int n_r =
          static_cast<int>((ne - i0 < static_cast<std::size_t>(kRows)) ? (ne - i0) : static_cast<std::size_t>(kRows));

      // 1. Coalesced cooperative load of `Q_tot[i0..i0+n_r-1, 0..7]` into `s_q`!
      if (lane < n_r * 8) {
        const int r = lane >> 3;
        const int m = lane & 7;
        const std::size_t i = i0 + static_cast<std::size_t>(r);
        const T gwq_im = (i == e) ? q_row[h * 8 + m] : s_gWq[i * 8 + m];
        s_q[lane] = qa_ql[i * d_qk + m] + gwq_im;
      }
      __syncwarp();

      // 2. `Q @ K^T` + softmax -> write `s_w[r * 64 + j]` with `j == e` split into `s_we[r]`!
      //    Setting `wr[e] = 0` lets `P @ V` run 100% branchless with ZERO cancellation!
      for (int r = 0; r < n_r; ++r) {
        const std::size_t i = i0 + static_cast<std::size_t>(r);
        T qi[8];
        if constexpr (std::is_same_v<T, float>) {
          const float4 q03 = *reinterpret_cast<const float4*>(s_q + r * 8);
          const float4 q47 = *reinterpret_cast<const float4*>(s_q + r * 8 + 4);
          qi[0] = q03.x;
          qi[1] = q03.y;
          qi[2] = q03.z;
          qi[3] = q03.w;
          qi[4] = q47.x;
          qi[5] = q47.y;
          qi[6] = q47.z;
          qi[7] = q47.w;
        } else {
#pragma unroll
          for (int m = 0; m < 8; ++m)
            qi[m] = s_q[r * 8 + m];
        }
        const T b_ie = (bq != nullptr && i != e) ? bq[i * h_tot + h_col] : T(0);
        T z0 = se_neg_inf<T>();
        if (v0) {
          z0 = (i == e) ? bq_j0 : ((j0 == e) ? b_ie : s_B[(i << 6) + j0]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            z0 = se_fma(qi[m], kj0[m], z0);
        }
        T z1 = se_neg_inf<T>();
        if (v1) {
          z1 = (i == e) ? bq_j1 : ((j1 == e) ? b_ie : s_B[(i << 6) + j1]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            z1 = se_fma(qi[m], kj1[m], z1);
        }
        const T max_z = warp_max_se<T>(se_fmax(z0, z1));
        const T e0 = v0 ? se_exp(z0 - max_z) : T(0);
        const T e1 = v1 ? se_exp(z1 - max_z) : T(0);
        const T inv_s = T(1) / warp_sum_se<T>(e0 + e1);
        const T w0 = v0 ? (e0 * inv_s) : T(0);
        const T w1 = v1 ? (e1 * inv_s) : T(0);
        T* wr = s_w + static_cast<std::size_t>(r) * 64;
        if (v0 && j0 == e) {
          s_we[r] = w0;
          wr[j0] = T(0);
        } else {
          wr[j0] = w0;
        }
        if (v1 && j1 == e) {
          s_we[r] = w1;
          wr[j1] = T(0);
        } else {
          wr[j1] = w1;
        }
      }
      __syncwarp();

      // 3. Branchless, ZERO-bank-conflict, ZERO-spill `P @ V` with staggered half-warps!
      if constexpr (kRows == 4) {
        if (n_r == 4) {
          float acc0 = (sub_id == 0) ? (s_we[0] * v_e_d) : 0.0f;
          float acc1 = (sub_id == 0) ? (s_we[1] * v_e_d) : 0.0f;
          float acc2 = (sub_id == 0) ? (s_we[2] * v_e_d) : 0.0f;
          float acc3 = (sub_id == 0) ? (s_we[3] * v_e_d) : 0.0f;
          const float* w0p = s_w;
          const float* w1p = s_w + 64;
          const float* w2p = s_w + 128;
          const float* w3p = s_w + 192;
          const std::size_t s_a = static_cast<std::size_t>(sub_id);
          const std::size_t s_b = static_cast<std::size_t>(1 - sub_id);
          for (std::size_t j = static_cast<std::size_t>(sub_id) * 4; j < ne_r8; j += 8) {
            // Half-warp 0 hits banks 0..15 while half-warp 1 hits banks 16..31 -> ZERO bank conflicts!
            const float va = s_V[(j + s_a) * 16 + d_lane];
            const float vb = s_V[(j + s_b) * 16 + d_lane];
            const float vc = s_V[(j + 2 + s_a) * 16 + d_lane];
            const float vd = s_V[(j + 2 + s_b) * 16 + d_lane];
            const float v0d = (sub_id == 0) ? va : vb;
            const float v1d = (sub_id == 0) ? vb : va;
            const float v2d = (sub_id == 0) ? vc : vd;
            const float v3d = (sub_id == 0) ? vd : vc;
            // Load 1 `float4` at a time to keep peak regs <= 56 (ZERO local stack spill!)
            const float4 fw0 = *reinterpret_cast<const float4*>(w0p + j);
            acc0 = fmaf(fw0.x, v0d, fmaf(fw0.y, v1d, fmaf(fw0.z, v2d, fmaf(fw0.w, v3d, acc0))));
            const float4 fw1 = *reinterpret_cast<const float4*>(w1p + j);
            acc1 = fmaf(fw1.x, v0d, fmaf(fw1.y, v1d, fmaf(fw1.z, v2d, fmaf(fw1.w, v3d, acc1))));
            const float4 fw2 = *reinterpret_cast<const float4*>(w2p + j);
            acc2 = fmaf(fw2.x, v0d, fmaf(fw2.y, v1d, fmaf(fw2.z, v2d, fmaf(fw2.w, v3d, acc2))));
            const float4 fw3 = *reinterpret_cast<const float4*>(w3p + j);
            acc3 = fmaf(fw3.x, v0d, fmaf(fw3.y, v1d, fmaf(fw3.z, v2d, fmaf(fw3.w, v3d, acc3))));
          }
          acc0 += __shfl_xor_sync(kFullMask, acc0, 16);
          acc1 += __shfl_xor_sync(kFullMask, acc1, 16);
          acc2 += __shfl_xor_sync(kFullMask, acc2, 16);
          acc3 += __shfl_xor_sync(kFullMask, acc3, 16);
          if (sub_id == 0) {
            a_ql[(i0 + 0) * d_a + d_lane] += acc0;
            a_ql[(i0 + 1) * d_a + d_lane] += acc1;
          } else {
            a_ql[(i0 + 2) * d_a + d_lane] += acc2;
            a_ql[(i0 + 3) * d_a + d_lane] += acc3;
          }
        } else {
          for (int r = 0; r < n_r; ++r) {
            float acc = (sub_id == 0) ? (s_we[r] * v_e_d) : 0.0f;
            const float* wr = s_w + static_cast<std::size_t>(r) * 64;
            for (std::size_t j = static_cast<std::size_t>(sub_id) * 4; j < ne_r8; j += 8) {
              const float4 fw = *reinterpret_cast<const float4*>(wr + j);
              acc = fmaf(fw.x, s_V[(j + 0) * 16 + d_lane], acc);
              acc = fmaf(fw.y, s_V[(j + 1) * 16 + d_lane], acc);
              acc = fmaf(fw.z, s_V[(j + 2) * 16 + d_lane], acc);
              acc = fmaf(fw.w, s_V[(j + 3) * 16 + d_lane], acc);
            }
            acc += __shfl_xor_sync(kFullMask, acc, 16);
            if (sub_id == 0)
              a_ql[(i0 + static_cast<std::size_t>(r)) * d_a + d_lane] += acc;
          }
        }
      } else {
        if (n_r == 2) {
          double acc0 = (sub_id == 0) ? (s_we[0] * v_e_d) : 0.0;
          double acc1 = (sub_id == 0) ? (s_we[1] * v_e_d) : 0.0;
          const double* w0p = s_w;
          const double* w1p = s_w + 64;
          for (std::size_t j = static_cast<std::size_t>(sub_id) * 2; j < ne_r4; j += 4) {
            const double v0d = s_V[(j + 0) * 16 + d_lane];
            const double v1d = s_V[(j + 1) * 16 + d_lane];
            const double2 dw0 = *reinterpret_cast<const double2*>(w0p + j);
            acc0 = fma(dw0.x, v0d, fma(dw0.y, v1d, acc0));
            const double2 dw1 = *reinterpret_cast<const double2*>(w1p + j);
            acc1 = fma(dw1.x, v0d, fma(dw1.y, v1d, acc1));
          }
          acc0 += __shfl_xor_sync(kFullMask, acc0, 16);
          acc1 += __shfl_xor_sync(kFullMask, acc1, 16);
          if (sub_id == 0) {
            a_ql[(i0 + 0) * d_a + d_lane] += acc0;
          } else {
            a_ql[(i0 + 1) * d_a + d_lane] += acc1;
          }
        } else {
          double acc = (sub_id == 0) ? (s_we[0] * v_e_d) : 0.0;
          for (std::size_t j = static_cast<std::size_t>(sub_id) * 2; j < ne_r4; j += 4) {
            const double2 dw = *reinterpret_cast<const double2*>(s_w + j);
            acc = fma(dw.x, s_V[(j + 0) * 16 + d_lane], acc);
            acc = fma(dw.y, s_V[(j + 1) * 16 + d_lane], acc);
          }
          acc += __shfl_xor_sync(kFullMask, acc, 16);
          if (sub_id == 0)
            a_ql[i0 * d_a + d_lane] += acc;
        }
      }
      __syncwarp();
    }
  }
}

// Fast Walker-Tiled Dense Attention for PR #30 (`ne <= 64, qk_dim == 8, v_dim == 64`):
// Grid: `dim3(H, N_wtiles)`, Block: `256` (8 warps).
// Padded `s_V[64 * 65]` (ZERO bank conflicts!), 2 columns/lane `(lane, lane+32)` (ZERO shuffles!),
// `kRows = 4` (FP32) / `2` (FP64) register tiling, and 100% 8-warp utilization even for `SE-MH` (`n_q == 1`)
// and `SE-MTM` (`n_q <= 4`) by parallelizing warps over `(ql, row_tile)`!
template <typename T>
__global__ __launch_bounds__(256, 2) void se_dense_attn_walker_8x64_kernel(std::size_t N_wtiles,
                                                                           std::size_t q0,
                                                                           std::size_t ne,
                                                                           std::size_t H,
                                                                           std::size_t h_tot,
                                                                           std::size_t bias_col0,
                                                                           const int* d_wt_wloc,
                                                                           const int* d_wt_qstart,
                                                                           const int* d_wt_qend,
                                                                           const int* d_group_elec,
                                                                           const int* d_move_group,
                                                                           const T* d_dn_qkvga_base,
                                                                           const T* d_b_u_all_base,
                                                                           const T* d_dn_qkvga_q,
                                                                           const T* d_b_e_q,
                                                                           const T* d_qa_q,
                                                                           T* a_inout) {
  const std::size_t h = static_cast<std::size_t>(blockIdx.x);
  const std::size_t wt = static_cast<std::size_t>(blockIdx.y);
  if (wt >= N_wtiles || h >= H)
    return;

  constexpr int kRows = std::is_same_v<T, float> ? 4 : 2;
  constexpr std::size_t kVStride = 65;  // Padded -> 0 bank conflicts on 32-lane col access!
  const std::size_t w_loc = static_cast<std::size_t>(d_wt_wloc[wt]);
  const std::size_t q_start = static_cast<std::size_t>(d_wt_qstart[wt]);
  const std::size_t q_end = static_cast<std::size_t>(d_wt_qend[wt]);
  const std::size_t n_q = q_end - q_start;
  const std::size_t d_qk = H * 8;
  const std::size_t d_a = H * 64;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t h_col = bias_col0 + h;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_gWq = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 8 * sizeof(T), 16);
  T* s_K = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 8 * sizeof(T), 16);
  T* s_V = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 64 * kVStride * sizeof(T), 16);
  T* s_B = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 64 * sizeof(T), 16);
  T* s_q_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * kRows * 8 * sizeof(T), 16);
  T* s_we_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * kRows * sizeof(T), 16);
  T* s_w_all = reinterpret_cast<T*>(smem_raw + off_b);

  const T* base_w = d_dn_qkvga_base + w_loc * ne * dn_cols;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * 8; idx += 256) {
    const std::size_t j = idx >> 3;
    const std::size_t m = idx & 7;
    s_gWq[idx] = base_w[j * dn_cols + h * 8 + m];
    s_K[idx] = base_w[j * dn_cols + d_qk + h * 8 + m];
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < 64 * 64; idx += 256) {
    const std::size_t j = idx >> 6;
    const std::size_t d = idx & 63;
    s_V[j * kVStride + d] = (j < ne) ? base_w[j * dn_cols + 2 * d_qk + h * 64 + d] : T(0);
  }
  for (std::size_t i = static_cast<std::size_t>(tid); i < ne; i += 256) {
    s_B[(i << 6) + i] = T(0);
  }
  if (d_b_u_all_base != nullptr) {
    const T* bu_w = d_b_u_all_base + w_loc * n_upairs * h_tot;
    for (std::size_t up = static_cast<std::size_t>(tid); up < n_upairs; up += 256) {
      std::size_t i = 0, j = 0;
      unpack_upair_se(up, ne, i, j);
      const T bv = bu_w[up * h_tot + h_col];
      s_B[(i << 6) + j] = bv;
      s_B[(j << 6) + i] = bv;
    }
  }

  // If `n_q == 1` (SE-MH!), patch moved row `e` directly into `s_gWq`, `s_K`, `s_V`, `s_B` ONCE
  // so all 8 warps process row tiles `i0 = wid*kRows` with ZERO `j == e` branches!
  if (n_q == 1) {
    __syncthreads();
    const std::size_t ql = q_start;
    const std::size_t e = static_cast<std::size_t>(d_group_elec[d_move_group[q0 + ql]]);
    const T* q_row = d_dn_qkvga_q + ql * dn_cols;
    if (tid < 8) {
      s_gWq[e * 8 + tid] = q_row[h * 8 + tid];
      s_K[e * 8 + tid] = q_row[d_qk + h * 8 + tid];
    }
    if (tid < 64) {
      s_V[e * kVStride + tid] = q_row[2 * d_qk + h * 64 + tid];
    }
    if (d_b_e_q != nullptr) {
      const T* bq = d_b_e_q + ql * ne * h_tot;
      for (std::size_t j = static_cast<std::size_t>(tid); j < ne; j += 256) {
        const T bv = (j == e) ? T(0) : bq[j * h_tot + h_col];
        s_B[(e << 6) + j] = bv;
        s_B[(j << 6) + e] = bv;
      }
    }
    __syncthreads();

    T* s_q = s_q_all + static_cast<std::size_t>(wid) * (kRows * 8);
    T* s_w = s_w_all + static_cast<std::size_t>(wid) * (kRows * 64);
    const std::size_t j0 = static_cast<std::size_t>(lane);
    const std::size_t j1 = static_cast<std::size_t>(lane + 32);
    const bool v0 = (j0 < ne);
    const bool v1 = (j1 < ne);
    T kj0[8], kj1[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      kj0[m] = v0 ? s_K[j0 * 8 + m] : T(0);
      kj1[m] = v1 ? s_K[j1 * 8 + m] : T(0);
    }

    const T* qa_ql = d_qa_q + ql * ne * d_qk + h * 8;
    T* a_ql = a_inout + ql * ne * d_a + h * 64;
    const std::size_t d0 = static_cast<std::size_t>(lane);
    const std::size_t d1 = d0 + 32;
    const std::size_t ne_r4 = (ne + 3u) & ~std::size_t(3);
    const std::size_t ne_r2 = (ne + 1u) & ~std::size_t(1);

    for (std::size_t i0 = static_cast<std::size_t>(wid) * kRows; i0 < ne; i0 += static_cast<std::size_t>(8 * kRows)) {
      const int n_r =
          static_cast<int>((ne - i0 < static_cast<std::size_t>(kRows)) ? (ne - i0) : static_cast<std::size_t>(kRows));
      if (lane < n_r * 8) {
        const int r = lane >> 3;
        const int m = lane & 7;
        const std::size_t i = i0 + static_cast<std::size_t>(r);
        s_q[lane] = qa_ql[i * d_qk + m] + s_gWq[i * 8 + m];
      }
      __syncwarp();

      for (int r = 0; r < n_r; ++r) {
        const std::size_t i = i0 + static_cast<std::size_t>(r);
        T qi[8];
        if constexpr (std::is_same_v<T, float>) {
          const float4 q03 = *reinterpret_cast<const float4*>(s_q + r * 8);
          const float4 q47 = *reinterpret_cast<const float4*>(s_q + r * 8 + 4);
          qi[0] = q03.x;
          qi[1] = q03.y;
          qi[2] = q03.z;
          qi[3] = q03.w;
          qi[4] = q47.x;
          qi[5] = q47.y;
          qi[6] = q47.z;
          qi[7] = q47.w;
        } else {
#pragma unroll
          for (int m = 0; m < 8; ++m)
            qi[m] = s_q[r * 8 + m];
        }
        T z0 = se_neg_inf<T>();
        if (v0) {
          z0 = s_B[(i << 6) + j0];
#pragma unroll
          for (int m = 0; m < 8; ++m)
            z0 = se_fma(qi[m], kj0[m], z0);
        }
        T z1 = se_neg_inf<T>();
        if (v1) {
          z1 = s_B[(i << 6) + j1];
#pragma unroll
          for (int m = 0; m < 8; ++m)
            z1 = se_fma(qi[m], kj1[m], z1);
        }
        const T max_z = warp_max_se<T>(se_fmax(z0, z1));
        const T e0 = v0 ? se_exp(z0 - max_z) : T(0);
        const T e1 = v1 ? se_exp(z1 - max_z) : T(0);
        const T inv_s = T(1) / warp_sum_se<T>(e0 + e1);
        T* wr = s_w + static_cast<std::size_t>(r) * 64;
        wr[j0] = v0 ? (e0 * inv_s) : T(0);
        wr[j1] = v1 ? (e1 * inv_s) : T(0);
      }
      __syncwarp();

      if constexpr (kRows == 4) {
        if (n_r == 4) {
          float a0_0 = 0.0f, a1_0 = 0.0f, a2_0 = 0.0f, a3_0 = 0.0f;
          float a0_1 = 0.0f, a1_1 = 0.0f, a2_1 = 0.0f, a3_1 = 0.0f;
          const float* w0p = s_w;
          const float* w1p = s_w + 64;
          const float* w2p = s_w + 128;
          const float* w3p = s_w + 192;
          for (std::size_t j = 0; j < ne_r4; j += 4) {
            const float v0_0 = s_V[(j + 0) * kVStride + d0];
            const float v1_0 = s_V[(j + 1) * kVStride + d0];
            const float v2_0 = s_V[(j + 2) * kVStride + d0];
            const float v3_0 = s_V[(j + 3) * kVStride + d0];
            const float v0_1 = s_V[(j + 0) * kVStride + d1];
            const float v1_1 = s_V[(j + 1) * kVStride + d1];
            const float v2_1 = s_V[(j + 2) * kVStride + d1];
            const float v3_1 = s_V[(j + 3) * kVStride + d1];
            const float4 fw0 = *reinterpret_cast<const float4*>(w0p + j);
            a0_0 = fmaf(fw0.x, v0_0, fmaf(fw0.y, v1_0, fmaf(fw0.z, v2_0, fmaf(fw0.w, v3_0, a0_0))));
            a0_1 = fmaf(fw0.x, v0_1, fmaf(fw0.y, v1_1, fmaf(fw0.z, v2_1, fmaf(fw0.w, v3_1, a0_1))));
            const float4 fw1 = *reinterpret_cast<const float4*>(w1p + j);
            a1_0 = fmaf(fw1.x, v0_0, fmaf(fw1.y, v1_0, fmaf(fw1.z, v2_0, fmaf(fw1.w, v3_0, a1_0))));
            a1_1 = fmaf(fw1.x, v0_1, fmaf(fw1.y, v1_1, fmaf(fw1.z, v2_1, fmaf(fw1.w, v3_1, a1_1))));
            const float4 fw2 = *reinterpret_cast<const float4*>(w2p + j);
            a2_0 = fmaf(fw2.x, v0_0, fmaf(fw2.y, v1_0, fmaf(fw2.z, v2_0, fmaf(fw2.w, v3_0, a2_0))));
            a2_1 = fmaf(fw2.x, v0_1, fmaf(fw2.y, v1_1, fmaf(fw2.z, v2_1, fmaf(fw2.w, v3_1, a2_1))));
            const float4 fw3 = *reinterpret_cast<const float4*>(w3p + j);
            a3_0 = fmaf(fw3.x, v0_0, fmaf(fw3.y, v1_0, fmaf(fw3.z, v2_0, fmaf(fw3.w, v3_0, a3_0))));
            a3_1 = fmaf(fw3.x, v0_1, fmaf(fw3.y, v1_1, fmaf(fw3.z, v2_1, fmaf(fw3.w, v3_1, a3_1))));
          }
          a_ql[(i0 + 0) * d_a + d0] += a0_0;
          a_ql[(i0 + 0) * d_a + d1] += a0_1;
          a_ql[(i0 + 1) * d_a + d0] += a1_0;
          a_ql[(i0 + 1) * d_a + d1] += a1_1;
          a_ql[(i0 + 2) * d_a + d0] += a2_0;
          a_ql[(i0 + 2) * d_a + d1] += a2_1;
          a_ql[(i0 + 3) * d_a + d0] += a3_0;
          a_ql[(i0 + 3) * d_a + d1] += a3_1;
        } else {
          for (int r = 0; r < n_r; ++r) {
            float a0 = 0.0f, a1 = 0.0f;
            const float* wr = s_w + static_cast<std::size_t>(r) * 64;
            for (std::size_t j = 0; j < ne_r4; j += 4) {
              const float4 fw = *reinterpret_cast<const float4*>(wr + j);
              a0 = fmaf(fw.x, s_V[(j + 0) * kVStride + d0],
                        fmaf(fw.y, s_V[(j + 1) * kVStride + d0],
                             fmaf(fw.z, s_V[(j + 2) * kVStride + d0], fmaf(fw.w, s_V[(j + 3) * kVStride + d0], a0))));
              a1 = fmaf(fw.x, s_V[(j + 0) * kVStride + d1],
                        fmaf(fw.y, s_V[(j + 1) * kVStride + d1],
                             fmaf(fw.z, s_V[(j + 2) * kVStride + d1], fmaf(fw.w, s_V[(j + 3) * kVStride + d1], a1))));
            }
            a_ql[(i0 + static_cast<std::size_t>(r)) * d_a + d0] += a0;
            a_ql[(i0 + static_cast<std::size_t>(r)) * d_a + d1] += a1;
          }
        }
      } else {
        if (n_r == 2) {
          double a0_0 = 0.0, a1_0 = 0.0, a0_1 = 0.0, a1_1 = 0.0;
          const double* w0p = s_w;
          const double* w1p = s_w + 64;
          for (std::size_t j = 0; j < ne_r2; j += 2) {
            const double v0_0 = s_V[(j + 0) * kVStride + d0];
            const double v1_0 = s_V[(j + 1) * kVStride + d0];
            const double v0_1 = s_V[(j + 0) * kVStride + d1];
            const double v1_1 = s_V[(j + 1) * kVStride + d1];
            const double2 dw0 = *reinterpret_cast<const double2*>(w0p + j);
            a0_0 = fma(dw0.x, v0_0, fma(dw0.y, v1_0, a0_0));
            a0_1 = fma(dw0.x, v0_1, fma(dw0.y, v1_1, a0_1));
            const double2 dw1 = *reinterpret_cast<const double2*>(w1p + j);
            a1_0 = fma(dw1.x, v0_0, fma(dw1.y, v1_0, a1_0));
            a1_1 = fma(dw1.x, v0_1, fma(dw1.y, v1_1, a1_1));
          }
          a_ql[(i0 + 0) * d_a + d0] += a0_0;
          a_ql[(i0 + 0) * d_a + d1] += a0_1;
          a_ql[(i0 + 1) * d_a + d0] += a1_0;
          a_ql[(i0 + 1) * d_a + d1] += a1_1;
        } else {
          double a0 = 0.0, a1 = 0.0;
          for (std::size_t j = 0; j < ne_r2; j += 2) {
            const double2 dw = *reinterpret_cast<const double2*>(s_w + j);
            a0 = fma(dw.x, s_V[(j + 0) * kVStride + d0], fma(dw.y, s_V[(j + 1) * kVStride + d0], a0));
            a1 = fma(dw.x, s_V[(j + 0) * kVStride + d1], fma(dw.y, s_V[(j + 1) * kVStride + d1], a1));
          }
          a_ql[i0 * d_a + d0] += a0;
          a_ql[i0 * d_a + d1] += a1;
        }
      }
      __syncwarp();
    }
    return;
  }

  __syncthreads();

  T* s_q = s_q_all + static_cast<std::size_t>(wid) * (kRows * 8);
  T* s_we = s_we_all + static_cast<std::size_t>(wid) * kRows;
  T* s_w = s_w_all + static_cast<std::size_t>(wid) * (kRows * 64);

  const std::size_t j0 = static_cast<std::size_t>(lane);
  const std::size_t j1 = static_cast<std::size_t>(lane + 32);
  const bool v0 = (j0 < ne);
  const bool v1 = (j1 < ne);
  const std::size_t d0 = static_cast<std::size_t>(lane);
  const std::size_t d1 = d0 + 32;
  const std::size_t ne_r4 = (ne + 3u) & ~std::size_t(3);
  const std::size_t ne_r2 = (ne + 1u) & ~std::size_t(1);

  // For small `n_q` (`2..4`, e.g., SE-MTM!), assign warps to `(ql, row_tile)` pairs for 100% warp occupancy!
  const std::size_t n_rtiles = (ne + static_cast<std::size_t>(kRows) - 1) / static_cast<std::size_t>(kRows);
  const bool split_rtiles = (n_q < 8);
  const std::size_t total_tasks = split_rtiles ? (n_q * n_rtiles) : n_q;

  std::size_t loaded_ql = ~std::size_t(0);
  std::size_t e = 0;
  const T* q_row = nullptr;
  const T* bq = nullptr;
  T kj0[8], kj1[8];
  T v_e_d0 = T(0), v_e_d1 = T(0);
  T bq_j0 = T(0), bq_j1 = T(0);

  for (std::size_t task = static_cast<std::size_t>(wid); task < total_tasks; task += 8) {
    const std::size_t ql = split_rtiles ? (q_start + task / n_rtiles) : (q_start + task);
    const std::size_t i_begin = split_rtiles ? ((task % n_rtiles) * static_cast<std::size_t>(kRows)) : 0;
    const std::size_t i_end_cand = i_begin + static_cast<std::size_t>(kRows);
    const std::size_t i_end = split_rtiles ? ((i_end_cand < ne) ? i_end_cand : ne) : ne;

    if (ql != loaded_ql) {
      loaded_ql = ql;
      const int g = d_move_group[q0 + ql];
      e = static_cast<std::size_t>(d_group_elec[g]);
      q_row = d_dn_qkvga_q + ql * dn_cols;
      bq = (d_b_e_q != nullptr) ? (d_b_e_q + ql * ne * h_tot) : nullptr;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const T ke_m = q_row[d_qk + h * 8 + m];
        kj0[m] = v0 ? ((j0 == e) ? ke_m : s_K[j0 * 8 + m]) : T(0);
        kj1[m] = v1 ? ((j1 == e) ? ke_m : s_K[j1 * 8 + m]) : T(0);
      }
      v_e_d0 = q_row[2 * d_qk + h * 64 + d0];
      v_e_d1 = q_row[2 * d_qk + h * 64 + d1];
      bq_j0 = (v0 && j0 != e && bq != nullptr) ? bq[j0 * h_tot + h_col] : T(0);
      bq_j1 = (v1 && j1 != e && bq != nullptr) ? bq[j1 * h_tot + h_col] : T(0);
    }

    const T* qa_ql = d_qa_q + ql * ne * d_qk + h * 8;
    T* a_ql = a_inout + ql * ne * d_a + h * 64;

    for (std::size_t i0 = i_begin; i0 < i_end; i0 += static_cast<std::size_t>(kRows)) {
      const int n_r =
          static_cast<int>((ne - i0 < static_cast<std::size_t>(kRows)) ? (ne - i0) : static_cast<std::size_t>(kRows));
      if (lane < n_r * 8) {
        const int r = lane >> 3;
        const int m = lane & 7;
        const std::size_t i = i0 + static_cast<std::size_t>(r);
        const T gwq_im = (i == e) ? q_row[h * 8 + m] : s_gWq[i * 8 + m];
        s_q[lane] = qa_ql[i * d_qk + m] + gwq_im;
      }
      __syncwarp();

      for (int r = 0; r < n_r; ++r) {
        const std::size_t i = i0 + static_cast<std::size_t>(r);
        T qi[8];
        if constexpr (std::is_same_v<T, float>) {
          const float4 q03 = *reinterpret_cast<const float4*>(s_q + r * 8);
          const float4 q47 = *reinterpret_cast<const float4*>(s_q + r * 8 + 4);
          qi[0] = q03.x;
          qi[1] = q03.y;
          qi[2] = q03.z;
          qi[3] = q03.w;
          qi[4] = q47.x;
          qi[5] = q47.y;
          qi[6] = q47.z;
          qi[7] = q47.w;
        } else {
#pragma unroll
          for (int m = 0; m < 8; ++m)
            qi[m] = s_q[r * 8 + m];
        }
        const T b_ie = (bq != nullptr && i != e) ? bq[i * h_tot + h_col] : T(0);
        T z0 = se_neg_inf<T>();
        if (v0) {
          z0 = (i == e) ? bq_j0 : ((j0 == e) ? b_ie : s_B[(i << 6) + j0]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            z0 = se_fma(qi[m], kj0[m], z0);
        }
        T z1 = se_neg_inf<T>();
        if (v1) {
          z1 = (i == e) ? bq_j1 : ((j1 == e) ? b_ie : s_B[(i << 6) + j1]);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            z1 = se_fma(qi[m], kj1[m], z1);
        }
        const T max_z = warp_max_se<T>(se_fmax(z0, z1));
        const T e0 = v0 ? se_exp(z0 - max_z) : T(0);
        const T e1 = v1 ? se_exp(z1 - max_z) : T(0);
        const T inv_s = T(1) / warp_sum_se<T>(e0 + e1);
        const T w0 = v0 ? (e0 * inv_s) : T(0);
        const T w1 = v1 ? (e1 * inv_s) : T(0);
        T* wr = s_w + static_cast<std::size_t>(r) * 64;
        if (v0 && j0 == e) {
          s_we[r] = w0;
          wr[j0] = T(0);
        } else {
          wr[j0] = w0;
        }
        if (v1 && j1 == e) {
          s_we[r] = w1;
          wr[j1] = T(0);
        } else {
          wr[j1] = w1;
        }
      }
      __syncwarp();

      if constexpr (kRows == 4) {
        if (n_r == 4) {
          float a0_0 = s_we[0] * v_e_d0, a1_0 = s_we[1] * v_e_d0;
          float a2_0 = s_we[2] * v_e_d0, a3_0 = s_we[3] * v_e_d0;
          float a0_1 = s_we[0] * v_e_d1, a1_1 = s_we[1] * v_e_d1;
          float a2_1 = s_we[2] * v_e_d1, a3_1 = s_we[3] * v_e_d1;
          const float* w0p = s_w;
          const float* w1p = s_w + 64;
          const float* w2p = s_w + 128;
          const float* w3p = s_w + 192;
          for (std::size_t j = 0; j < ne_r4; j += 4) {
            const float v0_0 = s_V[(j + 0) * kVStride + d0];
            const float v1_0 = s_V[(j + 1) * kVStride + d0];
            const float v2_0 = s_V[(j + 2) * kVStride + d0];
            const float v3_0 = s_V[(j + 3) * kVStride + d0];
            const float v0_1 = s_V[(j + 0) * kVStride + d1];
            const float v1_1 = s_V[(j + 1) * kVStride + d1];
            const float v2_1 = s_V[(j + 2) * kVStride + d1];
            const float v3_1 = s_V[(j + 3) * kVStride + d1];
            const float4 fw0 = *reinterpret_cast<const float4*>(w0p + j);
            a0_0 = fmaf(fw0.x, v0_0, fmaf(fw0.y, v1_0, fmaf(fw0.z, v2_0, fmaf(fw0.w, v3_0, a0_0))));
            a0_1 = fmaf(fw0.x, v0_1, fmaf(fw0.y, v1_1, fmaf(fw0.z, v2_1, fmaf(fw0.w, v3_1, a0_1))));
            const float4 fw1 = *reinterpret_cast<const float4*>(w1p + j);
            a1_0 = fmaf(fw1.x, v0_0, fmaf(fw1.y, v1_0, fmaf(fw1.z, v2_0, fmaf(fw1.w, v3_0, a1_0))));
            a1_1 = fmaf(fw1.x, v0_1, fmaf(fw1.y, v1_1, fmaf(fw1.z, v2_1, fmaf(fw1.w, v3_1, a1_1))));
            const float4 fw2 = *reinterpret_cast<const float4*>(w2p + j);
            a2_0 = fmaf(fw2.x, v0_0, fmaf(fw2.y, v1_0, fmaf(fw2.z, v2_0, fmaf(fw2.w, v3_0, a2_0))));
            a2_1 = fmaf(fw2.x, v0_1, fmaf(fw2.y, v1_1, fmaf(fw2.z, v2_1, fmaf(fw2.w, v3_1, a2_1))));
            const float4 fw3 = *reinterpret_cast<const float4*>(w3p + j);
            a3_0 = fmaf(fw3.x, v0_0, fmaf(fw3.y, v1_0, fmaf(fw3.z, v2_0, fmaf(fw3.w, v3_0, a3_0))));
            a3_1 = fmaf(fw3.x, v0_1, fmaf(fw3.y, v1_1, fmaf(fw3.z, v2_1, fmaf(fw3.w, v3_1, a3_1))));
          }
          a_ql[(i0 + 0) * d_a + d0] += a0_0;
          a_ql[(i0 + 0) * d_a + d1] += a0_1;
          a_ql[(i0 + 1) * d_a + d0] += a1_0;
          a_ql[(i0 + 1) * d_a + d1] += a1_1;
          a_ql[(i0 + 2) * d_a + d0] += a2_0;
          a_ql[(i0 + 2) * d_a + d1] += a2_1;
          a_ql[(i0 + 3) * d_a + d0] += a3_0;
          a_ql[(i0 + 3) * d_a + d1] += a3_1;
        } else {
          for (int r = 0; r < n_r; ++r) {
            float a0 = s_we[r] * v_e_d0;
            float a1 = s_we[r] * v_e_d1;
            const float* wr = s_w + static_cast<std::size_t>(r) * 64;
            for (std::size_t j = 0; j < ne_r4; j += 4) {
              const float4 fw = *reinterpret_cast<const float4*>(wr + j);
              a0 = fmaf(fw.x, s_V[(j + 0) * kVStride + d0],
                        fmaf(fw.y, s_V[(j + 1) * kVStride + d0],
                             fmaf(fw.z, s_V[(j + 2) * kVStride + d0], fmaf(fw.w, s_V[(j + 3) * kVStride + d0], a0))));
              a1 = fmaf(fw.x, s_V[(j + 0) * kVStride + d1],
                        fmaf(fw.y, s_V[(j + 1) * kVStride + d1],
                             fmaf(fw.z, s_V[(j + 2) * kVStride + d1], fmaf(fw.w, s_V[(j + 3) * kVStride + d1], a1))));
            }
            a_ql[(i0 + static_cast<std::size_t>(r)) * d_a + d0] += a0;
            a_ql[(i0 + static_cast<std::size_t>(r)) * d_a + d1] += a1;
          }
        }
      } else {
        if (n_r == 2) {
          double a0_0 = s_we[0] * v_e_d0, a1_0 = s_we[1] * v_e_d0;
          double a0_1 = s_we[0] * v_e_d1, a1_1 = s_we[1] * v_e_d1;
          const double* w0p = s_w;
          const double* w1p = s_w + 64;
          for (std::size_t j = 0; j < ne_r2; j += 2) {
            const double v0_0 = s_V[(j + 0) * kVStride + d0];
            const double v1_0 = s_V[(j + 1) * kVStride + d0];
            const double v0_1 = s_V[(j + 0) * kVStride + d1];
            const double v1_1 = s_V[(j + 1) * kVStride + d1];
            const double2 dw0 = *reinterpret_cast<const double2*>(w0p + j);
            a0_0 = fma(dw0.x, v0_0, fma(dw0.y, v1_0, a0_0));
            a0_1 = fma(dw0.x, v0_1, fma(dw0.y, v1_1, a0_1));
            const double2 dw1 = *reinterpret_cast<const double2*>(w1p + j);
            a1_0 = fma(dw1.x, v0_0, fma(dw1.y, v1_0, a1_0));
            a1_1 = fma(dw1.x, v0_1, fma(dw1.y, v1_1, a1_1));
          }
          a_ql[(i0 + 0) * d_a + d0] += a0_0;
          a_ql[(i0 + 0) * d_a + d1] += a0_1;
          a_ql[(i0 + 1) * d_a + d0] += a1_0;
          a_ql[(i0 + 1) * d_a + d1] += a1_1;
        } else {
          double a0 = s_we[0] * v_e_d0;
          double a1 = s_we[0] * v_e_d1;
          for (std::size_t j = 0; j < ne_r2; j += 2) {
            const double2 dw = *reinterpret_cast<const double2*>(s_w + j);
            a0 = fma(dw.x, s_V[(j + 0) * kVStride + d0], fma(dw.y, s_V[(j + 1) * kVStride + d0], a0));
            a1 = fma(dw.x, s_V[(j + 0) * kVStride + d1], fma(dw.y, s_V[(j + 1) * kVStride + d1], a1));
          }
          a_ql[i0 * d_a + d0] += a0;
          a_ql[i0 * d_a + d1] += a1;
        }
      }
      __syncwarp();
    }
  }
}

// Fast 8-Warp Walker-Tiled Dense Attention for `64 < ne <= 128, qk_dim == 8, v_dim == 64`!
// Keeps full `s_B[ne * ne]` in SMEM (zero `upair_index_se` global reads!) and caches `s_V_lo` (`32` cols)
// or full `s_V` (`64` cols when `kFullV`) in padded SMEM (`33`/`65` stride -> ZERO bank conflicts!).
template <typename T, bool kFullV>
__global__ __launch_bounds__(256) void se_dense_attn_walker_8x64_ne128_kernel(std::size_t N_wtiles,
                                                                              std::size_t q0,
                                                                              std::size_t ne,
                                                                              std::size_t H,
                                                                              std::size_t h_tot,
                                                                              std::size_t bias_col0,
                                                                              const int* d_wt_wloc,
                                                                              const int* d_wt_qstart,
                                                                              const int* d_wt_qend,
                                                                              const int* d_group_elec,
                                                                              const int* d_move_group,
                                                                              const T* d_dn_qkvga_base,
                                                                              const T* d_b_u_all_base,
                                                                              const T* d_dn_qkvga_q,
                                                                              const T* d_b_e_q,
                                                                              const T* d_qa_q,
                                                                              T* a_inout) {
  const std::size_t h = static_cast<std::size_t>(blockIdx.x);
  const std::size_t wt = static_cast<std::size_t>(blockIdx.y);
  if (wt >= N_wtiles || h >= H)
    return;

  const std::size_t w_loc = static_cast<std::size_t>(d_wt_wloc[wt]);
  const std::size_t q_start = static_cast<std::size_t>(d_wt_qstart[wt]);
  const std::size_t q_end = static_cast<std::size_t>(d_wt_qend[wt]);
  const std::size_t n_q = q_end - q_start;
  const std::size_t d_qk = H * 8;
  const std::size_t d_a = H * 64;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t h_col = bias_col0 + h;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  constexpr std::size_t kVCols = kFullV ? 64 : 32;
  constexpr std::size_t kVStride = kFullV ? 65 : 33;
  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_gWq = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 8 * sizeof(T), 16);
  T* s_K = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * 8 * sizeof(T), 16);
  T* s_B = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * ne * sizeof(T), 16);
  T* s_V = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * kVStride * sizeof(T), 16);
  T* s_w_all = reinterpret_cast<T*>(smem_raw + off_b);

  const T* base_w = d_dn_qkvga_base + w_loc * ne * dn_cols;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * 8; idx += 256) {
    const std::size_t j = idx >> 3;
    const std::size_t m = idx & 7;
    s_gWq[idx] = base_w[j * dn_cols + h * 8 + m];
    s_K[idx] = base_w[j * dn_cols + d_qk + h * 8 + m];
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * kVCols; idx += 256) {
    const std::size_t j = idx / kVCols;
    const std::size_t d = idx % kVCols;
    s_V[j * kVStride + d] = base_w[j * dn_cols + 2 * d_qk + h * 64 + d];
  }
  for (std::size_t i = static_cast<std::size_t>(tid); i < ne; i += 256) {
    s_B[i * ne + i] = T(0);
  }
  if (d_b_u_all_base != nullptr) {
    const T* bu_w = d_b_u_all_base + w_loc * n_upairs * h_tot;
    for (std::size_t up = static_cast<std::size_t>(tid); up < n_upairs; up += 256) {
      std::size_t i = 0, j = 0;
      unpack_upair_se(up, ne, i, j);
      const T bv = bu_w[up * h_tot + h_col];
      s_B[i * ne + j] = bv;
      s_B[j * ne + i] = bv;
    }
  }
  __syncthreads();

  T* s_w = s_w_all + static_cast<std::size_t>(wid) * 128;
  const std::size_t j0 = static_cast<std::size_t>(lane);
  const std::size_t j1 = j0 + 32;
  const std::size_t j2 = j0 + 64;
  const std::size_t j3 = j0 + 96;
  const bool v0 = (j0 < ne), v1 = (j1 < ne), v2 = (j2 < ne), v3 = (j3 < ne);
  const std::size_t d0 = static_cast<std::size_t>(lane);
  const std::size_t d1 = d0 + 32;

  const bool split_rows = (n_q < 8);
  const std::size_t total_tasks = split_rows ? (n_q * 8u) : n_q;

  std::size_t loaded_ql = ~std::size_t(0);
  std::size_t e = 0;
  const T* q_row = nullptr;
  const T* bq = nullptr;
  T k0[8], k1[8], k2[8], k3[8];
  T v_e0 = T(0), v_e1 = T(0);
  T bq0 = T(0), bq1 = T(0), bq2 = T(0), bq3 = T(0);

  for (std::size_t task = static_cast<std::size_t>(wid); task < total_tasks; task += 8) {
    const std::size_t ql = split_rows ? (q_start + task / 8u) : (q_start + task);
    const std::size_t i_start = split_rows ? (task % 8u) : 0;
    const std::size_t i_step = split_rows ? 8u : 1u;

    if (ql != loaded_ql) {
      loaded_ql = ql;
      e = static_cast<std::size_t>(d_group_elec[d_move_group[q0 + ql]]);
      q_row = d_dn_qkvga_q + ql * dn_cols;
      bq = (d_b_e_q != nullptr) ? (d_b_e_q + ql * ne * h_tot) : nullptr;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const T ke = q_row[d_qk + h * 8 + m];
        k0[m] = v0 ? ((j0 == e) ? ke : s_K[j0 * 8 + m]) : T(0);
        k1[m] = v1 ? ((j1 == e) ? ke : s_K[j1 * 8 + m]) : T(0);
        k2[m] = v2 ? ((j2 == e) ? ke : s_K[j2 * 8 + m]) : T(0);
        k3[m] = v3 ? ((j3 == e) ? ke : s_K[j3 * 8 + m]) : T(0);
      }
      v_e0 = q_row[2 * d_qk + h * 64 + d0];
      v_e1 = q_row[2 * d_qk + h * 64 + d1];
      bq0 = (v0 && j0 != e && bq != nullptr) ? bq[j0 * h_tot + h_col] : T(0);
      bq1 = (v1 && j1 != e && bq != nullptr) ? bq[j1 * h_tot + h_col] : T(0);
      bq2 = (v2 && j2 != e && bq != nullptr) ? bq[j2 * h_tot + h_col] : T(0);
      bq3 = (v3 && j3 != e && bq != nullptr) ? bq[j3 * h_tot + h_col] : T(0);
    }

    const T* qa_ql = d_qa_q + ql * ne * d_qk + h * 8;
    T* a_ql = a_inout + ql * ne * d_a + h * 64;

    for (std::size_t i = i_start; i < ne; i += i_step) {
      T qi[8];
      const T* qai = qa_ql + i * d_qk;
      const T* gwqi = (i == e) ? (q_row + h * 8) : (s_gWq + i * 8);
#pragma unroll
      for (int m = 0; m < 8; ++m)
        qi[m] = qai[m] + gwqi[m];

      const T b_ie = (bq != nullptr && i != e) ? bq[i * h_tot + h_col] : T(0);
      const T* bi_row = s_B + i * ne;
      T z0 = se_neg_inf<T>(), z1 = se_neg_inf<T>(), z2 = se_neg_inf<T>(), z3 = se_neg_inf<T>();
      if (v0) {
        z0 = (i == e) ? bq0 : ((j0 == e) ? b_ie : bi_row[j0]);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          z0 = se_fma(qi[m], k0[m], z0);
      }
      if (v1) {
        z1 = (i == e) ? bq1 : ((j1 == e) ? b_ie : bi_row[j1]);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          z1 = se_fma(qi[m], k1[m], z1);
      }
      if (v2) {
        z2 = (i == e) ? bq2 : ((j2 == e) ? b_ie : bi_row[j2]);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          z2 = se_fma(qi[m], k2[m], z2);
      }
      if (v3) {
        z3 = (i == e) ? bq3 : ((j3 == e) ? b_ie : bi_row[j3]);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          z3 = se_fma(qi[m], k3[m], z3);
      }
      const T max_z = warp_max_se<T>(se_fmax(se_fmax(z0, z1), se_fmax(z2, z3)));
      const T e0 = v0 ? se_exp(z0 - max_z) : T(0);
      const T e1 = v1 ? se_exp(z1 - max_z) : T(0);
      const T e2 = v2 ? se_exp(z2 - max_z) : T(0);
      const T e3 = v3 ? se_exp(z3 - max_z) : T(0);
      const T inv_s = T(1) / warp_sum_se<T>((e0 + e1) + (e2 + e3));
      if (v0)
        s_w[j0] = e0 * inv_s;
      if (v1)
        s_w[j1] = e1 * inv_s;
      if (v2)
        s_w[j2] = e2 * inv_s;
      if (v3)
        s_w[j3] = e3 * inv_s;
      __syncwarp();

      const T we = s_w[e];
      T acc0 = we * v_e0;
      T acc1 = we * v_e1;
      const T* vh_glob = base_w + 2 * d_qk + h * 64 + d1;
      for (std::size_t j = 0; j < ne; ++j) {
        if (j == e)
          continue;
        const T wj = s_w[j];
        acc0 = se_fma(wj, s_V[j * kVStride + d0], acc0);
        if constexpr (kFullV) {
          acc1 = se_fma(wj, s_V[j * kVStride + d1], acc1);
        } else {
          acc1 = se_fma(wj, vh_glob[j * dn_cols], acc1);
        }
      }
      a_ql[i * d_a + d0] += acc0;
      a_ql[i * d_a + d1] += acc1;
      __syncwarp();
    }
  }
}

// Fused Dense MLP + Residual + RMSNorm (in-place on `a_inout`):
// `a = RMSNorm(a + tanh(H_a + gW_ga + b_a))`, spill-free register-cached for `d_a <= 256`!
template <typename T>
__global__ void se_dense_mlp_res_rmsnorm_kernel(std::size_t Q_c,
                                                std::size_t q0,
                                                std::size_t w0,
                                                std::size_t ne,
                                                std::size_t d_a,
                                                std::size_t dn_cols,
                                                std::size_t ga_off,
                                                const int* d_group_walker,
                                                const int* d_group_elec,
                                                const int* d_move_group,
                                                const T* d_dn_qkvga_base,
                                                const T* d_dn_qkvga_q,
                                                const T* d_H_a,
                                                const T* d_b_a,
                                                const T* d_norm_a_opt,
                                                T* a_inout) {
  const std::size_t qi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (qi >= Q_c * ne)
    return;
  const std::size_t ql = qi / ne;
  const std::size_t i = qi % ne;
  const int g = d_move_group[q0 + ql];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);

  const T* ga_ptr =
      (i == e) ? (d_dn_qkvga_q + ql * dn_cols + ga_off) : (d_dn_qkvga_base + (w_loc * ne + i) * dn_cols + ga_off);
  const T* ha_ptr = d_H_a + qi * d_a;
  T* a_ptr = a_inout + qi * d_a;

  if (d_a <= 256) {
    T pre_r[8];
    T ms = T(0);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(k) * 32;
      if (c < d_a) {
        const T pre = a_ptr[c] + se_tanh(ha_ptr[c] + ga_ptr[c] + d_b_a[c]);
        pre_r[k] = pre;
        if (d_norm_a_opt != nullptr)
          ms = se_fma(pre, pre, ms);
        else
          a_ptr[c] = pre;
      }
    }
    if (d_norm_a_opt != nullptr) {
      const T sc = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(d_a) + static_cast<T>(kRmsNormEps));
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(k) * 32;
        if (c < d_a) {
          a_ptr[c] = d_norm_a_opt[c] * pre_r[k] * sc;
        }
      }
    }
  } else {
    T ms = T(0);
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_a; c += 32) {
      const T pre = a_ptr[c] + se_tanh(ha_ptr[c] + ga_ptr[c] + d_b_a[c]);
      a_ptr[c] = pre;
      if (d_norm_a_opt != nullptr)
        ms = se_fma(pre, pre, ms);
    }
    if (d_norm_a_opt != nullptr) {
      const T sc = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(d_a) + static_cast<T>(kRmsNormEps));
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_a; c += 32) {
        a_ptr[c] = d_norm_a_opt[c] * a_ptr[c] * sc;
      }
    }
  }
}

// =============================================================================
// 7. Stage B.5: Exact Division-Free Warp LU, Spill-Free Walker-Tiled Lemma,
//    Direct Flagged-Det Slater (`se_block_lu_factor_only_smem`), & Tiny4 Slater
// =============================================================================

template <typename InvT>
__device__ __forceinline__ void se_warp_lu_slogdet_guard(int dim,
                                                         InvT* s_C,
                                                         InvT* s_fac,
                                                         double& sign_out,
                                                         double& logabs_out,
                                                         double& max_c_init_out,
                                                         double& min_piv_out) {
  using MagT = std::conditional_t<std::is_same_v<InvT, SeDf64>, float, double>;
  const int lane = static_cast<int>(threadIdx.x & 31);
  MagT max_c = MagT(0);
  int nonfinite = 0;
  const int dd = dim * dim;
  for (int idx = lane; idx < dd; idx += 32) {
    const InvT cval = s_C[idx];
    if (!inv_isfinite(cval)) {
      nonfinite = 1;
    } else {
      const MagT av =
          std::is_same_v<InvT, SeDf64> ? static_cast<MagT>(inv_abs_f32(cval)) : static_cast<MagT>(inv_abs_f64(cval));
      if (av > max_c)
        max_c = av;
    }
  }
  const bool any_nonfinite = (__ballot_sync(kFullMask, nonfinite != 0) != 0);
  max_c_init_out = any_nonfinite ? INFINITY : static_cast<double>(warp_max_se<MagT>(max_c));
  if (any_nonfinite) {
    sign_out = 0.0;
    logabs_out = NAN;
    min_piv_out = 0.0;
    return;
  }

  double sgn = 1.0;
  double logabs = 0.0;
  double log_prod = 1.0;
  MagT min_piv = static_cast<MagT>(INFINITY);

  for (int p = 0; p < dim; ++p) {
    MagT my_abs = MagT(-1);
    int my_row = p;
    for (int r = p + lane; r < dim; r += 32) {
      const InvT cval = s_C[r * dim + p];
      const MagT v = inv_isfinite(cval) ? (std::is_same_v<InvT, SeDf64> ? static_cast<MagT>(inv_abs_f32(cval))
                                                                        : static_cast<MagT>(inv_abs_f64(cval)))
                                        : MagT(-1);
      if (v > my_abs) {
        my_abs = v;
        my_row = r;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const MagT oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!(my_abs > MagT(0))) {
      sgn = 0.0;
      logabs = -INFINITY;
      log_prod = 1.0;
      min_piv = MagT(0);
      break;
    }
    if (my_abs < min_piv)
      min_piv = my_abs;
    if (my_row != p) {
      sgn = -sgn;
      for (int c = p + lane; c < dim; c += 32) {
        const InvT tmp = s_C[p * dim + c];
        s_C[p * dim + c] = s_C[my_row * dim + c];
        s_C[my_row * dim + c] = tmp;
      }
      __syncwarp();
    }
    const InvT piv = s_C[p * dim + p];
    if (inv_is_neg(piv))
      sgn = -sgn;
    if (lane == 0) {
      log_prod *= inv_abs_f64(piv);
      if (log_prod < 1.0e-100 || log_prod > 1.0e100) {
        logabs += log(log_prod);
        log_prod = 1.0;
      }
    }
    if (p + 1 < dim) {
      const InvT inv_piv = inv_div(inv_one<InvT>(), piv);
      for (int r = p + 1 + lane; r < dim; r += 32) {
        s_fac[r] = inv_mul(s_C[r * dim + p], inv_piv);
      }
      __syncwarp();
      const int m = dim - 1 - p;
      if (m <= 8) {
        const int c_off = lane & 7;
        const int r_off = lane >> 3;
        if (c_off < m) {
          const int c = p + 1 + c_off;
          const InvT u_pc = s_C[p * dim + c];
          for (int r = p + 1 + r_off; r < dim; r += 4) {
            s_C[r * dim + c] = inv_fma(inv_neg(s_fac[r]), u_pc, s_C[r * dim + c]);
          }
        }
      } else if (m <= 16) {
        const int c_off = lane & 15;
        const int r_off = lane >> 4;
        if (c_off < m) {
          const int c = p + 1 + c_off;
          const InvT u_pc = s_C[p * dim + c];
          for (int r = p + 1 + r_off; r < dim; r += 2) {
            s_C[r * dim + c] = inv_fma(inv_neg(s_fac[r]), u_pc, s_C[r * dim + c]);
          }
        }
      } else if (dim <= 32) {
        const bool active_c = (lane > p && lane < dim);
        const InvT u_pc = active_c ? s_C[p * dim + lane] : inv_zero<InvT>();
        if (active_c) {
          for (int r = p + 1; r < dim; ++r) {
            s_C[r * dim + lane] = inv_fma(inv_neg(s_fac[r]), u_pc, s_C[r * dim + lane]);
          }
        }
      } else {
        for (int r = p + 1; r < dim; ++r) {
          const InvT f = inv_neg(s_fac[r]);
          for (int c = p + 1 + lane; c < dim; c += 32) {
            s_C[r * dim + c] = inv_fma(f, s_C[p * dim + c], s_C[r * dim + c]);
          }
        }
      }
      __syncwarp();
    }
  }
  if (lane == 0 && sgn != 0.0 && log_prod != 1.0) {
    logabs += log(log_prod);
  }
  sign_out = sgn;
  logabs_out = logabs;
  min_piv_out = static_cast<double>(min_piv);
}

// Path 5A (`use_lemma == true`): Spill-Free Walker-Tiled Rank-(R+1) Lemma!
// Grid: `dim3(K, N_wtiles)` (`k` fast-varying for 16x L2 reuse across determinants!), Block: `256` (8 warps).
// Inner matmuls (`y = da_e @ M_inv`, `C_upd = [y; B] @ dP`) use native `T` (`float` in FP32 for 2x
// throughput + 2x occupancy + `float4` loads, `double` in FP64 with `double2` loads), while `M_inv`
// inversion, `s_C`, `17x17` `LU(C)`, `logdets`, and `LogSumExp` ALWAYS run in exact IEEE FP64!
template <typename T, int kRankSpec, bool kUseSmemMinv, typename InvT = double>
__global__ __launch_bounds__(256, std::is_same_v<T, float> ? 4 : 3) void se_rank_rp1_lemma_walker_kernel(
    std::size_t N_wtiles,
    std::size_t q0,
    std::size_t Q_c,
    std::size_t ne,
    std::size_t ns0,
    std::size_t s1,
    std::size_t ns1,
    std::size_t K,
    std::size_t rank_rt,
    double max_c_limit,
    double min_piv_ratio,
    const int* d_wt_wloc,
    const int* d_wt_qstart,
    const int* d_wt_qend,
    const int* d_group_elec,
    const int* d_move_group,
    const std::uint8_t* d_det_bad,
    const InvT* d_Minv_in,
    const InvT* d_Bmat_in,
    const T* d_a1e_base,
    const T* d_P_base,
    const T* d_env_lr_base,
    const double* d_signs_base,
    const double* d_logdets_base,
    const T* d_a1e_e_q,
    const T* d_env_lr_e_q,
    const T* d_olr_spin,
    unsigned int* d_direct_cnt,
    int* d_direct_ql,
    int* d_direct_k,
    std::uint8_t* d_move_fb,
    unsigned int* d_move_fb_cnt,
    double* signs_q_out,
    double* logdets_q_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t wt = static_cast<std::size_t>(blockIdx.y);
  if (wt >= N_wtiles || k >= K)
    return;

  const std::size_t w_loc = static_cast<std::size_t>(d_wt_wloc[wt]);
  const std::size_t q_start = static_cast<std::size_t>(d_wt_qstart[wt]);
  const std::size_t q_end = static_cast<std::size_t>(d_wt_qend[wt]);
  const std::size_t wk = w_loc * K + k;
  const int tid = static_cast<int>(threadIdx.x);

  if (d_det_bad != nullptr && d_det_bad[wk] != 0) {
    const std::size_t n_m = q_end - q_start;
    __shared__ unsigned int s_base;
    if (tid == 0)
      s_base = atomicAdd(d_direct_cnt, static_cast<unsigned int>(n_m));
    __syncthreads();
    for (std::size_t i = static_cast<std::size_t>(tid); i < n_m; i += 256) {
      d_direct_ql[s_base + i] = static_cast<int>(q_start + i);
      d_direct_k[s_base + i] = static_cast<int>(k);
    }
    return;
  }

  const std::size_t rank = (kRankSpec > 0) ? static_cast<std::size_t>(kRankSpec) : rank_rt;
  const std::size_t dim = rank + 1;
  const std::size_t mr_act = K * rank;
  const std::size_t ne_pad = (ne & 1u) ? ne : (ne + 1);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  // Store transposed `s_B_T[i * rank + s]` (`ne x rank` of `T`, 16B aligned for `float4`/`double2`!)
  T* s_B_T = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * rank * sizeof(T), 16);
  T* s_da_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * ne * sizeof(T), 16);
  T* s_y_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * ne * sizeof(T), 16);
  InvT* s_C_all = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * dim * dim * sizeof(InvT), 16);
  InvT* s_fac_all = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * dim * sizeof(InvT), 16);

  T* s_Minv = nullptr;
  T* s_Pbase = nullptr;
  T* s_env = nullptr;

  const InvT* g_Minv = d_Minv_in + wk * ne * ne;
  const InvT* g_B = d_Bmat_in + wk * rank * ne;
  const T* g_a1e_base = d_a1e_base + wk * ne * ne;
  const T* g_Pbase = d_P_base + wk * ne * rank;
  const T* g_env = d_env_lr_base + wk * ne * rank;

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * rank; idx += 256) {
    const std::size_t i = idx / rank;
    const std::size_t s = idx % rank;
    s_B_T[idx] = inv_to_t<T>(g_B[s * ne + i]);
  }
  if constexpr (kUseSmemMinv) {
    s_Minv = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + ne * ne_pad * sizeof(T), 16);
    s_Pbase = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + ne * rank * sizeof(T), 16);
    s_env = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + ne * rank * sizeof(T), 16);

    for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * ne; idx += 256) {
      const std::size_t j = idx / ne;
      const std::size_t i = idx % ne;
      s_Minv[j * ne_pad + i] = inv_to_t<T>(g_Minv[idx]);
    }
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * rank; idx += 256) {
      s_Pbase[idx] = g_Pbase[idx];
      s_env[idx] = g_env[idx];
    }
  }
  __syncthreads();

  const T* Pbase_ptr = kUseSmemMinv ? s_Pbase : g_Pbase;
  const T* env_ptr = kUseSmemMinv ? s_env : g_env;
  const double sgn_base = d_signs_base[wk];
  const double ld_base = d_logdets_base[wk];

  T* s_da = s_da_all + static_cast<std::size_t>(wid) * ne;
  T* s_y = s_y_all + static_cast<std::size_t>(wid) * ne;
  InvT* s_C = s_C_all + static_cast<std::size_t>(wid) * dim * dim;
  InvT* s_fac = s_fac_all + static_cast<std::size_t>(wid) * dim;

  for (std::size_t ql = q_start + static_cast<std::size_t>(wid); ql < q_end; ql += 8) {
    const std::size_t e = static_cast<std::size_t>(d_group_elec[d_move_group[q0 + ql]]);
    const T* a1e_e = d_a1e_e_q + (ql * K + k) * ne;
    const T* a1e_b_e = g_a1e_base + e * ne;
    const T* env_e = d_env_lr_e_q + (ql * K + k) * rank;

    // 1. `da_e[j] = a1e_e[j] - a1e_base[e, j]` and `y = da_e @ M_inv`
    for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
      s_da[i] = a1e_e[i] - a1e_b_e[i];
    }
    __syncwarp();
    if constexpr (kUseSmemMinv) {
      if (ne <= 64) {
        const std::size_t i0 = static_cast<std::size_t>(lane);
        const std::size_t i1 = static_cast<std::size_t>(lane + 32);
        const bool v0 = (i0 < ne);
        const bool v1 = (i1 < ne);
        T y0 = T(0), y1 = T(0);
#pragma unroll 4
        for (std::size_t j = 0; j < ne; ++j) {
          const T daj = s_da[j];
          const T* mr = s_Minv + j * ne_pad;
          if (v0)
            y0 = se_fma(daj, mr[i0], y0);
          if (v1)
            y1 = se_fma(daj, mr[i1], y1);
        }
        if (v0)
          s_y[i0] = y0;
        if (v1)
          s_y[i1] = y1;
      } else {
        for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
          T yi = T(0);
          for (std::size_t j = 0; j < ne; ++j)
            yi = se_fma(s_da[j], s_Minv[j * ne_pad + i], yi);
          s_y[i] = yi;
        }
      }
    } else {
      for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
        InvT yi = inv_zero<InvT>();
        for (std::size_t j = 0; j < ne; ++j)
          yi = inv_fma_f(g_Minv[j * ne + i], s_da[j], yi);
        s_y[i] = inv_to_t<T>(yi);
      }
    }
    __syncwarp();

    // 2. Column 0 of C: C[0, 0] = 1 + y[e], C[1 + s, 0] = B[s, e]
    if (lane == 0)
      s_C[0] = inv_add(inv_one<InvT>(), inv_from_t<InvT>(s_y[e]));
    for (std::size_t s = static_cast<std::size_t>(lane); s < rank; s += 32) {
      s_C[(1 + s) * dim + 0] = inv_from_t<InvT>(s_B_T[e * rank + s]);
    }

    // 3. Columns 1..rank of C (100% register-resident, vectorized `float4`/`double2` `s_B_T` loads, ZERO spills!)
    if constexpr (kRankSpec == 16) {
      const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
      const std::size_t r = static_cast<std::size_t>(lane & 15);
      T a0 = T(0), a1 = T(0), a2 = T(0), a3 = T(0), a4 = T(0), a5 = T(0), a6 = T(0), a7 = T(0);
      T a8 = T(0), a9 = T(0), a10 = T(0), a11 = T(0), a12 = T(0), a13 = T(0), a14 = T(0), a15 = T(0), a16 = T(0);
      const T env_er = env_e[r];
      const T* olr_ch0_base = d_olr_spin + (ql * ns0) * mr_act + k * 16 + r;
      const T* olr_ch1_base = (ns1 > 0) ? (d_olr_spin + (Q_c * ns0 + ql * ns1) * mr_act + k * 16 + r) : nullptr;
      for (std::size_t i = sub_id; i < ne; i += 2) {
        const T olr_v = (ns1 > 0 && i >= s1) ? olr_ch1_base[(i - s1) * mr_act] : olr_ch0_base[i * mr_act];
        const T ev = (i == e) ? env_er : env_ptr[i * 16 + r];
        const T dp = se_fma(olr_v, ev, -Pbase_ptr[i * 16 + r]);
        a0 = se_fma(s_y[i], dp, a0);
        if constexpr (std::is_same_v<T, float>) {
          const float4* bt4 = reinterpret_cast<const float4*>(s_B_T + i * 16);
          const float4 v0 = bt4[0];
          a1 = fmaf(v0.x, dp, a1);
          a2 = fmaf(v0.y, dp, a2);
          a3 = fmaf(v0.z, dp, a3);
          a4 = fmaf(v0.w, dp, a4);
          const float4 v1 = bt4[1];
          a5 = fmaf(v1.x, dp, a5);
          a6 = fmaf(v1.y, dp, a6);
          a7 = fmaf(v1.z, dp, a7);
          a8 = fmaf(v1.w, dp, a8);
          const float4 v2 = bt4[2];
          a9 = fmaf(v2.x, dp, a9);
          a10 = fmaf(v2.y, dp, a10);
          a11 = fmaf(v2.z, dp, a11);
          a12 = fmaf(v2.w, dp, a12);
          const float4 v3 = bt4[3];
          a13 = fmaf(v3.x, dp, a13);
          a14 = fmaf(v3.y, dp, a14);
          a15 = fmaf(v3.z, dp, a15);
          a16 = fmaf(v3.w, dp, a16);
        } else {
          const double2* bt2 = reinterpret_cast<const double2*>(s_B_T + i * 16);
          const double2 d0 = bt2[0];
          a1 = fma(d0.x, dp, a1);
          a2 = fma(d0.y, dp, a2);
          const double2 d1 = bt2[1];
          a3 = fma(d1.x, dp, a3);
          a4 = fma(d1.y, dp, a4);
          const double2 d2 = bt2[2];
          a5 = fma(d2.x, dp, a5);
          a6 = fma(d2.y, dp, a6);
          const double2 d3 = bt2[3];
          a7 = fma(d3.x, dp, a7);
          a8 = fma(d3.y, dp, a8);
          const double2 d4 = bt2[4];
          a9 = fma(d4.x, dp, a9);
          a10 = fma(d4.y, dp, a10);
          const double2 d5 = bt2[5];
          a11 = fma(d5.x, dp, a11);
          a12 = fma(d5.y, dp, a12);
          const double2 d6 = bt2[6];
          a13 = fma(d6.x, dp, a13);
          a14 = fma(d6.y, dp, a14);
          const double2 d7 = bt2[7];
          a15 = fma(d7.x, dp, a15);
          a16 = fma(d7.y, dp, a16);
        }
      }
      auto store_row = [&](std::size_t row, T v) {
        InvT vd = inv_from_t<InvT>(v);
        vd = inv_add(vd, inv_shfl_xor(vd, 16));
        if (sub_id == 0) {
          s_C[row * 17 + (1 + r)] = (row == 1 + r) ? inv_add(vd, inv_one<InvT>()) : vd;
        }
      };
      store_row(0, a0);
      store_row(1, a1);
      store_row(2, a2);
      store_row(3, a3);
      store_row(4, a4);
      store_row(5, a5);
      store_row(6, a6);
      store_row(7, a7);
      store_row(8, a8);
      store_row(9, a9);
      store_row(10, a10);
      store_row(11, a11);
      store_row(12, a12);
      store_row(13, a13);
      store_row(14, a14);
      store_row(15, a15);
      store_row(16, a16);
    } else {
      // General rank path (spill-free 8-row tiling!)
      const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
      const std::size_t r_loc = static_cast<std::size_t>(lane & 15);
      for (std::size_t r0 = 0; r0 < rank; r0 += 16) {
        const std::size_t r = r0 + r_loc;
        InvT acc0 = inv_zero<InvT>();
        if (r < rank) {
          const T env_er = env_e[r];
          for (std::size_t i = sub_id; i < ne; i += 2) {
            const bool ch1 = (ns1 > 0 && i >= s1);
            const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
            const T olr_v = d_olr_spin[olr_row * mr_act + k * rank + r];
            const T ev = (i == e) ? env_er : env_ptr[i * rank + r];
            const T dp = se_fma(olr_v, ev, -Pbase_ptr[i * rank + r]);
            acc0 = inv_fma_f(inv_from_t<InvT>(s_y[i]), dp, acc0);
          }
        }
        acc0 = inv_add(acc0, inv_shfl_xor(acc0, 16));
        if (sub_id == 0 && r < rank)
          s_C[0 * dim + (1 + r)] = acc0;

        for (std::size_t s0 = 0; s0 < rank; s0 += 8) {
          InvT b0 = inv_zero<InvT>(), b1 = inv_zero<InvT>(), b2 = inv_zero<InvT>(), b3 = inv_zero<InvT>();
          InvT b4 = inv_zero<InvT>(), b5 = inv_zero<InvT>(), b6 = inv_zero<InvT>(), b7 = inv_zero<InvT>();
          if (r < rank) {
            const T env_er = env_e[r];
            for (std::size_t i = sub_id; i < ne; i += 2) {
              const bool ch1 = (ns1 > 0 && i >= s1);
              const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
              const T olr_v = d_olr_spin[olr_row * mr_act + k * rank + r];
              const T ev = (i == e) ? env_er : env_ptr[i * rank + r];
              const T dp = se_fma(olr_v, ev, -Pbase_ptr[i * rank + r]);
              const T* bt = s_B_T + i * rank + s0;
              if (s0 + 0 < rank)
                b0 = inv_fma_f(inv_from_t<InvT>(bt[0]), dp, b0);
              if (s0 + 1 < rank)
                b1 = inv_fma_f(inv_from_t<InvT>(bt[1]), dp, b1);
              if (s0 + 2 < rank)
                b2 = inv_fma_f(inv_from_t<InvT>(bt[2]), dp, b2);
              if (s0 + 3 < rank)
                b3 = inv_fma_f(inv_from_t<InvT>(bt[3]), dp, b3);
              if (s0 + 4 < rank)
                b4 = inv_fma_f(inv_from_t<InvT>(bt[4]), dp, b4);
              if (s0 + 5 < rank)
                b5 = inv_fma_f(inv_from_t<InvT>(bt[5]), dp, b5);
              if (s0 + 6 < rank)
                b6 = inv_fma_f(inv_from_t<InvT>(bt[6]), dp, b6);
              if (s0 + 7 < rank)
                b7 = inv_fma_f(inv_from_t<InvT>(bt[7]), dp, b7);
            }
          }
          auto store_s = [&](std::size_t ds, InvT v) {
            v = inv_add(v, inv_shfl_xor(v, 16));
            const std::size_t s = s0 + ds;
            if (sub_id == 0 && r < rank && s < rank) {
              s_C[(1 + s) * dim + (1 + r)] = (s == r) ? inv_add(v, inv_one<InvT>()) : v;
            }
          };
          store_s(0, b0);
          store_s(1, b1);
          store_s(2, b2);
          store_s(3, b3);
          store_s(4, b4);
          store_s(5, b5);
          store_s(6, b6);
          store_s(7, b7);
        }
      }
    }
    __syncwarp();

    // 4. Exact Division-Free Warp LU slogdet(C) in `InvT` + Runtime Conditioning Guard!
    double sgn_c = 1.0, ld_c = 0.0, max_c_init = 0.0, min_piv_c = 0.0;
    se_warp_lu_slogdet_guard<InvT>(static_cast<int>(dim), s_C, s_fac, sgn_c, ld_c, max_c_init, min_piv_c);
    if (lane == 0) {
      const bool c_bad =
          (sgn_c == 0.0) || !isfinite(ld_c) || (max_c_init > max_c_limit) || (min_piv_c < max_c_init * min_piv_ratio);
      if (c_bad && d_direct_cnt != nullptr) {
        const unsigned int slot = atomicAdd(d_direct_cnt, 1u);
        d_direct_ql[slot] = static_cast<int>(ql);
        d_direct_k[slot] = static_cast<int>(k);
      } else {
        if (c_bad && d_move_fb != nullptr) {
          d_move_fb[ql] = 1;
          if (d_move_fb_cnt != nullptr)
            atomicAdd(d_move_fb_cnt, 1u);
        }
        signs_q_out[ql * K + k] = sgn_base * sgn_c;
        logdets_q_out[ql * K + k] = (sgn_c == 0.0) ? -INFINITY : (ld_base + ld_c);
      }
    }
  }
}

// High-Occupancy 1-Warp-Per-(Move, Det) Rank-(R+1) Lemma for Single-Move SE-MH (`n_q == 1`!):
// 4 warps = 128 threads/CTA -> 100% warp efficiency (vs 12.5% in walker-tiled kernel for `K_try=1`)
// and ZERO wasted SMEM staging of `M_inv`!
template <typename T, int kRankSpec, typename InvT = double>
__global__ __launch_bounds__(128) void se_rank_rp1_lemma_single_move_kernel(std::size_t q0,
                                                                            std::size_t Q_c,
                                                                            std::size_t w0,
                                                                            std::size_t ne,
                                                                            std::size_t ns0,
                                                                            std::size_t s1,
                                                                            std::size_t ns1,
                                                                            std::size_t K,
                                                                            std::size_t rank_rt,
                                                                            double max_c_limit,
                                                                            double min_piv_ratio,
                                                                            const int* d_group_walker,
                                                                            const int* d_group_elec,
                                                                            const int* d_move_group,
                                                                            const std::uint8_t* d_det_bad,
                                                                            const InvT* d_Minv_in,
                                                                            const InvT* d_Bmat_in,
                                                                            const T* d_a1e_base,
                                                                            const T* d_P_base,
                                                                            const T* d_env_lr_base,
                                                                            const double* d_signs_base,
                                                                            const double* d_logdets_base,
                                                                            const T* d_a1e_e_q,
                                                                            const T* d_env_lr_e_q,
                                                                            const T* d_olr_spin,
                                                                            unsigned int* d_direct_cnt,
                                                                            int* d_direct_ql,
                                                                            int* d_direct_k,
                                                                            std::uint8_t* d_move_fb,
                                                                            unsigned int* d_move_fb_cnt,
                                                                            double* signs_q_out,
                                                                            double* logdets_q_out) {
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t qk = (static_cast<std::size_t>(blockIdx.x) << 2) + static_cast<std::size_t>(wid);
  if (qk >= Q_c * K)
    return;

  const std::size_t ql = qk / K;
  const std::size_t k = qk % K;
  const int g = d_move_group[q0 + ql];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t wk = w_loc * K + k;

  if (d_det_bad != nullptr && d_det_bad[wk] != 0) {
    if (lane == 0 && d_direct_cnt != nullptr) {
      const unsigned int slot = atomicAdd(d_direct_cnt, 1u);
      d_direct_ql[slot] = static_cast<int>(ql);
      d_direct_k[slot] = static_cast<int>(k);
    }
    return;
  }

  const std::size_t rank = (kRankSpec > 0) ? static_cast<std::size_t>(kRankSpec) : rank_rt;
  const std::size_t dim = rank + 1;
  const std::size_t mr_act = K * rank;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_da_all = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * ne * sizeof(T), 16);
  InvT* s_y_all = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * ne * sizeof(InvT), 16);
  InvT* s_C_all = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * dim * dim * sizeof(InvT), 16);
  InvT* s_fac_all = reinterpret_cast<InvT*>(smem_raw + off_b);

  T* s_da = s_da_all + static_cast<std::size_t>(wid) * ne;
  InvT* s_y = s_y_all + static_cast<std::size_t>(wid) * ne;
  InvT* s_C = s_C_all + static_cast<std::size_t>(wid) * dim * dim;
  InvT* s_fac = s_fac_all + static_cast<std::size_t>(wid) * dim;

  const InvT* g_Minv = d_Minv_in + wk * ne * ne;
  const InvT* g_B = d_Bmat_in + wk * rank * ne;
  const T* g_a1e_base = d_a1e_base + wk * ne * ne;
  const T* g_Pbase = d_P_base + wk * ne * rank;
  const T* g_env = d_env_lr_base + wk * ne * rank;
  const T* a1e_e = d_a1e_e_q + (ql * K + k) * ne;
  const T* a1e_b_e = g_a1e_base + e * ne;
  const T* env_e = d_env_lr_e_q + (ql * K + k) * rank;

  // 1. `da_e` and `y = da_e @ M_inv` (coalesced over `i` in 48-bit `SeDf64` or IEEE `double`!)
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    s_da[i] = a1e_e[i] - a1e_b_e[i];
  }
  __syncwarp();
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    InvT yi = inv_zero<InvT>();
    std::size_t j = 0;
    for (; j + 3 < ne; j += 4) {
      yi = inv_fma_f(g_Minv[(j + 0) * ne + i], s_da[j + 0],
                     inv_fma_f(g_Minv[(j + 1) * ne + i], s_da[j + 1],
                               inv_fma_f(g_Minv[(j + 2) * ne + i], s_da[j + 2],
                                         inv_fma_f(g_Minv[(j + 3) * ne + i], s_da[j + 3], yi))));
    }
    for (; j < ne; ++j)
      yi = inv_fma_f(g_Minv[j * ne + i], s_da[j], yi);
    s_y[i] = yi;
  }
  __syncwarp();

  // 2. Column 0 of C
  if (lane == 0)
    s_C[0] = inv_add(inv_one<InvT>(), s_y[e]);
  for (std::size_t s = static_cast<std::size_t>(lane); s < rank; s += 32) {
    s_C[(1 + s) * dim + 0] = g_B[s * ne + e];
  }

  // 3. Columns 1..rank of C (`[y; B] @ dP + [0; I]`) in full `InvT` (`SeDf64` / `double`)!
  if constexpr (kRankSpec == 16) {
    const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
    const std::size_t r = static_cast<std::size_t>(lane & 15);
    InvT a0 = inv_zero<InvT>(), a1 = inv_zero<InvT>(), a2 = inv_zero<InvT>(), a3 = inv_zero<InvT>();
    InvT a4 = inv_zero<InvT>(), a5 = inv_zero<InvT>(), a6 = inv_zero<InvT>(), a7 = inv_zero<InvT>();
    InvT a8 = inv_zero<InvT>(), a9 = inv_zero<InvT>(), a10 = inv_zero<InvT>(), a11 = inv_zero<InvT>();
    InvT a12 = inv_zero<InvT>(), a13 = inv_zero<InvT>(), a14 = inv_zero<InvT>(), a15 = inv_zero<InvT>(),
         a16 = inv_zero<InvT>();
    const T env_er = env_e[r];
    const T* olr_ch0_base = d_olr_spin + (ql * ns0) * mr_act + k * 16 + r;
    const T* olr_ch1_base = (ns1 > 0) ? (d_olr_spin + (Q_c * ns0 + ql * ns1) * mr_act + k * 16 + r) : nullptr;
    for (std::size_t i = sub_id; i < ne; i += 2) {
      const T olr_v = (ns1 > 0 && i >= s1) ? olr_ch1_base[(i - s1) * mr_act] : olr_ch0_base[i * mr_act];
      const T ev = (i == e) ? env_er : g_env[i * 16 + r];
      const T dp = se_fma(olr_v, ev, -g_Pbase[i * 16 + r]);
      a0 = inv_fma_f(s_y[i], dp, a0);
      a1 = inv_fma_f(g_B[0 * ne + i], dp, a1);
      a2 = inv_fma_f(g_B[1 * ne + i], dp, a2);
      a3 = inv_fma_f(g_B[2 * ne + i], dp, a3);
      a4 = inv_fma_f(g_B[3 * ne + i], dp, a4);
      a5 = inv_fma_f(g_B[4 * ne + i], dp, a5);
      a6 = inv_fma_f(g_B[5 * ne + i], dp, a6);
      a7 = inv_fma_f(g_B[6 * ne + i], dp, a7);
      a8 = inv_fma_f(g_B[7 * ne + i], dp, a8);
      a9 = inv_fma_f(g_B[8 * ne + i], dp, a9);
      a10 = inv_fma_f(g_B[9 * ne + i], dp, a10);
      a11 = inv_fma_f(g_B[10 * ne + i], dp, a11);
      a12 = inv_fma_f(g_B[11 * ne + i], dp, a12);
      a13 = inv_fma_f(g_B[12 * ne + i], dp, a13);
      a14 = inv_fma_f(g_B[13 * ne + i], dp, a14);
      a15 = inv_fma_f(g_B[14 * ne + i], dp, a15);
      a16 = inv_fma_f(g_B[15 * ne + i], dp, a16);
    }
    auto store_row = [&](std::size_t row, InvT vd) {
      vd = inv_add(vd, inv_shfl_xor(vd, 16));
      if (sub_id == 0) {
        s_C[row * 17 + (1 + r)] = (row == 1 + r) ? inv_add(vd, inv_one<InvT>()) : vd;
      }
    };
    store_row(0, a0);
    store_row(1, a1);
    store_row(2, a2);
    store_row(3, a3);
    store_row(4, a4);
    store_row(5, a5);
    store_row(6, a6);
    store_row(7, a7);
    store_row(8, a8);
    store_row(9, a9);
    store_row(10, a10);
    store_row(11, a11);
    store_row(12, a12);
    store_row(13, a13);
    store_row(14, a14);
    store_row(15, a15);
    store_row(16, a16);
  } else {
    const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
    const std::size_t r_loc = static_cast<std::size_t>(lane & 15);
    for (std::size_t r0 = 0; r0 < rank; r0 += 16) {
      const std::size_t r = r0 + r_loc;
      InvT acc0 = inv_zero<InvT>();
      if (r < rank) {
        const T env_er = env_e[r];
        for (std::size_t i = sub_id; i < ne; i += 2) {
          const bool ch1 = (ns1 > 0 && i >= s1);
          const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
          const T olr_v = d_olr_spin[olr_row * mr_act + k * rank + r];
          const T ev = (i == e) ? env_er : g_env[i * rank + r];
          const T dp = se_fma(olr_v, ev, -g_Pbase[i * rank + r]);
          acc0 = inv_fma_f(s_y[i], dp, acc0);
        }
      }
      acc0 = inv_add(acc0, inv_shfl_xor(acc0, 16));
      if (sub_id == 0 && r < rank)
        s_C[0 * dim + (1 + r)] = acc0;

      for (std::size_t s0 = 0; s0 < rank; s0 += 8) {
        InvT b0 = inv_zero<InvT>(), b1 = inv_zero<InvT>(), b2 = inv_zero<InvT>(), b3 = inv_zero<InvT>();
        InvT b4 = inv_zero<InvT>(), b5 = inv_zero<InvT>(), b6 = inv_zero<InvT>(), b7 = inv_zero<InvT>();
        if (r < rank) {
          const T env_er = env_e[r];
          for (std::size_t i = sub_id; i < ne; i += 2) {
            const bool ch1 = (ns1 > 0 && i >= s1);
            const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
            const T olr_v = d_olr_spin[olr_row * mr_act + k * rank + r];
            const T ev = (i == e) ? env_er : g_env[i * rank + r];
            const T dp = se_fma(olr_v, ev, -g_Pbase[i * rank + r]);
            if (s0 + 0 < rank)
              b0 = inv_fma_f(g_B[(s0 + 0) * ne + i], dp, b0);
            if (s0 + 1 < rank)
              b1 = inv_fma_f(g_B[(s0 + 1) * ne + i], dp, b1);
            if (s0 + 2 < rank)
              b2 = inv_fma_f(g_B[(s0 + 2) * ne + i], dp, b2);
            if (s0 + 3 < rank)
              b3 = inv_fma_f(g_B[(s0 + 3) * ne + i], dp, b3);
            if (s0 + 4 < rank)
              b4 = inv_fma_f(g_B[(s0 + 4) * ne + i], dp, b4);
            if (s0 + 5 < rank)
              b5 = inv_fma_f(g_B[(s0 + 5) * ne + i], dp, b5);
            if (s0 + 6 < rank)
              b6 = inv_fma_f(g_B[(s0 + 6) * ne + i], dp, b6);
            if (s0 + 7 < rank)
              b7 = inv_fma_f(g_B[(s0 + 7) * ne + i], dp, b7);
          }
        }
        auto store_s = [&](std::size_t ds, InvT v) {
          v = inv_add(v, inv_shfl_xor(v, 16));
          const std::size_t s = s0 + ds;
          if (sub_id == 0 && r < rank && s < rank) {
            s_C[(1 + s) * dim + (1 + r)] = (s == r) ? inv_add(v, inv_one<InvT>()) : v;
          }
        };
        store_s(0, b0);
        store_s(1, b1);
        store_s(2, b2);
        store_s(3, b3);
        store_s(4, b4);
        store_s(5, b5);
        store_s(6, b6);
        store_s(7, b7);
      }
    }
  }
  __syncwarp();

  double sgn_c = 1.0, ld_c = 0.0, max_c_init = 0.0, min_piv_c = 0.0;
  se_warp_lu_slogdet_guard<InvT>(static_cast<int>(dim), s_C, s_fac, sgn_c, ld_c, max_c_init, min_piv_c);
  if (lane == 0) {
    const bool c_bad =
        (sgn_c == 0.0) || !isfinite(ld_c) || (max_c_init > max_c_limit) || (min_piv_c < max_c_init * min_piv_ratio);
    if (c_bad && d_direct_cnt != nullptr) {
      const unsigned int slot = atomicAdd(d_direct_cnt, 1u);
      d_direct_ql[slot] = static_cast<int>(ql);
      d_direct_k[slot] = static_cast<int>(k);
    } else {
      if (c_bad && d_move_fb != nullptr) {
        d_move_fb[ql] = 1;
        if (d_move_fb_cnt != nullptr)
          atomicAdd(d_move_fb_cnt, 1u);
      }
      signs_q_out[qk] = d_signs_base[wk] * sgn_c;
      logdets_q_out[qk] = (sgn_c == 0.0) ? -INFINITY : (d_logdets_base[wk] + ld_c);
    }
  }
}

// Per-Determinant Direct In-SMEM Slater Assembly + Exact LU (`block_lu_factor_smem<T>`):
// Evaluates ONLY flagged `(ql, k)` tasks directly from cached `A_1e`, `olr`, `env_lr`, `V`
// with ZERO neural network recomputation! Matches `eval_log_psi_batch<T>` LU bit-for-bit!
template <typename T>
__global__ void se_direct_flagged_slater_kernel(std::size_t n_tasks,
                                                std::size_t q0,
                                                std::size_t w0,
                                                std::size_t Q_c,
                                                std::size_t ne,
                                                std::size_t ns0,
                                                std::size_t s1,
                                                std::size_t ns1,
                                                std::size_t K,
                                                std::size_t rank,
                                                const int* d_direct_ql,
                                                const int* d_direct_k,
                                                const int* d_group_walker,
                                                const int* d_group_elec,
                                                const int* d_move_group,
                                                const T* d_a1e_base,
                                                const T* d_env_lr_base,
                                                const T* d_v_active,
                                                const T* d_a1e_e_q,
                                                const T* d_env_lr_e_q,
                                                const T* d_olr_spin,
                                                double* signs_q_out,
                                                double* logdets_q_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= n_tasks)
    return;

  const std::size_t ql = static_cast<std::size_t>(d_direct_ql[m]);
  const std::size_t k = static_cast<std::size_t>(d_direct_k[m]);
  const int g = d_move_group[q0 + ql];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t wk = w_loc * K + k;
  const std::size_t nn = ne * ne;
  const std::size_t mr_act = K * rank;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  double* s_max = reinterpret_cast<double*>(smem_raw);
  int* s_idx = reinterpret_cast<int*>(s_max + 8);
  int* s_sign = s_idx + 8;
  int* s_sing = s_sign + 1;
  std::size_t off_b = 640;
  T* lu = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + nn * sizeof(T));
  T* s_P = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * rank * sizeof(T));
  T* s_V = reinterpret_cast<T*>(smem_raw + off_b);

  // 1. Load `s_P[ne, rank] = olr[ql, :, k, :] * env` and `s_V[rank, ne] = V[k]` into SMEM
  const T* g_env = d_env_lr_base + wk * ne * rank;
  const T* env_e = d_env_lr_e_q + (ql * K + k) * rank;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * rank; idx += 256) {
    const std::size_t i = idx / rank;
    const std::size_t r = idx % rank;
    const bool ch1 = (ns1 > 0 && i >= s1);
    const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
    const T olr_v = d_olr_spin[olr_row * mr_act + k * rank + r];
    const T ev = (i == e) ? env_e[r] : g_env[idx];
    s_P[idx] = olr_v * ev;
  }
  const T* g_v = d_v_active + k * rank * ne;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < rank * ne; idx += 256) {
    s_V[idx] = g_v[idx];
  }
  if (tid == 0) {
    *s_sign = 1;
    *s_sing = 0;
  }
  __syncthreads();

  // 2. Assemble `lu = A_1e' + s_P @ s_V` in-place in SMEM!
  const T* g_a1e = d_a1e_base + wk * nn;
  const T* a1e_e = d_a1e_e_q + (ql * K + k) * ne;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nn; idx += 256) {
    const std::size_t i = idx / ne;
    const std::size_t j = idx % ne;
    T acc = (i == e) ? a1e_e[j] : g_a1e[idx];
    const T* p_i = s_P + i * rank;
    if (rank == 16) {
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        acc = se_fma(p_i[r], s_V[static_cast<std::size_t>(r) * ne + j], acc);
      }
    } else {
      for (std::size_t r = 0; r < rank; ++r) {
        acc = se_fma(p_i[r], s_V[r * ne + j], acc);
      }
    }
    lu[idx] = acc;
  }
  __syncthreads();

  // 3. Exact 256-thread partial-pivoting LU (`slogdet` only — identical to `block_lu_factor_smem<T>`!)
  for (std::size_t p = 0; p < ne; ++p) {
    T best_v = T(-1);
    int best_r = static_cast<int>(p);
    for (std::size_t r = p + static_cast<std::size_t>(tid); r < ne; r += 256) {
      const T v = se_fabs(lu[r * ne + p]);
      if (v > best_v) {
        best_v = v;
        best_r = static_cast<int>(r);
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
        if (grow != static_cast<int>(p))
          *s_sign = -(*s_sign);
      }
    }
    __syncthreads();

    if (*s_sing) {
      if (tid == 0) {
        signs_q_out[ql * K + k] = 0.0;
        logdets_q_out[ql * K + k] = -INFINITY;
      }
      return;
    }

    const std::size_t p_row = static_cast<std::size_t>(s_idx[0]);
    if (p_row != p) {
      for (std::size_t c = p + static_cast<std::size_t>(tid); c < ne; c += 256) {
        const T tmp = lu[p * ne + c];
        lu[p * ne + c] = lu[p_row * ne + c];
        lu[p_row * ne + c] = tmp;
      }
      __syncthreads();
    }

    const T diag = lu[p * ne + p];
    if (tid == 0 && diag < T(0))
      *s_sign = -(*s_sign);
    const T inv_d = T(1) / diag;
    for (std::size_t r = p + 1 + static_cast<std::size_t>(tid); r < ne; r += 256) {
      lu[r * ne + p] *= inv_d;
    }
    __syncthreads();

    for (std::size_t r = p + 1 + static_cast<std::size_t>(warp_id); r < ne; r += 8) {
      const T f = lu[r * ne + p];
      for (std::size_t c = p + 1 + static_cast<std::size_t>(lane); c < ne; c += 32) {
        lu[r * ne + c] = se_fma(-f, lu[p * ne + c], lu[r * ne + c]);
      }
    }
    __syncthreads();
  }

  double ld_loc = 0.0;
  for (std::size_t p = static_cast<std::size_t>(tid); p < ne; p += 256) {
    ld_loc += static_cast<double>(se_log(se_fabs(lu[p * ne + p])));
  }
  ld_loc = warp_sum_se<double>(ld_loc);
  if (lane == 0)
    s_max[warp_id] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w)
      s += s_max[w];
    signs_q_out[ql * K + k] = static_cast<double>(*s_sign);
    logdets_q_out[ql * K + k] = s;
  }
}

// Fast 1-Thread-Per-Matrix Direct Slater Kernel for Tiny `ne <= 4` (`c_ccecp`!):
// 32x higher thread efficiency than warp-per-matrix on 4x4 matrices!
template <typename T>
__global__ void se_direct_tiny4_slater_kernel(std::size_t Q_c,
                                              std::size_t q0,
                                              std::size_t w0,
                                              std::size_t ne,
                                              std::size_t ns0,
                                              std::size_t s1,
                                              std::size_t ns1,
                                              std::size_t K,
                                              std::size_t rank,
                                              const int* d_group_walker,
                                              const int* d_group_elec,
                                              const int* d_move_group,
                                              const T* d_a1e_base,
                                              const T* d_env_lr_base,
                                              const T* d_v_active,
                                              const T* d_a1e_e_q,
                                              const T* d_env_lr_e_q,
                                              const T* d_olr_spin,
                                              double* signs_q_out,
                                              double* logdets_q_out) {
  const std::size_t qk = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (qk >= Q_c * K)
    return;
  const std::size_t ql = qk / K;
  const std::size_t k = qk % K;
  const int g = d_move_group[q0 + ql];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t wk = w_loc * K + k;
  const std::size_t nn = ne * ne;
  const std::size_t mr_act = K * rank;

  const T* g_a1e = d_a1e_base + wk * nn;
  const T* g_env = d_env_lr_base + wk * ne * rank;
  const T* g_v = d_v_active + k * rank * ne;
  const T* a1e_e = d_a1e_e_q + (ql * K + k) * ne;
  const T* env_e = d_env_lr_e_q + (ql * K + k) * rank;

  double M[16];
  for (std::size_t i = 0; i < ne; ++i) {
    const bool ch1 = (ns1 > 0 && i >= s1);
    const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
    const T* olr_r = d_olr_spin + olr_row * mr_act + k * rank;
    const T* ev_r = (i == e) ? env_e : (g_env + i * rank);
    for (std::size_t j = 0; j < ne; ++j) {
      double acc = static_cast<double>((i == e) ? a1e_e[j] : g_a1e[i * ne + j]);
      for (std::size_t r = 0; r < rank; ++r) {
        const double p_ir = static_cast<double>(olr_r[r]) * static_cast<double>(ev_r[r]);
        acc = fma(p_ir, static_cast<double>(g_v[r * ne + j]), acc);
      }
      M[i * ne + j] = acc;
    }
  }

  double sgn = 1.0;
  double logabs = 0.0;
  for (std::size_t p = 0; p < ne; ++p) {
    std::size_t best_r = p;
    double best_v = fabs(M[p * ne + p]);
    for (std::size_t r = p + 1; r < ne; ++r) {
      const double v = fabs(M[r * ne + p]);
      if (v > best_v) {
        best_v = v;
        best_r = r;
      }
    }
    if (!(best_v > 0.0)) {
      signs_q_out[qk] = 0.0;
      logdets_q_out[qk] = -INFINITY;
      return;
    }
    if (best_r != p) {
      sgn = -sgn;
      for (std::size_t c = p; c < ne; ++c) {
        const double tmp = M[p * ne + c];
        M[p * ne + c] = M[best_r * ne + c];
        M[best_r * ne + c] = tmp;
      }
    }
    const double piv = M[p * ne + p];
    if (piv < 0.0)
      sgn = -sgn;
    logabs += log(fabs(piv));
    const double inv_p = 1.0 / piv;
    for (std::size_t r = p + 1; r < ne; ++r) {
      const double f = M[r * ne + p] * inv_p;
      for (std::size_t c = p + 1; c < ne; ++c) {
        M[r * ne + c] = fma(-f, M[p * ne + c], M[r * ne + c]);
      }
    }
  }
  signs_q_out[qk] = sgn;
  logdets_q_out[qk] = logabs;
}

// Path 5B (`!use_lemma`, i.e., `4 < ne <= rank + 1`): Direct FP64 small-`ne` Slater assembly + LU!
// Grid: `dim3(G_c, K)`, Block: `128` threads (4 warps).
template <typename T>
__global__ void se_direct_small_slater_kernel(std::size_t g0,
                                              std::size_t G_c,
                                              std::size_t q0,
                                              std::size_t w0,
                                              std::size_t Q_c,
                                              std::size_t ne,
                                              std::size_t ns0,
                                              std::size_t s1,
                                              std::size_t ns1,
                                              std::size_t K,
                                              std::size_t rank,
                                              const int* d_group_walker,
                                              const int* d_group_elec,
                                              const int* d_group_q_offsets,
                                              const T* d_a1e_base,
                                              const T* d_env_lr_base,
                                              const T* d_v_active,
                                              const T* d_a1e_e_q,
                                              const T* d_env_lr_e_q,
                                              const T* d_olr_spin,
                                              double* signs_q_out,
                                              double* logdets_q_out) {
  const std::size_t g_loc = static_cast<std::size_t>(blockIdx.x);
  const std::size_t k = static_cast<std::size_t>(blockIdx.y);
  if (g_loc >= G_c || k >= K)
    return;

  const std::size_t g = g0 + g_loc;
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t q_start = static_cast<std::size_t>(d_group_q_offsets[g]) - q0;
  const std::size_t q_end = static_cast<std::size_t>(d_group_q_offsets[g + 1]) - q0;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t wk = w_loc * K + k;
  const std::size_t nn = ne * ne;
  const std::size_t mr_act = K * rank;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  double* s_A1e = reinterpret_cast<double*>(smem_raw + off_b);
  off_b = align_up_se(off_b + nn * sizeof(double));
  double* s_V = reinterpret_cast<double*>(smem_raw + off_b);
  off_b = align_up_se(off_b + rank * ne * sizeof(double));
  T* s_env = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * rank * sizeof(T));
  double* s_M_all = reinterpret_cast<double*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * nn * sizeof(double));
  double* s_fac_all = reinterpret_cast<double*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 4 * ne * sizeof(double));

  const T* g_a1e = d_a1e_base + wk * nn;
  const T* g_env = d_env_lr_base + wk * ne * rank;
  const T* g_v = d_v_active + k * rank * ne;
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 128) {
    s_A1e[i] = static_cast<double>(g_a1e[i]);
  }
  for (std::size_t i = static_cast<std::size_t>(tid); i < rank * ne; i += 128) {
    s_V[i] = static_cast<double>(g_v[i]);
  }
  for (std::size_t i = static_cast<std::size_t>(tid); i < ne * rank; i += 128) {
    s_env[i] = g_env[i];
  }
  __syncthreads();

  double* s_M = s_M_all + static_cast<std::size_t>(wid) * nn;
  double* s_fac = s_fac_all + static_cast<std::size_t>(wid) * ne;

  for (std::size_t ql = q_start + static_cast<std::size_t>(wid); ql < q_end; ql += 4) {
    const T* a1e_e = d_a1e_e_q + (ql * K + k) * ne;
    const T* env_e = d_env_lr_e_q + (ql * K + k) * rank;

    for (std::size_t ij = static_cast<std::size_t>(lane); ij < nn; ij += 32) {
      const std::size_t i = ij / ne;
      const std::size_t j = ij % ne;
      double acc = (i == e) ? static_cast<double>(a1e_e[j]) : s_A1e[ij];
      const bool ch1 = (ns1 > 0 && i >= s1);
      const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
      const T* olr_r = d_olr_spin + olr_row * mr_act + k * rank;
      const T* ev_r = (i == e) ? env_e : (s_env + i * rank);
      for (std::size_t r = 0; r < rank; ++r) {
        const double p_ir = static_cast<double>(olr_r[r]) * static_cast<double>(ev_r[r]);
        acc = fma(p_ir, s_V[r * ne + j], acc);
      }
      s_M[ij] = acc;
    }
    __syncwarp();

    double sgn = 1.0, ld = 0.0, dummy_mc = 0.0, dummy_mp = 0.0;
    se_warp_lu_slogdet_guard<double>(static_cast<int>(ne), s_M, s_fac, sgn, ld, dummy_mc, dummy_mp);
    if (lane == 0) {
      signs_q_out[ql * K + k] = sgn;
      logdets_q_out[ql * K + k] = ld;
    }
  }
}

// Stage B.6: Combine LogSumExp across K active-state determinants + exact FP64 Jastrow + state_scale
template <typename T>
__global__ void se_combine_logsumexp_kernel(std::size_t Q_c,
                                            std::size_t q0,
                                            std::size_t w0,
                                            std::size_t K,
                                            const int* d_group_walker,
                                            const int* d_move_group,
                                            const std::uint8_t* d_walker_fallback,
                                            const double* signs_q,
                                            const double* logdets_q,
                                            const double* j_tot_q_opt,
                                            double state_scale,
                                            const T* det_log_weights,
                                            T* sign_out,
                                            T* log_abs_out) {
  const std::size_t ql = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (ql >= Q_c)
    return;
  const std::size_t q = q0 + ql;
  if (d_walker_fallback != nullptr) {
    const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[d_move_group[q]]) - w0;
    if (d_walker_fallback[w_loc] != 0)
      return;
  }

  const std::size_t k0 = ql * K;
  double w_bar = 0.0;
  if (det_log_weights) {
    for (std::size_t k = lane; k < K; k += 32)
      w_bar += static_cast<double>(det_log_weights[k]);
    w_bar = warp_sum_se<double>(w_bar) / static_cast<double>(K);
  }
  auto weighted_log = [&](std::size_t k) {
    const double ld = logdets_q[k0 + k];
    return det_log_weights && isfinite(ld) ? ld + (static_cast<double>(det_log_weights[k]) - w_bar) : ld;
  };
  double loc_max = -INFINITY;
  for (std::size_t k = static_cast<std::size_t>(lane); k < K; k += 32) {
    const double ld = weighted_log(k);
    if (ld > loc_max)
      loc_max = ld;
  }
  const double max_ld = warp_max_se<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = static_cast<std::size_t>(lane); k < K; k += 32) {
      if (isfinite(logdets_q[k0 + k])) {
        loc_sum += signs_q[k0 + k] * exp(weighted_log(k) - max_ld);
      }
    }
  }
  const double sum_s = warp_sum_se<double>(loc_sum);
  if (lane == 0) {
    const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
    if (j_tot_q_opt != nullptr)
      la += j_tot_q_opt[ql];
    la += state_scale;
    if (sign_out != nullptr)
      sign_out[q] = static_cast<T>(sgn);
    if (log_abs_out != nullptr)
      log_abs_out[q] = static_cast<T>(la);
  }
}

// Fallback assembly/scatter kernels for huge `ne` where direct SMEM LU does not fit
template <typename T>
__global__ void se_build_fallback_R_kernel(std::size_t n_fb,
                                           std::size_t ne,
                                           const int* d_fb_move_idx,
                                           const int* d_group_walker,
                                           const int* d_group_elec,
                                           const int* d_move_group,
                                           const T* d_R_base,
                                           const T* d_move_pos_3,
                                           T* d_R_fb_out) {
  const std::size_t D = 3 * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_fb * D)
    return;
  const std::size_t fb = idx / D;
  const std::size_t d = idx % D;
  const int q = d_fb_move_idx[fb];
  const int g = d_move_group[q];
  const int w = d_group_walker[g];
  const int e = d_group_elec[g];
  const std::size_t i = d / 3;
  const std::size_t c = d % 3;
  if (static_cast<int>(i) == e) {
    d_R_fb_out[idx] = d_move_pos_3[static_cast<std::size_t>(q) * 3 + c];
  } else {
    d_R_fb_out[idx] = d_R_base[static_cast<std::size_t>(w) * D + d];
  }
}

template <typename T>
__global__ void se_scatter_fallback_moves_kernel(std::size_t q_off,
                                                 std::size_t n_fb,
                                                 std::size_t ne,
                                                 const int* d_group_walker,
                                                 const int* d_group_elec,
                                                 const int* d_move_group,
                                                 const T* d_R_base,
                                                 const T* d_move_pos_3,
                                                 T* d_R_fb_out) {
  const std::size_t D = 3 * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_fb * D)
    return;
  const std::size_t fb = idx / D;
  const std::size_t d = idx % D;
  const std::size_t q = q_off + fb;
  const int g = d_move_group[q];
  const int w = d_group_walker[g];
  const int e = d_group_elec[g];
  const std::size_t i = d / 3;
  const std::size_t c = d % 3;
  if (static_cast<int>(i) == e) {
    d_R_fb_out[idx] = d_move_pos_3[q * 3 + c];
  } else {
    d_R_fb_out[idx] = d_R_base[static_cast<std::size_t>(w) * D + d];
  }
}

template <typename T>
__global__ void se_scatter_fallback_out_kernel(std::size_t n_fb,
                                               const int* d_fb_move_idx,
                                               const T* d_s_fb,
                                               const T* d_la_fb,
                                               T* d_sign_out,
                                               T* d_log_abs_out) {
  const std::size_t fb = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (fb >= n_fb)
    return;
  const int q = d_fb_move_idx[fb];
  if (d_sign_out != nullptr)
    d_sign_out[q] = d_s_fb[fb];
  if (d_log_abs_out != nullptr)
    d_log_abs_out[q] = d_la_fb[fb];
}

template <typename T>
inline void launch_se_dense_attn(CudaContext& ctx,
                                 std::size_t N_wtiles,
                                 std::size_t g0,
                                 std::size_t G_c,
                                 std::size_t q0,
                                 std::size_t w0,
                                 std::size_t ne,
                                 std::size_t H,
                                 std::size_t qk_dim,
                                 std::size_t v_dim,
                                 std::size_t h_tot,
                                 std::size_t bias_col0,
                                 const int* d_wt_wloc,
                                 const int* d_wt_qstart,
                                 const int* d_wt_qend,
                                 const int* d_group_walker,
                                 const int* d_group_elec,
                                 const int* d_group_q_offsets,
                                 const int* d_move_group,
                                 const T* d_dn_qkvga_base,
                                 const T* d_b_u_all_base,
                                 const T* d_dn_qkvga_q,
                                 const T* d_b_e_q,
                                 const T* d_qa_q,
                                 const T* d_va_q,
                                 T* a_inout) {
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  if (d_va_q)
    N_wtiles = 0;  // Walker-tiled variants share V across proposals.

  // Fast Walker-Tiled path (`ne <= 64, qk_dim == 8, v_dim == 64` — PR #30 default!)
  if (ne <= 64 && qk_dim == 8 && v_dim == 64 && N_wtiles > 0) {
    constexpr std::size_t kRows = std::is_same_v<T, float> ? 4 : 2;
    const std::size_t smem_w64 = align_up_se(ne * 8 * sizeof(T), 16) * 2 + align_up_se(64 * 65 * sizeof(T), 16) +
                                 align_up_se(ne * 64 * sizeof(T), 16) + align_up_se(8 * kRows * 8 * sizeof(T), 16) +
                                 align_up_se(8 * kRows * sizeof(T), 16) + align_up_se(8 * kRows * 64 * sizeof(T), 16);
    if (configure_se_smem<9, T>(ctx, se_dense_attn_walker_8x64_kernel<T>, smem_w64)) {
      const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(N_wtiles));
      se_dense_attn_walker_8x64_kernel<T><<<grid, 256, smem_w64, ctx.stream()>>>(
          N_wtiles, q0, ne, H, h_tot, bias_col0, d_wt_wloc, d_wt_qstart, d_wt_qend, d_group_elec, d_move_group,
          d_dn_qkvga_base, d_b_u_all_base, d_dn_qkvga_q, d_b_e_q, d_qa_q, a_inout);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }

  // Fast 8-Warp `s_B`-in-SMEM path (`64 < ne <= 128, qk_dim == 8, v_dim == 64` — PR #30 100e!)
  if (ne > 64 && ne <= 128 && qk_dim == 8 && v_dim == 64 && N_wtiles > 0) {
    const std::size_t base_smem = align_up_se(ne * 8 * sizeof(T), 16) * 2 + align_up_se(ne * ne * sizeof(T), 16) +
                                  align_up_se(8 * 128 * sizeof(T), 16);
    const std::size_t smem_fullv = base_smem + align_up_se(ne * 65 * sizeof(T), 16);
    const std::size_t smem_halfv = base_smem + align_up_se(ne * 33 * sizeof(T), 16);
    if (configure_se_smem<11, T>(ctx, se_dense_attn_walker_8x64_ne128_kernel<T, true>, smem_fullv)) {
      const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(N_wtiles));
      se_dense_attn_walker_8x64_ne128_kernel<T, true><<<grid, 256, smem_fullv, ctx.stream()>>>(
          N_wtiles, q0, ne, H, h_tot, bias_col0, d_wt_wloc, d_wt_qstart, d_wt_qend, d_group_elec, d_move_group,
          d_dn_qkvga_base, d_b_u_all_base, d_dn_qkvga_q, d_b_e_q, d_qa_q, a_inout);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
    if (configure_se_smem<12, T>(ctx, se_dense_attn_walker_8x64_ne128_kernel<T, false>, smem_halfv)) {
      const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(N_wtiles));
      se_dense_attn_walker_8x64_ne128_kernel<T, false><<<grid, 256, smem_halfv, ctx.stream()>>>(
          N_wtiles, q0, ne, H, h_tot, bias_col0, d_wt_wloc, d_wt_qstart, d_wt_qend, d_group_elec, d_move_group,
          d_dn_qkvga_base, d_b_u_all_base, d_dn_qkvga_q, d_b_e_q, d_qa_q, a_inout);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }

  // Fast Walker-Tiled path (`ne <= 64, qk_dim == 8, v_dim == 16`)
  if (ne <= 64 && qk_dim == 8 && v_dim == 16 && N_wtiles > 0) {
    constexpr std::size_t kRows = std::is_same_v<T, float> ? 4 : 2;
    const std::size_t smem_w = align_up_se(ne * 8 * sizeof(T), 16) * 2 + align_up_se(64 * 16 * sizeof(T), 16) +
                               align_up_se(ne * 64 * sizeof(T), 16) + align_up_se(8 * kRows * 8 * sizeof(T), 16) +
                               align_up_se(8 * kRows * sizeof(T), 16) + align_up_se(8 * kRows * 64 * sizeof(T), 16);
    if (configure_se_smem<10, T>(ctx, se_dense_attn_walker_8x16_kernel<T>, smem_w)) {
      const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(N_wtiles));
      se_dense_attn_walker_8x16_kernel<T><<<grid, 256, smem_w, ctx.stream()>>>(
          N_wtiles, q0, ne, H, h_tot, bias_col0, d_wt_wloc, d_wt_qstart, d_wt_qend, d_group_elec, d_move_group,
          d_dn_qkvga_base, d_b_u_all_base, d_dn_qkvga_q, d_b_e_q, d_qa_q, a_inout);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }

  // General grouped path for arbitrary `(ne > 64, qk_dim, v_dim)`
  const std::size_t smem_no_b = align_up_se(ne * qk_dim * sizeof(T)) + align_up_se(ne * qk_dim * sizeof(T)) +
                                align_up_se(ne * v_dim * sizeof(T)) + align_up_se(4 * ne * sizeof(T));
  const std::size_t smem_with_b = smem_no_b + align_up_se(ne * ne * sizeof(T));
  const bool use_smem_b = (smem_with_b + 256 <= max_smem);
  const std::size_t smem_need = use_smem_b ? smem_with_b : smem_no_b;
  const dim3 grid(static_cast<unsigned int>(G_c), static_cast<unsigned int>(H));

  auto dispatch = [&](auto qk_tag, auto v_tag, auto b_tag) {
    constexpr int kQk = decltype(qk_tag)::value;
    constexpr int kV = decltype(v_tag)::value;
    constexpr bool kB = decltype(b_tag)::value;
    auto kernel = se_dense_attn_grouped_kernel<T, kQk, kV, kB>;
    (void)configure_se_smem<11 + kQk * 8 + (kV == 64 ? 4 : 0) + (kB ? 1 : 0), T>(ctx, kernel, smem_need);
    kernel<<<grid, 128, smem_need, ctx.stream()>>>(g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot, bias_col0,
                                                   d_group_walker, d_group_elec, d_group_q_offsets, d_dn_qkvga_base,
                                                   d_b_u_all_base, d_dn_qkvga_q, d_b_e_q, d_qa_q, d_va_q, a_inout);
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  if (use_smem_b) {
    if (qk_dim == 8 && v_dim == 64) {
      dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 64>{}, std::true_type{});
    } else if (qk_dim == 8 && v_dim == 16) {
      dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::true_type{});
    } else if (qk_dim == 4 && v_dim == 8) {
      dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::true_type{});
    } else {
      dispatch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::true_type{});
    }
  } else {
    if (qk_dim == 8 && v_dim == 64) {
      dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 64>{}, std::false_type{});
    } else if (qk_dim == 8 && v_dim == 16) {
      dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::false_type{});
    } else {
      dispatch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::false_type{});
    }
  }
}

// High-occupancy 1-warp-per-(ql, k) Direct Small Slater for Single-Move SE-MH (`4 < ne <= rank+1`):
// 4 warps = 128 threads/CTA -> 100% warp occupancy (vs 25% in group kernel when `K_try == 1`)!
template <typename T>
__global__ __launch_bounds__(128) void se_direct_small_slater_single_move_kernel(std::size_t q0,
                                                                                 std::size_t w0,
                                                                                 std::size_t Q_c,
                                                                                 std::size_t ne,
                                                                                 std::size_t ns0,
                                                                                 std::size_t s1,
                                                                                 std::size_t ns1,
                                                                                 std::size_t K,
                                                                                 std::size_t rank,
                                                                                 const int* d_group_walker,
                                                                                 const int* d_group_elec,
                                                                                 const int* d_move_group,
                                                                                 const T* d_a1e_base,
                                                                                 const T* d_env_lr_base,
                                                                                 const T* d_v_active,
                                                                                 const T* d_a1e_e_q,
                                                                                 const T* d_env_lr_e_q,
                                                                                 const T* d_olr_spin,
                                                                                 double* signs_q_out,
                                                                                 double* logdets_q_out) {
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t qk = (static_cast<std::size_t>(blockIdx.x) << 2) + static_cast<std::size_t>(wid);
  if (qk >= Q_c * K)
    return;

  const std::size_t ql = qk / K;
  const std::size_t k = qk % K;
  const int g = d_move_group[q0 + ql];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);
  const std::size_t wk = w_loc * K + k;
  const std::size_t nn = ne * ne;
  const std::size_t mr_act = K * rank;

  extern __shared__ unsigned char smem_raw[];
  double* s_M_all = reinterpret_cast<double*>(smem_raw);
  double* s_fac_all = reinterpret_cast<double*>(smem_raw + align_up_se(4 * nn * sizeof(double), 16));
  double* s_M = s_M_all + static_cast<std::size_t>(wid) * nn;
  double* s_fac = s_fac_all + static_cast<std::size_t>(wid) * ne;

  const T* g_a1e = d_a1e_base + wk * nn;
  const T* g_env = d_env_lr_base + wk * ne * rank;
  const T* g_v = d_v_active + k * rank * ne;
  const T* a1e_e = d_a1e_e_q + (ql * K + k) * ne;
  const T* env_e = d_env_lr_e_q + (ql * K + k) * rank;

  for (std::size_t ij = static_cast<std::size_t>(lane); ij < nn; ij += 32) {
    const std::size_t i = ij / ne;
    const std::size_t j = ij % ne;
    double acc = static_cast<double>((i == e) ? a1e_e[j] : g_a1e[ij]);
    const bool ch1 = (ns1 > 0 && i >= s1);
    const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
    const T* olr_r = d_olr_spin + olr_row * mr_act + k * rank;
    const T* ev_r = (i == e) ? env_e : (g_env + i * rank);
    for (std::size_t r = 0; r < rank; ++r) {
      const double p_ir = static_cast<double>(olr_r[r]) * static_cast<double>(ev_r[r]);
      acc = fma(p_ir, static_cast<double>(g_v[r * ne + j]), acc);
    }
    s_M[ij] = acc;
  }
  __syncwarp();

  double sgn = 1.0, ld = 0.0, dummy_mc = 0.0, dummy_mp = 0.0;
  se_warp_lu_slogdet_guard<double>(static_cast<int>(ne), s_M, s_fac, sgn, ld, dummy_mc, dummy_mp);
  if (lane == 0) {
    signs_q_out[qk] = sgn;
    logdets_q_out[qk] = ld;
  }
}

// =============================================================================
// 8. Persistent Diff-Validated `SeBaseCache<T>` + Exact FP64 Rank-(R+1) Woodbury
// =============================================================================

__device__ __forceinline__ std::uint64_t se_splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

template <typename T>
__device__ __forceinline__ std::uint64_t se_val_bits(T v) {
  if constexpr (std::is_same_v<T, float>) {
    return static_cast<std::uint64_t>(__float_as_uint(v));
  } else {
    return static_cast<std::uint64_t>(__double_as_longlong(v));
  }
}

template <typename T>
__device__ __forceinline__ bool se_pos3_eq(const T* a, const T* b) {
  return (se_val_bits(a[0]) == se_val_bits(b[0])) && (se_val_bits(a[1]) == se_val_bits(b[1])) &&
         (se_val_bits(a[2]) == se_val_bits(b[2]));
}

// Multi-CTA 128-bit order-independent bitwise hash of `(d_params, d_atoms, d_spins)` (~30 us on 64 blocks!).
// Expects `d_hash2_out` zero-initialized before launch!
template <typename T>
__global__ void se_hash_params_kernel(const T* d_params,
                                      std::size_t n_params,
                                      const T* d_atoms,
                                      std::size_t n_atoms3,
                                      const T* d_spins,
                                      std::size_t ne,
                                      std::uint64_t* d_hash2_out) {
  static_assert(sizeof(unsigned long long) == sizeof(std::uint64_t), "64-bit ULL required");
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t gid = static_cast<std::size_t>(blockIdx.x) * 256 + static_cast<std::size_t>(tid);
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256;

  std::uint64_t h0 = 0ULL;
  std::uint64_t h1 = 0ULL;
  for (std::size_t i = gid; i < n_params; i += stride) {
    const std::uint64_t b = se_val_bits(d_params[i]);
    const std::uint64_t m0 = se_splitmix64(b ^ (i * 0x9E3779B97F4A7C15ULL));
    const std::uint64_t m1 = se_splitmix64((b + 0x517CC1B727220A95ULL) ^ (i * 0xBF58476D1CE4E5B9ULL));
    h0 ^= m0;
    h1 += m1;
  }
  if (blockIdx.x == 0) {
    if (d_atoms != nullptr) {
      for (std::size_t i = static_cast<std::size_t>(tid); i < n_atoms3; i += 256) {
        const std::uint64_t b = se_val_bits(d_atoms[i]);
        h0 ^= se_splitmix64(b ^ ((i + 0x100000000ULL) * 0x9E3779B97F4A7C15ULL));
        h1 += se_splitmix64(b ^ ((i + 0x200000000ULL) * 0x94D049BB133111EBULL));
      }
    }
    if (d_spins != nullptr) {
      for (std::size_t i = static_cast<std::size_t>(tid); i < ne; i += 256) {
        const std::uint64_t b = se_val_bits(d_spins[i]);
        h0 ^= se_splitmix64(b ^ ((i + 0x300000000ULL) * 0x9E3779B97F4A7C15ULL));
        h1 += se_splitmix64(b ^ ((i + 0x400000000ULL) * 0x94D049BB133111EBULL));
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    h0 ^= __shfl_xor_sync(kFullMask, h0, off);
    h1 += __shfl_xor_sync(kFullMask, h1, off);
  }
  __shared__ std::uint64_t s_h0[8], s_h1[8];
  if (lane == 0) {
    s_h0[wid] = h0;
    s_h1[wid] = h1;
  }
  __syncthreads();
  if (tid == 0) {
    std::uint64_t g0 = 0ULL, g1 = 0ULL;
    for (int w = 0; w < 8; ++w) {
      g0 ^= s_h0[w];
      g1 += s_h1[w];
    }
    atomicXor(reinterpret_cast<unsigned long long*>(d_hash2_out + 0), static_cast<unsigned long long>(g0));
    atomicAdd(reinterpret_cast<unsigned long long*>(d_hash2_out + 1), static_cast<unsigned long long>(g1));
  }
}

// 1 warp per walker: bitwise diffs `d_R_new` vs `d_R_cached` AND matches single-electron moves
// against BOTH 2-slot ring-buffer `StageBSlot`s in a single pass!
// `d_stats4_out`: `[n_moved_1, n_moved_multi, n_matched_s0, n_matched_s1]`.
template <typename T>
__global__ __launch_bounds__(128) void se_diff_and_match_walkers_kernel(std::size_t B,
                                                                        std::size_t ne,
                                                                        const T* d_R_new,
                                                                        const T* d_R_cached,
                                                                        bool s0_valid,
                                                                        const int* s0_wq_start,
                                                                        const int* s0_wq_end,
                                                                        const int* s0_move_e,
                                                                        const T* s0_move_pos,
                                                                        bool s1_valid,
                                                                        const int* s1_wq_start,
                                                                        const int* s1_wq_end,
                                                                        const int* s1_move_e,
                                                                        const T* s1_move_pos,
                                                                        unsigned int* d_stats4_out,
                                                                        int* d_upd0_w,
                                                                        int* d_upd0_e,
                                                                        int* d_upd0_ql,
                                                                        int* d_upd1_w,
                                                                        int* d_upd1_e,
                                                                        int* d_upd1_ql) {
  const std::size_t w = (static_cast<std::size_t>(blockIdx.x) << 2) + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (w >= B)
    return;

  const T* rn = d_R_new + w * ne * 3;
  const T* rc = d_R_cached + w * ne * 3;
  int moved_cnt = 0;
  int moved_e = -1;
  for (std::size_t i0 = 0; i0 < ne; i0 += 32) {
    const std::size_t i = i0 + static_cast<std::size_t>(lane);
    const bool diff = (i < ne) && !se_pos3_eq(rn + i * 3, rc + i * 3);
    const unsigned int mask = __ballot_sync(kFullMask, diff);
    if (mask != 0u) {
      moved_cnt += __popc(mask);
      moved_e = static_cast<int>(i0) + (__ffs(static_cast<int>(mask)) - 1);
    }
  }

  if (lane != 0 || moved_cnt == 0)
    return;
  if (moved_cnt > 1) {
    atomicAdd(d_stats4_out + 1, 1u);
    return;
  }
  atomicAdd(d_stats4_out + 0, 1u);

  const T* r_target = rn + static_cast<std::size_t>(moved_e) * 3;
  if (s0_valid) {
    const int qs = s0_wq_start[w];
    const int qe = s0_wq_end[w];
    for (int ql = qs; ql < qe; ++ql) {
      if (s0_move_e[ql] == moved_e && se_pos3_eq(s0_move_pos + static_cast<std::size_t>(ql) * 3, r_target)) {
        const unsigned int slot = atomicAdd(d_stats4_out + 2, 1u);
        d_upd0_w[slot] = static_cast<int>(w);
        d_upd0_e[slot] = moved_e;
        d_upd0_ql[slot] = ql;
        break;
      }
    }
  }
  if (s1_valid) {
    const int qs = s1_wq_start[w];
    const int qe = s1_wq_end[w];
    for (int ql = qs; ql < qe; ++ql) {
      if (s1_move_e[ql] == moved_e && se_pos3_eq(s1_move_pos + static_cast<std::size_t>(ql) * 3, r_target)) {
        const unsigned int slot = atomicAdd(d_stats4_out + 3, 1u);
        d_upd1_w[slot] = static_cast<int>(w);
        d_upd1_e[slot] = moved_e;
        d_upd1_ql[slot] = ql;
        break;
      }
    }
  }
}

template <typename T>
struct SeDensePtrArray {
  T* base[16];
  const T* q[16];
};

// Exact O(ne) incremental update of `j_tot_base[w]` and ALL `j_e_base[w, 0..ne-1]` for moved walkers!
// MUST run BEFORE overwriting `d_R_base[w, e]` and `d_u_ctx_base[w, e]`.
// 4 warps = 128 threads/CTA -> 4 moved walkers/CTA sharing NJ weights in SMEM!
template <typename T>
__global__ __launch_bounds__(128) void se_cache_update_jastrow_kernel(std::size_t M_upd,
                                                                      std::size_t ne,
                                                                      bool nj_enabled,
                                                                      std::size_t d_u,
                                                                      std::size_t d_h,
                                                                      T nj_scale,
                                                                      net::PairDamping<T> damping,
                                                                      bool add_simple_ee,
                                                                      int n_alpha,
                                                                      const T* p_ee_par,
                                                                      const T* p_ee_anti,
                                                                      const int* d_upd_w,
                                                                      const int* d_upd_e,
                                                                      const int* d_upd_ql,
                                                                      const T* d_R_base,
                                                                      const T* d_spins,
                                                                      const T* d_slot_move_pos,
                                                                      const T* d_u_ctx_base,
                                                                      const T* d_slot_u_ctx_q,
                                                                      const T* d_nj_w1,
                                                                      const T* d_nj_b1,
                                                                      const T* d_nj_w2,
                                                                      double* d_j_tot_base,
                                                                      double* d_j_e_base) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t m = (static_cast<std::size_t>(blockIdx.x) << 2) + static_cast<std::size_t>(wid);
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_w1 = nullptr;
  T* s_b1 = nullptr;
  T* s_w2 = nullptr;
  T* s_u_old_all = nullptr;
  T* s_u_new_all = nullptr;
  if (nj_enabled) {
    s_w1 = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + pair_in * d_h * sizeof(T));
    s_b1 = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + d_h * sizeof(T));
    s_w2 = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + d_h * sizeof(T));
    s_u_old_all = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + 4 * d_u * sizeof(T));
    s_u_new_all = reinterpret_cast<T*>(smem_raw + off_b);
    for (std::size_t i = static_cast<std::size_t>(tid); i < pair_in * d_h; i += 128) {
      s_w1[i] = d_nj_w1[i];
    }
    for (std::size_t i = static_cast<std::size_t>(tid); i < d_h; i += 128) {
      s_b1[i] = d_nj_b1[i];
      s_w2[i] = d_nj_w2[i];
    }
    __syncthreads();
  }
  if (m >= M_upd)
    return;

  const std::size_t w = static_cast<std::size_t>(d_upd_w[m]);
  const std::size_t e = static_cast<std::size_t>(d_upd_e[m]);
  const std::size_t ql = static_cast<std::size_t>(d_upd_ql[m]);
  const T* R_w = d_R_base + w * ne * 3;
  const T* r_old = R_w + e * 3;
  const T* r_new = d_slot_move_pos + ql * 3;
  const T rox = r_old[0], roy = r_old[1], roz = r_old[2];
  const T rnx = r_new[0], rny = r_new[1], rnz = r_new[2];

  T* u_old = nj_enabled ? (s_u_old_all + static_cast<std::size_t>(wid) * d_u) : nullptr;
  T* u_new = nj_enabled ? (s_u_new_all + static_cast<std::size_t>(wid) * d_u) : nullptr;
  if (nj_enabled) {
    const T* uo_g = d_u_ctx_base + (w * ne + e) * d_u;
    const T* un_g = d_slot_u_ctx_q + ql * d_u;
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_u; c += 32) {
      u_old[c] = uo_g[c];
      u_new[c] = un_g[c];
    }
    __syncwarp();
  }

  const T sp_e = d_spins[e];
  const bool e_up = (static_cast<int>(e) < n_alpha);
  const double a_par = (add_simple_ee && p_ee_par != nullptr) ? fabs(static_cast<double>(*p_ee_par)) : 0.0;
  const double a_anti = (add_simple_ee && p_ee_anti != nullptr) ? fabs(static_cast<double>(*p_ee_anti)) : 0.0;
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;

  auto eval_pair_val = [&](T rex, T rey, T rez, const T* ue_ptr, T rjx, T rjy, T rjz, const T* uj_ptr,
                           std::size_t rbf_off, bool same_sp) -> double {
    const T vx = rjx - rex;
    const T vy = rjy - rey;
    const T vz = rjz - rez;
    const T u_sq = vx * vx + vy * vy + vz * vz;
    double val = 0.0;
    if (nj_enabled) {
      T rbf[16];
      eval_rbf16_se<T>(u_sq, rbf);
      T z = T(0);
      for (std::size_t k = 0; k < d_h; ++k) {
        T h_acc = s_b1[k];
#pragma unroll
        for (int mm = 0; mm < 16; ++mm) {
          h_acc = se_fma(rbf[mm], s_w1[(rbf_off + static_cast<std::size_t>(mm)) * d_h + k], h_acc);
        }
        for (std::size_t c = 0; c < d_u; ++c) {
          const T ue_c = ue_ptr[c];
          const T uj_c = uj_ptr[c];
          const T us = T(0.5) * (ue_c + uj_c);
          const T df = ue_c - uj_c;
          const T ud = T(0.5) * df * df;
          h_acc = se_fma(us, s_w1[(kPairFeatDim + c) * d_h + k], h_acc);
          h_acc = se_fma(ud, s_w1[(kPairFeatDim + d_u + c) * d_h + k], h_acc);
        }
        z = se_fma(se_tanh(h_acc), s_w2[k], z);
      }
      const T gd = damping.value(static_cast<T>(nj_scale), u_sq);
      val += static_cast<double>(gd * se_tanh(z));
    }
    if (add_simple_ee) {
      const double r = static_cast<double>(se_sqrt(u_sq));
      val += same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
    }
    return val;
  };

  double sum_new = 0.0;
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    if (j == e)
      continue;
    const T rjx = R_w[j * 3 + 0], rjy = R_w[j * 3 + 1], rjz = R_w[j * 3 + 2];
    const T* uj_ptr = nj_enabled ? (d_u_ctx_base + (w * ne + j) * d_u) : nullptr;
    const bool same_rbf = (sp_e * d_spins[j] > T(0));
    const std::size_t rbf_off = same_rbf ? 0 : kNumRbfPerSpin;
    const bool same_sp = ((static_cast<int>(j) < n_alpha) == e_up);
    const double j_old = eval_pair_val(rox, roy, roz, u_old, rjx, rjy, rjz, uj_ptr, rbf_off, same_sp);
    const double j_new = eval_pair_val(rnx, rny, rnz, u_new, rjx, rjy, rjz, uj_ptr, rbf_off, same_sp);
    d_j_e_base[w * ne + j] += (j_new - j_old);
    sum_new += j_new;
  }
  sum_new = warp_sum_se<double>(sum_new);
  if (lane == 0) {
    const double base_excl = d_j_tot_base[w] - d_j_e_base[w * ne + e];
    d_j_e_base[w * ne + e] = sum_new;
    d_j_tot_base[w] = base_excl + sum_new;
  }
}

// 1 CTA (128 threads) per moved walker `m`: updates row `e` of `R`, `l0_qkv`, `dn_qkvga[d]`,
// `u_ctx`, `b_u_all_base`, (if `!use_lemma`) `a1e`/`env_lr`, row `e` + col `e` of `l0_logits`,
// AND O(ne * d_a) exact update of `(d_l0_m_base, d_l0_S_base, d_l0_O_base)`!
template <typename T>
__global__ __launch_bounds__(128) void se_cache_update_rows_and_logits_kernel(std::size_t M_upd,
                                                                              std::size_t ne,
                                                                              std::size_t H,
                                                                              std::size_t qk_dim,
                                                                              std::size_t v_dim,
                                                                              std::size_t l0_cols,
                                                                              std::size_t n_dense,
                                                                              std::size_t dn_cols,
                                                                              std::size_t h_tot,
                                                                              bool nj_enabled,
                                                                              std::size_t d_u,
                                                                              bool update_nonlemma_orb,
                                                                              std::size_t K,
                                                                              std::size_t rank,
                                                                              const int* d_upd_w,
                                                                              const int* d_upd_e,
                                                                              const int* d_upd_ql,
                                                                              const T* d_slot_move_pos,
                                                                              const T* d_slot_l0_qkv_q,
                                                                              SeDensePtrArray<T> dn_ptrs,
                                                                              const T* d_slot_u_ctx_q,
                                                                              const T* d_slot_b_e_q,
                                                                              const T* d_slot_da1e_q,
                                                                              const T* d_slot_env_lr_e_q,
                                                                              T* d_R_base,
                                                                              T* d_l0_qkv_base,
                                                                              T* d_l0_logits_base,
                                                                              T* d_b_u_all_base,
                                                                              T* d_u_ctx_base,
                                                                              T* d_a1e_base,
                                                                              T* d_env_lr_base,
                                                                              T* d_l0_m_base = nullptr,
                                                                              T* d_l0_S_base = nullptr,
                                                                              T* d_l0_O_base = nullptr,
                                                                              const int* d_walker_age = nullptr) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_upd)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t w = static_cast<std::size_t>(d_upd_w[m]);
  const std::size_t e = static_cast<std::size_t>(d_upd_e[m]);
  const std::size_t ql = static_cast<std::size_t>(d_upd_ql[m]);
  const std::size_t we = w * ne + e;
  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_a = H * v_dim;

  extern __shared__ unsigned char smem_raw[];
  T* s_v_old = nullptr;
  T* s_z_old = nullptr;
  T* s_w_all = nullptr;
  const bool upd_l0_o = (d_l0_O_base != nullptr && d_l0_m_base != nullptr && d_l0_S_base != nullptr);
  if (upd_l0_o) {
    std::size_t off_b = 0;
    s_v_old = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + d_a * sizeof(T));
    s_z_old = reinterpret_cast<T*>(smem_raw + off_b);
    off_b = align_up_se(off_b + H * ne * sizeof(T));
    s_w_all = reinterpret_cast<T*>(smem_raw + off_b);

    const T* v_old_g = d_l0_qkv_base + we * l0_cols + 2 * d_qk;
    for (std::size_t c = static_cast<std::size_t>(tid); c < d_a; c += 128)
      s_v_old[c] = v_old_g[c];
    const T* logits_w_old = d_l0_logits_base + w * H * ne * ne;
    for (std::size_t hi = static_cast<std::size_t>(tid); hi < H * ne; hi += 128) {
      const std::size_t h = hi / ne;
      const std::size_t i = hi % ne;
      s_z_old[hi] = logits_w_old[(h * ne + i) * ne + e];
    }
    __syncthreads();
  }

  if (tid < 3) {
    d_R_base[we * 3 + tid] = d_slot_move_pos[ql * 3 + tid];
  }
  for (std::size_t c = static_cast<std::size_t>(tid); c < l0_cols; c += 128) {
    d_l0_qkv_base[we * l0_cols + c] = d_slot_l0_qkv_q[ql * l0_cols + c];
  }
  for (std::size_t d = 0; d < n_dense; ++d) {
    T* dst = dn_ptrs.base[d] + we * dn_cols;
    const T* src = dn_ptrs.q[d] + ql * dn_cols;
    for (std::size_t c = static_cast<std::size_t>(tid); c < dn_cols; c += 128) {
      dst[c] = src[c];
    }
  }
  if (nj_enabled) {
    T* dst = d_u_ctx_base + we * d_u;
    const T* src = d_slot_u_ctx_q + ql * d_u;
    for (std::size_t c = static_cast<std::size_t>(tid); c < d_u; c += 128) {
      dst[c] = src[c];
    }
  }
  if (h_tot > 0 && d_b_u_all_base != nullptr && d_slot_b_e_q != nullptr) {
    const std::size_t n_upairs = (ne * (ne - 1)) / 2;
    T* bu_w = d_b_u_all_base + w * n_upairs * h_tot;
    const T* bq = d_slot_b_e_q + ql * ne * h_tot;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * h_tot; idx += 128) {
      const std::size_t j = idx / h_tot;
      const std::size_t c = idx % h_tot;
      if (j == e)
        continue;
      const std::size_t a = (e < j) ? e : j;
      const std::size_t b_e = (e < j) ? j : e;
      bu_w[upair_index_se(a, b_e, ne) * h_tot + c] = bq[idx];
    }
  }
  if (update_nonlemma_orb) {
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < K * ne; idx += 128) {
      const std::size_t k = idx / ne;
      const std::size_t j = idx % ne;
      d_a1e_base[((w * K + k) * ne + e) * ne + j] = d_slot_da1e_q[ql * K * ne + idx];
    }
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < K * rank; idx += 128) {
      const std::size_t k = idx / rank;
      const std::size_t r = idx % rank;
      d_env_lr_base[((w * K + k) * ne + e) * rank + r] = d_slot_env_lr_e_q[ql * K * rank + idx];
    }
  }
  __syncthreads();

  // Recompute ONLY row `e` and col `e` of `d_l0_logits_base[w, h, :, :]` (100% bit-exact!)
  const T* qkv_w = d_l0_qkv_base + w * ne * l0_cols;
  const T* q_e = qkv_w + e * l0_cols;
  const T* k_e = q_e + d_qk;
  T* logits_w = d_l0_logits_base + w * H * ne * ne;
  const T* bq = (h_tot > 0 && d_slot_b_e_q != nullptr) ? (d_slot_b_e_q + ql * ne * h_tot) : nullptr;
  for (std::size_t hj = static_cast<std::size_t>(tid); hj < H * ne; hj += 128) {
    const std::size_t h = hj / ne;
    const std::size_t j = hj % ne;
    const std::size_t hq = h * qk_dim;
    const T b_ej = (j != e && bq != nullptr) ? bq[j * h_tot + h] : T(0);
    const T* q_j = qkv_w + j * l0_cols + hq;
    const T* k_j = qkv_w + j * l0_cols + d_qk + hq;
    T z_ej = b_ej;
    for (std::size_t mm = 0; mm < qk_dim; ++mm)
      z_ej = se_fma(q_e[hq + mm], k_j[mm], z_ej);
    logits_w[(h * ne + e) * ne + j] = z_ej;
    if (j != e) {
      T z_je = b_ej;
      for (std::size_t mm = 0; mm < qk_dim; ++mm)
        z_je = se_fma(q_j[mm], k_e[hq + mm], z_je);
      logits_w[(h * ne + j) * ne + e] = z_je;
    }
  }

  if (upd_l0_o) {
    __syncthreads();
    const T* v_new = q_e + 2 * d_qk;
    const bool force_exact_l0 = (d_walker_age != nullptr) && ((d_walker_age[w] & 7) == 0);
    T* s_w = s_w_all + static_cast<std::size_t>(wid) * ne;
    for (std::size_t i = static_cast<std::size_t>(wid); i < ne; i += 4) {
      T* o_row = d_l0_O_base + (w * ne + i) * d_a;
      for (std::size_t h = 0; h < H; ++h) {
        const std::size_t ms_idx = (w * H + h) * ne + i;
        bool did_fast = false;
        if (i != e && !force_exact_l0) {
          const double m_old = static_cast<double>(d_l0_m_base[ms_idx]);
          const double S_old = static_cast<double>(d_l0_S_base[ms_idx]);
          const double w_old = exp(static_cast<double>(s_z_old[h * ne + i]) - m_old);
          const double S_rem = S_old - w_old;
          if (w_old <= 0.25 * S_old && S_rem >= 0.5) {
            const double z_new = static_cast<double>(logits_w[(h * ne + i) * ne + e]);
            const double m_new = fmax(m_old, z_new);
            const double al = exp(m_old - m_new);
            const double be = exp(z_new - m_new);
            const double S_new = fma(al, S_rem, be);
            if (isfinite(S_new) && S_new >= 0.5 && al * S_rem >= 0.25) {
              if (lane == 0) {
                d_l0_m_base[ms_idx] = static_cast<T>(m_new);
                d_l0_S_base[ms_idx] = static_cast<T>(S_new);
              }
              const T w_old_t = static_cast<T>(w_old);
              const T al_t = static_cast<T>(al);
              const T be_t = static_cast<T>(be);
              const std::size_t h_off = h * v_dim;
              if (v_dim == 64) {
                const std::size_t c0 = h_off + static_cast<std::size_t>(lane);
                const std::size_t c1 = c0 + 32;
                o_row[c0] = se_fma(al_t, se_fma(-w_old_t, s_v_old[c0], o_row[c0]), be_t * v_new[c0]);
                o_row[c1] = se_fma(al_t, se_fma(-w_old_t, s_v_old[c1], o_row[c1]), be_t * v_new[c1]);
              } else {
                for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
                  const std::size_t c = h_off + d;
                  o_row[c] = se_fma(al_t, se_fma(-w_old_t, s_v_old[c], o_row[c]), be_t * v_new[c]);
                }
              }
              did_fast = true;
            }
          }
        }
        if (!did_fast) {
          const T* z_row = logits_w + (h * ne + i) * ne;
          T max_z = se_neg_inf<T>();
          for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
            const T z = z_row[j];
            if (z > max_z)
              max_z = z;
          }
          max_z = warp_max_se<T>(max_z);
          T sum_e = T(0);
          for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
            const T ew = se_exp(z_row[j] - max_z);
            s_w[j] = ew;
            sum_e += ew;
          }
          const T S_new = warp_sum_se<T>(sum_e);
          if (lane == 0) {
            d_l0_m_base[ms_idx] = max_z;
            d_l0_S_base[ms_idx] = S_new;
          }
          __syncwarp();
          const std::size_t h_off = h * v_dim;
          if (v_dim == 64) {
            const std::size_t c0 = h_off + static_cast<std::size_t>(lane);
            const std::size_t c1 = c0 + 32;
            T a0 = T(0), a1 = T(0);
            for (std::size_t j = 0; j < ne; ++j) {
              const T wj = s_w[j];
              const T* vj = qkv_w + j * l0_cols + 2 * d_qk;
              a0 = se_fma(wj, vj[c0], a0);
              a1 = se_fma(wj, vj[c1], a1);
            }
            o_row[c0] = a0;
            o_row[c1] = a1;
          } else {
            for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
              const std::size_t c = h_off + d;
              T acc = T(0);
              for (std::size_t j = 0; j < ne; ++j) {
                acc = se_fma(s_w[j], qkv_w[j * l0_cols + 2 * d_qk + c], acc);
              }
              o_row[c] = acc;
            }
          }
        }
        __syncwarp();
      }
    }
  }
}

// Rank-(R+1) Woodbury Inverse Update for `M' = M + U W`!
// Grid: `dim3(K, M_upd)`, Block: `256` threads (8 warps).
// Runs end-to-end in `InvT` (`SeDf64` 48-bit ~3e-15 on 100% FP32 pipes for T4/L4/RTX -> ZERO FP64 stalls
// and ZERO FP32 drift across 5+ sweeps; IEEE `double` for FP64 models and native-FP64 A100/H100!).
template <typename T, typename InvT>
__global__ __launch_bounds__(256) void se_cache_woodbury_update_kernel(std::size_t M_upd,
                                                                       std::size_t Q_saved,
                                                                       std::size_t ne,
                                                                       std::size_t ns0,
                                                                       std::size_t s1,
                                                                       std::size_t ns1,
                                                                       std::size_t K,
                                                                       std::size_t rank,
                                                                       int max_age,
                                                                       double max_c_limit,
                                                                       double min_piv_ratio,
                                                                       double max_inv_limit,
                                                                       const int* d_upd_w,
                                                                       const int* d_upd_e,
                                                                       const int* d_upd_ql,
                                                                       const int* d_walker_age,
                                                                       const T* d_slot_da1e_q,
                                                                       const T* d_slot_env_lr_e_q,
                                                                       const T* d_slot_olr_spin,
                                                                       T* d_a1e_base,
                                                                       T* d_env_lr_base,
                                                                       T* d_P_base,
                                                                       InvT* d_Minv_io,
                                                                       InvT* d_Bmat_io,
                                                                       double* d_signs_base,
                                                                       double* d_logdets_base,
                                                                       std::uint8_t* d_det_bad,
                                                                       unsigned int* d_refresh_cnt,
                                                                       int* d_refresh_w,
                                                                       int* d_refresh_k) {
  using MagT = std::conditional_t<std::is_same_v<InvT, SeDf64>, float, double>;
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t m = static_cast<std::size_t>(blockIdx.y);
  if (k >= K || m >= M_upd)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t w = static_cast<std::size_t>(d_upd_w[m]);
  const std::size_t e = static_cast<std::size_t>(d_upd_e[m]);
  const std::size_t ql = static_cast<std::size_t>(d_upd_ql[m]);
  const std::size_t wk = w * K + k;
  const std::size_t dim = rank + 1;
  const std::size_t mr_act = K * rank;
  const std::size_t ne_pad = (ne & 1u) ? ne : (ne + 1);

  extern __shared__ unsigned char smem_raw[];
  std::size_t off_b = 0;
  T* s_da = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + ne * sizeof(T), 16);
  T* s_dP_T = reinterpret_cast<T*>(smem_raw + off_b);
  off_b = align_up_se(off_b + rank * ne_pad * sizeof(T), 16);
  InvT* s_Z = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + dim * ne * sizeof(InvT), 16);
  InvT* s_X = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + dim * ne * sizeof(InvT), 16);
  InvT* s_C = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + dim * dim * sizeof(InvT), 16);
  InvT* s_yrow_all = reinterpret_cast<InvT*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * dim * sizeof(InvT), 16);
  int* s_piv = reinterpret_cast<int*>(smem_raw + off_b);

  __shared__ double s_sgn_c, s_ld_c;
  __shared__ MagT s_wmax[8];
  __shared__ int s_wbad[8];
  __shared__ int s_c_bad;

  T* g_a1e = d_a1e_base + wk * ne * ne;
  T* g_env = d_env_lr_base + wk * ne * rank;
  T* g_P = d_P_base + wk * ne * rank;
  const T* a1e_new = d_slot_da1e_q + (ql * K + k) * ne;
  const T* env_new = d_slot_env_lr_e_q + (ql * K + k) * rank;

  // 1. ALWAYS update `a1e_base[e, :]`, `P_base[:, :]`, `env_lr_base[e, :]` AND record transposed `s_dP_T[r, i]`!
  for (std::size_t j = static_cast<std::size_t>(tid); j < ne; j += 256) {
    const T nv = a1e_new[j];
    const T ov = g_a1e[e * ne + j];
    s_da[j] = nv - ov;
    g_a1e[e * ne + j] = nv;
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * rank; idx += 256) {
    const std::size_t i = idx / rank;
    const std::size_t r = idx % rank;
    const bool ch1 = (ns1 > 0 && i >= s1);
    const std::size_t olr_row = ch1 ? (Q_saved * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
    const T olr_v = d_slot_olr_spin[olr_row * mr_act + k * rank + r];
    const T ev = (i == e) ? env_new[r] : g_env[idx];
    const T p_new = olr_v * ev;
    const T p_old = g_P[idx];
    s_dP_T[r * ne_pad + i] = p_new - p_old;
    g_P[idx] = p_new;
  }
  __syncthreads();
  for (std::size_t r = static_cast<std::size_t>(tid); r < rank; r += 256) {
    g_env[e * rank + r] = env_new[r];
  }

  // 2. If base det was already bad OR walker hit periodic refresh age -> refresh via exact FP64 LU!
  if (d_det_bad[wk] != 0 || d_walker_age[w] >= max_age) {
    if (tid == 0) {
      const unsigned int slot = atomicAdd(d_refresh_cnt, 1u);
      d_refresh_w[slot] = static_cast<int>(w);
      d_refresh_k[slot] = static_cast<int>(k);
    }
    return;
  }

  InvT* g_Minv = d_Minv_io + wk * ne * ne;
  InvT* g_Bmat = d_Bmat_io + wk * rank * ne;

  // 3. Form `Z = [y; B]` (`dim x ne`) in `InvT` SMEM (`y = da @ Minv` with 4x unroll!)
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < rank * ne; idx += 256) {
    s_Z[ne + idx] = g_Bmat[idx];
  }
  for (std::size_t i = static_cast<std::size_t>(tid); i < ne; i += 256) {
    InvT yi = inv_zero<InvT>();
    std::size_t j = 0;
    for (; j + 3 < ne; j += 4) {
      yi = inv_fma_f(g_Minv[(j + 0) * ne + i], s_da[j + 0],
                     inv_fma_f(g_Minv[(j + 1) * ne + i], s_da[j + 1],
                               inv_fma_f(g_Minv[(j + 2) * ne + i], s_da[j + 2],
                                         inv_fma_f(g_Minv[(j + 3) * ne + i], s_da[j + 3], yi))));
    }
    for (; j < ne; ++j)
      yi = inv_fma_f(g_Minv[j * ne + i], s_da[j], yi);
    s_Z[i] = yi;
  }
  __syncthreads();

  // 4. Form `C = I + Z @ U` (`dim x dim`) in `InvT` (`SeDf64` or `double`!)
  const std::size_t dd = dim * dim;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < dd; idx += 256) {
    const std::size_t p = idx / dim;
    const std::size_t q = idx % dim;
    if (q == 0) {
      s_C[idx] = (p == 0) ? inv_add(inv_one<InvT>(), s_Z[p * ne + e]) : s_Z[p * ne + e];
    } else {
      const std::size_t r = q - 1;
      InvT acc = inv_zero<InvT>();
      const InvT* zp = s_Z + p * ne;
      const T* dpr = s_dP_T + r * ne_pad;
      std::size_t i = 0;
      for (; i + 3 < ne; i += 4) {
        acc = inv_fma_f(
            zp[i + 0], dpr[i + 0],
            inv_fma_f(zp[i + 1], dpr[i + 1], inv_fma_f(zp[i + 2], dpr[i + 2], inv_fma_f(zp[i + 3], dpr[i + 3], acc))));
      }
      for (; i < ne; ++i)
        acc = inv_fma_f(zp[i], dpr[i], acc);
      s_C[idx] = (p == q) ? inv_add(acc, inv_one<InvT>()) : acc;
    }
  }
  __syncthreads();

  // 5. Warp 0 performs partial-pivoting LU of `s_C[dim, dim]` in `InvT` (storing `L` & `U` in-place!)
  if (wid == 0) {
    for (std::size_t p = static_cast<std::size_t>(lane); p < dim; p += 32)
      s_piv[p] = static_cast<int>(p);
    MagT max_c = MagT(0);
    int nonfinite = 0;
    for (std::size_t idx = static_cast<std::size_t>(lane); idx < dd; idx += 32) {
      const InvT cval = s_C[idx];
      if (!inv_isfinite(cval)) {
        nonfinite = 1;
      } else {
        const MagT av =
            std::is_same_v<InvT, SeDf64> ? static_cast<MagT>(inv_abs_f32(cval)) : static_cast<MagT>(inv_abs_f64(cval));
        if (av > max_c)
          max_c = av;
      }
    }
    const bool any_nf = (__ballot_sync(kFullMask, nonfinite != 0) != 0);
    const double max_c_init = any_nf ? INFINITY : static_cast<double>(warp_max_se<MagT>(max_c));
    double sgn = any_nf ? 0.0 : 1.0;
    double logabs = any_nf ? NAN : 0.0;
    double log_prod = 1.0;
    MagT min_piv = any_nf ? MagT(0) : static_cast<MagT>(INFINITY);

    for (std::size_t p = 0; !any_nf && p < dim; ++p) {
      MagT my_abs = MagT(-1);
      int my_row = static_cast<int>(p);
      for (std::size_t r = p + static_cast<std::size_t>(lane); r < dim; r += 32) {
        const InvT cval = s_C[r * dim + p];
        const MagT v = inv_isfinite(cval) ? (std::is_same_v<InvT, SeDf64> ? static_cast<MagT>(inv_abs_f32(cval))
                                                                          : static_cast<MagT>(inv_abs_f64(cval)))
                                          : MagT(-1);
        if (v > my_abs) {
          my_abs = v;
          my_row = static_cast<int>(r);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const MagT oa = __shfl_xor_sync(kFullMask, my_abs, off);
        const int orow = __shfl_xor_sync(kFullMask, my_row, off);
        if (oa > my_abs || (oa == my_abs && orow < my_row)) {
          my_abs = oa;
          my_row = orow;
        }
      }
      if (!(my_abs > MagT(0))) {
        sgn = 0.0;
        logabs = -INFINITY;
        log_prod = 1.0;
        min_piv = MagT(0);
        break;
      }
      if (my_abs < min_piv)
        min_piv = my_abs;
      if (static_cast<std::size_t>(my_row) != p) {
        sgn = -sgn;
        if (lane == 0) {
          const int tp = s_piv[p];
          s_piv[p] = s_piv[my_row];
          s_piv[my_row] = tp;
        }
        for (std::size_t c = static_cast<std::size_t>(lane); c < dim; c += 32) {
          const InvT tmp = s_C[p * dim + c];
          s_C[p * dim + c] = s_C[static_cast<std::size_t>(my_row) * dim + c];
          s_C[static_cast<std::size_t>(my_row) * dim + c] = tmp;
        }
        __syncwarp();
      }
      const InvT piv = s_C[p * dim + p];
      if (inv_is_neg(piv))
        sgn = -sgn;
      if (lane == 0) {
        log_prod *= inv_abs_f64(piv);
        if (log_prod < 1.0e-100 || log_prod > 1.0e100) {
          logabs += log(log_prod);
          log_prod = 1.0;
        }
      }
      if (p + 1 < dim) {
        const InvT inv_piv = inv_div(inv_one<InvT>(), piv);
        for (std::size_t r = p + 1 + static_cast<std::size_t>(lane); r < dim; r += 32) {
          s_C[r * dim + p] = inv_mul(s_C[r * dim + p], inv_piv);
        }
        __syncwarp();
        for (std::size_t r = p + 1; r < dim; ++r) {
          const InvT f = inv_neg(s_C[r * dim + p]);
          for (std::size_t c = p + 1 + static_cast<std::size_t>(lane); c < dim; c += 32) {
            s_C[r * dim + c] = inv_fma(f, s_C[p * dim + c], s_C[r * dim + c]);
          }
        }
        __syncwarp();
      }
    }
    if (lane == 0) {
      if (sgn != 0.0 && log_prod != 1.0)
        logabs += log(log_prod);
      const bool bad = any_nf || (sgn == 0.0) || !isfinite(logabs) || (max_c_init > max_c_limit) ||
                       (static_cast<double>(min_piv) < max_c_init * min_piv_ratio);
      s_c_bad = bad ? 1 : 0;
      s_sgn_c = sgn;
      s_ld_c = logabs;
    }
  }
  __syncthreads();

  if (s_c_bad != 0) {
    if (tid == 0) {
      const unsigned int slot = atomicAdd(d_refresh_cnt, 1u);
      d_refresh_w[slot] = static_cast<int>(w);
      d_refresh_k[slot] = static_cast<int>(k);
    }
    return;
  }

  // 6. Solve `L U X = P Z` directly in `InvT` (register-resident `xc[20]`!),
  //    storing `B' = V (M')^{-1} = X[1..rank, :]` and `s_X[dim, ne]`!
  if (dim <= 20) {
    for (std::size_t c = static_cast<std::size_t>(tid); c < ne; c += 256) {
      InvT xc[20];
      for (std::size_t p = 0; p < dim; ++p) {
        xc[p] = s_Z[static_cast<std::size_t>(s_piv[p]) * ne + c];
      }
      for (std::size_t p = 0; p < dim; ++p) {
        InvT sum = xc[p];
        const InvT* cp = s_C + p * dim;
        for (std::size_t q = 0; q < p; ++q)
          sum = inv_fma(inv_neg(cp[q]), xc[q], sum);
        xc[p] = sum;
      }
      for (std::size_t p = dim; p-- > 0;) {
        InvT sum = xc[p];
        const InvT* cp = s_C + p * dim;
        for (std::size_t q = p + 1; q < dim; ++q)
          sum = inv_fma(inv_neg(cp[q]), xc[q], sum);
        xc[p] = inv_div(sum, cp[p]);
      }
      for (std::size_t p = 0; p < dim; ++p)
        s_X[p * ne + c] = xc[p];
      for (std::size_t s = 0; s < rank; ++s)
        g_Bmat[s * ne + c] = xc[1 + s];
    }
  } else {
    for (std::size_t c = static_cast<std::size_t>(tid); c < ne; c += 256) {
      for (std::size_t p = 0; p < dim; ++p) {
        s_X[p * ne + c] = s_Z[static_cast<std::size_t>(s_piv[p]) * ne + c];
      }
      for (std::size_t p = 0; p < dim; ++p) {
        InvT sum = s_X[p * ne + c];
        const InvT* cp = s_C + p * dim;
        for (std::size_t q = 0; q < p; ++q)
          sum = inv_fma(inv_neg(cp[q]), s_X[q * ne + c], sum);
        s_X[p * ne + c] = sum;
      }
      for (std::size_t p = dim; p-- > 0;) {
        InvT sum = s_X[p * ne + c];
        const InvT* cp = s_C + p * dim;
        for (std::size_t q = p + 1; q < dim; ++q)
          sum = inv_fma(inv_neg(cp[q]), s_X[q * ne + c], sum);
        s_X[p * ne + c] = inv_div(sum, cp[p]);
      }
      for (std::size_t s = 0; s < rank; ++s) {
        g_Bmat[s * ne + c] = s_X[(1 + s) * ne + c];
      }
    }
  }
  __syncthreads();

  // 7. Single-read/single-write row-by-row update in `InvT` with ZERO SMEM bank conflicts & 4x `r`-unroll!
  InvT* s_yrow = s_yrow_all + static_cast<std::size_t>(wid) * dim;
  MagT loc_max_inv = MagT(0);
  int loc_bad = 0;
  for (std::size_t j = static_cast<std::size_t>(wid); j < ne; j += 8) {
    InvT* mj = g_Minv + j * ne;
    InvT m_reg[4];
    if (ne <= 128) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const std::size_t t = static_cast<std::size_t>(lane) + static_cast<std::size_t>(it) * 32;
        m_reg[it] = (t < ne) ? mj[t] : inv_zero<InvT>();
      }
    }
    if (lane == 0)
      s_yrow[0] = mj[e];
    std::size_t r = 0;
    for (; r + 3 < rank; r += 4) {
      InvT a0 = inv_zero<InvT>(), a1 = inv_zero<InvT>(), a2 = inv_zero<InvT>(), a3 = inv_zero<InvT>();
      const T* d0 = s_dP_T + (r + 0) * ne_pad;
      const T* d1 = s_dP_T + (r + 1) * ne_pad;
      const T* d2 = s_dP_T + (r + 2) * ne_pad;
      const T* d3 = s_dP_T + (r + 3) * ne_pad;
      if (ne <= 128) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const std::size_t t = static_cast<std::size_t>(lane) + static_cast<std::size_t>(it) * 32;
          if (t < ne) {
            const InvT mv = m_reg[it];
            a0 = inv_fma_f(mv, d0[t], a0);
            a1 = inv_fma_f(mv, d1[t], a1);
            a2 = inv_fma_f(mv, d2[t], a2);
            a3 = inv_fma_f(mv, d3[t], a3);
          }
        }
      } else {
        for (std::size_t t = static_cast<std::size_t>(lane); t < ne; t += 32) {
          const InvT mv = mj[t];
          a0 = inv_fma_f(mv, d0[t], a0);
          a1 = inv_fma_f(mv, d1[t], a1);
          a2 = inv_fma_f(mv, d2[t], a2);
          a3 = inv_fma_f(mv, d3[t], a3);
        }
      }
      a0 = inv_warp_sum(a0);
      a1 = inv_warp_sum(a1);
      a2 = inv_warp_sum(a2);
      a3 = inv_warp_sum(a3);
      if (lane == 0) {
        s_yrow[1 + r + 0] = a0;
        s_yrow[1 + r + 1] = a1;
        s_yrow[1 + r + 2] = a2;
        s_yrow[1 + r + 3] = a3;
      }
    }
    for (; r < rank; ++r) {
      InvT acc = inv_zero<InvT>();
      const T* dr = s_dP_T + r * ne_pad;
      if (ne <= 128) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const std::size_t t = static_cast<std::size_t>(lane) + static_cast<std::size_t>(it) * 32;
          if (t < ne)
            acc = inv_fma_f(m_reg[it], dr[t], acc);
        }
      } else {
        for (std::size_t t = static_cast<std::size_t>(lane); t < ne; t += 32) {
          acc = inv_fma_f(mj[t], dr[t], acc);
        }
      }
      acc = inv_warp_sum(acc);
      if (lane == 0)
        s_yrow[1 + r] = acc;
    }
    __syncwarp();

    if (ne <= 128) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(it) * 32;
        if (c < ne) {
          InvT v = m_reg[it];
          for (std::size_t p = 0; p < dim; ++p)
            v = inv_fma(inv_neg(s_yrow[p]), s_X[p * ne + c], v);
          mj[c] = v;
          if (!inv_isfinite(v)) {
            loc_bad = 1;
          } else {
            const MagT av =
                std::is_same_v<InvT, SeDf64> ? static_cast<MagT>(inv_abs_f32(v)) : static_cast<MagT>(inv_abs_f64(v));
            if (av > loc_max_inv)
              loc_max_inv = av;
          }
        }
      }
    } else {
      for (std::size_t c = static_cast<std::size_t>(lane); c < ne; c += 32) {
        InvT v = mj[c];
        for (std::size_t p = 0; p < dim; ++p)
          v = inv_fma(inv_neg(s_yrow[p]), s_X[p * ne + c], v);
        mj[c] = v;
        if (!inv_isfinite(v)) {
          loc_bad = 1;
        } else {
          const MagT av =
              std::is_same_v<InvT, SeDf64> ? static_cast<MagT>(inv_abs_f32(v)) : static_cast<MagT>(inv_abs_f64(v));
          if (av > loc_max_inv)
            loc_max_inv = av;
        }
      }
    }
    __syncwarp();
  }

  loc_max_inv = warp_max_se<MagT>(loc_max_inv);
  const int w_bad = (__ballot_sync(kFullMask, loc_bad != 0) != 0) ? 1 : 0;
  if (lane == 0) {
    s_wmax[wid] = loc_max_inv;
    s_wbad[wid] = w_bad;
  }
  __syncthreads();
  if (tid == 0) {
    MagT gmax = s_wmax[0];
    int gbad = s_wbad[0];
    for (int ww = 1; ww < 8; ++ww) {
      if (s_wmax[ww] > gmax)
        gmax = s_wmax[ww];
      gbad |= s_wbad[ww];
    }
    if (gbad != 0 || static_cast<double>(gmax) > max_inv_limit) {
      const unsigned int slot = atomicAdd(d_refresh_cnt, 1u);
      d_refresh_w[slot] = static_cast<int>(w);
      d_refresh_k[slot] = static_cast<int>(k);
    } else {
      d_signs_base[wk] *= s_sgn_c;
      d_logdets_base[wk] += s_ld_c;
      d_det_bad[wk] = 0;
    }
  }
}

static __global__ void se_cache_init_staggered_age_kernel(std::size_t B_c, int max_age, int* d_walker_age) {
  const std::size_t w = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (w < B_c)
    d_walker_age[w] = (max_age > 1) ? static_cast<int>(w % static_cast<std::size_t>(max_age)) : 0;
}

static __global__ void se_cache_bump_age_kernel(std::size_t M_upd, const int* d_upd_w, int max_age, int* d_walker_age) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M_upd)
    return;
  const int w = d_upd_w[m];
  const int cur = d_walker_age[w];
  d_walker_age[w] = (cur >= max_age) ? 0 : (cur + 1);
}

template <typename T>
__global__ void se_assemble_refresh_m_f64_kernel(std::size_t n_ref,
                                                 std::size_t ne,
                                                 std::size_t K,
                                                 std::size_t rank,
                                                 const int* d_ref_w,
                                                 const int* d_ref_k,
                                                 const T* d_a1e_base,
                                                 const T* d_P_base,
                                                 const double* d_v_active_f64,
                                                 double* d_M_ref_out) {
  const std::size_t nn = ne * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_ref * nn)
    return;
  const std::size_t m = idx / nn;
  const std::size_t rem = idx % nn;
  const std::size_t i = rem / ne;
  const std::size_t j = rem % ne;
  const std::size_t w = static_cast<std::size_t>(d_ref_w[m]);
  const std::size_t k = static_cast<std::size_t>(d_ref_k[m]);
  const std::size_t wk = w * K + k;
  double acc = static_cast<double>(d_a1e_base[wk * nn + rem]);
  const T* p_row = d_P_base + (wk * ne + i) * rank;
  const double* v_k = d_v_active_f64 + k * rank * ne;
  for (std::size_t r = 0; r < rank; ++r) {
    acc = fma(static_cast<double>(p_row[r]), v_k[r * ne + j], acc);
  }
  d_M_ref_out[idx] = acc;
}

template <typename InvT>
__global__ void se_scatter_refresh_and_bmat_kernel(std::size_t n_ref,
                                                   std::size_t ne,
                                                   std::size_t K,
                                                   std::size_t rank,
                                                   const int* d_ref_w,
                                                   const int* d_ref_k,
                                                   const double* d_s_ref,
                                                   const double* d_ld_ref,
                                                   const double* d_Minv_ref,
                                                   const std::uint8_t* d_bad_ref,
                                                   const double* d_v_active_f64,
                                                   double* d_signs_base,
                                                   double* d_logdets_base,
                                                   InvT* d_Minv_base,
                                                   InvT* d_Bmat_base,
                                                   std::uint8_t* d_det_bad_base) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= n_ref)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t w = static_cast<std::size_t>(d_ref_w[m]);
  const std::size_t k = static_cast<std::size_t>(d_ref_k[m]);
  const std::size_t wk = w * K + k;
  const std::size_t nn = ne * ne;
  if (tid == 0) {
    d_signs_base[wk] = d_s_ref[m];
    d_logdets_base[wk] = d_ld_ref[m];
    d_det_bad_base[wk] = d_bad_ref[m];
  }
  const double* src_inv = d_Minv_ref + m * nn;
  InvT* dst_inv = d_Minv_base + wk * nn;
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
    dst_inv[i] = inv_from_f64<InvT>(src_inv[i]);
  }
  const double* v_k = d_v_active_f64 + k * rank * ne;
  InvT* dst_b = d_Bmat_base + wk * rank * ne;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < rank * ne; idx += 256) {
    const std::size_t r = idx / ne;
    const std::size_t j = idx % ne;
    double acc = 0.0;
    const double* vr = v_k + r * ne;
    for (std::size_t t = 0; t < ne; ++t)
      acc = fma(vr[t], src_inv[t * ne + j], acc);
    dst_b[idx] = inv_from_f64<InvT>(acc);
  }
}

static __global__ void se_cast_f64_to_df64_kernel(std::size_t n, const double* src, SeDf64* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = df_from_f64(src[idx]);
}

static __global__ void se_build_slot_move_meta_kernel(std::size_t Q_c,
                                                      std::size_t q0,
                                                      const int* d_group_elec,
                                                      const int* d_move_group,
                                                      int* d_slot_move_e) {
  const std::size_t ql = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ql >= Q_c)
    return;
  d_slot_move_e[ql] = d_group_elec[d_move_group[q0 + ql]];
}

template <typename T>
struct SeStageBSlot {
  bool valid = false;
  std::size_t B = 0;
  std::size_t Q_saved = 0;
  std::size_t ne = 0;
  std::size_t n_dense = 0;
  std::uint64_t h0 = 0;
  std::uint64_t h1 = 0;

  DeviceBuffer<int> d_wq_start;
  DeviceBuffer<int> d_wq_end;
  DeviceBuffer<int> d_move_e;
  DeviceBuffer<T> d_move_pos;
  DeviceBuffer<T> d_l0_qkv_q;
  std::vector<DeviceBuffer<T>> d_dn_qkvga_q;
  DeviceBuffer<T> d_u_ctx_q;
  DeviceBuffer<T> d_da1e_q;
  DeviceBuffer<T> d_env_lr_e_q;
  DeviceBuffer<T> d_b_e_q;
  DeviceBuffer<T> d_olr_spin;

  void release() {
    valid = false;
    B = Q_saved = ne = n_dense = 0;
    h0 = h1 = 0;
    d_wq_start = DeviceBuffer<int>{};
    d_wq_end = DeviceBuffer<int>{};
    d_move_e = DeviceBuffer<int>{};
    d_move_pos = DeviceBuffer<T>{};
    d_l0_qkv_q = DeviceBuffer<T>{};
    d_dn_qkvga_q.clear();
    d_u_ctx_q = DeviceBuffer<T>{};
    d_da1e_q = DeviceBuffer<T>{};
    d_env_lr_e_q = DeviceBuffer<T>{};
    d_b_e_q = DeviceBuffer<T>{};
    d_olr_spin = DeviceBuffer<T>{};
  }
};

template <typename T>
struct SeBaseCache {
  bool valid = false;
  std::uint64_t lru_tick = 0;
  std::size_t alloc_bytes = 0;
  int device_id = -1;
  const T* d_params_ptr = nullptr;
  const T* d_atoms_ptr = nullptr;
  const T* d_spins_ptr = nullptr;
  std::uint64_t cfg_fp = 0;
  std::uint64_t h0 = 0;
  std::uint64_t h1 = 0;
  double s_scale = 0.0;
  std::size_t active_state_idx = 0;
  std::size_t B = 0;
  std::size_t ne = 0;
  std::size_t na = 0;
  std::size_t K = 0;
  std::size_t rank = 0;
  std::size_t d_g = 0;
  std::size_t d_a = 0;
  std::size_t H = 0;
  std::size_t qk_dim = 0;
  std::size_t v_dim = 0;
  std::size_t n_dense = 0;
  std::size_t num_layers = 0;
  bool use_layer_norm = false;
  bool nj_enabled = false;
  bool add_simple_ee = false;
  bool use_lemma = false;
  bool use_df64_inv = false;

  DeviceBuffer<T> d_R_base;
  DeviceBuffer<T> d_l0_qkv_base;
  DeviceBuffer<T> d_l0_logits_base;
  DeviceBuffer<T> d_l0_m_base;
  DeviceBuffer<T> d_l0_S_base;
  DeviceBuffer<T> d_l0_O_base;
  DeviceBuffer<T> d_b_u_all_base;
  std::vector<DeviceBuffer<T>> d_dn_qkvga_base;
  DeviceBuffer<T> d_u_ctx_base;
  DeviceBuffer<T> d_a1e_base;
  DeviceBuffer<T> d_env_lr_base;
  DeviceBuffer<T> d_P_base;
  DeviceBuffer<double> d_Minv_f64;
  DeviceBuffer<double> d_Bmat_f64;
  DeviceBuffer<SeDf64> d_Minv_df64;
  DeviceBuffer<SeDf64> d_Bmat_df64;
  DeviceBuffer<double> d_signs_base;
  DeviceBuffer<double> d_logdets_base;
  DeviceBuffer<std::uint8_t> d_det_bad;
  DeviceBuffer<int> d_walker_age;
  DeviceBuffer<double> d_j_tot_base;
  DeviceBuffer<double> d_j_e_base;

  SeStageBSlot<T> slots[2];
  int next_slot = 0;

  void invalidate_slots() {
    slots[0].valid = false;
    slots[1].valid = false;
    next_slot = 0;
  }

  void release_unused_buffers(bool need_lemma,
                              bool df64_inv,
                              bool need_l0_o,
                              bool need_h,
                              bool need_nj,
                              bool need_jas) {
    if (!need_lemma || df64_inv) {
      d_Minv_f64 = DeviceBuffer<double>{};
      d_Bmat_f64 = DeviceBuffer<double>{};
    }
    if (!need_lemma || !df64_inv) {
      d_Minv_df64 = DeviceBuffer<SeDf64>{};
      d_Bmat_df64 = DeviceBuffer<SeDf64>{};
    }
    if (!need_lemma) {
      d_P_base = DeviceBuffer<T>{};
      d_signs_base = DeviceBuffer<double>{};
      d_logdets_base = DeviceBuffer<double>{};
      d_det_bad = DeviceBuffer<std::uint8_t>{};
    }
    if (!need_l0_o) {
      d_l0_m_base = DeviceBuffer<T>{};
      d_l0_S_base = DeviceBuffer<T>{};
      d_l0_O_base = DeviceBuffer<T>{};
    }
    if (!need_h)
      d_b_u_all_base = DeviceBuffer<T>{};
    if (!need_nj)
      d_u_ctx_base = DeviceBuffer<T>{};
    if (!need_jas) {
      d_j_tot_base = DeviceBuffer<double>{};
      d_j_e_base = DeviceBuffer<double>{};
    }
  }

  void release() {
    valid = false;
    alloc_bytes = 0;
    device_id = -1;
    d_params_ptr = nullptr;
    d_atoms_ptr = nullptr;
    d_spins_ptr = nullptr;
    cfg_fp = h0 = h1 = 0;
    d_R_base = DeviceBuffer<T>{};
    d_l0_qkv_base = DeviceBuffer<T>{};
    d_l0_logits_base = DeviceBuffer<T>{};
    d_l0_m_base = DeviceBuffer<T>{};
    d_l0_S_base = DeviceBuffer<T>{};
    d_l0_O_base = DeviceBuffer<T>{};
    d_b_u_all_base = DeviceBuffer<T>{};
    d_dn_qkvga_base.clear();
    d_u_ctx_base = DeviceBuffer<T>{};
    d_a1e_base = DeviceBuffer<T>{};
    d_env_lr_base = DeviceBuffer<T>{};
    d_P_base = DeviceBuffer<T>{};
    d_Minv_f64 = DeviceBuffer<double>{};
    d_Bmat_f64 = DeviceBuffer<double>{};
    d_Minv_df64 = DeviceBuffer<SeDf64>{};
    d_Bmat_df64 = DeviceBuffer<SeDf64>{};
    d_signs_base = DeviceBuffer<double>{};
    d_logdets_base = DeviceBuffer<double>{};
    d_det_bad = DeviceBuffer<std::uint8_t>{};
    d_walker_age = DeviceBuffer<int>{};
    d_j_tot_base = DeviceBuffer<double>{};
    d_j_e_base = DeviceBuffer<double>{};
    slots[0].release();
    slots[1].release();
    next_slot = 0;
  }
};

template <typename T>
struct SeCachePool {
  static constexpr std::size_t kMaxEntries = 4;
  std::array<SeBaseCache<T>, kMaxEntries> entries;
  std::uint64_t clock = 0;

  SeBaseCache<T>& acquire(int dev_id,
                          const T* d_params,
                          std::size_t s_idx,
                          std::uint64_t cfg_fp,
                          std::size_t need_bytes,
                          std::size_t total_cap) {
    // 1. Exact match on `(device_id, d_params, active_state_idx, cfg_fp)` -> zero thrashing across
    //    multi-wavefunction (`wf_` vs `base_wf_`), excited states, and multi-GPU!
    std::size_t chosen = kMaxEntries;
    for (std::size_t i = 0; i < kMaxEntries; ++i) {
      if (entries[i].valid && entries[i].device_id == dev_id && entries[i].d_params_ptr == d_params &&
          entries[i].active_state_idx == s_idx && entries[i].cfg_fp == cfg_fp) {
        chosen = i;
        break;
      }
    }
    // 2. Otherwise reuse an invalid entry or evict the LRU entry (releasing all its VRAM first!)
    if (chosen == kMaxEntries) {
      std::size_t lru_idx = 0;
      std::uint64_t lru_min = std::numeric_limits<std::uint64_t>::max();
      for (std::size_t i = 0; i < kMaxEntries; ++i) {
        if (!entries[i].valid) {
          chosen = i;
          break;
        }
        if (entries[i].lru_tick < lru_min) {
          lru_min = entries[i].lru_tick;
          lru_idx = i;
        }
      }
      if (chosen == kMaxEntries)
        chosen = lru_idx;
      entries[chosen].release();
    }
    entries[chosen].lru_tick = ++clock;

    // 3. Enforce strict global VRAM budget across all cached entries by evicting oldest other entries!
    while (true) {
      std::size_t other_bytes = 0;
      std::size_t victim = kMaxEntries;
      std::uint64_t vmin = std::numeric_limits<std::uint64_t>::max();
      for (std::size_t i = 0; i < kMaxEntries; ++i) {
        if (i == chosen || entries[i].alloc_bytes == 0)
          continue;
        other_bytes += entries[i].alloc_bytes;
        if (entries[i].lru_tick < vmin) {
          vmin = entries[i].lru_tick;
          victim = i;
        }
      }
      if (other_bytes + need_bytes <= total_cap || victim == kMaxEntries)
        break;
      entries[victim].release();
    }
    return entries[chosen];
  }

  void evict_params(const void* d_params_ptr) {
    for (auto& e : entries) {
      if (static_cast<const void*>(e.d_params_ptr) == d_params_ptr)
        e.release();
    }
  }

  void clear_all() {
    for (auto& e : entries)
      e.release();
  }
};

template <typename T>
inline std::pair<std::mutex&, SeCachePool<T>&> get_se_cache_pool() {
  static std::mutex s_mu;
  // Immortal singleton pool: avoids `cudaFree` during static teardown after CUDA driver unload;
  // entries are explicitly bounded/evicted on key mismatch, VRAM pressure, or `evict_se_cache_for_params`.
  static SeCachePool<T>* s_pool = new SeCachePool<T>();
  return {s_mu, *s_pool};
}

inline std::uint64_t se_compute_config_fingerprint(const SystemSpec& sys,
                                                   const net::NodusFormerConfig& cfg,
                                                   const net::NodusFormerWavefunction::Layout& lay,
                                                   std::size_t active_state_idx,
                                                   double s_scale,
                                                   std::size_t param_span) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  auto mix_u64 = [&](std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  auto mix_f64 = [&](double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    mix_u64(bits);
  };
  mix_u64(static_cast<std::uint64_t>(sys.ndim));
  mix_u64(static_cast<std::uint64_t>(sys.pbc.enabled ? 1 : 0));
  mix_u64(static_cast<std::uint64_t>(sys.nspins.size()));
  for (int ns : sys.nspins)
    mix_u64(static_cast<std::uint64_t>(ns));
  mix_u64(static_cast<std::uint64_t>(sys.atoms.size()));
  for (const auto& at : sys.atoms)
    mix_f64(at.charge);

  mix_u64(static_cast<std::uint64_t>(cfg.determinants));
  mix_u64(static_cast<std::uint64_t>(cfg.states));
  mix_u64(static_cast<std::uint64_t>(cfg.bias_orbitals ? 1 : 0));
  mix_u64(lay.has_det_weights);
  mix_u64(lay.has_en_jastrow);
  mix_f64(cfg.envelope_sigma_min);
  mix_u64(cfg.normalize_envelope_pi ? 1 : 0);
  mix_u64(cfg.normalize_lowrank_heads ? 1 : 0);
  mix_u64(lay.attn_l0.has_out_proj);
  for (const auto& da : lay.dense_attn) {
    mix_u64(da.is_dense_v);
    mix_u64(da.has_out_proj);
  }
  mix_u64(static_cast<std::uint64_t>(cfg.feature_layer.kind));
  mix_u64(static_cast<std::uint64_t>(cfg.feature_layer.rescale_inputs ? 1 : 0));
  mix_u64(static_cast<std::uint64_t>(cfg.feature_layer.include_r_ae ? 1 : 0));
  mix_u64(static_cast<std::uint64_t>(cfg.feature_layer.zora_features ? 1 : 0));
  mix_u64(static_cast<std::uint64_t>(cfg.envelope.kind));
  mix_u64(static_cast<std::uint64_t>(cfg.envelope.bottleneck_nenv));
  mix_u64(static_cast<std::uint64_t>(cfg.envelope.pbc_min_kpoints));
  mix_u64(static_cast<std::uint64_t>(cfg.jastrow));
  mix_u64(static_cast<std::uint64_t>(cfg.num_layers));
  mix_u64(static_cast<std::uint64_t>(cfg.embed_dim));
  mix_u64(static_cast<std::uint64_t>(cfg.num_heads));
  mix_u64(static_cast<std::uint64_t>(cfg.heads_dim));
  mix_u64(static_cast<std::uint64_t>(cfg.qk_dim));
  mix_u64(static_cast<std::uint64_t>(cfg.mlp_hidden_dims.size()));
  for (std::size_t d : cfg.mlp_hidden_dims)
    mix_u64(static_cast<std::uint64_t>(d));
  mix_u64(static_cast<std::uint64_t>(lay.dense_steps.size()));
  for (std::size_t ds : lay.dense_steps)
    mix_u64(static_cast<std::uint64_t>(ds));
  mix_u64(static_cast<std::uint64_t>(cfg.use_layer_norm ? 1 : 0));
  mix_u64(static_cast<std::uint64_t>(cfg.lowrank_rank));
  mix_u64(static_cast<std::uint64_t>(cfg.use_neural_pair_jastrow ? 1 : 0));
  mix_u64(static_cast<std::uint64_t>(cfg.pair_jastrow_ctx_dim));
  mix_u64(static_cast<std::uint64_t>(cfg.pair_jastrow_hidden_dim));
  mix_f64(cfg.pair_jastrow_scale);
  mix_f64(cfg.pair_jastrow_r0);
  mix_f64(cfg.pair_jastrow_cutoff);
  mix_u64(static_cast<std::uint64_t>(cfg.state_scale.size()));
  for (double sc : cfg.state_scale)
    mix_f64(sc);

  mix_u64(static_cast<std::uint64_t>(lay.k_tot));
  mix_u64(static_cast<std::uint64_t>(lay.num_states));
  mix_u64(static_cast<std::uint64_t>(lay.many_body_dim));
  mix_u64(static_cast<std::uint64_t>(lay.feat_spec.d1_in));
  mix_u64(static_cast<std::uint64_t>(lay.env_1e_spec.cfg.kind));
  mix_u64(static_cast<std::uint64_t>(lay.env_lr_spec.cfg.kind));
  mix_u64(static_cast<std::uint64_t>(lay.jas_spec.kind));
  mix_u64(static_cast<std::uint64_t>(lay.nj.enabled ? 1 : 0));
  for (std::size_t ch = 0; ch < lay.active_spin_counts.size(); ++ch) {
    mix_u64(static_cast<std::uint64_t>(lay.active_spin_counts[ch]));
    mix_u64(static_cast<std::uint64_t>(lay.active_spin_offsets[ch]));
    mix_u64(static_cast<std::uint64_t>(lay.orbital_1e[ch].has_bias ? 1 : 0));
    mix_u64(static_cast<std::uint64_t>(lay.orbital_lr[ch].has_bias ? 1 : 0));
  }
  mix_u64(static_cast<std::uint64_t>(active_state_idx));
  mix_f64(s_scale);
  mix_u64(static_cast<std::uint64_t>(param_span));
  return h;
}

inline std::size_t se_compute_param_span(const SystemSpec& sys,
                                         const net::NodusFormerConfig& cfg,
                                         const net::NodusFormerWavefunction::Layout& lay) noexcept {
  std::size_t span = 0;
  auto upd_lin = [&](const net::NodusFormerWavefunction::LinearRef& lr) {
    span = std::max(span, lr.off_w + lr.in_dim * lr.out_dim);
    if (lr.has_bias)
      span = std::max(span, lr.off_b + lr.out_dim);
  };
  auto upd_sc = [&](const net::NodusFormerWavefunction::ScaleRef& sr) { span = std::max(span, sr.off + sr.dim); };
  upd_lin(lay.embed);
  for (const auto& layer : lay.mlp) {
    for (const auto& lr : layer)
      upd_lin(lr);
  }
  upd_lin(lay.attn_l0.q_w);
  upd_lin(lay.attn_l0.k_w);
  upd_lin(lay.attn_l0.v_w);
  if (lay.attn_l0.has_out_proj)
    upd_lin(lay.attn_l0.o_w);
  if (lay.has_det_weights)
    span = std::max(span, lay.off_det_log_weights + lay.k_tot);
  if (lay.has_en_jastrow)
    span = std::max(span, lay.off_en_jastrow + 2 * sys.num_atoms());
  upd_lin(lay.attn_l0.pair_w);
  for (const auto& da : lay.dense_attn) {
    upd_lin(da.q_w);
    upd_lin(da.is_dense_v ? da.v_w_a : da.q_w_a);
    if (da.has_out_proj)
      upd_lin(da.o_w);
    upd_lin(da.k_w);
    upd_lin(da.v_w);
    upd_lin(da.pair_w);
  }
  for (const auto& dm : lay.dense_mlp) {
    upd_lin(dm.w_aa);
    upd_lin(dm.w_ga);
    span = std::max(span, dm.off_b_a + lay.many_body_dim);
  }
  for (const auto& s : lay.dense_norm_a)
    upd_sc(s);
  for (const auto& s : lay.g0_scale)
    upd_sc(s);
  if (cfg.use_layer_norm)
    upd_sc(lay.norm_a0);
  for (const auto& s : lay.norm_g)
    upd_sc(s);
  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.num_atoms();
  span = std::max(span, lay.off_lowrank_v + lay.k_tot * cfg.lowrank_rank * ne);
  if (lay.nj.enabled) {
    upd_lin(lay.nj.w1);
    upd_lin(lay.nj.w2);
    upd_lin(lay.nj.w_u);
    span = std::max(span, lay.nj.off_b1 + cfg.pair_jastrow_hidden_dim);
  }
  for (const auto& lr : lay.orbital_1e)
    upd_lin(lr);
  for (const auto& lr : lay.orbital_lr)
    upd_lin(lr);
  if (na > 0 && lay.env_1e_spec.cfg.kind != net::EnvelopeKind::kNull) {
    for (const auto& ch : lay.env_1e_spec.channels) {
      span = std::max(span, ch.off_pi + na * lay.k_tot * ne);
      span = std::max(span, ch.off_sigma + na * lay.k_tot * ne);
    }
  }
  if (na > 0 && lay.env_lr_spec.cfg.kind != net::EnvelopeKind::kNull) {
    for (const auto& ch : lay.env_lr_spec.channels) {
      span = std::max(span, ch.off_pi + na * lay.k_tot * cfg.lowrank_rank);
      span = std::max(span, ch.off_sigma + na * lay.k_tot * cfg.lowrank_rank);
    }
  }
  const auto jp = detail::GpuJastrowParams::from_spec(lay.jas_spec);
  if (lay.jas_spec.kind == net::JastrowKind::kSimpleEE) {
    span = std::max(span, jp.off_ee_par + 1);
    span = std::max(span, jp.off_ee_anti + 1);
  }
  return span;
}

}  // namespace detail_se

// =============================================================================
// Public Entry Points for `GpuNodusFormer<T>`
// =============================================================================

template <typename T>
inline void evict_se_cache_for_params(const T* d_params) {
  auto pool_pair = detail_se::get_se_cache_pool<T>();
  std::lock_guard<std::mutex> lk(pool_pair.first);
  pool_pair.second.evict_params(static_cast<const void*>(d_params));
}

template <typename T>
inline void clear_se_cache() {
  auto pool_pair = detail_se::get_se_cache_pool<T>();
  std::lock_guard<std::mutex> lk(pool_pair.first);
  pool_pair.second.clear_all();
}

inline bool supports_single_electron_batch(const SystemSpec& sys,
                                           const net::NodusFormerConfig& cfg,
                                           const net::NodusFormerWavefunction::Layout& lay) noexcept {
  if (sys.ndim != 3)
    return false;
  if (cfg.lowrank_rank == 0)
    return false;
  if (sys.pbc.enabled)
    return false;
  if (lay.feat_spec.cfg.kind != net::FeatureLayerKind::kStandard)
    return false;
  const bool env1_ok = (lay.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                        lay.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool envr_ok = (lay.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                        lay.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  if (!env1_ok || !envr_ok)
    return false;
  const bool jas_ok = (lay.jas_spec.kind == net::JastrowKind::kNone) ||
                      (lay.jas_spec.kind == net::JastrowKind::kSimpleEE && !lay.jas_spec.pbc_enabled);
  if (!jas_ok)
    return false;
  const std::size_t n_ch = lay.active_spin_counts.size();
  if (n_ch < 1 || n_ch > 2 || lay.active_spin_offsets[0] != 0)
    return false;
  if (cfg.num_layers == 0)
    return false;
  if (cfg.use_core_rbf() || cfg.use_l0_residual || cfg.use_mb_jastrow)
    return false;
  return true;
}

template <typename T>
inline bool prefer_full_forward(const CudaDeviceProps& device,
                                const net::NodusFormerConfig& cfg,
                                std::size_t batch,
                                std::size_t moves) {
  const bool multiref =
      cfg.attn_mode != "dense_q" || cfg.use_attn_out_proj || cfg.use_det_weights || cfg.envelope_sigma_min > 0.0;
  // L4 hybrid FP32 MTM amortizes the cache at B=128 for both the four
  // forward and the three reverse trials. Keep the conservative default elsewhere.
  const bool l4_mtm =
      std::is_same_v<T, float> && cfg.attn_mode == "hybrid" && moves >= 3 * batch && device.name == "NVIDIA L4";
  return multiref && batch < (l4_mtm ? 128u : 1024u);
}

template <typename T>
void eval_single_electron_batch_impl(
    CudaContext& ctx,
    const SystemSpec& sys,
    const net::NodusFormerConfig& cfg,
    const net::NodusFormerWavefunction::Layout& lay,
    const T* d_params,
    const T* d_atoms,
    const T* d_spins,
    const T* e1_sig0,
    const T* e1_sig1,
    const T* lr_sig0,
    const T* lr_sig1,
    const T* e1_pi0,
    const T* e1_pi1,
    const T* lr_pi0,
    const T* lr_pi1,
    const T* olr_w0,
    const T* olr_w1,
    long long olr_stride,
    const T* lv_eff,
    typename GpuNodusFormer<T>::CheckpointStats& stats,
    std::size_t active_state_idx,
    std::size_t workspace_budget,
    const std::function<void(CudaContext&, std::size_t, const T*, T*, T*)>& eval_log_psi_fallback_fn,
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
    T* d_log_abs_out) {
  using namespace detail_se;
  if (B == 0 || num_groups == 0 || total_moves == 0)
    return;
  ctx.bind_device();

  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d_in = lay.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t H = cfg.num_heads;
  const std::size_t qk_dim = cfg.qk_dim;
  const std::size_t v_dim = cfg.heads_dim;
  const std::size_t d_qk = H * qk_dim;
  const std::size_t n_dense = lay.dense_steps.size();
  const bool any_dense_v =
      std::any_of(lay.dense_attn.begin(), lay.dense_attn.end(), [](const auto& da) { return da.is_dense_v; });
  const std::size_t proj_width = any_dense_v ? std::max(d_a, d_qk) : d_qk;
  const std::size_t K = cfg.determinants;
  const std::size_t k_tot = lay.k_tot;
  const std::size_t s_idx = (active_state_idx < lay.num_states) ? active_state_idx : 0;
  const std::size_t k_base = s_idx * K;
  const double s_scale = (s_idx < cfg.state_scale.size()) ? cfg.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg.lowrank_rank;
  const bool use_lemma = (ne > rank + 1) && !(std::is_same_v<T, float> && !cfg.use_layer_norm && ne <= 24);
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(qk_dim)));
  const T* P = d_params;

  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t smem_l0_base_req = align_up_se(4 * d_a * sizeof(T)) + align_up_se(4 * ne * sizeof(T)) +
                                       align_up_se(4 * d_qk * sizeof(T)) + align_up_se(4 * H * sizeof(T)) * 3 +
                                       align_up_se(d_a * sizeof(T));
  const std::size_t smem_dense_no_b_req = align_up_se(ne * qk_dim * sizeof(T)) + align_up_se(ne * qk_dim * sizeof(T)) +
                                          align_up_se(ne * v_dim * sizeof(T)) + align_up_se(4 * ne * sizeof(T));
  const std::size_t dim_req = rank + 1;
  const std::size_t smem_no_minv_req =
      align_up_se(ne * rank * sizeof(T), 16) + align_up_se(8 * ne * sizeof(T), 16) * 2 +
      align_up_se(8 * dim_req * dim_req * sizeof(double), 16) + align_up_se(8 * dim_req * sizeof(double), 16);
  const std::size_t smem_small_req = align_up_se(ne * ne * sizeof(double)) + align_up_se(rank * ne * sizeof(double)) +
                                     align_up_se(ne * rank * sizeof(T)) + align_up_se(4 * ne * ne * sizeof(double)) +
                                     align_up_se(4 * ne * sizeof(double));
  const bool smem_fits =
      (smem_l0_base_req + 256 <= max_smem) && (n_dense == 0 || smem_dense_no_b_req + 256 <= max_smem) &&
      (use_lemma ? (smem_no_minv_req + 256 <= max_smem) : (ne <= 4 || smem_small_req + 256 <= max_smem));
  // Without normalization the small-Slater FP32 path
  // can amplify row-update rounding near a node. Use the dense reference.
  const bool unstable_small = std::is_same_v<T, float> && !use_lemma && !cfg.use_layer_norm;
  // Keep the sampler, proposal stream and trial order identical for dense parity runs.
  const char* dense = std::getenv("FERMINET_SE_FULL_FORWARD");
  // Dense-V at high rank amplifies FP32 row-update errors near nodes.
  const bool unstable_v = std::is_same_v<T, float> && cfg.attn_mode == "dense_v" && 2 * rank >= ne;
  const bool prefer_full = (dense && *dense) ? *dense == '1' : prefer_full_forward<T>(ctx.props(), cfg, B, total_moves);
  // Incremental feature kernels use a four-column stride per atom (ZORA needs eight) and no J_eN.
  if (lay.has_en_jastrow || lay.feat_spec.cfg.zora_features || !smem_fits || unstable_small || unstable_v ||
      prefer_full) {
    stats.se_fallback_moves += total_moves;
    DeviceArena& fb_arena = ctx.arena();
    constexpr std::size_t kFbChunk = 4096;
    for (std::size_t off = 0; off < total_moves; off += kFbChunk) {
      const std::size_t cnt = std::min(kFbChunk, total_moves - off);
      DeviceArenaScope fb_scope(fb_arena);
      T* d_R_fb = fb_arena.alloc<T>(cnt * D);
      T* d_s_fb = (d_sign_out != nullptr) ? (d_sign_out + off) : fb_arena.alloc<T>(cnt);
      T* d_la_fb = (d_log_abs_out != nullptr) ? (d_log_abs_out + off) : fb_arena.alloc<T>(cnt);
      se_scatter_fallback_moves_kernel<T><<<static_cast<unsigned int>((cnt * D + 255) / 256), 256, 0, ctx.stream()>>>(
          off, cnt, ne, d_group_walker, d_group_elec, d_move_group, d_R_base, d_move_pos_3, d_R_fb);
      FERMINET_CUDA_LAUNCH_CHECK();
      eval_log_psi_fallback_fn(ctx, cnt, d_R_fb, d_s_fb, d_la_fb);
    }
    return;
  }

  const std::size_t n_ch = lay.active_spin_counts.size();
  const std::size_t ns0 = lay.active_spin_counts[0];
  const std::size_t s1 = (n_ch == 2) ? lay.active_spin_offsets[1] : ne;
  const std::size_t ns1 = (n_ch == 2) ? lay.active_spin_counts[1] : 0;
  const bool null_1e = (lay.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
  const bool null_lr = (lay.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
  if (null_1e) {
    e1_pi0 = nullptr;
    e1_pi1 = nullptr;
  } else if (n_ch < 2) {
    e1_pi1 = nullptr;
  }
  if (null_lr) {
    lr_pi0 = nullptr;
    lr_pi1 = nullptr;
  } else if (n_ch < 2) {
    lr_pi1 = nullptr;
  }
  const T* orb1_b0 = lay.orbital_1e[0].has_bias ? (P + lay.orbital_1e[0].off_b) : nullptr;
  const T* orb1_b1 = (n_ch == 2 && lay.orbital_1e[1].has_bias) ? (P + lay.orbital_1e[1].off_b) : nullptr;

  const auto jp = detail::GpuJastrowParams::from_spec(lay.jas_spec);
  const bool add_simple_ee = (lay.jas_spec.kind == net::JastrowKind::kSimpleEE && n_upairs > 0);
  const bool nj_enabled = (lay.nj.enabled && n_upairs > 0);
  const bool any_jastrow = add_simple_ee || nj_enabled;
  const std::size_t d_u = nj_enabled ? cfg.pair_jastrow_ctx_dim : 0;
  const std::size_t d_h = nj_enabled ? cfg.pair_jastrow_hidden_dim : 0;
  const T nj_scale = static_cast<T>(cfg.pair_jastrow_scale);
  const net::PairDamping<T> damping(cfg.pair_jastrow_r0, cfg.pair_jastrow_cutoff);

  DeviceArena& arena = ctx.arena();
  DeviceArenaScope outer_scope(arena);

  // Pack small shared parameter tables once
  const std::size_t l0_cols = 2 * d_qk + d_a;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  const std::size_t h_tot = (n_upairs > 0) ? (H * (1 + n_dense)) : 0;

  // Dynamically size walker chunk `B_chunk_max` and move chunk `Q_chunk_max` from available VRAM!
  const std::size_t avail_vram = ctx.free_and_total_vram().first + arena.reusable_bytes();
  const std::size_t budget = (workspace_budget > 0) ? std::min(workspace_budget, avail_vram / 2) : (avail_vram / 2);
  const std::size_t cache_budget = std::max<std::size_t>(64ULL << 20, (budget * 2) / 5);
  const std::size_t move_budget = std::max<std::size_t>(64ULL << 20, (budget * 2) / 5);

  // On 1:32/1:64 FP64 GPUs (T4 sm_75, L4 sm_89, RTX), SeDf64 delivers 48-bit (~3e-15) precision
  // on 100% FP32 pipes (zero FP64 pipe stalls, zero FP32 Woodbury drift over 5+ sweeps!).
  // On native 1:2 FP64 DMMA GPUs (A100 sm_80, H100 sm_90+), native IEEE double is already fast!
  const bool has_fast_fp64 = (ctx.props().major == 8 && ctx.props().minor == 0) || (ctx.props().major >= 9);
  const bool use_df64_inv = std::is_same_v<T, float> && !has_fast_fp64;
  constexpr std::size_t inv_elem_bytes = 8;  // sizeof(SeDf64) == sizeof(double) == 8!
  const std::size_t persist_bytes_per_walker = (ne * (l0_cols + n_dense * dn_cols + d_u + d_a) + H * ne * (ne + 2) +
                                                n_upairs * h_tot + K * ne * ne + 2 * K * ne * rank) *
                                                   sizeof(T) +
                                               (use_lemma ? (K * (ne * ne + rank * ne) * inv_elem_bytes) : 0) +
                                               (ne + 2 * K + 2) * sizeof(double) + 4096;
  const std::size_t bytes_per_base_walker =
      persist_bytes_per_walker + (ne * d_g * 2) * sizeof(T) + (use_lemma ? (K * ne * ne * sizeof(double)) : 0);
  const std::size_t B_chunk_max = std::max<std::size_t>(
      1, std::min<std::size_t>(
             B, std::min<std::size_t>(1024, cache_budget / std::max<std::size_t>(1, bytes_per_base_walker))));

  const std::size_t bytes_per_move = (d_g * 3 + l0_cols + n_dense * dn_cols + d_u + na +
                                      ne * (h_tot + 2 * d_a + proj_width + K * rank) + K * (ne + rank)) *
                                         sizeof(T) +
                                     (2 * K + 2) * sizeof(double) + 1024;
  const std::size_t Q_chunk_max =
      std::max<std::size_t>(64, std::min<std::size_t>(32768, move_budget / std::max<std::size_t>(1, bytes_per_move)));

  const std::size_t smem_direct_slater =
      640 + align_up_se(ne * ne * sizeof(T)) + align_up_se(ne * rank * sizeof(T)) * 2;
  const bool can_direct_smem = use_lemma && (smem_direct_slater + 256 <= max_smem);

  // Persistent diff-validated Stage A base cache pool (4-entry LRU, strict global VRAM cap,
  // zero thrashing across multi-wf/excited-states/multi-GPU, complete config fingerprint!).
  const std::size_t persist_cap = std::min<std::size_t>(1536ULL << 20, avail_vram / 2);
  const std::size_t need_persist_bytes = B * persist_bytes_per_walker;
  const bool use_persistent_cache =
      (B <= 1024) && (need_persist_bytes <= persist_cap) && (B * bytes_per_base_walker <= (avail_vram * 3) / 5);
  const std::size_t param_span = use_persistent_cache ? se_compute_param_span(sys, cfg, lay) : 0;
  const std::uint64_t cur_cfg_fp =
      use_persistent_cache ? se_compute_config_fingerprint(sys, cfg, lay, s_idx, s_scale, param_span) : 0;
  static const bool prof_se = (std::getenv("FERMINET_PROF_SE") != nullptr);
  auto prof_mark = [&](CudaEventHandle& ev) {
    if (!prof_se)
      return;
    ev.ensure_created(0);
    ev.record(ctx.stream());
  };
  auto prof_ms = [](const CudaEventHandle& a, const CudaEventHandle& b) -> float {
    if (!a || !b)
      return 0.0f;
    return b.elapsed_ms(a);
  };
  CudaEventHandle ev_t0;
  std::size_t prof_n_ref = 0;
  const char* prof_hit = "cold";
  prof_mark(ev_t0);
  auto pool_pair = get_se_cache_pool<T>();
  std::unique_lock<std::mutex> cache_lk(pool_pair.first, std::defer_lock);
  SeBaseCache<T>* pcache_ptr = nullptr;
  if (use_persistent_cache) {
    cache_lk.lock();
    pcache_ptr =
        &pool_pair.second.acquire(ctx.device_id(), d_params, s_idx, cur_cfg_fp, need_persist_bytes, persist_cap);
  }

  const bool cache_key_ok = use_persistent_cache && pcache_ptr != nullptr && pcache_ptr->valid &&
                            (pcache_ptr->device_id == ctx.device_id()) && (pcache_ptr->d_params_ptr == d_params) &&
                            (pcache_ptr->d_atoms_ptr == d_atoms) && (pcache_ptr->d_spins_ptr == d_spins) &&
                            (pcache_ptr->cfg_fp == cur_cfg_fp) && (pcache_ptr->active_state_idx == s_idx) &&
                            (pcache_ptr->s_scale == s_scale) && (pcache_ptr->B == B) && (pcache_ptr->ne == ne) &&
                            (pcache_ptr->na == na) && (pcache_ptr->K == K) && (pcache_ptr->rank == rank) &&
                            (pcache_ptr->d_g == d_g) && (pcache_ptr->d_a == d_a) && (pcache_ptr->H == H) &&
                            (pcache_ptr->qk_dim == qk_dim) && (pcache_ptr->v_dim == v_dim) &&
                            (pcache_ptr->n_dense == n_dense) && (pcache_ptr->num_layers == cfg.num_layers) &&
                            (pcache_ptr->use_layer_norm == cfg.use_layer_norm) &&
                            (pcache_ptr->nj_enabled == nj_enabled) && (pcache_ptr->add_simple_ee == add_simple_ee) &&
                            (pcache_ptr->use_lemma == use_lemma) && (pcache_ptr->use_df64_inv == use_df64_inv);

  std::uint64_t* d_hash2 = use_persistent_cache ? arena.alloc_zero<std::uint64_t>(2, ctx.stream()) : nullptr;
  unsigned int* d_diff_stats4 = cache_key_ok ? arena.alloc_zero<unsigned int>(4, ctx.stream()) : nullptr;
  int* d_upd0_w = cache_key_ok ? arena.alloc<int>(B) : nullptr;
  int* d_upd0_e = cache_key_ok ? arena.alloc<int>(B) : nullptr;
  int* d_upd0_ql = cache_key_ok ? arena.alloc<int>(B) : nullptr;
  int* d_upd1_w = cache_key_ok ? arena.alloc<int>(B) : nullptr;
  int* d_upd1_e = cache_key_ok ? arena.alloc<int>(B) : nullptr;
  int* d_upd1_ql = cache_key_ok ? arena.alloc<int>(B) : nullptr;

  if (use_persistent_cache) {
    const unsigned int h_blks =
        static_cast<unsigned int>(std::max<std::size_t>(1, std::min<std::size_t>(64, (param_span + 255) / 256)));
    se_hash_params_kernel<T>
        <<<h_blks, 256, 0, ctx.stream()>>>(d_params, param_span, d_atoms, na * 3, d_spins, ne, d_hash2);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (cache_key_ok) {
      SeBaseCache<T>& pcache = *pcache_ptr;
      const bool s0_ok = pcache.slots[0].valid && (pcache.slots[0].B == B) && (pcache.slots[0].ne == ne) &&
                         (pcache.slots[0].n_dense == n_dense);
      const bool s1_ok = pcache.slots[1].valid && (pcache.slots[1].B == B) && (pcache.slots[1].ne == ne) &&
                         (pcache.slots[1].n_dense == n_dense);
      const unsigned int diff_blks = static_cast<unsigned int>((B + 3) / 4);
      se_diff_and_match_walkers_kernel<T><<<diff_blks, 128, 0, ctx.stream()>>>(
          B, ne, d_R_base, pcache.d_R_base.data(), s0_ok, s0_ok ? pcache.slots[0].d_wq_start.data() : nullptr,
          s0_ok ? pcache.slots[0].d_wq_end.data() : nullptr, s0_ok ? pcache.slots[0].d_move_e.data() : nullptr,
          s0_ok ? pcache.slots[0].d_move_pos.data() : nullptr, s1_ok,
          s1_ok ? pcache.slots[1].d_wq_start.data() : nullptr, s1_ok ? pcache.slots[1].d_wq_end.data() : nullptr,
          s1_ok ? pcache.slots[1].d_move_e.data() : nullptr, s1_ok ? pcache.slots[1].d_move_pos.data() : nullptr,
          d_diff_stats4, d_upd0_w, d_upd0_e, d_upd0_ql, d_upd1_w, d_upd1_e, d_upd1_ql);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // Download group metadata + cache hash/diff counters in ONE single `ctx.synchronize()`!
  std::vector<int> h_gw(num_groups), h_ge(num_groups), h_gq(num_groups + 1);
  std::uint64_t cur_h0 = 0, cur_h1 = 0;
  unsigned int h_n_moved_1 = 0, h_n_moved_multi = 0, h_n_match0 = 0, h_n_match1 = 0;
  {
    const std::size_t meta_bytes = (3 * num_groups + 1) * sizeof(int);
    const std::size_t hash_off = align_up_se(meta_bytes, 8);
    const std::size_t stats_off = hash_off + 2 * sizeof(std::uint64_t);
    std::uint8_t* stg_raw = ctx.staging_ptr<std::uint8_t>(stats_off + 4 * sizeof(unsigned int));
    int* stg = reinterpret_cast<int*>(stg_raw);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(stg, d_group_walker, num_groups * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg + num_groups, d_group_elec, num_groups * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg + 2 * num_groups, d_group_q_offsets, (num_groups + 1) * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    if (use_persistent_cache) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg_raw + hash_off, d_hash2, 2 * sizeof(std::uint64_t),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    }
    if (cache_key_ok) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg_raw + stats_off, d_diff_stats4, 4 * sizeof(unsigned int),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
    }
    ctx.synchronize();
    std::copy_n(stg, num_groups, h_gw.data());
    std::copy_n(stg + num_groups, num_groups, h_ge.data());
    std::copy_n(stg + 2 * num_groups, num_groups + 1, h_gq.data());
    if (use_persistent_cache) {
      auto* h2 = reinterpret_cast<const std::uint64_t*>(stg_raw + hash_off);
      cur_h0 = h2[0];
      cur_h1 = h2[1];
    }
    if (cache_key_ok) {
      auto* s4 = reinterpret_cast<const unsigned int*>(stg_raw + stats_off);
      h_n_moved_1 = s4[0];
      h_n_moved_multi = s4[1];
      h_n_match0 = s4[2];
      h_n_match1 = s4[3];
    }
  }

  T* w_pair_cat = nullptr;
  if (h_tot > 0) {
    w_pair_cat = arena.alloc<T>(kPairFeatDim * h_tot);
    const std::size_t n_pair_layers = 1 + n_dense;
    if (n_pair_layers <= 16) {
      SePairWeightOffsets offs{};
      offs.off[0] = lay.attn_l0.pair_w.off_w;
      for (std::size_t d = 0; d < n_dense; ++d)
        offs.off[1 + d] = lay.dense_attn[d].pair_w.off_w;
      se_pack_pair_weights_kernel<T>
          <<<static_cast<unsigned int>((kPairFeatDim * h_tot + 255) / 256), 256, 0, ctx.stream()>>>(
              P, offs, n_pair_layers, H, w_pair_cat);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(w_pair_cat, h_tot * sizeof(T), P + lay.attn_l0.pair_w.off_w, H * sizeof(T),
                                            H * sizeof(T), kPairFeatDim, cudaMemcpyDeviceToDevice, ctx.stream()));
      for (std::size_t d = 0; d < n_dense; ++d) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(w_pair_cat + (1 + d) * H, h_tot * sizeof(T),
                                              P + lay.dense_attn[d].pair_w.off_w, H * sizeof(T), H * sizeof(T),
                                              kPairFeatDim, cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    }
  }

  T* w_l0_qkv = arena.alloc<T>(d_g * l0_cols);
  se_pack_qkv_weights_kernel<T><<<static_cast<unsigned int>((d_g * l0_cols + 255) / 256), 256, 0, ctx.stream()>>>(
      d_g, d_qk, d_qk, d_a, 0, P + lay.attn_l0.q_w.off_w, inv_sqrt_qk, P + lay.attn_l0.k_w.off_w,
      P + lay.attn_l0.v_w.off_w, nullptr, w_l0_qkv);
  FERMINET_CUDA_LAUNCH_CHECK();

  std::vector<T*> w_dn_qkvga(n_dense, nullptr);
  for (std::size_t d = 0; d < n_dense; ++d) {
    w_dn_qkvga[d] = arena.alloc<T>(d_g * dn_cols);
    se_pack_qkv_weights_kernel<T><<<static_cast<unsigned int>((d_g * dn_cols + 255) / 256), 256, 0, ctx.stream()>>>(
        d_g, d_qk, d_qk, d_a, d_a, P + lay.dense_attn[d].q_w.off_w, inv_sqrt_qk, P + lay.dense_attn[d].k_w.off_w,
        P + lay.dense_attn[d].v_w.off_w, P + lay.dense_mlp[d].w_ga.off_w, w_dn_qkvga[d]);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const T* v_active = lv_eff + k_base * rank * ne;
  double* v_active_f64 = nullptr;
  if (use_lemma) {
    const std::size_t nv = K * rank * ne;
    v_active_f64 = arena.alloc<double>(nv);
    se_cast_to_f64_kernel<T>
        <<<static_cast<unsigned int>((nv + 255) / 256), 256, 0, ctx.stream()>>>(nv, v_active, v_active_f64);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // Iterate over active walker chunks `[w0, w1)` aligned to group boundaries
  std::size_t g_cursor = 0;
  while (g_cursor < num_groups) {
    std::size_t w0 = 0;
    std::size_t g_w_end = num_groups;
    std::size_t w1 = B;
    if (!use_persistent_cache) {
      w0 = static_cast<std::size_t>(h_gw[g_cursor]);
      const std::size_t w1_cap = std::min(B, w0 + B_chunk_max);
      g_w_end = g_cursor;
      while (g_w_end < num_groups && static_cast<std::size_t>(h_gw[g_w_end]) < w1_cap) {
        ++g_w_end;
      }
      w1 = static_cast<std::size_t>(h_gw[g_w_end - 1]) + 1;
    }
    const std::size_t B_c = w1 - w0;
    const T* d_R_c = d_R_base + w0 * D;

    DeviceArenaScope walker_scope(arena);
    CudaEventHandle ev_diff, ev_sta, ev_wb, ev_ref;
    CudaEventHandle ev_b0, ev_b1, ev_b2, ev_b3, ev_b4, ev_b5o, ev_b5s, ev_b6;

    // =========================================================================
    // STAGE A: Persistent Cache Hit / Exact FP64 Woodbury Update / Full Build
    // =========================================================================
    T* d_l0_qkv_base = nullptr;
    T* d_l0_logits_base = nullptr;
    T* d_l0_m_base = nullptr;
    T* d_l0_S_base = nullptr;
    T* d_l0_O_base = nullptr;
    T* d_b_u_all_base = nullptr;
    std::vector<T*> d_dn_qkvga_base(n_dense, nullptr);
    T* d_u_ctx_base = nullptr;
    T* d_a1e_base = nullptr;
    T* d_env_lr_base = nullptr;
    T* d_P_base = nullptr;
    double* d_Minv_f64 = nullptr;
    double* d_Bmat_f64 = nullptr;
    SeDf64* d_Minv_df64 = nullptr;
    SeDf64* d_Bmat_df64 = nullptr;
    double* d_signs_base = nullptr;
    double* d_logdets_base = nullptr;
    std::uint8_t* d_det_bad = nullptr;
    std::uint8_t* d_walker_fallback = (use_lemma && !can_direct_smem) ? arena.alloc<std::uint8_t>(B_c) : nullptr;
    double* d_j_tot_base = nullptr;
    double* d_j_e_base = nullptr;

    bool need_stage_a = true;
    const double kCondLimit = 1.0e5;
    constexpr int kMaxWbAge = 40;
    const std::size_t smem_l0_upd =
        align_up_se(d_a * sizeof(T)) + align_up_se(H * ne * sizeof(T)) + align_up_se(4 * ne * sizeof(T));
    const bool use_l0_o_cache = (smem_l0_upd + 256 <= max_smem);
    prof_mark(ev_diff);

    if (use_persistent_cache) {
      SeBaseCache<T>& pcache = *pcache_ptr;
      const bool params_match = cache_key_ok && (cur_h0 == pcache.h0) && (cur_h1 == pcache.h1);
      const std::size_t dim_wb = rank + 1;
      const std::size_t ne_pad_wb = (ne & 1u) ? ne : (ne + 1);
      const std::size_t smem_wb = align_up_se(ne * sizeof(T), 16) + align_up_se(rank * ne_pad_wb * sizeof(T), 16) +
                                  align_up_se(dim_wb * ne * inv_elem_bytes, 16) * 2 +
                                  align_up_se(dim_wb * dim_wb * inv_elem_bytes, 16) +
                                  align_up_se(8 * dim_wb * inv_elem_bytes, 16) + align_up_se(dim_wb * sizeof(int), 16);
      const std::size_t smem_jas_upd = nj_enabled
                                           ? (align_up_se((kPairFeatDim + 2 * d_u) * d_h * sizeof(T)) +
                                              align_up_se(d_h * sizeof(T)) * 2 + align_up_se(4 * d_u * sizeof(T)) * 2)
                                           : 0;
      const bool can_inc_update = (n_dense <= 16) &&
                                  (!nj_enabled || (d_u <= 32 && d_h <= 64 && smem_jas_upd + 256 <= max_smem)) &&
                                  (!use_lemma || (smem_wb + 256 <= max_smem));

      if (params_match && h_n_moved_multi == 0 && h_n_moved_1 == 0) {
        // OUTCOME A: 0 electrons moved (e.g. MTM reverse x_star or repeated ECP) -> 100% cache hit!
        need_stage_a = false;
        prof_hit = "hitA";
        stats.se_reused_walkers += B_c;
      } else if (params_match && h_n_moved_multi == 0 && h_n_moved_1 > 0 && can_inc_update &&
                 (h_n_match0 == h_n_moved_1 || h_n_match1 == h_n_moved_1)) {
        // OUTCOME B: <= 1 electron moved per walker & 100% matched in StageBSlot -> exact O(ne) + Woodbury update!
        need_stage_a = false;
        prof_hit = "hitB";
        stats.se_reused_walkers += B_c - h_n_moved_1;
        stats.se_updated_walkers += h_n_moved_1;
        const int latest = pcache.next_slot ^ 1;
        const int slot_idx =
            (h_n_match0 == h_n_moved_1 && h_n_match1 == h_n_moved_1) ? latest : ((h_n_match0 == h_n_moved_1) ? 0 : 1);
        const SeStageBSlot<T>& sl = pcache.slots[slot_idx];
        const std::size_t M_upd = static_cast<std::size_t>(h_n_moved_1);
        const int* d_uw = (slot_idx == 0) ? d_upd0_w : d_upd1_w;
        const int* d_ue = (slot_idx == 0) ? d_upd0_e : d_upd1_e;
        const int* d_uql = (slot_idx == 0) ? d_upd0_ql : d_upd1_ql;

        // 1. Update Jastrow `d_j_tot_base` & ALL `d_j_e_base[w, 0..ne-1]` BEFORE overwriting R / u_ctx!
        if (any_jastrow) {
          if (smem_jas_upd > 0) {
            (void)configure_se_smem<140, T>(ctx, se_cache_update_jastrow_kernel<T>, smem_jas_upd);
          }
          const unsigned int j_blks = static_cast<unsigned int>((M_upd + 3) / 4);
          se_cache_update_jastrow_kernel<T><<<j_blks, 128, smem_jas_upd, ctx.stream()>>>(
              M_upd, ne, nj_enabled, d_u, d_h, nj_scale, damping, add_simple_ee, jp.n_alpha,
              add_simple_ee ? (P + jp.off_ee_par) : nullptr, add_simple_ee ? (P + jp.off_ee_anti) : nullptr, d_uw, d_ue,
              d_uql, pcache.d_R_base.data(), d_spins, sl.d_move_pos.data(),
              nj_enabled ? pcache.d_u_ctx_base.data() : nullptr, nj_enabled ? sl.d_u_ctx_q.data() : nullptr,
              nj_enabled ? (P + lay.nj.w1.off_w) : nullptr, nj_enabled ? (P + lay.nj.off_b1) : nullptr,
              nj_enabled ? (P + lay.nj.w2.off_w) : nullptr, pcache.d_j_tot_base.data(), pcache.d_j_e_base.data());
          FERMINET_CUDA_LAUNCH_CHECK();
        }

        // 2. Update row `e` of `R`, `l0_qkv`, `dn_qkvga`, `u_ctx`, `b_u_all`, row/col `e` of `l0_logits`,
        //    AND `(d_l0_m_base, d_l0_S_base, d_l0_O_base)` (with exact refresh every 8 moves & S>=0.5 guard)!
        SeDensePtrArray<T> dn_ptrs{};
        for (std::size_t d = 0; d < n_dense; ++d) {
          dn_ptrs.base[d] = pcache.d_dn_qkvga_base[d].data();
          dn_ptrs.q[d] = sl.d_dn_qkvga_q[d].data();
        }
        const std::size_t smem_r = use_l0_o_cache ? smem_l0_upd : 0;
        if (smem_r > 0) {
          (void)configure_se_smem<145, T>(ctx, se_cache_update_rows_and_logits_kernel<T>, smem_r);
        }
        se_cache_update_rows_and_logits_kernel<T><<<static_cast<unsigned int>(M_upd), 128, smem_r, ctx.stream()>>>(
            M_upd, ne, H, qk_dim, v_dim, l0_cols, n_dense, dn_cols, h_tot, nj_enabled, d_u, !use_lemma, K, rank, d_uw,
            d_ue, d_uql, sl.d_move_pos.data(), sl.d_l0_qkv_q.data(), dn_ptrs,
            nj_enabled ? sl.d_u_ctx_q.data() : nullptr, (h_tot > 0) ? sl.d_b_e_q.data() : nullptr, sl.d_da1e_q.data(),
            sl.d_env_lr_e_q.data(), pcache.d_R_base.data(), pcache.d_l0_qkv_base.data(), pcache.d_l0_logits_base.data(),
            (h_tot > 0) ? pcache.d_b_u_all_base.data() : nullptr, nj_enabled ? pcache.d_u_ctx_base.data() : nullptr,
            pcache.d_a1e_base.data(), pcache.d_env_lr_base.data(), use_l0_o_cache ? pcache.d_l0_m_base.data() : nullptr,
            use_l0_o_cache ? pcache.d_l0_S_base.data() : nullptr, use_l0_o_cache ? pcache.d_l0_O_base.data() : nullptr,
            pcache.d_walker_age.data());
        FERMINET_CUDA_LAUNCH_CHECK();

        // 3. Rank-(R+1) Woodbury inverse update (`(M')^{-1}` and `B' = (C^{-1} Z)_{1..R,:}`!)
        if (use_lemma) {
          DeviceArenaScope wb_scope(arena);
          unsigned int* d_ref_cnt = arena.alloc_zero<unsigned int>(1, ctx.stream());
          int* d_ref_w = arena.alloc<int>(M_upd * K);
          int* d_ref_k = arena.alloc<int>(M_upd * K);
          constexpr double kWbMaxC = 1.0e5;
          constexpr double kWbMinPiv = 1.0e-8;
          constexpr double kWbMaxInv = 1.0e6;

          const dim3 wb_grid(static_cast<unsigned int>(K), static_cast<unsigned int>(M_upd));
          if (use_df64_inv) {
            (void)configure_se_smem<142, T>(ctx, se_cache_woodbury_update_kernel<T, SeDf64>, smem_wb);
            se_cache_woodbury_update_kernel<T, SeDf64><<<wb_grid, 256, smem_wb, ctx.stream()>>>(
                M_upd, sl.Q_saved, ne, ns0, s1, ns1, K, rank, kMaxWbAge, kWbMaxC, kWbMinPiv, kWbMaxInv, d_uw, d_ue,
                d_uql, pcache.d_walker_age.data(), sl.d_da1e_q.data(), sl.d_env_lr_e_q.data(), sl.d_olr_spin.data(),
                pcache.d_a1e_base.data(), pcache.d_env_lr_base.data(), pcache.d_P_base.data(),
                pcache.d_Minv_df64.data(), pcache.d_Bmat_df64.data(), pcache.d_signs_base.data(),
                pcache.d_logdets_base.data(), pcache.d_det_bad.data(), d_ref_cnt, d_ref_w, d_ref_k);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            (void)configure_se_smem<141, T>(ctx, se_cache_woodbury_update_kernel<T, double>, smem_wb);
            se_cache_woodbury_update_kernel<T, double><<<wb_grid, 256, smem_wb, ctx.stream()>>>(
                M_upd, sl.Q_saved, ne, ns0, s1, ns1, K, rank, kMaxWbAge, kWbMaxC, kWbMinPiv, kWbMaxInv, d_uw, d_ue,
                d_uql, pcache.d_walker_age.data(), sl.d_da1e_q.data(), sl.d_env_lr_e_q.data(), sl.d_olr_spin.data(),
                pcache.d_a1e_base.data(), pcache.d_env_lr_base.data(), pcache.d_P_base.data(), pcache.d_Minv_f64.data(),
                pcache.d_Bmat_f64.data(), pcache.d_signs_base.data(), pcache.d_logdets_base.data(),
                pcache.d_det_bad.data(), d_ref_cnt, d_ref_w, d_ref_k);
            FERMINET_CUDA_LAUNCH_CHECK();
          }

          se_cache_bump_age_kernel<<<static_cast<unsigned int>((M_upd + 255) / 256), 256, 0, ctx.stream()>>>(
              M_upd, d_uw, kMaxWbAge, pcache.d_walker_age.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          prof_mark(ev_wb);

          unsigned int* stg_rc = ctx.staging_ptr<unsigned int>(1);
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(stg_rc, d_ref_cnt, sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream()));
          ctx.synchronize();
          const std::size_t n_ref = static_cast<std::size_t>(stg_rc[0]);
          prof_n_ref = n_ref;
          if (n_ref > 0) {
            double* d_M_ref = arena.alloc<double>(n_ref * ne * ne);
            double* d_Minv_ref = arena.alloc<double>(n_ref * ne * ne);
            double* d_s_ref = arena.alloc<double>(n_ref);
            double* d_ld_ref = arena.alloc<double>(n_ref);
            std::uint8_t* d_bad_ref = arena.alloc<std::uint8_t>(n_ref);
            se_assemble_refresh_m_f64_kernel<T>
                <<<static_cast<unsigned int>((n_ref * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                    n_ref, ne, K, rank, d_ref_w, d_ref_k, pcache.d_a1e_base.data(), pcache.d_P_base.data(),
                    v_active_f64, d_M_ref);
            FERMINET_CUDA_LAUNCH_CHECK();
            launch_se_fp64_slogdet_inv_cond(ctx, arena, n_ref, ne, d_M_ref, kCondLimit, d_s_ref, d_ld_ref, d_Minv_ref,
                                            d_bad_ref);
            if (use_df64_inv) {
              se_scatter_refresh_and_bmat_kernel<SeDf64><<<static_cast<unsigned int>(n_ref), 256, 0, ctx.stream()>>>(
                  n_ref, ne, K, rank, d_ref_w, d_ref_k, d_s_ref, d_ld_ref, d_Minv_ref, d_bad_ref, v_active_f64,
                  pcache.d_signs_base.data(), pcache.d_logdets_base.data(), pcache.d_Minv_df64.data(),
                  pcache.d_Bmat_df64.data(), pcache.d_det_bad.data());
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              se_scatter_refresh_and_bmat_kernel<double><<<static_cast<unsigned int>(n_ref), 256, 0, ctx.stream()>>>(
                  n_ref, ne, K, rank, d_ref_w, d_ref_k, d_s_ref, d_ld_ref, d_Minv_ref, d_bad_ref, v_active_f64,
                  pcache.d_signs_base.data(), pcache.d_logdets_base.data(), pcache.d_Minv_f64.data(),
                  pcache.d_Bmat_f64.data(), pcache.d_det_bad.data());
              FERMINET_CUDA_LAUNCH_CHECK();
            }
          }
          prof_mark(ev_ref);
        } else {
          se_cache_bump_age_kernel<<<static_cast<unsigned int>((M_upd + 255) / 256), 256, 0, ctx.stream()>>>(
              M_upd, d_uw, kMaxWbAge, pcache.d_walker_age.data());
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        // Old StageBSlots were computed against pre-update R_base -> invalidate now!
        pcache.invalidate_slots();
      }

      if (need_stage_a) {
        pcache.valid = false;
        pcache.invalidate_slots();
        pcache.release_unused_buffers(use_lemma, use_df64_inv, use_l0_o_cache, h_tot > 0, nj_enabled, any_jastrow);
        pcache.d_R_base.resize(B_c * D, false, ctx.stream());
        pcache.d_l0_qkv_base.resize(B_c * ne * l0_cols, false, ctx.stream());
        pcache.d_l0_logits_base.resize(B_c * H * ne * ne, false, ctx.stream());
        if (use_l0_o_cache) {
          pcache.d_l0_m_base.resize(B_c * H * ne, false, ctx.stream());
          pcache.d_l0_S_base.resize(B_c * H * ne, false, ctx.stream());
          pcache.d_l0_O_base.resize(B_c * ne * d_a, false, ctx.stream());
        }
        if (h_tot > 0)
          pcache.d_b_u_all_base.resize(B_c * n_upairs * h_tot, false, ctx.stream());
        pcache.d_dn_qkvga_base.resize(n_dense);
        for (std::size_t d = 0; d < n_dense; ++d) {
          pcache.d_dn_qkvga_base[d].resize(B_c * ne * dn_cols, false, ctx.stream());
        }
        if (nj_enabled)
          pcache.d_u_ctx_base.resize(B_c * ne * d_u, false, ctx.stream());
        pcache.d_a1e_base.resize(B_c * K * ne * ne, false, ctx.stream());
        pcache.d_env_lr_base.resize(B_c * K * ne * rank, false, ctx.stream());
        pcache.d_walker_age.resize(B_c, false, ctx.stream());
        se_cache_init_staggered_age_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, kMaxWbAge, pcache.d_walker_age.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        if (use_lemma) {
          pcache.d_P_base.resize(B_c * K * ne * rank, false, ctx.stream());
          if (use_df64_inv) {
            pcache.d_Minv_df64.resize(B_c * K * ne * ne, false, ctx.stream());
            pcache.d_Bmat_df64.resize(B_c * K * rank * ne, false, ctx.stream());
          } else {
            pcache.d_Minv_f64.resize(B_c * K * ne * ne, false, ctx.stream());
            pcache.d_Bmat_f64.resize(B_c * K * rank * ne, false, ctx.stream());
          }
          pcache.d_signs_base.resize(B_c * K, false, ctx.stream());
          pcache.d_logdets_base.resize(B_c * K, false, ctx.stream());
          pcache.d_det_bad.resize(B_c * K, false, ctx.stream());
        }
        if (any_jastrow) {
          pcache.d_j_tot_base.resize(B_c, false, ctx.stream());
          pcache.d_j_e_base.resize(B_c * ne, false, ctx.stream());
        }
        pcache.alloc_bytes = need_persist_bytes;
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(pcache.d_R_base.data(), d_R_c, B_c * D * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }

      d_l0_qkv_base = pcache.d_l0_qkv_base.data();
      d_l0_logits_base = pcache.d_l0_logits_base.data();
      d_l0_m_base = use_l0_o_cache ? pcache.d_l0_m_base.data() : nullptr;
      d_l0_S_base = use_l0_o_cache ? pcache.d_l0_S_base.data() : nullptr;
      d_l0_O_base = use_l0_o_cache ? pcache.d_l0_O_base.data() : nullptr;
      d_b_u_all_base = (h_tot > 0) ? pcache.d_b_u_all_base.data() : nullptr;
      for (std::size_t d = 0; d < n_dense; ++d)
        d_dn_qkvga_base[d] = pcache.d_dn_qkvga_base[d].data();
      d_u_ctx_base = nj_enabled ? pcache.d_u_ctx_base.data() : nullptr;
      d_a1e_base = pcache.d_a1e_base.data();
      d_env_lr_base = pcache.d_env_lr_base.data();
      d_P_base = use_lemma ? pcache.d_P_base.data() : nullptr;
      d_Minv_f64 = (use_lemma && !use_df64_inv) ? pcache.d_Minv_f64.data() : nullptr;
      d_Bmat_f64 = (use_lemma && !use_df64_inv) ? pcache.d_Bmat_f64.data() : nullptr;
      d_Minv_df64 = (use_lemma && use_df64_inv) ? pcache.d_Minv_df64.data() : nullptr;
      d_Bmat_df64 = (use_lemma && use_df64_inv) ? pcache.d_Bmat_df64.data() : nullptr;
      d_signs_base = use_lemma ? pcache.d_signs_base.data() : nullptr;
      d_logdets_base = use_lemma ? pcache.d_logdets_base.data() : nullptr;
      d_det_bad = use_lemma ? pcache.d_det_bad.data() : nullptr;
      d_j_tot_base = any_jastrow ? pcache.d_j_tot_base.data() : nullptr;
      d_j_e_base = any_jastrow ? pcache.d_j_e_base.data() : nullptr;
    } else {
      d_l0_qkv_base = arena.alloc<T>(B_c * ne * l0_cols);
      d_l0_logits_base = arena.alloc<T>(B_c * H * ne * ne);
      if (use_l0_o_cache) {
        d_l0_m_base = arena.alloc<T>(B_c * H * ne);
        d_l0_S_base = arena.alloc<T>(B_c * H * ne);
        d_l0_O_base = arena.alloc<T>(B_c * ne * d_a);
      }
      d_b_u_all_base = (h_tot > 0) ? arena.alloc<T>(B_c * n_upairs * h_tot) : nullptr;
      for (std::size_t d = 0; d < n_dense; ++d) {
        d_dn_qkvga_base[d] = arena.alloc<T>(B_c * ne * dn_cols);
      }
      d_u_ctx_base = nj_enabled ? arena.alloc<T>(B_c * ne * d_u) : nullptr;
      d_a1e_base = arena.alloc<T>(B_c * K * ne * ne);
      d_env_lr_base = arena.alloc<T>(B_c * K * ne * rank);
      d_P_base = use_lemma ? arena.alloc<T>(B_c * K * ne * rank) : nullptr;
      d_Minv_f64 = (use_lemma && !use_df64_inv) ? arena.alloc<double>(B_c * K * ne * ne) : nullptr;
      d_Bmat_f64 = (use_lemma && !use_df64_inv) ? arena.alloc<double>(B_c * K * rank * ne) : nullptr;
      d_Minv_df64 = (use_lemma && use_df64_inv) ? arena.alloc<SeDf64>(B_c * K * ne * ne) : nullptr;
      d_Bmat_df64 = (use_lemma && use_df64_inv) ? arena.alloc<SeDf64>(B_c * K * rank * ne) : nullptr;
      d_signs_base = use_lemma ? arena.alloc<double>(B_c * K) : nullptr;
      d_logdets_base = use_lemma ? arena.alloc<double>(B_c * K) : nullptr;
      d_det_bad = use_lemma ? arena.alloc<std::uint8_t>(B_c * K) : nullptr;
      d_j_tot_base = any_jastrow ? arena.alloc<double>(B_c) : nullptr;
      d_j_e_base = any_jastrow ? arena.alloc<double>(B_c * ne) : nullptr;
    }

    if (need_stage_a) {
      stats.se_rebuilt_walkers += B_c;
      DeviceArenaScope base_tmp_scope(arena);
      T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
      DeviceMatrixView<T> g_base = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
      DeviceMatrixView<T> a_base = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      // Reuse `pair_f_u` between bias projection and Neural Jastrow when `n_upairs <= 8192`!
      const bool reuse_pair_f_u = (h_tot > 0) && nj_enabled && (n_upairs <= 8192);
      DeviceMatrixView<T> pair_f_u_saved =
          reuse_pair_f_u ? make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim) : DeviceMatrixView<T>{};
      {
        DeviceArenaScope bb_scope(arena);
        DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
        {
          DeviceArenaScope feat_scope(arena);
          DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
          se_build_1e_feat_rae_base_kernel<T>
              <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, na, lay.feat_spec.cfg.rescale_inputs, d_R_c, d_atoms, d_spins, d_r_ae, feat.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay.embed.off_w, d_in, d_g), g0);
        }

        if (h_tot > 0) {
          DeviceArenaScope rbf_scope(arena);
          DeviceMatrixView<T> pair_f_u =
              reuse_pair_f_u ? pair_f_u_saved : make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
          se_build_upair_rbf_base_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, n_upairs, d_R_c, d_spins, pair_f_u.data(), 0);
          FERMINET_CUDA_LAUNCH_CHECK();
          blas::gemm<T>(ctx, pair_f_u, ConstDeviceMatrixView<T>(w_pair_cat, kPairFeatDim, h_tot),
                        DeviceMatrixView<T>(d_b_u_all_base, B_c * n_upairs, h_tot));
        }

        const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
        const unsigned int attn_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
        const std::size_t smem_attn = 4 * ne * sizeof(T);
        std::size_t d_idx = 0;

        for (std::size_t t = 0; t < cfg.num_layers; ++t) {
          DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_base;
          const std::size_t n_mlp = lay.mlp[t].size();
          if (n_mlp == 0 && t == 0) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_base.data(), g0.data(), g_base.size() * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          }
          {
            DeviceArenaScope mlp_scope(arena);
            DeviceMatrixView<T> z = g_in;
            for (std::size_t p = 0; p < n_mlp; ++p) {
              const auto& mr = lay.mlp[t][p];
              DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
              blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
              if (p + 1 < n_mlp) {
                se_tanh_bias_kernel<T><<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
                FERMINET_CUDA_LAUNCH_CHECK();
                z = zn;
              } else {
                const T* gs_ptr = (t > 0) ? (P + lay.g0_scale[t - 1].off) : nullptr;
                const T* ns_ptr = cfg.use_layer_norm ? (P + lay.norm_g[t].off) : nullptr;
                se_fused_tanh_res_g0_rmsnorm_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                    g_in.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, g_base.data(), B_c * ne, d_g);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
            }
          }

          if (t == 0) {
            blas::gemm<T>(ctx, g_base, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols),
                          DeviceMatrixView<T>(d_l0_qkv_base, B_c * ne, l0_cols));
            DeviceArenaScope l0_scope(arena);
            T* out = lay.attn_l0.has_out_proj ? arena.alloc<T>(B_c * ne * d_a) : a_base.data();
            se_base_biased_attn_kernel<T><<<attn_blks, 128, smem_attn, ctx.stream()>>>(
                B_c, ne, H, qk_dim, v_dim, d_l0_qkv_base, d_l0_qkv_base + d_qk, d_l0_qkv_base + 2 * d_qk,
                d_b_u_all_base, h_tot, 0, out, false, d_l0_logits_base, l0_cols, l0_cols, l0_cols, d_l0_m_base,
                d_l0_S_base, d_l0_O_base);
            FERMINET_CUDA_LAUNCH_CHECK();
            if (lay.attn_l0.has_out_proj) {
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(out, B_c * ne, d_a),
                            ConstDeviceMatrixView<T>(P + lay.attn_l0.o_w.off_w, d_a, d_a), a_base);
            }
            if (cfg.use_layer_norm) {
              se_rmsnorm_warp_kernel<T>
                  <<<rn_blks, 128, 0, ctx.stream()>>>(a_base.data(), P + lay.norm_a0.off, a_base.data(), B_c * ne, d_a);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
          } else if (d_idx < n_dense && lay.dense_steps[d_idx] == t) {
            const auto& da = lay.dense_attn[d_idx];
            const auto& dm = lay.dense_mlp[d_idx];
            T* dn_buf = d_dn_qkvga_base[d_idx];
            blas::gemm<T>(ctx, g_base, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols),
                          DeviceMatrixView<T>(dn_buf, B_c * ne, dn_cols));
            DeviceArenaScope dn_tmp_scope(arena);
            const std::size_t width = da.is_dense_v ? d_a : d_qk;
            T* projected = arena.alloc<T>(B_c * ne * width);
            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(projected, width * sizeof(T), dn_buf + (da.is_dense_v ? 2 * d_qk : 0),
                                                  dn_cols * sizeof(T), width * sizeof(T), B_c * ne,
                                                  cudaMemcpyDeviceToDevice, ctx.stream()));
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, width, d_a,
                          da.is_dense_v ? T(1) : inv_sqrt_qk, a_base.data(), d_a,
                          P + (da.is_dense_v ? da.v_w_a.off_w : da.q_w_a.off_w), width, T(1), projected, width);
            T* h_tmp = arena.alloc<T>(B_c * ne * d_a);
            se_base_biased_attn_kernel<T><<<attn_blks, 128, smem_attn, ctx.stream()>>>(
                B_c, ne, H, qk_dim, v_dim, da.is_dense_v ? dn_buf : projected, dn_buf + d_qk,
                da.is_dense_v ? projected : dn_buf + 2 * d_qk, d_b_u_all_base, h_tot, (1 + d_idx) * H,
                da.has_out_proj ? h_tmp : a_base.data(), !da.has_out_proj, nullptr, da.is_dense_v ? dn_cols : d_qk,
                dn_cols, da.is_dense_v ? d_a : dn_cols);
            FERMINET_CUDA_LAUNCH_CHECK();
            if (da.has_out_proj) {
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(h_tmp, B_c * ne, d_a),
                            ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), a_base, T(1), T(1));
            }

            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(h_tmp, d_a * sizeof(T), dn_buf + 2 * d_qk + d_a, dn_cols * sizeof(T),
                                                  d_a * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a, d_a, T(1),
                          a_base.data(), d_a, P + dm.w_aa.off_w, d_a, T(1), h_tmp, d_a);
            const T* ns_a = cfg.use_layer_norm ? (P + lay.dense_norm_a[d_idx].off) : nullptr;
            se_fused_tanh_res_g0_rmsnorm_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                a_base.data(), h_tmp, P + dm.off_b_a, nullptr, nullptr, ns_a, a_base.data(), B_c * ne, d_a);
            FERMINET_CUDA_LAUNCH_CHECK();
            ++d_idx;
          }
        }
      }

      // Base orbital factors + (if `use_lemma`) FP64 base Slater inversion + `B_mat = V @ M_inv`
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        DeviceArenaScope orb_scope(arena);
        const std::size_t mr_act = K * rank;
        const std::size_t mr_full = k_tot * rank;
        const std::size_t m1_act = K * ne;
        const std::size_t m1_full = k_tot * ne;

        T* g_spin = arena.alloc<T>(B_c * ne * d_g);
        T* a_spin = arena.alloc<T>(B_c * ne * d_a);
        se_deinterleave_spins_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns0, s1, ns1, d_g, g_base.data(), g_spin);
        FERMINET_CUDA_LAUNCH_CHECK();
        se_deinterleave_spins_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns0, s1, ns1, d_a, a_base.data(), a_spin);
        FERMINET_CUDA_LAUNCH_CHECK();

        T* olr_spin = arena.alloc<T>(B_c * ne * mr_act);
        {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_spin + r_off * d_a, B_c * ns, d_a),
                          ConstDeviceMatrixView<T>(w_lr_ch + k_base * rank, d_a, mr_act, mr_full),
                          DeviceMatrixView<T>(olr_spin + r_off * mr_act, B_c * ns, mr_act));
            r_off += B_c * ns;
          }
        }
        se_base_env_plr_kernel<T><<<static_cast<unsigned int>((B_c * ne * mr_act + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, ns0, s1, ns1, k_base, K, k_tot, rank, null_lr, lr_pi0, lr_sig0, lr_pi1, lr_sig1, d_r_ae,
            olr_spin, d_env_lr_base, d_P_base);
        FERMINET_CUDA_LAUNCH_CHECK();

        T* o1_spin = arena.alloc<T>(B_c * ne * m1_act);
        {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay.active_spin_counts[ch];
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(g_spin + r_off * d_g, B_c * ns, d_g),
                          ConstDeviceMatrixView<T>(P + lay.orbital_1e[ch].off_w + k_base * ne, d_g, m1_act, m1_full),
                          DeviceMatrixView<T>(o1_spin + r_off * m1_act, B_c * ns, m1_act));
            r_off += B_c * ns;
          }
        }
        double* d_M_base_f64 = use_lemma ? arena.alloc<double>(B_c * K * ne * ne) : nullptr;
        se_base_a1e_and_m_f64_kernel<T>
            <<<static_cast<unsigned int>((B_c * K * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, ns0, s1, ns1, k_base, K, k_tot, rank, null_1e, o1_spin, orb1_b0, orb1_b1, e1_pi0, e1_sig0,
                e1_pi1, e1_sig1, d_r_ae, d_P_base, v_active, d_a1e_base, d_M_base_f64);
        FERMINET_CUDA_LAUNCH_CHECK();

        if (use_lemma) {
          DeviceArenaScope inv_tmp_scope(arena);
          double* d_Minv_stage_f64 = use_df64_inv ? arena.alloc<double>(B_c * K * ne * ne) : d_Minv_f64;
          double* d_Bmat_stage_f64 = use_df64_inv ? arena.alloc<double>(B_c * K * rank * ne) : d_Bmat_f64;
          launch_se_fp64_slogdet_inv_cond(ctx, arena, B_c * K, ne, d_M_base_f64, kCondLimit, d_signs_base,
                                          d_logdets_base, d_Minv_stage_f64, d_det_bad);

          // B_mat_f64[w, k] = V_active_f64[k] @ M_inv_f64[w, k]
          for (std::size_t k = 0; k < K; ++k) {
            blas::gemm_strided_batched<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rank, ne, ne,
                                               1.0, v_active_f64 + k * rank * ne, ne, 0LL,
                                               d_Minv_stage_f64 + k * ne * ne, ne, static_cast<long long>(K * ne * ne),
                                               0.0, d_Bmat_stage_f64 + k * rank * ne, ne,
                                               static_cast<long long>(K * rank * ne), B_c);
          }
          if (use_df64_inv) {
            const std::size_t n_minv = B_c * K * ne * ne;
            const std::size_t n_bmat = B_c * K * rank * ne;
            se_cast_f64_to_df64_kernel<<<static_cast<unsigned int>((n_minv + 255) / 256), 256, 0, ctx.stream()>>>(
                n_minv, d_Minv_stage_f64, d_Minv_df64);
            FERMINET_CUDA_LAUNCH_CHECK();
            se_cast_f64_to_df64_kernel<<<static_cast<unsigned int>((n_bmat + 255) / 256), 256, 0, ctx.stream()>>>(
                n_bmat, d_Bmat_stage_f64, d_Bmat_df64);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
      }

      // Base Jastrow (`j_tot_base` & per-electron `j_e_base` in FP64)
      if (any_jastrow) {
        DeviceArenaScope jas_scope(arena);
        T* z_u_ptr = nullptr;
        if (nj_enabled) {
          const std::size_t pair_in = kPairFeatDim + 2 * d_u;
          blas::gemm<T>(ctx, g_base, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u),
                        DeviceMatrixView<T>(d_u_ctx_base, B_c * ne, d_u));
          DeviceMatrixView<T> z_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, 1);
          constexpr std::size_t kPairTile = 8192;
          for (std::size_t up0 = 0; up0 < n_upairs; up0 += kPairTile) {
            DeviceArenaScope t_scope(arena);
            const std::size_t u_len = std::min(kPairTile, n_upairs - up0);
            T* pf_ptr = nullptr;
            if (reuse_pair_f_u && up0 == 0 && u_len == n_upairs) {
              pf_ptr = pair_f_u_saved.data();
            } else {
              DeviceMatrixView<T> pf_t = make_device_arena_matrix<T>(arena, B_c * u_len, kPairFeatDim);
              se_build_upair_rbf_base_kernel<T>
                  <<<static_cast<unsigned int>((B_c * u_len * 32 + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, u_len, d_R_c, d_spins, pf_t.data(), up0);
              FERMINET_CUDA_LAUNCH_CHECK();
              pf_ptr = pf_t.data();
            }
            DeviceMatrixView<T> pctx_t = make_device_arena_matrix<T>(arena, B_c * u_len, pair_in);
            se_build_nj_pctx_upair_base_kernel<T>
                <<<static_cast<unsigned int>((B_c * u_len * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, u_len, d_u, pf_ptr, d_u_ctx_base, pctx_t.data(), up0);
            FERMINET_CUDA_LAUNCH_CHECK();
            DeviceMatrixView<T> h_t = make_device_arena_matrix<T>(arena, B_c * u_len, d_h);
            blas::gemm<T>(ctx, pctx_t, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_t);
            se_tanh_bias_kernel<T><<<static_cast<unsigned int>((h_t.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                h_t.data(), P + lay.nj.off_b1, h_t.data(), B_c * u_len, d_h);
            FERMINET_CUDA_LAUNCH_CHECK();
            DeviceMatrixView<T> z_t = (u_len == n_upairs) ? z_u : make_device_arena_matrix<T>(arena, B_c * u_len, 1);
            blas::gemm<T>(ctx, h_t, ConstDeviceMatrixView<T>(P + lay.nj.w2.off_w, d_h, 1), z_t);
            if (u_len < n_upairs) {
              FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(z_u.data() + up0, n_upairs * sizeof(T), z_t.data(),
                                                    u_len * sizeof(T), u_len * sizeof(T), B_c, cudaMemcpyDeviceToDevice,
                                                    ctx.stream()));
            }
          }
          z_u_ptr = z_u.data();
        }
        const std::size_t smem_je = (ne <= 256) ? (ne * sizeof(double)) : 0;
        se_base_jastrow_per_elec_kernel<T><<<static_cast<unsigned int>(B_c), 128, smem_je, ctx.stream()>>>(
            B_c, ne, n_upairs, cfg.pair_jastrow_scale, damping, d_R_c, z_u_ptr, add_simple_ee, jp.n_alpha,
            add_simple_ee ? (P + jp.off_ee_par) : nullptr, add_simple_ee ? (P + jp.off_ee_anti) : nullptr, d_j_tot_base,
            d_j_e_base);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      if (use_persistent_cache) {
        SeBaseCache<T>& pcache = *pcache_ptr;
        pcache.device_id = ctx.device_id();
        pcache.d_params_ptr = d_params;
        pcache.d_atoms_ptr = d_atoms;
        pcache.d_spins_ptr = d_spins;
        pcache.cfg_fp = cur_cfg_fp;
        pcache.h0 = cur_h0;
        pcache.h1 = cur_h1;
        pcache.s_scale = s_scale;
        pcache.active_state_idx = s_idx;
        pcache.B = B;
        pcache.ne = ne;
        pcache.na = na;
        pcache.K = K;
        pcache.rank = rank;
        pcache.d_g = d_g;
        pcache.d_a = d_a;
        pcache.H = H;
        pcache.qk_dim = qk_dim;
        pcache.v_dim = v_dim;
        pcache.n_dense = n_dense;
        pcache.num_layers = cfg.num_layers;
        pcache.use_layer_norm = cfg.use_layer_norm;
        pcache.nj_enabled = nj_enabled;
        pcache.add_simple_ee = add_simple_ee;
        pcache.use_lemma = use_lemma;
        pcache.use_df64_inv = use_df64_inv;
        pcache.valid = true;
      }
    }  // `need_stage_a`
    prof_mark(ev_sta);

    // Always reduce `d_walker_fallback` from current `d_det_bad` when `ne` is too large for in-SMEM LU
    if (d_walker_fallback != nullptr) {
      se_reduce_walker_fallback_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, K, d_det_bad, d_walker_fallback);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    // Only sync walker fallback when `ne` is too large for per-determinant in-SMEM direct LU
    std::vector<std::uint8_t> h_walker_fb(B_c, 0);
    bool any_walker_fb = false;
    if (d_walker_fallback != nullptr) {
      std::uint8_t* stg_fb = ctx.staging_ptr<std::uint8_t>(B_c);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(stg_fb, d_walker_fallback, B_c * sizeof(std::uint8_t), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      for (std::size_t w = 0; w < B_c; ++w) {
        h_walker_fb[w] = stg_fb[w];
        if (stg_fb[w] != 0)
          any_walker_fb = true;
      }
    }

    // =========================================================================
    // STAGE B: Process groups `[g_cursor, g_w_end)` in move chunks `<= Q_chunk_max`
    // =========================================================================
    std::vector<int> h_fb_moves;
    for (std::size_t g0 = g_cursor; g0 < g_w_end;) {
      const std::size_t q0 = static_cast<std::size_t>(h_gq[g0]);
      std::size_t g1 = g0 + 1;
      while (g1 < g_w_end && (static_cast<std::size_t>(h_gq[g1 + 1]) - q0) <= Q_chunk_max) {
        ++g1;
      }
      const std::size_t G_c = g1 - g0;
      const std::size_t q1 = static_cast<std::size_t>(h_gq[g1]);
      const std::size_t Q_c = q1 - q0;
      if (Q_c == 0) {
        g0 = g1;
        continue;
      }

      // Collect any fallback moves in `[g0, g1)` (usually 0!)
      bool all_fb = any_walker_fb;
      if (any_walker_fb) {
        for (std::size_t g = g0; g < g1; ++g) {
          const std::size_t wl = static_cast<std::size_t>(h_gw[g]) - w0;
          if (h_walker_fb[wl] != 0) {
            for (int q = h_gq[g]; q < h_gq[g + 1]; ++q)
              h_fb_moves.push_back(q);
          } else {
            all_fb = false;
          }
        }
      } else {
        all_fb = false;
      }
      if (all_fb) {
        g0 = g1;
        continue;
      }

      // Build spin-channel move index lists + walker-tile ranges `[q_start, q_end)` on host (tiny!)
      std::vector<int> h_idx_ch0, h_idx_ch1, h_move_slot(Q_c, 0);
      h_idx_ch0.reserve(Q_c);
      if (n_ch == 2)
        h_idx_ch1.reserve(Q_c);
      std::vector<int> h_wt_wloc, h_wt_qstart, h_wt_qend;
      const std::size_t slot_bytes_est = (Q_c * (3 + l0_cols + n_dense * dn_cols + d_u + K * ne + K * rank +
                                                 ne * h_tot + (use_lemma ? (ne * K * rank) : 0))) *
                                         sizeof(T);
      const std::size_t slot_cap = std::min<std::size_t>(512ULL << 20, avail_vram / 5);
      bool want_save_slot = use_persistent_cache && (g0 == 0) && (g1 == num_groups) && (Q_c == total_moves) &&
                            (Q_c <= 8192) && (n_dense <= 16) && (slot_bytes_est <= slot_cap);
      std::vector<int> h_wq_start(want_save_slot ? B : 0, 0);
      std::vector<int> h_wq_end(want_save_slot ? B : 0, 0);
      // Verify per-walker group contiguity (each walker `gw` must occupy a single contiguous range `[wq_start,
      // wq_end)`!)
      std::vector<std::uint8_t> seen_w(want_save_slot ? B : 0, 0);
      constexpr std::size_t kMovesPerTile = 64;
      std::size_t max_moves_per_tile = 0;
      std::size_t cur_w = static_cast<std::size_t>(h_gw[g0]);
      if (want_save_slot && cur_w < B)
        seen_w[cur_w] = 1;
      std::size_t cur_qs = 0;
      for (std::size_t g = g0; g < g1; ++g) {
        const std::size_t gw = static_cast<std::size_t>(h_gw[g]);
        const std::size_t g_qs = static_cast<std::size_t>(h_gq[g]) - q0;
        const std::size_t g_qe = static_cast<std::size_t>(h_gq[g + 1]) - q0;
        if (gw != cur_w) {
          if (want_save_slot) {
            if (gw >= B || seen_w[gw] != 0)
              want_save_slot = false;
            else
              seen_w[gw] = 1;
          }
          for (std::size_t t0 = cur_qs; t0 < g_qs; t0 += kMovesPerTile) {
            const std::size_t t1 = std::min(t0 + kMovesPerTile, g_qs);
            max_moves_per_tile = std::max(max_moves_per_tile, t1 - t0);
            h_wt_wloc.push_back(static_cast<int>(cur_w - w0));
            h_wt_qstart.push_back(static_cast<int>(t0));
            h_wt_qend.push_back(static_cast<int>(t1));
          }
          cur_w = gw;
          cur_qs = g_qs;
        }
        if (want_save_slot && g_qe > g_qs) {
          if (h_wq_end[gw] == h_wq_start[gw]) {
            h_wq_start[gw] = static_cast<int>(g_qs);
            h_wq_end[gw] = static_cast<int>(g_qe);
          } else {
            h_wq_end[gw] = static_cast<int>(g_qe);
          }
        }
        const bool ch1 = (ns1 > 0 && static_cast<std::size_t>(h_ge[g]) >= s1);
        for (int q = h_gq[g]; q < h_gq[g + 1]; ++q) {
          const int ql = static_cast<int>(static_cast<std::size_t>(q) - q0);
          if (ch1) {
            h_move_slot[ql] = static_cast<int>(h_idx_ch1.size());
            h_idx_ch1.push_back(ql);
          } else {
            h_move_slot[ql] = static_cast<int>(h_idx_ch0.size());
            h_idx_ch0.push_back(ql);
          }
        }
      }
      for (std::size_t t0 = cur_qs; t0 < Q_c; t0 += kMovesPerTile) {
        const std::size_t t1 = std::min(t0 + kMovesPerTile, Q_c);
        max_moves_per_tile = std::max(max_moves_per_tile, t1 - t0);
        h_wt_wloc.push_back(static_cast<int>(cur_w - w0));
        h_wt_qstart.push_back(static_cast<int>(t0));
        h_wt_qend.push_back(static_cast<int>(t1));
      }
      const std::size_t N_wtiles = h_wt_wloc.size();
      const std::size_t n0 = h_idx_ch0.size();
      const std::size_t n1 = h_idx_ch1.size();

      DeviceArenaScope move_scope(arena);
      prof_mark(ev_b0);
      // Pre-allocate StageBSlot buffers so Stage B.1-B.5 write DIRECTLY into slot (ZERO D2D copies & ZERO extra syncs)!
      SeStageBSlot<T>* save_dst = nullptr;
      if (want_save_slot) {
        SeBaseCache<T>& pcache = *pcache_ptr;
        save_dst = &pcache.slots[pcache.next_slot];
        pcache.next_slot ^= 1;
        save_dst->valid = false;
        save_dst->d_wq_start.resize(B, false, ctx.stream());
        save_dst->d_wq_end.resize(B, false, ctx.stream());
        save_dst->d_move_e.resize(Q_c, false, ctx.stream());
        save_dst->d_move_pos.resize(Q_c * 3, false, ctx.stream());
        save_dst->d_l0_qkv_q.resize(Q_c * l0_cols, false, ctx.stream());
        save_dst->d_dn_qkvga_q.resize(n_dense);
        for (std::size_t d = 0; d < n_dense; ++d) {
          save_dst->d_dn_qkvga_q[d].resize(Q_c * dn_cols, false, ctx.stream());
        }
        if (nj_enabled)
          save_dst->d_u_ctx_q.resize(Q_c * d_u, false, ctx.stream());
        save_dst->d_da1e_q.resize(Q_c * K * ne, false, ctx.stream());
        save_dst->d_env_lr_e_q.resize(Q_c * K * rank, false, ctx.stream());
        if (h_tot > 0)
          save_dst->d_b_e_q.resize(Q_c * ne * h_tot, false, ctx.stream());
        if (use_lemma)
          save_dst->d_olr_spin.resize(Q_c * ne * K * rank, false, ctx.stream());
      }
      // Pack all per-chunk host index arrays (+ slot wq_start/wq_end) into ONE single HtoD upload!
      const std::size_t pack_ints =
          3 * N_wtiles + Q_c + ((n0 > 0 && n1 > 0) ? (n0 + n1) : 0) + (save_dst ? (2 * B) : 0);
      int* d_pack_meta = arena.alloc<int>(pack_ints);
      std::vector<int> h_pack(pack_ints);
      std::size_t p_off = 0;
      std::copy_n(h_wt_wloc.data(), N_wtiles, h_pack.data() + p_off);
      int* d_wt_wloc = d_pack_meta + p_off;
      p_off += N_wtiles;
      std::copy_n(h_wt_qstart.data(), N_wtiles, h_pack.data() + p_off);
      int* d_wt_qstart = d_pack_meta + p_off;
      p_off += N_wtiles;
      std::copy_n(h_wt_qend.data(), N_wtiles, h_pack.data() + p_off);
      int* d_wt_qend = d_pack_meta + p_off;
      p_off += N_wtiles;
      std::copy_n(h_move_slot.data(), Q_c, h_pack.data() + p_off);
      int* d_move_slot_chunk = d_pack_meta + p_off;
      p_off += Q_c;
      int* d_idx0_chunk = nullptr;
      int* d_idx1_chunk = nullptr;
      if (n0 > 0 && n1 > 0) {
        std::copy_n(h_idx_ch0.data(), n0, h_pack.data() + p_off);
        d_idx0_chunk = d_pack_meta + p_off;
        p_off += n0;
        std::copy_n(h_idx_ch1.data(), n1, h_pack.data() + p_off);
        d_idx1_chunk = d_pack_meta + p_off;
        p_off += n1;
      }
      int* d_wqs_pack = nullptr;
      int* d_wqe_pack = nullptr;
      if (save_dst) {
        std::copy_n(h_wq_start.data(), B, h_pack.data() + p_off);
        d_wqs_pack = d_pack_meta + p_off;
        p_off += B;
        std::copy_n(h_wq_end.data(), B, h_pack.data() + p_off);
        d_wqe_pack = d_pack_meta + p_off;
        p_off += B;
      }
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_pack_meta, h_pack.data(), pack_ints * sizeof(int), cudaMemcpyHostToDevice, ctx.stream()));
      if (save_dst) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(save_dst->d_wq_start.data(), d_wqs_pack, B * sizeof(int),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(save_dst->d_wq_end.data(), d_wqe_pack, B * sizeof(int),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        se_build_slot_move_meta_kernel<<<static_cast<unsigned int>((Q_c + 255) / 256), 256, 0, ctx.stream()>>>(
            Q_c, q0, d_group_elec, d_move_group, save_dst->d_move_e.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(save_dst->d_move_pos.data(), d_move_pos_3 + q0 * 3, Q_c * 3 * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }

      // -----------------------------------------------------------------------
      // Stage B.1: 1e Backbone on Moved Row `e` ONLY (`Q_c` rows!)
      // -----------------------------------------------------------------------
      T* d_l0_qkv_q = save_dst ? save_dst->d_l0_qkv_q.data() : arena.alloc<T>(Q_c * l0_cols);
      std::vector<T*> d_dn_qkvga_q(n_dense, nullptr);
      for (std::size_t d = 0; d < n_dense; ++d) {
        d_dn_qkvga_q[d] = save_dst ? save_dst->d_dn_qkvga_q[d].data() : arena.alloc<T>(Q_c * dn_cols);
      }
      T* d_u_ctx_q = nj_enabled ? (save_dst ? save_dst->d_u_ctx_q.data() : arena.alloc<T>(Q_c * d_u)) : nullptr;
      T* d_da1e_q = save_dst ? save_dst->d_da1e_q.data() : arena.alloc<T>(Q_c * K * ne);
      T* d_env_lr_e_q = save_dst ? save_dst->d_env_lr_e_q.data() : arena.alloc<T>(Q_c * K * rank);

      {
        DeviceArenaScope b1_scope(arena);
        T* d_r_ae_q = (na > 0) ? arena.alloc<T>(Q_c * na) : nullptr;
        DeviceMatrixView<T> g_q = make_device_arena_matrix<T>(arena, Q_c, d_g);
        DeviceMatrixView<T> g0_q = make_device_arena_matrix<T>(arena, Q_c, d_g);
        {
          DeviceArenaScope f_scope(arena);
          DeviceMatrixView<T> feat_q = make_device_arena_matrix<T>(arena, Q_c, d_in);
          se_build_1e_feat_rae_moves_kernel<T><<<static_cast<unsigned int>((Q_c + 255) / 256), 256, 0, ctx.stream()>>>(
              Q_c, q0, na, lay.feat_spec.cfg.rescale_inputs, d_group_elec, d_move_group, d_move_pos_3, d_atoms, d_spins,
              d_r_ae_q, feat_q.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          blas::gemm<T>(ctx, feat_q, ConstDeviceMatrixView<T>(P + lay.embed.off_w, d_in, d_g), g0_q);
        }

        const unsigned int rn_q_blks = static_cast<unsigned int>((Q_c * 32 + 127) / 128);
        std::size_t d_idx = 0;
        for (std::size_t t = 0; t < cfg.num_layers; ++t) {
          DeviceMatrixView<T> g_in = (t == 0) ? g0_q : g_q;
          const std::size_t n_mlp = lay.mlp[t].size();
          if (n_mlp == 0 && t == 0) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_q.data(), g0_q.data(), g_q.size() * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          }
          {
            DeviceArenaScope mlp_scope(arena);
            DeviceMatrixView<T> z = g_in;
            for (std::size_t p = 0; p < n_mlp; ++p) {
              const auto& mr = lay.mlp[t][p];
              DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, Q_c, mr.out_dim);
              blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
              if (p + 1 < n_mlp) {
                se_tanh_bias_kernel<T><<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    zn.data(), P + mr.off_b, zn.data(), Q_c, mr.out_dim);
                FERMINET_CUDA_LAUNCH_CHECK();
                z = zn;
              } else {
                const T* gs_ptr = (t > 0) ? (P + lay.g0_scale[t - 1].off) : nullptr;
                const T* ns_ptr = cfg.use_layer_norm ? (P + lay.norm_g[t].off) : nullptr;
                se_fused_tanh_res_g0_rmsnorm_kernel<T><<<rn_q_blks, 128, 0, ctx.stream()>>>(
                    g_in.data(), zn.data(), P + mr.off_b, g0_q.data(), gs_ptr, ns_ptr, g_q.data(), Q_c, d_g);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
            }
          }
          if (t == 0) {
            blas::gemm<T>(ctx, g_q, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols),
                          DeviceMatrixView<T>(d_l0_qkv_q, Q_c, l0_cols));
          } else if (d_idx < n_dense && lay.dense_steps[d_idx] == t) {
            blas::gemm<T>(ctx, g_q, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols),
                          DeviceMatrixView<T>(d_dn_qkvga_q[d_idx], Q_c, dn_cols));
            ++d_idx;
          }
        }

        if (nj_enabled) {
          blas::gemm<T>(ctx, g_q, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u),
                        DeviceMatrixView<T>(d_u_ctx_q, Q_c, d_u));
        }

        // Compute `orbital_1e` for moved row `e` (spin-channel split) + `da1e_q` + `env_lr_e_q`
        {
          ScopedHighPrecisionMatmul hp_guard(ctx);
          DeviceArenaScope o1_scope(arena);
          const std::size_t m1_act = K * ne;
          const std::size_t m1_full = k_tot * ne;

          int* d_move_slot = d_move_slot_chunk;
          T* d_o1_ch0 = nullptr;
          T* d_o1_ch1 = nullptr;
          if (n0 > 0) {
            d_o1_ch0 = arena.alloc<T>(n0 * m1_act);
            if (n1 == 0) {
              blas::gemm<T>(ctx, g_q,
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[0].off_w + k_base * ne, d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch0, n0, m1_act));
            } else {
              T* d_g0 = arena.alloc<T>(n0 * d_g);
              se_gather_rows_by_idx_kernel<T>
                  <<<static_cast<unsigned int>((n0 * d_g + 255) / 256), 256, 0, ctx.stream()>>>(n0, d_g, d_idx0_chunk,
                                                                                                g_q.data(), d_g0);
              FERMINET_CUDA_LAUNCH_CHECK();
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_g0, n0, d_g),
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[0].off_w + k_base * ne, d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch0, n0, m1_act));
            }
          }
          if (n1 > 0) {
            d_o1_ch1 = arena.alloc<T>(n1 * m1_act);
            if (n0 == 0) {
              blas::gemm<T>(ctx, g_q,
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[1].off_w + k_base * ne, d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch1, n1, m1_act));
            } else {
              T* d_g1 = arena.alloc<T>(n1 * d_g);
              se_gather_rows_by_idx_kernel<T>
                  <<<static_cast<unsigned int>((n1 * d_g + 255) / 256), 256, 0, ctx.stream()>>>(n1, d_g, d_idx1_chunk,
                                                                                                g_q.data(), d_g1);
              FERMINET_CUDA_LAUNCH_CHECK();
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_g1, n1, d_g),
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[1].off_w + k_base * ne, d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch1, n1, m1_act));
            }
          }
          const std::size_t tot_da = Q_c * (m1_act + K * rank);
          se_build_da1e_and_envlr_e_kernel<T>
              <<<static_cast<unsigned int>((tot_da + 255) / 256), 256, 0, ctx.stream()>>>(
                  Q_c, q0, w0, ne, na, s1, ns1, k_base, K, k_tot, rank, use_lemma, null_1e, null_lr, d_group_walker,
                  d_group_elec, d_move_group, d_move_slot, d_o1_ch0, d_o1_ch1, orb1_b0, orb1_b1, e1_pi0, e1_sig0,
                  e1_pi1, e1_sig1, lr_pi0, lr_sig0, lr_pi1, lr_sig1, d_r_ae_q, d_a1e_base, d_da1e_q, d_env_lr_e_q);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }  // `b1_scope` freed!
      prof_mark(ev_b1);

      // -----------------------------------------------------------------------
      // Stage B.2: Pair RBF + Pair Biases `b_e_q` + Exact Jastrow `j_tot_q`
      // -----------------------------------------------------------------------
      T* d_b_e_q = (h_tot > 0) ? (save_dst ? save_dst->d_b_e_q.data() : arena.alloc<T>(Q_c * ne * h_tot)) : nullptr;
      double* d_j_tot_q = any_jastrow ? arena.alloc<double>(Q_c) : nullptr;
      if (h_tot > 0 || any_jastrow) {
        const std::size_t pair_in = kPairFeatDim + 2 * d_u;
        const std::size_t smem_fused_b2 =
            align_up_se(kPairFeatDim * h_tot * sizeof(T)) + align_up_se(ne * 3 * sizeof(T)) +
            align_up_se(ne * sizeof(T)) +
            (nj_enabled ? (align_up_se(pair_in * d_h * sizeof(T)) + align_up_se(d_h * sizeof(T)) * 2 +
                           align_up_se(ne * d_u * sizeof(T)) + align_up_se(4 * d_u * sizeof(T)))
                        : 0);
        const bool can_fuse_b2 = (!nj_enabled || (d_u <= 32 && d_h <= 64)) &&
                                 configure_se_smem<1, T>(ctx, se_pair_rbf_bias_jastrow_fused_kernel<T>, smem_fused_b2);
        if (can_fuse_b2) {
          se_pair_rbf_bias_jastrow_fused_kernel<T>
              <<<static_cast<unsigned int>(G_c), 128, smem_fused_b2, ctx.stream()>>>(
                  g0, G_c, q0, w0, ne, h_tot, nj_enabled, d_u, d_h, nj_scale, damping, add_simple_ee, jp.n_alpha,
                  add_simple_ee ? (P + jp.off_ee_par) : nullptr, add_simple_ee ? (P + jp.off_ee_anti) : nullptr,
                  d_group_walker, d_group_elec, d_group_q_offsets, d_R_c, d_spins, d_move_pos_3, w_pair_cat,
                  d_u_ctx_base, d_u_ctx_q, nj_enabled ? (P + lay.nj.w1.off_w) : nullptr,
                  nj_enabled ? (P + lay.nj.off_b1) : nullptr, nj_enabled ? (P + lay.nj.w2.off_w) : nullptr,
                  d_j_tot_base, d_j_e_base, d_b_e_q, d_j_tot_q);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          DeviceArenaScope b2_fb_scope(arena);
          DeviceMatrixView<T> pf_e = make_device_arena_matrix<T>(arena, Q_c * ne, kPairFeatDim);
          DeviceMatrixView<T> pctx_e =
              nj_enabled ? make_device_arena_matrix<T>(arena, Q_c * ne, pair_in) : DeviceMatrixView<T>{};
          se_build_move_pair_rbf_pctx_kernel<T>
              <<<static_cast<unsigned int>((Q_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  Q_c, q0, w0, ne, nj_enabled, d_u, d_group_walker, d_group_elec, d_move_group, d_R_c, d_spins,
                  d_move_pos_3, d_u_ctx_base, d_u_ctx_q, pf_e.data(), pctx_e.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          if (h_tot > 0) {
            blas::gemm<T>(ctx, pf_e, ConstDeviceMatrixView<T>(w_pair_cat, kPairFeatDim, h_tot),
                          DeviceMatrixView<T>(d_b_e_q, Q_c * ne, h_tot));
          }
          T* z_e_ptr = nullptr;
          if (nj_enabled) {
            DeviceMatrixView<T> h_e = make_device_arena_matrix<T>(arena, Q_c * ne, d_h);
            blas::gemm<T>(ctx, pctx_e, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_e);
            se_tanh_bias_kernel<T><<<static_cast<unsigned int>((h_e.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                h_e.data(), P + lay.nj.off_b1, h_e.data(), Q_c * ne, d_h);
            FERMINET_CUDA_LAUNCH_CHECK();
            DeviceMatrixView<T> z_e = make_device_arena_matrix<T>(arena, Q_c * ne, 1);
            blas::gemm<T>(ctx, h_e, ConstDeviceMatrixView<T>(P + lay.nj.w2.off_w, d_h, 1), z_e);
            z_e_ptr = z_e.data();
          }
          if (any_jastrow) {
            se_reduce_move_jastrow_kernel<T>
                <<<static_cast<unsigned int>((Q_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                    Q_c, q0, w0, ne, nj_scale, damping, z_e_ptr, add_simple_ee, jp.n_alpha,
                    add_simple_ee ? (P + jp.off_ee_par) : nullptr, add_simple_ee ? (P + jp.off_ee_anti) : nullptr,
                    d_group_walker, d_group_elec, d_move_group, d_R_c, d_move_pos_3, d_j_tot_base, d_j_e_base,
                    d_j_tot_q);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
      }

      // -----------------------------------------------------------------------
      // Stage B.3: L0 Zero-Cancellation Incremental Attention + Fused RMSNorm
      // -----------------------------------------------------------------------
      prof_mark(ev_b2);
      DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, Q_c * ne, d_a);
      {
        DeviceArenaScope l0_scope(arena);
        T* out = lay.attn_l0.has_out_proj ? arena.alloc<T>(Q_c * ne * d_a) : a_cur.data();
        const std::size_t smem_l0_base = align_up_se(4 * d_a * sizeof(T)) + align_up_se(4 * ne * sizeof(T)) +
                                         align_up_se(4 * d_qk * sizeof(T)) + align_up_se(4 * H * sizeof(T)) * 3 +
                                         align_up_se(d_a * sizeof(T));
        const std::size_t smem_l0_kv =
            smem_l0_base + align_up_se(ne * d_a * sizeof(T)) + align_up_se(ne * d_qk * sizeof(T));
        const T* norm_a0_ptr = cfg.use_layer_norm && !lay.attn_l0.has_out_proj ? (P + lay.norm_a0.off) : nullptr;
        if (configure_se_smem<2, T>(ctx, se_l0_incr_attn_rmsnorm_kernel<T, true>, smem_l0_kv)) {
          se_l0_incr_attn_rmsnorm_kernel<T, true><<<static_cast<unsigned int>(G_c), 128, smem_l0_kv, ctx.stream()>>>(
              g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot, d_group_walker, d_group_elec, d_group_q_offsets,
              d_l0_qkv_base, d_l0_logits_base, d_l0_qkv_q, d_b_e_q, norm_a0_ptr, out, d_l0_m_base, d_l0_S_base,
              d_l0_O_base);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          (void)configure_se_smem<3, T>(ctx, se_l0_incr_attn_rmsnorm_kernel<T, false>, smem_l0_base);
          se_l0_incr_attn_rmsnorm_kernel<T, false><<<static_cast<unsigned int>(G_c), 128, smem_l0_base, ctx.stream()>>>(
              g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot, d_group_walker, d_group_elec, d_group_q_offsets,
              d_l0_qkv_base, d_l0_logits_base, d_l0_qkv_q, d_b_e_q, norm_a0_ptr, out, d_l0_m_base, d_l0_S_base,
              d_l0_O_base);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        if (lay.attn_l0.has_out_proj) {
          blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(out, Q_c * ne, d_a),
                        ConstDeviceMatrixView<T>(P + lay.attn_l0.o_w.off_w, d_a, d_a), a_cur);
          if (cfg.use_layer_norm) {
            se_rmsnorm_warp_kernel<T><<<static_cast<unsigned int>((Q_c * ne + 3) / 4), 128, 0, ctx.stream()>>>(
                a_cur.data(), P + lay.norm_a0.off, a_cur.data(), Q_c * ne, d_a);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
      }

      // -----------------------------------------------------------------------
      // Stage B.4: Dense Steps (`dense_attn` + `dense_mlp` + RMSNorm)
      // -----------------------------------------------------------------------
      prof_mark(ev_b3);
      if (n_dense > 0) {
        DeviceArenaScope dn_scope(arena);
        T* projected = arena.alloc<T>(Q_c * ne * proj_width);
        DeviceMatrixView<T> ha_buf = make_device_arena_matrix<T>(arena, Q_c * ne, d_a);
        const unsigned int dm_blks = static_cast<unsigned int>((Q_c * ne * 32 + 127) / 128);

        for (std::size_t d = 0; d < n_dense; ++d) {
          const auto& da = lay.dense_attn[d];
          const auto& dm = lay.dense_mlp[d];
          const std::size_t width = da.is_dense_v ? d_a : d_qk;
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, Q_c * ne, width, d_a,
                        da.is_dense_v ? T(1) : inv_sqrt_qk, a_cur.data(), d_a,
                        P + (da.is_dense_v ? da.v_w_a.off_w : da.q_w_a.off_w), width, T(0), projected, width);
          if (da.has_out_proj) {
            FERMINET_CUDA_CHECK(cudaMemsetAsync(ha_buf.data(), 0, ha_buf.size() * sizeof(T), ctx.stream()));
          }

          launch_se_dense_attn<T>(ctx, N_wtiles, g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot, (1 + d) * H, d_wt_wloc,
                                  d_wt_qstart, d_wt_qend, d_group_walker, d_group_elec, d_group_q_offsets, d_move_group,
                                  d_dn_qkvga_base[d], d_b_u_all_base, d_dn_qkvga_q[d], d_b_e_q,
                                  da.is_dense_v ? nullptr : projected, da.is_dense_v ? projected : nullptr,
                                  da.has_out_proj ? ha_buf.data() : a_cur.data());
          if (da.has_out_proj) {
            blas::gemm<T>(ctx, ha_buf, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), a_cur, T(1), T(1));
          }

          blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), ha_buf);
          const T* ns_a = cfg.use_layer_norm ? (P + lay.dense_norm_a[d].off) : nullptr;
          se_dense_mlp_res_rmsnorm_kernel<T><<<dm_blks, 128, 0, ctx.stream()>>>(
              Q_c, q0, w0, ne, d_a, dn_cols, 2 * d_qk + d_a, d_group_walker, d_group_elec, d_move_group,
              d_dn_qkvga_base[d], d_dn_qkvga_q[d], ha_buf.data(), P + dm.off_b_a, ns_a, a_cur.data());
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }

      // -----------------------------------------------------------------------
      // Stage B.5: `olr = a_cur @ W_lr` + Exact FP64 Slater (Rank-(R+1) or Direct)
      // -----------------------------------------------------------------------
      prof_mark(ev_b4);
      double* d_signs_q = arena.alloc<double>(Q_c * K);
      double* d_logdets_q = arena.alloc<double>(Q_c * K);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        DeviceArenaScope sl_scope(arena);
        const std::size_t mr_act = K * rank;
        const std::size_t mr_full = k_tot * rank;
        T* d_a_spin = arena.alloc<T>(Q_c * ne * d_a);
        T* d_olr_spin = (save_dst && use_lemma) ? save_dst->d_olr_spin.data() : arena.alloc<T>(Q_c * ne * mr_act);

        se_deinterleave_spins_kernel<T>
            <<<static_cast<unsigned int>((Q_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                Q_c, ne, ns0, s1, ns1, d_a, a_cur.data(), d_a_spin);
        FERMINET_CUDA_LAUNCH_CHECK();

        if (n_ch == 2 && ns0 == ns1 && olr_stride >= 0) {
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, Q_c * ns0, mr_act,
                                        d_a, T(1), d_a_spin, d_a, static_cast<long long>(Q_c * ns0 * d_a),
                                        olr_w0 + k_base * rank, mr_full, olr_stride, T(0), d_olr_spin, mr_act,
                                        static_cast<long long>(Q_c * ns0 * mr_act), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_a_spin + r_off * d_a, Q_c * ns, d_a),
                          ConstDeviceMatrixView<T>(w_lr_ch + k_base * rank, d_a, mr_act, mr_full),
                          DeviceMatrixView<T>(d_olr_spin + r_off * mr_act, Q_c * ns, mr_act));
            r_off += Q_c * ns;
          }
        }
        prof_mark(ev_b5o);

        if (use_lemma) {
          const std::size_t dim = rank + 1;
          const std::size_t ne_pad = (ne & 1u) ? ne : (ne + 1);
          const std::size_t smem_no_minv =
              align_up_se(ne * rank * sizeof(T), 16) + align_up_se(8 * ne * sizeof(T), 16) * 2 +
              align_up_se(8 * dim * dim * sizeof(double), 16) + align_up_se(8 * dim * sizeof(double), 16);
          const std::size_t smem_with_minv =
              smem_no_minv + align_up_se(ne * ne_pad * sizeof(T), 16) + align_up_se(ne * rank * sizeof(T), 16) * 2;
          const bool use_smem_minv = (smem_with_minv + 256 <= max_smem);
          const std::size_t smem_lem = use_smem_minv ? smem_with_minv : smem_no_minv;

          unsigned int* d_direct_cnt = can_direct_smem ? arena.alloc<unsigned int>(1) : nullptr;
          int* d_direct_ql = can_direct_smem ? arena.alloc<int>(Q_c * K) : nullptr;
          int* d_direct_k = can_direct_smem ? arena.alloc<int>(Q_c * K) : nullptr;
          std::uint8_t* d_move_fb = !can_direct_smem ? arena.alloc<std::uint8_t>(Q_c) : nullptr;
          unsigned int* d_move_fb_cnt = !can_direct_smem ? arena.alloc<unsigned int>(1) : nullptr;
          if (can_direct_smem) {
            FERMINET_CUDA_CHECK(cudaMemsetAsync(d_direct_cnt, 0, sizeof(unsigned int), ctx.stream()));
          } else {
            FERMINET_CUDA_CHECK(cudaMemsetAsync(d_move_fb, 0, Q_c * sizeof(std::uint8_t), ctx.stream()));
            FERMINET_CUDA_CHECK(cudaMemsetAsync(d_move_fb_cnt, 0, sizeof(unsigned int), ctx.stream()));
          }
          const double kMaxCLimit = 1.0e5;
          const double kMinPivRatio = 1.0e-8;

          const std::size_t smem_single =
              align_up_se(4 * ne * sizeof(T), 16) + align_up_se(4 * ne * inv_elem_bytes, 16) +
              align_up_se(4 * dim * dim * inv_elem_bytes, 16) + align_up_se(4 * dim * inv_elem_bytes, 16);
          if (max_moves_per_tile <= 4 && (smem_single + 256 <= max_smem)) {
            const unsigned int sm_blks = static_cast<unsigned int>((Q_c * K + 3) / 4);
            auto launch_single = [&](auto rank_tag) {
              constexpr int kR = decltype(rank_tag)::value;
              if (use_df64_inv) {
                auto kernel = se_rank_rp1_lemma_single_move_kernel<T, kR, SeDf64>;
                (void)configure_se_smem<150 + kR, T>(ctx, kernel, smem_single);
                kernel<<<sm_blks, 128, smem_single, ctx.stream()>>>(
                    q0, Q_c, w0, ne, ns0, s1, ns1, K, rank, kMaxCLimit, kMinPivRatio, d_group_walker, d_group_elec,
                    d_move_group, can_direct_smem ? d_det_bad : nullptr, d_Minv_df64, d_Bmat_df64, d_a1e_base, d_P_base,
                    d_env_lr_base, d_signs_base, d_logdets_base, d_da1e_q, d_env_lr_e_q, d_olr_spin, d_direct_cnt,
                    d_direct_ql, d_direct_k, d_move_fb, d_move_fb_cnt, d_signs_q, d_logdets_q);
                FERMINET_CUDA_LAUNCH_CHECK();
              } else {
                auto kernel = se_rank_rp1_lemma_single_move_kernel<T, kR, double>;
                (void)configure_se_smem<130 + kR, T>(ctx, kernel, smem_single);
                kernel<<<sm_blks, 128, smem_single, ctx.stream()>>>(
                    q0, Q_c, w0, ne, ns0, s1, ns1, K, rank, kMaxCLimit, kMinPivRatio, d_group_walker, d_group_elec,
                    d_move_group, can_direct_smem ? d_det_bad : nullptr, d_Minv_f64, d_Bmat_f64, d_a1e_base, d_P_base,
                    d_env_lr_base, d_signs_base, d_logdets_base, d_da1e_q, d_env_lr_e_q, d_olr_spin, d_direct_cnt,
                    d_direct_ql, d_direct_k, d_move_fb, d_move_fb_cnt, d_signs_q, d_logdets_q);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
            };
            if (rank == 16)
              launch_single(std::integral_constant<int, 16>{});
            else
              launch_single(std::integral_constant<int, 0>{});
          } else {
            const double walker_max_c = std::is_same_v<T, float> ? 1.0e2 : kMaxCLimit;
            const double walker_min_piv = std::is_same_v<T, float> ? 1.0e-3 : kMinPivRatio;
            const dim3 wt_grid(static_cast<unsigned int>(K), static_cast<unsigned int>(N_wtiles));
            auto launch_lemma = [&](auto rank_tag, auto smem_tag) {
              constexpr int kR = decltype(rank_tag)::value;
              constexpr bool kM = decltype(smem_tag)::value;
              if (use_df64_inv) {
                auto kernel = se_rank_rp1_lemma_walker_kernel<T, kR, kM, SeDf64>;
                (void)configure_se_smem<170 + kR * 2 + (kM ? 1 : 0), T>(ctx, kernel, smem_lem);
                kernel<<<wt_grid, 256, smem_lem, ctx.stream()>>>(
                    N_wtiles, q0, Q_c, ne, ns0, s1, ns1, K, rank, walker_max_c, walker_min_piv, d_wt_wloc, d_wt_qstart,
                    d_wt_qend, d_group_elec, d_move_group, can_direct_smem ? d_det_bad : nullptr, d_Minv_df64,
                    d_Bmat_df64, d_a1e_base, d_P_base, d_env_lr_base, d_signs_base, d_logdets_base, d_da1e_q,
                    d_env_lr_e_q, d_olr_spin, d_direct_cnt, d_direct_ql, d_direct_k, d_move_fb, d_move_fb_cnt,
                    d_signs_q, d_logdets_q);
                FERMINET_CUDA_LAUNCH_CHECK();
              } else {
                auto kernel = se_rank_rp1_lemma_walker_kernel<T, kR, kM, double>;
                (void)configure_se_smem<100 + kR * 2 + (kM ? 1 : 0), T>(ctx, kernel, smem_lem);
                kernel<<<wt_grid, 256, smem_lem, ctx.stream()>>>(
                    N_wtiles, q0, Q_c, ne, ns0, s1, ns1, K, rank, walker_max_c, walker_min_piv, d_wt_wloc, d_wt_qstart,
                    d_wt_qend, d_group_elec, d_move_group, can_direct_smem ? d_det_bad : nullptr, d_Minv_f64,
                    d_Bmat_f64, d_a1e_base, d_P_base, d_env_lr_base, d_signs_base, d_logdets_base, d_da1e_q,
                    d_env_lr_e_q, d_olr_spin, d_direct_cnt, d_direct_ql, d_direct_k, d_move_fb, d_move_fb_cnt,
                    d_signs_q, d_logdets_q);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
            };
            if (rank == 16) {
              if (use_smem_minv)
                launch_lemma(std::integral_constant<int, 16>{}, std::true_type{});
              else
                launch_lemma(std::integral_constant<int, 16>{}, std::false_type{});
            } else {
              if (use_smem_minv)
                launch_lemma(std::integral_constant<int, 0>{}, std::true_type{});
              else
                launch_lemma(std::integral_constant<int, 0>{}, std::false_type{});
            }
          }

          if (can_direct_smem) {
            unsigned int* stg_cnt = ctx.staging_ptr<unsigned int>(1);
            FERMINET_CUDA_CHECK(
                cudaMemcpyAsync(stg_cnt, d_direct_cnt, sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
            const std::size_t n_direct = static_cast<std::size_t>(stg_cnt[0]);
            if (n_direct > 0) {
              (void)configure_se_smem<4, T>(ctx, se_direct_flagged_slater_kernel<T>, smem_direct_slater);
              se_direct_flagged_slater_kernel<T>
                  <<<static_cast<unsigned int>(n_direct), 256, smem_direct_slater, ctx.stream()>>>(
                      n_direct, q0, w0, Q_c, ne, ns0, s1, ns1, K, rank, d_direct_ql, d_direct_k, d_group_walker,
                      d_group_elec, d_move_group, d_a1e_base, d_env_lr_base, v_active, d_da1e_q, d_env_lr_e_q,
                      d_olr_spin, d_signs_q, d_logdets_q);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
          } else {
            unsigned int* stg_mfb_cnt = ctx.staging_ptr<unsigned int>(1);
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg_mfb_cnt, d_move_fb_cnt, sizeof(unsigned int),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
            if (stg_mfb_cnt[0] > 0) {
              std::vector<std::uint8_t> h_move_fb(Q_c, 0);
              std::uint8_t* stg_mfb = ctx.staging_ptr<std::uint8_t>(Q_c);
              FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg_mfb, d_move_fb, Q_c * sizeof(std::uint8_t),
                                                  cudaMemcpyDeviceToHost, ctx.stream()));
              ctx.synchronize();
              std::copy_n(stg_mfb, Q_c, h_move_fb.data());
              for (std::size_t g = g0; g < g1; ++g) {
                const std::size_t wl = static_cast<std::size_t>(h_gw[g]) - w0;
                if (any_walker_fb && h_walker_fb[wl] != 0)
                  continue;
                for (int q = h_gq[g]; q < h_gq[g + 1]; ++q) {
                  const std::size_t ql = static_cast<std::size_t>(q) - q0;
                  if (h_move_fb[ql] != 0)
                    h_fb_moves.push_back(q);
                }
              }
            }
          }
        } else if (ne <= 4) {
          const std::size_t n_qk = Q_c * K;
          se_direct_tiny4_slater_kernel<T><<<static_cast<unsigned int>((n_qk + 255) / 256), 256, 0, ctx.stream()>>>(
              Q_c, q0, w0, ne, ns0, s1, ns1, K, rank, d_group_walker, d_group_elec, d_move_group, d_a1e_base,
              d_env_lr_base, v_active, d_da1e_q, d_env_lr_e_q, d_olr_spin, d_signs_q, d_logdets_q);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          const std::size_t smem_small_1 =
              align_up_se(4 * ne * ne * sizeof(double), 16) + align_up_se(4 * ne * sizeof(double), 16);
          if (max_moves_per_tile == 1 &&
              configure_se_smem<6, T>(ctx, se_direct_small_slater_single_move_kernel<T>, smem_small_1)) {
            const unsigned int sm_blks = static_cast<unsigned int>((Q_c * K + 3) / 4);
            se_direct_small_slater_single_move_kernel<T><<<sm_blks, 128, smem_small_1, ctx.stream()>>>(
                q0, w0, Q_c, ne, ns0, s1, ns1, K, rank, d_group_walker, d_group_elec, d_move_group, d_a1e_base,
                d_env_lr_base, v_active, d_da1e_q, d_env_lr_e_q, d_olr_spin, d_signs_q, d_logdets_q);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            const dim3 sl_grid(static_cast<unsigned int>(G_c), static_cast<unsigned int>(K));
            const std::size_t smem_small =
                align_up_se(ne * ne * sizeof(double)) + align_up_se(rank * ne * sizeof(double)) +
                align_up_se(ne * rank * sizeof(T)) + align_up_se(4 * ne * ne * sizeof(double)) +
                align_up_se(4 * ne * sizeof(double));
            (void)configure_se_smem<5, T>(ctx, se_direct_small_slater_kernel<T>, smem_small);
            se_direct_small_slater_kernel<T><<<sl_grid, 128, smem_small, ctx.stream()>>>(
                g0, G_c, q0, w0, Q_c, ne, ns0, s1, ns1, K, rank, d_group_walker, d_group_elec, d_group_q_offsets,
                d_a1e_base, d_env_lr_base, v_active, d_da1e_q, d_env_lr_e_q, d_olr_spin, d_signs_q, d_logdets_q);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }

        // Mark Stage B slot valid (all buffers were written directly in-place — ZERO D2D copies!)
        if (save_dst) {
          save_dst->B = B;
          save_dst->Q_saved = Q_c;
          save_dst->ne = ne;
          save_dst->n_dense = n_dense;
          save_dst->h0 = cur_h0;
          save_dst->h1 = cur_h1;
          save_dst->valid = true;
        }
        prof_mark(ev_b5s);
      }

      // Stage B.6: Combine LogSumExp + Jastrow + state_scale
      se_combine_logsumexp_kernel<T><<<static_cast<unsigned int>((Q_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          Q_c, q0, w0, K, d_group_walker, d_move_group, d_walker_fallback, d_signs_q, d_logdets_q, d_j_tot_q, s_scale,
          lay.has_det_weights ? P + lay.off_det_log_weights + k_base : nullptr, d_sign_out, d_log_abs_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      prof_mark(ev_b6);

      g0 = g1;
    }

    if (prof_se) {
      ctx.synchronize();
      std::fprintf(stderr,
                   "[PROF-SE %s B=%zu ne=%zu Q=%zu] diff=%.2f wb=%.2f ref=%.2f(n=%zu) stA=%.2f | "
                   "B1=%.2f B2=%.2f B3=%.2f B4=%.2f B5o=%.2f B5s=%.2f B6=%.2f | tot=%.2f ms\n",
                   prof_hit, B, ne, total_moves, prof_ms(ev_t0, ev_diff), prof_ms(ev_diff, ev_wb),
                   prof_ms(ev_wb, ev_ref), prof_n_ref, prof_ms(ev_diff, ev_sta), prof_ms(ev_b0, ev_b1),
                   prof_ms(ev_b1, ev_b2), prof_ms(ev_b2, ev_b3), prof_ms(ev_b3, ev_b4), prof_ms(ev_b4, ev_b5o),
                   prof_ms(ev_b5o, ev_b5s), prof_ms(ev_b5s, ev_b6), prof_ms(ev_t0, ev_b6));
      prof_mark(ev_t0);
    }

    // Evaluate any singular / ill-conditioned fallback moves via exact full `eval_log_psi_batch`
    if (!h_fb_moves.empty()) {
      const std::size_t n_fb = h_fb_moves.size();
      stats.se_fallback_moves += n_fb;
      constexpr std::size_t kFbChunk = 4096;
      for (std::size_t off = 0; off < n_fb; off += kFbChunk) {
        const std::size_t cnt = std::min(kFbChunk, n_fb - off);
        DeviceArenaScope fb_scope(arena);
        int* d_fb_idx = arena.alloc<int>(cnt);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_fb_idx, h_fb_moves.data() + off, cnt * sizeof(int),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        T* d_R_fb = arena.alloc<T>(cnt * D);
        T* d_s_fb = arena.alloc<T>(cnt);
        T* d_la_fb = arena.alloc<T>(cnt);
        se_build_fallback_R_kernel<T><<<static_cast<unsigned int>((cnt * D + 255) / 256), 256, 0, ctx.stream()>>>(
            cnt, ne, d_fb_idx, d_group_walker, d_group_elec, d_move_group, d_R_base, d_move_pos_3, d_R_fb);
        FERMINET_CUDA_LAUNCH_CHECK();
        eval_log_psi_fallback_fn(ctx, cnt, d_R_fb, d_s_fb, d_la_fb);
        se_scatter_fallback_out_kernel<T><<<static_cast<unsigned int>((cnt + 255) / 256), 256, 0, ctx.stream()>>>(
            cnt, d_fb_idx, d_s_fb, d_la_fb, d_sign_out, d_log_abs_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    g_cursor = g_w_end;
  }
}

}  // namespace ferminet::cuda::nf_se
