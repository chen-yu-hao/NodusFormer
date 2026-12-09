#pragma once

#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
  if constexpr (std::is_same_v<T, float>) return fmaf(a, b, c);
  else return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T se_exp(T x) {
  if constexpr (std::is_same_v<T, float>) return expf(x);
  else return exp(x);
}

template <typename T>
__device__ __forceinline__ T se_tanh(T x) {
  if constexpr (std::is_same_v<T, float>) return tanhf(x);
  else return tanh(x);
}

template <typename T>
__device__ __forceinline__ T se_sqrt(T x) {
  if constexpr (std::is_same_v<T, float>) return sqrtf(x);
  else return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T se_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>) return rsqrtf(x);
  else return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T se_fabs(T x) {
  if constexpr (std::is_same_v<T, float>) return fabsf(x);
  else return fabs(x);
}

template <typename T>
__device__ __forceinline__ T se_log(T x) {
  if constexpr (std::is_same_v<T, float>) return logf(x);
  else return log(x);
}

template <typename T>
__device__ __forceinline__ T se_log1p(T x) {
  if constexpr (std::is_same_v<T, float>) return log1pf(x);
  else return log1p(x);
}

template <typename T>
__device__ __forceinline__ T se_fmax(T a, T b) {
  if constexpr (std::is_same_v<T, float>) return fmaxf(a, b);
  else return fmax(a, b);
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
    if (other > val) val = other;
  }
  return val;
}

__device__ __forceinline__ void atomic_add_f64_se(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 600)
  atomicAdd(addr, val);
#else
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

__device__ __forceinline__ std::size_t upair_index_se(std::size_t a,
                                                      std::size_t b,
                                                      std::size_t ne) {
  return (a * (2 * ne - 1 - a)) / 2 + (b - a - 1);
}

__device__ __forceinline__ void unpack_upair_se(std::size_t p,
                                                std::size_t ne,
                                                std::size_t& i_out,
                                                std::size_t& j_out) {
  nf_attn_fast::unpack_upair_fast_dev(p, ne, i_out, j_out);
}

__host__ __device__ __forceinline__ std::size_t align_up_se(std::size_t x, std::size_t a = 8) {
  return (x + (a - 1)) & ~(a - 1);
}

template <int KernelTag, typename T, typename KernelFn>
inline void configure_se_smem(int device_id,
                              KernelFn kernel,
                              std::size_t smem_bytes,
                              std::size_t default_smem,
                              cudaStream_t stream) {
  int cur_dev = -1;
  if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != device_id) {
    FERMINET_CUDA_CHECK(cudaSetDevice(device_id));
  }

  static std::mutex s_mu;
  static std::vector<std::size_t> s_max_dyn_per_dev;
  static std::vector<std::size_t> s_static_smem_per_dev;
  static std::vector<bool> s_carveout_set;
  const std::size_t dev_idx = static_cast<std::size_t>(std::max(device_id, 0));
  {
    std::lock_guard<std::mutex> lk(s_mu);
    if (dev_idx < s_carveout_set.size() && s_carveout_set[dev_idx]) {
      const std::size_t def_dyn =
          (default_smem > s_static_smem_per_dev[dev_idx])
              ? (default_smem - s_static_smem_per_dev[dev_idx])
              : 0;
      if (smem_bytes <= def_dyn || smem_bytes <= s_max_dyn_per_dev[dev_idx]) {
        return;
      }
    }
  }

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||
      cap != cudaStreamCaptureStatusNone) {
    return;
  }

  std::lock_guard<std::mutex> lk(s_mu);
  if (dev_idx >= s_carveout_set.size()) {
    s_carveout_set.resize(dev_idx + 1, false);
    s_static_smem_per_dev.resize(dev_idx + 1, 0);
    s_max_dyn_per_dev.resize(dev_idx + 1, 0);
  }
  if (!s_carveout_set[dev_idx]) {
    cudaFuncAttributes attr{};
    FERMINET_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    s_static_smem_per_dev[dev_idx] = attr.sharedSizeBytes;
    (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    s_carveout_set[dev_idx] = true;
  }
  const std::size_t def_dyn =
      (default_smem > s_static_smem_per_dev[dev_idx])
          ? (default_smem - s_static_smem_per_dev[dev_idx])
          : 0;
  if (smem_bytes > def_dyn && smem_bytes > s_max_dyn_per_dev[dev_idx]) {
    FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    s_max_dyn_per_dev[dev_idx] = smem_bytes;
  }
}

template <typename T>
__device__ __forceinline__ void rbf_shell_params_se(int m, T& mu, T& inv_sig2) {
  switch (m) {
    case 0:  { constexpr T s = T(0.25); mu = T(0.30); inv_sig2 = T(1) / (s * s); break; }
    case 1:  { constexpr T s = T(0.28); mu = T(0.50); inv_sig2 = T(1) / (s * s); break; }
    case 2:  { constexpr T s = T(0.32); mu = T(0.75); inv_sig2 = T(1) / (s * s); break; }
    case 3:  { constexpr T s = T(0.38); mu = T(1.05); inv_sig2 = T(1) / (s * s); break; }
    case 4:  { constexpr T s = T(0.45); mu = T(1.40); inv_sig2 = T(1) / (s * s); break; }
    case 5:  { constexpr T s = T(0.52); mu = T(1.80); inv_sig2 = T(1) / (s * s); break; }
    case 6:  { constexpr T s = T(0.62); mu = T(2.30); inv_sig2 = T(1) / (s * s); break; }
    case 7:  { constexpr T s = T(0.72); mu = T(2.90); inv_sig2 = T(1) / (s * s); break; }
    case 8:  { constexpr T s = T(0.85); mu = T(3.60); inv_sig2 = T(1) / (s * s); break; }
    case 9:  { constexpr T s = T(1.00); mu = T(4.40); inv_sig2 = T(1) / (s * s); break; }
    case 10: { constexpr T s = T(1.15); mu = T(5.40); inv_sig2 = T(1) / (s * s); break; }
    default: { constexpr T s = T(1.35); mu = T(6.60); inv_sig2 = T(1) / (s * s); break; }
  }
}

template <typename T>
__device__ __forceinline__ T eval_rbf_single_se(int k, T u) {
  if (k == 0) return T(1);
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
  if (m == 1) return T(1) / q;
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
  if (idx >= kPairFeatDim * h_tot) return;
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
__global__ void se_cast_to_f64_kernel(std::size_t n, const T* src, double* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = static_cast<double>(src[idx]);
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
  if (bi >= B_c * ne) return;
  const std::size_t i = bi % ne;
  T* dst_row = feat_out + bi * d_in;
  dst_row[d1] = d_spins[i];
  if (na == 0) return;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  for (std::size_t I = 0; I < na; ++I) {
    const T* aI = d_atoms + I * 3;
    const T ux = rix - aI[0];
    const T uy = riy - aI[1];
    const T uz = riz - aI[2];
    const T r = se_sqrt(ux * ux + uy * uy + uz * uz);
    if (r_ae_out != nullptr) r_ae_out[bi * na + I] = r;
    T* dst = dst_row + I * 4;
    if (!rescale_inputs) {
      dst[0] = r;
      dst[1] = ux;
      dst[2] = uy;
      dst[3] = uz;
    } else {
      const T s = se_rescale_s_dev<T>(r);
      dst[0] = se_log1p(r);
      dst[1] = ux * s;
      dst[2] = uy * s;
      dst[3] = uz * s;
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
  if (ql >= Q_c) return;
  const std::size_t q = q0 + ql;
  const int g = d_move_group[q];
  const int e = d_group_elec[g];
  T* dst_row = feat_out + ql * d_in;
  dst_row[d1] = d_spins[e];
  if (na == 0) return;
  const T* ri = d_move_pos_3 + q * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  for (std::size_t I = 0; I < na; ++I) {
    const T* aI = d_atoms + I * 3;
    const T ux = rix - aI[0];
    const T uy = riy - aI[1];
    const T uz = riz - aI[2];
    const T r = se_sqrt(ux * ux + uy * uy + uz * uz);
    if (r_ae_out != nullptr) r_ae_out[ql * na + I] = r;
    T* dst = dst_row + I * 4;
    if (!rescale_inputs) {
      dst[0] = r;
      dst[1] = ux;
      dst[2] = uy;
      dst[3] = uz;
    } else {
      const T s = se_rescale_s_dev<T>(r);
      dst[0] = se_log1p(r);
      dst[1] = ux * s;
      dst[2] = uy * s;
      dst[3] = uz * s;
    }
  }
}

template <typename T>
__global__ void se_tanh_bias_kernel(const T* lin,
                                    const T* bias,
                                    T* out,
                                    std::size_t rows,
                                    std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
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
  if (row >= rows || C == 0) return;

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
    if (norm_scale == nullptr) return;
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
      if (norm_scale != nullptr) ms = se_fma(pre, pre, ms);
    }
    if (norm_scale == nullptr) return;
    const T s = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      out[base + c] = norm_scale[c] * out[base + c] * s;
    }
  }
}

template <typename T>
__global__ void se_rmsnorm_warp_kernel(const T* X,
                                       const T* scale,
                                       T* Y,
                                       std::size_t rows,
                                       std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (row >= rows || C == 0) return;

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
  if (up_tot >= B_c * n_upairs) return;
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

// Base attention kernel (1 warp per `(b, h, i)`), optionally writing exact logits `logits_out[b, h, i, j]`.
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
                                           std::size_t v_ld) {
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

  const std::size_t d_v = H * v_dim;
  const T* qi_g = Q + (b * ne + i) * q_ld + h * qk_dim;
  if (qk_dim <= 32 && static_cast<std::size_t>(lane) < qk_dim) {
    s_qi[w][lane] = qi_g[lane];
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
    if (qk_dim <= 32) {
      for (std::size_t m = 0; m < qk_dim; ++m) z = se_fma(s_qi[w][m], kj[m], z);
    } else {
      for (std::size_t m = 0; m < qk_dim; ++m) z = se_fma(qi_g[m], kj[m], z);
    }
    if (logits_out != nullptr) {
      logits_out[((b * H + h) * ne + i) * ne + j] = z;
    }
    s_w[j] = z;
    if (z > max_z) max_z = z;
  }
  max_z = warp_max_se<T>(max_z);

  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = se_exp(s_w[j] - max_z);
    s_w[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_se<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    s_w[j] *= inv_s;
  }
  __syncwarp();

  T* oi = out + (b * ne + i) * d_v + h * v_dim;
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
      oi[sub_lane] = accum_out ? (oi[sub_lane] + acc) : acc;
    }
  } else {
    for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
      T acc = accum_out ? oi[d] : T(0);
      for (std::size_t j = 0; j < ne; ++j) {
        acc = se_fma(s_w[j], V[(b * ne + j) * v_ld + h * v_dim + d], acc);
      }
      oi[d] = acc;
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
  if (idx >= B_c * ne * d_in) return;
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
  if (idx >= B_c * ne * mr_act) return;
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
  T ev = T(1);
  if (!null_lr) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + bi * na;
    ev = T(0);
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * mr_full + col_full;
      ev = se_fma(pi[pm], se_exp(-sig[pm] * r_ae[I]), ev);
    }
  }
  const std::size_t dst = ((b * K + k) * ne + ig) * rank + r;
  env_lr_out[dst] = ev;
  if (plr_out != nullptr) plr_out[dst] = lv * ev;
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
  if (idx >= B_c * K * ne * ne) return;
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
  const T lv = o1_spin[src_row * m1_act + col_act] + (bias != nullptr ? bias[col_full] : T(0));
  T ev = T(1);
  if (!null_1e) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + (b * ne + ig) * na;
    ev = T(0);
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * m1_full + col_full;
      ev = se_fma(pi[pm], se_exp(-sig[pm] * r_ae[I]), ev);
    }
  }
  const T a1e_val = lv * ev;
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
  if (m >= M_mats) return;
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
    if (av > loc_max_a) loc_max_a = av;
  }
  loc_max_a = warp_max_se<double>(loc_max_a);
  if (lane == 0) s_max[warp_id] = loc_max_a;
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
      if (s_max[w] > ma) ma = s_max[w];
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
      for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) dst[i] = 0.0;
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
    if (tid == 0 && diag < 0.0) *s_sign = -(*s_sign);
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
  if (lane == 0) s_max[warp_id] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w) s += s_max[w];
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
      if (av > loc_max_inv) loc_max_inv = av;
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
      if (s_max[w] > mi) mi = s_max[w];
      any_b |= s_idx[w];
    }
    const double ld = logdets_out[m];
    const bool bad = (any_b != 0) || !isfinite(ld) || (s_max_a_final * mi > cond_limit);
    det_bad_out[m] = bad ? 1 : 0;
  }
}

// Large-matrix (`ne > 79`) cuBLAS FP64 LU + inverse helpers
static __global__ void se_transpose_f64_kernel(std::size_t n,
                                        const double* src,
                                        double* dst,
                                        const double* signs_opt) {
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
  if (m >= count) return;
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
  if (m >= count) return;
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
    if ((pivot[i] != i + 1) != (diag < 0.0)) sign = -sign;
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
  for (int i = threadIdx.x; i < n; i += blockDim.x) rows[i] = i;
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
  if (m >= M_mats) return;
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
    if (!isfinite(va) || !isfinite(vi)) nb = 1;
    else {
      if (fabs(va) > ma) ma = fabs(va);
      if (fabs(vi) > mi) mi = fabs(vi);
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
      if (s_ma[w] > gma) gma = s_ma[w];
      if (s_mi[w] > gmi) gmi = s_mi[w];
      gb |= s_nb[w];
    }
    const bool bad = (signs[m] == 0.0) || !isfinite(logdets[m]) || (gb != 0) ||
                     (gma * gmi > cond_limit);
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
  if (M_mats == 0) return;
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t smem_need = 640 + 2 * ne * ne * sizeof(double);
  if (ne <= 79 && smem_need + 256 <= max_smem) {
    configure_se_smem<0, double>(ctx.device_id(), se_block_slogdet_inv_cond_f64_kernel,
                                 smem_need, def_smem, ctx.stream());
    se_block_slogdet_inv_cond_f64_kernel<<<static_cast<unsigned int>(M_mats), 256, smem_need,
                                           ctx.stream()>>>(
        M_mats, ne, d_M_f64, cond_limit, d_signs, d_logdets, d_Minv_f64, d_det_bad);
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
      se_transpose_f64_kernel<<<dim3(tiles, tiles, cnt), block, 0, ctx.stream()>>>(
          ne, src + off * nn, dst + off * nn, s_mask ? s_mask + off : nullptr);
    }
  };

  transpose(d_M_f64, lu, nullptr);
  const unsigned int blks = static_cast<unsigned int>((M_mats + 127) / 128);
  se_make_ptrs_kernel<<<blks, 128, 0, ctx.stream()>>>(M_mats, nn, lu, lu_ptrs, solved, inv_ptrs);
  FERMINET_CUBLAS_CHECK(cublasDgetrfBatched(ctx.cublas(), dim, lu_ptrs, dim, pivots, info,
                                           static_cast<int>(M_mats)));
  se_slogdet_from_cublas_lu_kernel<<<blks, 128, 0, ctx.stream()>>>(
      M_mats, dim, lu, pivots, info, d_signs, d_logdets);
  se_make_inv_rhs_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
      dim, pivots, d_signs, perm, solved);
  const double one = 1.0;
  FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
      ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
      dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim, static_cast<int>(M_mats)));
  FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(
      ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
      dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim, static_cast<int>(M_mats)));
  transpose(solved, d_Minv_f64, d_signs);
  se_check_cond_f64_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
      M_mats, nn, d_M_f64, d_Minv_f64, d_signs, d_logdets, cond_limit, d_det_bad);
}

static __global__ void se_reduce_walker_fallback_kernel(std::size_t B_c,
                                                 std::size_t K,
                                                 const std::uint8_t* det_bad,
                                                 std::uint8_t* walker_fb_out) {
  const std::size_t w = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (w >= B_c) return;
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
                                                double nj_alpha,
                                                const T* d_R,
                                                const T* z_u_mat,
                                                bool add_simple_ee,
                                                int n_alpha,
                                                const T* p_ee_par,
                                                const T* p_ee_anti,
                                                double* j_tot_out,
                                                double* j_e_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c) return;
  const int tid = static_cast<int>(threadIdx.x);

  extern __shared__ double s_je[];
  __shared__ double s_w[4];
  const bool use_smem_je = (ne <= 256);
  if (use_smem_je) {
    for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128) s_je[e] = 0.0;
  } else {
    for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128) j_e_out[b * ne + e] = 0.0;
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
      const T gd = static_cast<T>(nj_scale) / (T(1) + static_cast<T>(nj_alpha) * u_sq);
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
  if ((tid & 31) == 0) s_w[tid >> 5] = sum_tot;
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
  if (idx >= n_rows * cols) return;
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
  if (idx >= Q_c * total_per_q) return;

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
    const T lv = o1_src[slot * m1_act + off] + (bias != nullptr ? bias[col_full] : T(0));
    T ev = T(1);
    if (!null_1e) {
      const T* pi = ch1 ? e1_pi1 : e1_pi0;
      const T* sig = ch1 ? e1_sig1 : e1_sig0;
      ev = T(0);
      for (std::size_t I = 0; I < na; ++I) {
        const std::size_t pm = I * m1_full + col_full;
        ev = se_fma(pi[pm], se_exp(-sig[pm] * r_ae[I]), ev);
      }
    }
    const T val = lv * ev;
    da1e_or_a1e_out[ql * m1_act + off] = val;
  } else {
    const std::size_t roff = off - m1_act;
    const std::size_t k = roff / rank;
    const std::size_t r = roff % rank;
    const std::size_t col_full = (k_base + k) * rank + r;
    T ev = T(1);
    if (!null_lr) {
      const T* pi = ch1 ? lr_pi1 : lr_pi0;
      const T* sig = ch1 ? lr_sig1 : lr_sig0;
      ev = T(0);
      for (std::size_t I = 0; I < na; ++I) {
        const std::size_t pm = I * mr_full + col_full;
        ev = se_fma(pi[pm], se_exp(-sig[pm] * r_ae[I]), ev);
      }
    }
    env_lr_e_out[ql * mr_act + roff] = ev;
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
                                                      T nj_alpha,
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
  if (g_loc >= G_c) return;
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
  const double j_base_excl =
      (d_j_tot_base != nullptr ? d_j_tot_base[w_loc] : 0.0) -
      (d_j_e_base != nullptr ? d_j_e_base[w_loc * ne + e] : 0.0);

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
      T* b_dst = (h_tot > 0) ? (b_e_q_out + (ql * ne + j) * h_tot) : nullptr;
      if (j == e) {
        for (std::size_t c = 0; c < h_tot; ++c) b_dst[c] = T(0);
        continue;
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
            const T ue_c = u_m[c];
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
            const T ue_c = u_m[c];
            const T uj_c = uj[c];
            const T us = T(0.5) * (ue_c + uj_c);
            const T df = ue_c - uj_c;
            const T ud = T(0.5) * df * df;
            h_acc = se_fma(us, s_w1[(kPairFeatDim + c) * d_h + k], h_acc);
            h_acc = se_fma(ud, s_w1[(kPairFeatDim + d_u + c) * d_h + k], h_acc);
          }
          z = se_fma(se_tanh(h_acc), s_w2[k], z);
        }
        const T gd = nj_scale / (T(1) + nj_alpha * u_sq);
        j_lane += static_cast<double>(gd * se_tanh(z));
      }

      if (add_simple_ee) {
        const double r = static_cast<double>(se_sqrt(u_sq));
        const bool same_sp = ((static_cast<int>(j) < n_alpha) == e_up);
        j_lane += same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
      }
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
  if (qj >= Q_c * ne) return;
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
    for (std::size_t c = 0; c < kPairFeatDim; ++c) pf_dst[c] = T(0);
    if (pc_dst != nullptr) {
      for (std::size_t c = 0; c < pair_in; ++c) pc_dst[c] = T(0);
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
  for (std::size_t c = 0; c < kPairFeatDim; ++c) pf_dst[c] = T(0);
  for (int m = 0; m < 16; ++m) pf_dst[off + static_cast<std::size_t>(m)] = rbf[m];
  if (pc_dst != nullptr) {
    for (std::size_t c = 0; c < kPairFeatDim; ++c) pc_dst[c] = pf_dst[c];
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
                                              T nj_alpha,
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
  if (ql >= Q_c) return;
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
    if (j == e) continue;
    const T* rj = d_R_c + (w_loc * ne + j) * 3;
    const T vx = rj[0] - rex;
    const T vy = rj[1] - rey;
    const T vz = rj[2] - rez;
    const T u_sq = vx * vx + vy * vy + vz * vz;
    if (z_e_mat != nullptr) {
      const T gd = nj_scale / (T(1) + nj_alpha * u_sq);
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
    const double base_excl =
        (d_j_tot_base != nullptr ? d_j_tot_base[w_loc] : 0.0) -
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
                                               T* a_out) {
  const std::size_t g_loc = static_cast<std::size_t>(blockIdx.x);
  if (g_loc >= G_c) return;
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
    if constexpr (kCacheKV) return s_V[j * d_a + c];
    else return qkv_w[j * l0_cols + 2 * d_qk + c];
  };
  auto get_K = [&](std::size_t j, std::size_t c) -> T {
    if constexpr (kCacheKV) return s_K[j * d_qk + c];
    else return qkv_w[j * l0_cols + d_qk + c];
  };

  for (std::size_t i = static_cast<std::size_t>(wid); i < ne; i += 4) {
    if (i != e) {
      // Load Q_0[w_loc, i] ONCE for this row
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_qk; c += 32) {
        s_qi[c] = qkv_w[i * l0_cols + c];
      }
      __syncwarp();

      // Precompute exact zero-cancellation (m_excl, S_excl, O_excl) over j != e ONCE for all moves in group!
      for (std::size_t h = 0; h < H; ++h) {
        const T* z_row = logits_w + (h * ne + i) * ne;
        T m_ex = se_neg_inf<T>();
        for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
          if (j != e) {
            const T z = z_row[j];
            if (z > m_ex) m_ex = z;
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
              if (j != e) acc = se_fma(s_w[j], get_V(j, vc), acc);
            }
          }
          acc += __shfl_xor_sync(kFullMask, acc, 16);
          if (sub_id == 0 && sub_lane < v_dim) s_O[h * v_dim + sub_lane] = acc;
        } else {
          for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
            const std::size_t vc = h * v_dim + d;
            T acc = T(0);
            for (std::size_t j = 0; j < ne; ++j) {
              if (j != e) acc = se_fma(s_w[j], get_V(j, vc), acc);
            }
            s_O[vc] = acc;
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
        if (d_a <= 128) {
          T a_reg[4];
          T ms = T(0);
#pragma unroll
          for (int rk = 0; rk < 4; ++rk) {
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
              if (d_norm_a0_opt != nullptr) ms = se_fma(av, av, ms);
              else dst[c] = av;
            }
          }
          if (d_norm_a0_opt != nullptr) {
            const T sc = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(d_a) + static_cast<T>(kRmsNormEps));
#pragma unroll
            for (int rk = 0; rk < 4; ++rk) {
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
            if (d_norm_a0_opt != nullptr) ms = se_fma(av, av, ms);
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
              for (std::size_t m = 0; m < qk_dim; ++m) z = se_fma(s_qi[hq + m], k_q[hq + m], z);
            } else {
              for (std::size_t m = 0; m < qk_dim; ++m) z = se_fma(s_qi[hq + m], get_K(j, hq + m), z);
            }
            s_w[j] = z;
            if (z > max_z) max_z = z;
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
            if (sub_id == 0 && sub_lane < v_dim) s_O[h * v_dim + sub_lane] = acc;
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
                                             T* a_inout) {
  const std::size_t g_loc = static_cast<std::size_t>(blockIdx.x);
  const std::size_t h = static_cast<std::size_t>(blockIdx.y);
  if (g_loc >= G_c || h >= H) return;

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
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * v_dim; idx += 128) {
    const std::size_t j = idx / v_dim;
    const std::size_t d = idx % v_dim;
    s_V[idx] = base_w[j * dn_cols + 2 * d_qk + h * v_dim + d];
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
    for (std::size_t d = static_cast<std::size_t>(tid); d < v_dim; d += 128) {
      s_V[e * v_dim + d] = q_row[2 * d_qk + h * v_dim + d];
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
      const T* qa_i = d_qa_q + (ql * ne + i) * d_qk + h * qk_dim;
      const T* gwq_i = s_gWq + i * qk_dim;

      T qi_r[kQkSpec > 0 ? kQkSpec : 1];
      if constexpr (kQkSpec > 0) {
#pragma unroll
        for (int m = 0; m < kQkSpec; ++m) qi_r[m] = qa_i[m] + gwq_i[m];
      }

      T max_z = se_neg_inf<T>();
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
        T z = T(0);
        if constexpr (kSmemB) {
          z = s_B[i * ne + j];
        } else if (j != i) {
          if (i == e) z = bq_glob ? bq_glob[j * h_tot + h_col] : T(0);
          else if (j == e) z = bq_glob ? bq_glob[i * h_tot + h_col] : T(0);
          else if (bu_w_glob != nullptr) {
            const std::size_t a = (i < j) ? i : j;
            const std::size_t b_e = (i < j) ? j : i;
            z = bu_w_glob[upair_index_se(a, b_e, ne) * h_tot + h_col];
          }
        }
        const T* kj = s_K + j * qk_dim;
        if constexpr (kQkSpec > 0) {
#pragma unroll
          for (int m = 0; m < kQkSpec; ++m) z = se_fma(qi_r[m], kj[m], z);
        } else {
          for (std::size_t m = 0; m < qk_dim; ++m) z = se_fma(qa_i[m] + gwq_i[m], kj[m], z);
        }
        s_w[j] = z;
        if (z > max_z) max_z = z;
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
      if constexpr (kVSpec > 0 && kVSpec <= 16) {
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
    if (ql + 1 < q_end) __syncthreads();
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
  if (wt >= N_wtiles || h >= H) return;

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
      const int n_r = static_cast<int>((ne - i0 < static_cast<std::size_t>(kRows)) ? (ne - i0) : static_cast<std::size_t>(kRows));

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
          qi[0] = q03.x; qi[1] = q03.y; qi[2] = q03.z; qi[3] = q03.w;
          qi[4] = q47.x; qi[5] = q47.y; qi[6] = q47.z; qi[7] = q47.w;
        } else {
#pragma unroll
          for (int m = 0; m < 8; ++m) qi[m] = s_q[r * 8 + m];
        }
        const T b_ie = (bq != nullptr && i != e) ? bq[i * h_tot + h_col] : T(0);
        T z0 = se_neg_inf<T>();
        if (v0) {
          z0 = (i == e) ? bq_j0 : ((j0 == e) ? b_ie : s_B[(i << 6) + j0]);
#pragma unroll
          for (int m = 0; m < 8; ++m) z0 = se_fma(qi[m], kj0[m], z0);
        }
        T z1 = se_neg_inf<T>();
        if (v1) {
          z1 = (i == e) ? bq_j1 : ((j1 == e) ? b_ie : s_B[(i << 6) + j1]);
#pragma unroll
          for (int m = 0; m < 8; ++m) z1 = se_fma(qi[m], kj1[m], z1);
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
            if (sub_id == 0) a_ql[(i0 + static_cast<std::size_t>(r)) * d_a + d_lane] += acc;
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
          if (sub_id == 0) a_ql[i0 * d_a + d_lane] += acc;
        }
      }
      __syncwarp();
    }
  }
}

// Fused Dense MLP + Residual + RMSNorm (in-place on `a_inout`):
// `a = RMSNorm(a + tanh(H_a + gW_ga + b_a))`, spill-free register-cached for `d_a <= 128`!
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
  if (qi >= Q_c * ne) return;
  const std::size_t ql = qi / ne;
  const std::size_t i = qi % ne;
  const int g = d_move_group[q0 + ql];
  const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[g]) - w0;
  const std::size_t e = static_cast<std::size_t>(d_group_elec[g]);

  const T* ga_ptr = (i == e) ? (d_dn_qkvga_q + ql * dn_cols + ga_off)
                             : (d_dn_qkvga_base + (w_loc * ne + i) * dn_cols + ga_off);
  const T* ha_ptr = d_H_a + qi * d_a;
  T* a_ptr = a_inout + qi * d_a;

  if (d_a <= 128) {
    T pre_r[4];
    T ms = T(0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane) + static_cast<std::size_t>(k) * 32;
      if (c < d_a) {
        const T pre = a_ptr[c] + se_tanh(ha_ptr[c] + ga_ptr[c] + d_b_a[c]);
        pre_r[k] = pre;
        if (d_norm_a_opt != nullptr) ms = se_fma(pre, pre, ms);
        else a_ptr[c] = pre;
      }
    }
    if (d_norm_a_opt != nullptr) {
      const T sc = se_rsqrt(warp_sum_se<T>(ms) / static_cast<T>(d_a) + static_cast<T>(kRmsNormEps));
#pragma unroll
      for (int k = 0; k < 4; ++k) {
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
      if (d_norm_a_opt != nullptr) ms = se_fma(pre, pre, ms);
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

__device__ __forceinline__ void se_warp_fp64_lu_slogdet_guard(int dim,
                                                              double* s_C,
                                                              double* s_fac,
                                                              double& sign_out,
                                                              double& logabs_out,
                                                              double& max_c_init_out,
                                                              double& min_piv_out) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  double max_c = 0.0;
  const int dd = dim * dim;
  for (int idx = lane; idx < dd; idx += 32) {
    const double av = fabs(s_C[idx]);
    if (av > max_c) max_c = av;
  }
  max_c_init_out = warp_max_se<double>(max_c);

  double sgn = 1.0;
  double logabs = 0.0;
  double log_prod = 1.0;
  double min_piv = INFINITY;

  for (int p = 0; p < dim; ++p) {
    double my_abs = -1.0;
    int my_row = p;
    for (int r = p + lane; r < dim; r += 32) {
      const double v = fabs(s_C[r * dim + p]);
      if (v > my_abs) {
        my_abs = v;
        my_row = r;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const double oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!(my_abs > 0.0)) {
      sgn = 0.0;
      logabs = -INFINITY;
      log_prod = 1.0;
      min_piv = 0.0;
      break;
    }
    if (my_abs < min_piv) min_piv = my_abs;
    if (my_row != p) {
      sgn = -sgn;
      for (int c = p + lane; c < dim; c += 32) {
        const double tmp = s_C[p * dim + c];
        s_C[p * dim + c] = s_C[my_row * dim + c];
        s_C[my_row * dim + c] = tmp;
      }
      __syncwarp();
    }
    const double piv = s_C[p * dim + p];
    if (piv < 0.0) sgn = -sgn;
    if (lane == 0) {
      log_prod *= fabs(piv);
      if (log_prod < 1.0e-100 || log_prod > 1.0e100) {
        logabs += log(log_prod);
        log_prod = 1.0;
      }
    }
    if (p + 1 < dim) {
      const double inv_piv = 1.0 / piv;
      for (int r = p + 1 + lane; r < dim; r += 32) {
        s_fac[r] = s_C[r * dim + p] * inv_piv;
      }
      __syncwarp();
      const int m = dim - 1 - p;
      if (m <= 8) {
        // 4-row parallel division-free Schur update (all 32 lanes active!)
        const int c_off = lane & 7;
        const int r_off = lane >> 3;
        if (c_off < m) {
          const int c = p + 1 + c_off;
          const double u_pc = s_C[p * dim + c];
          for (int r = p + 1 + r_off; r < dim; r += 4) {
            s_C[r * dim + c] = fma(-s_fac[r], u_pc, s_C[r * dim + c]);
          }
        }
      } else if (m <= 16) {
        // 2-row parallel division-free Schur update (up to 32 lanes active!)
        const int c_off = lane & 15;
        const int r_off = lane >> 4;
        if (c_off < m) {
          const int c = p + 1 + c_off;
          const double u_pc = s_C[p * dim + c];
          for (int r = p + 1 + r_off; r < dim; r += 2) {
            s_C[r * dim + c] = fma(-s_fac[r], u_pc, s_C[r * dim + c]);
          }
        }
      } else if (dim <= 32) {
        const bool active_c = (lane > p && lane < dim);
        const double u_pc = active_c ? s_C[p * dim + lane] : 0.0;
        if (active_c) {
          for (int r = p + 1; r < dim; ++r) {
            s_C[r * dim + lane] = fma(-s_fac[r], u_pc, s_C[r * dim + lane]);
          }
        }
      } else {
        for (int r = p + 1; r < dim; ++r) {
          const double f = s_fac[r];
          for (int c = p + 1 + lane; c < dim; c += 32) {
            s_C[r * dim + c] = fma(-f, s_C[p * dim + c], s_C[r * dim + c]);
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
  min_piv_out = min_piv;
}

// Path 5A (`use_lemma == true`): Spill-Free Walker-Tiled Rank-(R+1) Lemma!
// Grid: `dim3(K, N_wtiles)` (`k` fast-varying for 16x L2 reuse across determinants!), Block: `256` (8 warps).
// Inner matmuls (`y = da_e @ M_inv`, `C_upd = [y; B] @ dP`) use native `T` (`float` in FP32 for 2x
// throughput + 2x occupancy + `float4` loads, `double` in FP64 with `double2` loads), while `M_inv`
// inversion, `s_C`, `17x17` `LU(C)`, `logdets`, and `LogSumExp` ALWAYS run in exact IEEE FP64!
template <typename T, int kRankSpec, bool kUseSmemMinv>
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
    const double* d_Minv_f64,
    const double* d_Bmat_f64,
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
  if (wt >= N_wtiles || k >= K) return;

  const std::size_t w_loc = static_cast<std::size_t>(d_wt_wloc[wt]);
  const std::size_t q_start = static_cast<std::size_t>(d_wt_qstart[wt]);
  const std::size_t q_end = static_cast<std::size_t>(d_wt_qend[wt]);
  const std::size_t wk = w_loc * K + k;
  const int tid = static_cast<int>(threadIdx.x);

  if (d_det_bad != nullptr && d_det_bad[wk] != 0) {
    const std::size_t n_m = q_end - q_start;
    __shared__ unsigned int s_base;
    if (tid == 0) s_base = atomicAdd(d_direct_cnt, static_cast<unsigned int>(n_m));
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
  double* s_C_all = reinterpret_cast<double*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * dim * dim * sizeof(double), 16);
  double* s_fac_all = reinterpret_cast<double*>(smem_raw + off_b);
  off_b = align_up_se(off_b + 8 * dim * sizeof(double), 16);

  T* s_Minv = nullptr;
  T* s_Pbase = nullptr;
  T* s_env = nullptr;

  const double* g_Minv = d_Minv_f64 + wk * ne * ne;
  const double* g_B = d_Bmat_f64 + wk * rank * ne;
  const T* g_a1e_base = d_a1e_base + wk * ne * ne;
  const T* g_Pbase = d_P_base + wk * ne * rank;
  const T* g_env = d_env_lr_base + wk * ne * rank;

  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * rank; idx += 256) {
    const std::size_t i = idx / rank;
    const std::size_t s = idx % rank;
    s_B_T[idx] = static_cast<T>(g_B[s * ne + i]);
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
      s_Minv[j * ne_pad + i] = static_cast<T>(g_Minv[idx]);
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
  double* s_C = s_C_all + static_cast<std::size_t>(wid) * dim * dim;
  double* s_fac = s_fac_all + static_cast<std::size_t>(wid) * dim;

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
          if (v0) y0 = se_fma(daj, mr[i0], y0);
          if (v1) y1 = se_fma(daj, mr[i1], y1);
        }
        if (v0) s_y[i0] = y0;
        if (v1) s_y[i1] = y1;
      } else {
        for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
          T yi = T(0);
          for (std::size_t j = 0; j < ne; ++j) yi = se_fma(s_da[j], s_Minv[j * ne_pad + i], yi);
          s_y[i] = yi;
        }
      }
    } else {
      for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
        double yi = 0.0;
        for (std::size_t j = 0; j < ne; ++j) yi = fma(static_cast<double>(s_da[j]), g_Minv[j * ne + i], yi);
        s_y[i] = static_cast<T>(yi);
      }
    }
    __syncwarp();

    // 2. Column 0 of C: C[0, 0] = 1 + y[e], C[1 + s, 0] = B[s, e]
    if (lane == 0) s_C[0] = 1.0 + static_cast<double>(s_y[e]);
    for (std::size_t s = static_cast<std::size_t>(lane); s < rank; s += 32) {
      s_C[(1 + s) * dim + 0] = static_cast<double>(s_B_T[e * rank + s]);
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
        const T olr_v = (ns1 > 0 && i >= s1)
                            ? olr_ch1_base[(i - s1) * mr_act]
                            : olr_ch0_base[i * mr_act];
        const T ev = (i == e) ? env_er : env_ptr[i * 16 + r];
        const T dp = se_fma(olr_v, ev, -Pbase_ptr[i * 16 + r]);
        a0 = se_fma(s_y[i], dp, a0);
        if constexpr (std::is_same_v<T, float>) {
          const float4* bt4 = reinterpret_cast<const float4*>(s_B_T + i * 16);
          const float4 v0 = bt4[0];
          a1  = fmaf(v0.x, dp, a1);  a2  = fmaf(v0.y, dp, a2);
          a3  = fmaf(v0.z, dp, a3);  a4  = fmaf(v0.w, dp, a4);
          const float4 v1 = bt4[1];
          a5  = fmaf(v1.x, dp, a5);  a6  = fmaf(v1.y, dp, a6);
          a7  = fmaf(v1.z, dp, a7);  a8  = fmaf(v1.w, dp, a8);
          const float4 v2 = bt4[2];
          a9  = fmaf(v2.x, dp, a9);  a10 = fmaf(v2.y, dp, a10);
          a11 = fmaf(v2.z, dp, a11); a12 = fmaf(v2.w, dp, a12);
          const float4 v3 = bt4[3];
          a13 = fmaf(v3.x, dp, a13); a14 = fmaf(v3.y, dp, a14);
          a15 = fmaf(v3.z, dp, a15); a16 = fmaf(v3.w, dp, a16);
        } else {
          const double2* bt2 = reinterpret_cast<const double2*>(s_B_T + i * 16);
          const double2 d0 = bt2[0];
          a1  = fma(d0.x, dp, a1);  a2  = fma(d0.y, dp, a2);
          const double2 d1 = bt2[1];
          a3  = fma(d1.x, dp, a3);  a4  = fma(d1.y, dp, a4);
          const double2 d2 = bt2[2];
          a5  = fma(d2.x, dp, a5);  a6  = fma(d2.y, dp, a6);
          const double2 d3 = bt2[3];
          a7  = fma(d3.x, dp, a7);  a8  = fma(d3.y, dp, a8);
          const double2 d4 = bt2[4];
          a9  = fma(d4.x, dp, a9);  a10 = fma(d4.y, dp, a10);
          const double2 d5 = bt2[5];
          a11 = fma(d5.x, dp, a11); a12 = fma(d5.y, dp, a12);
          const double2 d6 = bt2[6];
          a13 = fma(d6.x, dp, a13); a14 = fma(d6.y, dp, a14);
          const double2 d7 = bt2[7];
          a15 = fma(d7.x, dp, a15); a16 = fma(d7.y, dp, a16);
        }
      }
      auto store_row = [&](std::size_t row, T v) {
        double vd = static_cast<double>(v);
        vd += __shfl_xor_sync(kFullMask, vd, 16);
        if (sub_id == 0) s_C[row * 17 + (1 + r)] = vd + ((row == 1 + r) ? 1.0 : 0.0);
      };
      store_row(0, a0);   store_row(1, a1);   store_row(2, a2);   store_row(3, a3);
      store_row(4, a4);   store_row(5, a5);   store_row(6, a6);   store_row(7, a7);
      store_row(8, a8);   store_row(9, a9);   store_row(10, a10); store_row(11, a11);
      store_row(12, a12); store_row(13, a13); store_row(14, a14); store_row(15, a15);
      store_row(16, a16);
    } else {
      // General rank path (spill-free 8-row tiling!)
      const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
      const std::size_t r_loc = static_cast<std::size_t>(lane & 15);
      for (std::size_t r0 = 0; r0 < rank; r0 += 16) {
        const std::size_t r = r0 + r_loc;
        double acc0 = 0.0;
        if (r < rank) {
          const T env_er = env_e[r];
          for (std::size_t i = sub_id; i < ne; i += 2) {
            const bool ch1 = (ns1 > 0 && i >= s1);
            const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
            const double olr_v = static_cast<double>(d_olr_spin[olr_row * mr_act + k * rank + r]);
            const double ev = static_cast<double>((i == e) ? env_er : env_ptr[i * rank + r]);
            const double pb = static_cast<double>(Pbase_ptr[i * rank + r]);
            acc0 = fma(static_cast<double>(s_y[i]), fma(olr_v, ev, -pb), acc0);
          }
        }
        acc0 += __shfl_xor_sync(kFullMask, acc0, 16);
        if (sub_id == 0 && r < rank) s_C[0 * dim + (1 + r)] = acc0;

        for (std::size_t s0 = 0; s0 < rank; s0 += 8) {
          double b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
          if (r < rank) {
            const T env_er = env_e[r];
            for (std::size_t i = sub_id; i < ne; i += 2) {
              const bool ch1 = (ns1 > 0 && i >= s1);
              const std::size_t olr_row = ch1 ? (Q_c * ns0 + ql * ns1 + (i - s1)) : (ql * ns0 + i);
              const double olr_v = static_cast<double>(d_olr_spin[olr_row * mr_act + k * rank + r]);
              const double ev = static_cast<double>((i == e) ? env_er : env_ptr[i * rank + r]);
              const double pb = static_cast<double>(Pbase_ptr[i * rank + r]);
              const double dp = fma(olr_v, ev, -pb);
              const T* bt = s_B_T + i * rank + s0;
              if (s0 + 0 < rank) b0 = fma(static_cast<double>(bt[0]), dp, b0);
              if (s0 + 1 < rank) b1 = fma(static_cast<double>(bt[1]), dp, b1);
              if (s0 + 2 < rank) b2 = fma(static_cast<double>(bt[2]), dp, b2);
              if (s0 + 3 < rank) b3 = fma(static_cast<double>(bt[3]), dp, b3);
              if (s0 + 4 < rank) b4 = fma(static_cast<double>(bt[4]), dp, b4);
              if (s0 + 5 < rank) b5 = fma(static_cast<double>(bt[5]), dp, b5);
              if (s0 + 6 < rank) b6 = fma(static_cast<double>(bt[6]), dp, b6);
              if (s0 + 7 < rank) b7 = fma(static_cast<double>(bt[7]), dp, b7);
            }
          }
          auto store_s = [&](std::size_t ds, double v) {
            v += __shfl_xor_sync(kFullMask, v, 16);
            const std::size_t s = s0 + ds;
            if (sub_id == 0 && r < rank && s < rank) {
              s_C[(1 + s) * dim + (1 + r)] = v + ((s == r) ? 1.0 : 0.0);
            }
          };
          store_s(0, b0); store_s(1, b1); store_s(2, b2); store_s(3, b3);
          store_s(4, b4); store_s(5, b5); store_s(6, b6); store_s(7, b7);
        }
      }
    }
    __syncwarp();

    // 4. Exact Division-Free FP64 Warp LU slogdet(C) + Runtime Conditioning Guard!
    double sgn_c = 1.0, ld_c = 0.0, max_c_init = 0.0, min_piv_c = 0.0;
    se_warp_fp64_lu_slogdet_guard(static_cast<int>(dim), s_C, s_fac, sgn_c, ld_c, max_c_init, min_piv_c);
    if (lane == 0) {
      const bool c_bad = (sgn_c == 0.0) || !isfinite(ld_c) ||
                         (max_c_init > max_c_limit) ||
                         (min_piv_c < max_c_init * min_piv_ratio);
      if (c_bad && d_direct_cnt != nullptr) {
        const unsigned int slot = atomicAdd(d_direct_cnt, 1u);
        d_direct_ql[slot] = static_cast<int>(ql);
        d_direct_k[slot] = static_cast<int>(k);
      } else {
        if (c_bad && d_move_fb != nullptr) {
          d_move_fb[ql] = 1;
          if (d_move_fb_cnt != nullptr) atomicAdd(d_move_fb_cnt, 1u);
        }
        signs_q_out[ql * K + k] = sgn_base * sgn_c;
        logdets_q_out[ql * K + k] = (sgn_c == 0.0) ? -INFINITY : (ld_base + ld_c);
      }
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
  if (m >= n_tasks) return;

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
        if (grow != static_cast<int>(p)) *s_sign = -(*s_sign);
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
    if (tid == 0 && diag < T(0)) *s_sign = -(*s_sign);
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
  if (lane == 0) s_max[warp_id] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w) s += s_max[w];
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
  if (qk >= Q_c * K) return;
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
    if (piv < 0.0) sgn = -sgn;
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
  if (g_loc >= G_c || k >= K) return;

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
    se_warp_fp64_lu_slogdet_guard(static_cast<int>(ne), s_M, s_fac, sgn, ld, dummy_mc, dummy_mp);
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
                                            T* sign_out,
                                            T* log_abs_out) {
  const std::size_t ql = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (ql >= Q_c) return;
  const std::size_t q = q0 + ql;
  if (d_walker_fallback != nullptr) {
    const std::size_t w_loc = static_cast<std::size_t>(d_group_walker[d_move_group[q]]) - w0;
    if (d_walker_fallback[w_loc] != 0) return;
  }

  const std::size_t k0 = ql * K;
  double loc_max = -INFINITY;
  for (std::size_t k = static_cast<std::size_t>(lane); k < K; k += 32) {
    if (logdets_q[k0 + k] > loc_max) loc_max = logdets_q[k0 + k];
  }
  const double max_ld = warp_max_se<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = static_cast<std::size_t>(lane); k < K; k += 32) {
      if (isfinite(logdets_q[k0 + k])) {
        loc_sum += signs_q[k0 + k] * exp(logdets_q[k0 + k] - max_ld);
      }
    }
  }
  const double sum_s = warp_sum_se<double>(loc_sum);
  if (lane == 0) {
    const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
    if (j_tot_q_opt != nullptr) la += j_tot_q_opt[ql];
    la += state_scale;
    if (sign_out != nullptr) sign_out[q] = static_cast<T>(sgn);
    if (log_abs_out != nullptr) log_abs_out[q] = static_cast<T>(la);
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
  if (idx >= n_fb * D) return;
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
  if (idx >= n_fb * D) return;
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
  if (fb >= n_fb) return;
  const int q = d_fb_move_idx[fb];
  if (d_sign_out != nullptr) d_sign_out[q] = d_s_fb[fb];
  if (d_log_abs_out != nullptr) d_log_abs_out[q] = d_la_fb[fb];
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
                                 T* a_inout) {
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);

  // Fast Walker-Tiled path (`ne <= 64, qk_dim == 8, v_dim == 16`)
  if (ne <= 64 && qk_dim == 8 && v_dim == 16 && N_wtiles > 0) {
    constexpr std::size_t kRows = std::is_same_v<T, float> ? 4 : 2;
    const std::size_t smem_w =
        align_up_se(ne * 8 * sizeof(T), 16) * 2 +
        align_up_se(64 * 16 * sizeof(T), 16) +
        align_up_se(ne * 64 * sizeof(T), 16) +
        align_up_se(8 * kRows * 8 * sizeof(T), 16) +
        align_up_se(8 * kRows * sizeof(T), 16) +
        align_up_se(8 * kRows * 64 * sizeof(T), 16);
    if (smem_w + 256 <= max_smem) {
      configure_se_smem<10, T>(ctx.device_id(), se_dense_attn_walker_8x16_kernel<T>,
                               smem_w, def_smem, ctx.stream());
      const dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(N_wtiles));
      se_dense_attn_walker_8x16_kernel<T><<<grid, 256, smem_w, ctx.stream()>>>(
          N_wtiles, q0, ne, H, h_tot, bias_col0,
          d_wt_wloc, d_wt_qstart, d_wt_qend, d_group_elec, d_move_group,
          d_dn_qkvga_base, d_b_u_all_base, d_dn_qkvga_q, d_b_e_q, d_qa_q, a_inout);
      return;
    }
  }

  // General grouped path for arbitrary `(ne > 64, qk_dim, v_dim)`
  const std::size_t smem_no_b =
      align_up_se(ne * qk_dim * sizeof(T)) +
      align_up_se(ne * qk_dim * sizeof(T)) +
      align_up_se(ne * v_dim * sizeof(T)) +
      align_up_se(4 * ne * sizeof(T));
  const std::size_t smem_with_b = smem_no_b + align_up_se(ne * ne * sizeof(T));
  const bool use_smem_b = (smem_with_b + 256 <= max_smem);
  const std::size_t smem_need = use_smem_b ? smem_with_b : smem_no_b;
  const dim3 grid(static_cast<unsigned int>(G_c), static_cast<unsigned int>(H));

  auto dispatch = [&](auto qk_tag, auto v_tag, auto b_tag) {
    constexpr int kQk = decltype(qk_tag)::value;
    constexpr int kV = decltype(v_tag)::value;
    constexpr bool kB = decltype(b_tag)::value;
    auto kernel = se_dense_attn_grouped_kernel<T, kQk, kV, kB>;
    configure_se_smem<11 + kQk * 4 + (kB ? 1 : 0), T>(
        ctx.device_id(), kernel, smem_need, def_smem, ctx.stream());
    kernel<<<grid, 128, smem_need, ctx.stream()>>>(
        g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot, bias_col0,
        d_group_walker, d_group_elec, d_group_q_offsets,
        d_dn_qkvga_base, d_b_u_all_base, d_dn_qkvga_q, d_b_e_q, d_qa_q, a_inout);
  };

  if (use_smem_b) {
    if (qk_dim == 8 && v_dim == 16) {
      dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::true_type{});
    } else if (qk_dim == 4 && v_dim == 8) {
      dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::true_type{});
    } else {
      dispatch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::true_type{});
    }
  } else {
    if (qk_dim == 8 && v_dim == 16) {
      dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::false_type{});
    } else {
      dispatch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::false_type{});
    }
  }
}

}  // namespace detail_se

// =============================================================================
// Public Entry Points for `GpuNodusFormer<T>`
// =============================================================================

inline bool supports_single_electron_batch(const SystemSpec& sys,
                                           const net::NodusFormerConfig& cfg,
                                           const net::NodusFormerWavefunction::Layout& lay) noexcept {
  if (sys.ndim != 3) return false;
  if (cfg.lowrank_rank == 0) return false;
  if (sys.pbc.enabled) return false;
  if (lay.feat_spec.cfg.kind != net::FeatureLayerKind::kStandard) return false;
  const bool env1_ok = (lay.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                        lay.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool envr_ok = (lay.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                        lay.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  if (!env1_ok || !envr_ok) return false;
  const bool jas_ok = (lay.jas_spec.kind == net::JastrowKind::kNone) ||
                      (lay.jas_spec.kind == net::JastrowKind::kSimpleEE && !lay.jas_spec.pbc_enabled);
  if (!jas_ok) return false;
  const std::size_t n_ch = lay.active_spin_counts.size();
  if (n_ch < 1 || n_ch > 2 || lay.active_spin_offsets[0] != 0) return false;
  if (cfg.num_layers == 0) return false;
  return true;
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
  if (B == 0 || num_groups == 0 || total_moves == 0) return;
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
  const std::size_t K = cfg.determinants;
  const std::size_t k_tot = lay.k_tot;
  const std::size_t s_idx = (active_state_idx < lay.num_states) ? active_state_idx : 0;
  const std::size_t k_base = s_idx * K;
  const double s_scale = (s_idx < cfg.state_scale.size()) ? cfg.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg.lowrank_rank;
  const bool use_lemma = (ne > rank + 1);
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(qk_dim)));
  const T* P = d_params;

  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t smem_l0_base_req =
      align_up_se(4 * d_a * sizeof(T)) +
      align_up_se(4 * ne * sizeof(T)) +
      align_up_se(4 * d_qk * sizeof(T)) +
      align_up_se(4 * H * sizeof(T)) * 3 +
      align_up_se(d_a * sizeof(T));
  const std::size_t smem_dense_no_b_req =
      align_up_se(ne * qk_dim * sizeof(T)) +
      align_up_se(ne * qk_dim * sizeof(T)) +
      align_up_se(ne * v_dim * sizeof(T)) +
      align_up_se(4 * ne * sizeof(T));
  const std::size_t dim_req = rank + 1;
  const std::size_t smem_no_minv_req =
      align_up_se(ne * rank * sizeof(T), 16) +
      align_up_se(8 * ne * sizeof(T), 16) * 2 +
      align_up_se(8 * dim_req * dim_req * sizeof(double), 16) +
      align_up_se(8 * dim_req * sizeof(double), 16);
  const std::size_t smem_small_req =
      align_up_se(ne * ne * sizeof(double)) +
      align_up_se(rank * ne * sizeof(double)) +
      align_up_se(ne * rank * sizeof(T)) +
      align_up_se(4 * ne * ne * sizeof(double)) +
      align_up_se(4 * ne * sizeof(double));
  const bool smem_fits =
      (smem_l0_base_req + 256 <= max_smem) &&
      (n_dense == 0 || smem_dense_no_b_req + 256 <= max_smem) &&
      (use_lemma ? (smem_no_minv_req + 256 <= max_smem)
                 : (ne <= 4 || smem_small_req + 256 <= max_smem));
  if (!smem_fits) {
    DeviceArena& fb_arena = ctx.arena();
    constexpr std::size_t kFbChunk = 4096;
    for (std::size_t off = 0; off < total_moves; off += kFbChunk) {
      const std::size_t cnt = std::min(kFbChunk, total_moves - off);
      DeviceArenaScope fb_scope(fb_arena);
      T* d_R_fb = fb_arena.alloc<T>(cnt * D);
      T* d_s_fb = (d_sign_out != nullptr) ? (d_sign_out + off) : fb_arena.alloc<T>(cnt);
      T* d_la_fb = (d_log_abs_out != nullptr) ? (d_log_abs_out + off) : fb_arena.alloc<T>(cnt);
      se_scatter_fallback_moves_kernel<T>
          <<<static_cast<unsigned int>((cnt * D + 255) / 256), 256, 0, ctx.stream()>>>(
              off, cnt, ne, d_group_walker, d_group_elec, d_move_group,
              d_R_base, d_move_pos_3, d_R_fb);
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
  const T* e1_pi0 = null_1e ? nullptr : (P + lay.env_1e_spec.channels[0].off_pi);
  const T* e1_sig0 = null_1e ? nullptr : (P + lay.env_1e_spec.channels[0].off_sigma);
  const T* e1_pi1 = (null_1e || n_ch < 2) ? nullptr : (P + lay.env_1e_spec.channels[1].off_pi);
  const T* e1_sig1 = (null_1e || n_ch < 2) ? nullptr : (P + lay.env_1e_spec.channels[1].off_sigma);
  const T* lr_pi0 = null_lr ? nullptr : (P + lay.env_lr_spec.channels[0].off_pi);
  const T* lr_sig0 = null_lr ? nullptr : (P + lay.env_lr_spec.channels[0].off_sigma);
  const T* lr_pi1 = (null_lr || n_ch < 2) ? nullptr : (P + lay.env_lr_spec.channels[1].off_pi);
  const T* lr_sig1 = (null_lr || n_ch < 2) ? nullptr : (P + lay.env_lr_spec.channels[1].off_sigma);
  const T* orb1_b0 = lay.orbital_1e[0].has_bias ? (P + lay.orbital_1e[0].off_b) : nullptr;
  const T* orb1_b1 = (n_ch == 2 && lay.orbital_1e[1].has_bias) ? (P + lay.orbital_1e[1].off_b) : nullptr;

  const auto jp = detail::GpuJastrowParams::from_spec(lay.jas_spec);
  const bool add_simple_ee = (lay.jas_spec.kind == net::JastrowKind::kSimpleEE && n_upairs > 0);
  const bool nj_enabled = (lay.nj.enabled && n_upairs > 0);
  const bool any_jastrow = add_simple_ee || nj_enabled;
  const std::size_t d_u = nj_enabled ? cfg.pair_jastrow_ctx_dim : 0;
  const std::size_t d_h = nj_enabled ? cfg.pair_jastrow_hidden_dim : 0;
  const T nj_scale = static_cast<T>(cfg.pair_jastrow_scale);
  const T nj_alpha = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));

  // Download tiny group metadata (`3 * num_groups + 1` ints) once for clean walker & move chunking!
  std::vector<int> h_gw(num_groups), h_ge(num_groups), h_gq(num_groups + 1);
  {
    int* stg = ctx.staging_ptr<int>(3 * num_groups + 1);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg, d_group_walker, num_groups * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg + num_groups, d_group_elec, num_groups * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg + 2 * num_groups, d_group_q_offsets,
                                        (num_groups + 1) * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    std::copy_n(stg, num_groups, h_gw.data());
    std::copy_n(stg + num_groups, num_groups, h_ge.data());
    std::copy_n(stg + 2 * num_groups, num_groups + 1, h_gq.data());
  }

  DeviceArena& arena = ctx.arena();
  DeviceArenaScope outer_scope(arena);

  // Pack small shared parameter tables once
  const std::size_t l0_cols = 2 * d_qk + d_a;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  const std::size_t h_tot = (n_upairs > 0) ? (H * (1 + n_dense)) : 0;

  T* w_pair_cat = nullptr;
  if (h_tot > 0) {
    w_pair_cat = arena.alloc<T>(kPairFeatDim * h_tot);
    const std::size_t n_pair_layers = 1 + n_dense;
    if (n_pair_layers <= 16) {
      SePairWeightOffsets offs{};
      offs.off[0] = lay.attn_l0.pair_w.off_w;
      for (std::size_t d = 0; d < n_dense; ++d) offs.off[1 + d] = lay.dense_attn[d].pair_w.off_w;
      se_pack_pair_weights_kernel<T>
          <<<static_cast<unsigned int>((kPairFeatDim * h_tot + 255) / 256), 256, 0, ctx.stream()>>>(
              P, offs, n_pair_layers, H, w_pair_cat);
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
          w_pair_cat, h_tot * sizeof(T), P + lay.attn_l0.pair_w.off_w, H * sizeof(T),
          H * sizeof(T), kPairFeatDim, cudaMemcpyDeviceToDevice, ctx.stream()));
      for (std::size_t d = 0; d < n_dense; ++d) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
            w_pair_cat + (1 + d) * H, h_tot * sizeof(T), P + lay.dense_attn[d].pair_w.off_w,
            H * sizeof(T), H * sizeof(T), kPairFeatDim, cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    }
  }

  T* w_l0_qkv = arena.alloc<T>(d_g * l0_cols);
  se_pack_qkv_weights_kernel<T>
      <<<static_cast<unsigned int>((d_g * l0_cols + 255) / 256), 256, 0, ctx.stream()>>>(
          d_g, d_qk, d_qk, d_a, 0, P + lay.attn_l0.q_w.off_w, inv_sqrt_qk,
          P + lay.attn_l0.k_w.off_w, P + lay.attn_l0.v_w.off_w, nullptr, w_l0_qkv);

  std::vector<T*> w_dn_qkvga(n_dense, nullptr);
  for (std::size_t d = 0; d < n_dense; ++d) {
    w_dn_qkvga[d] = arena.alloc<T>(d_g * dn_cols);
    se_pack_qkv_weights_kernel<T>
        <<<static_cast<unsigned int>((d_g * dn_cols + 255) / 256), 256, 0, ctx.stream()>>>(
            d_g, d_qk, d_qk, d_a, d_a, P + lay.dense_attn[d].q_w.off_w, inv_sqrt_qk,
            P + lay.dense_attn[d].k_w.off_w, P + lay.dense_attn[d].v_w.off_w,
            P + lay.dense_mlp[d].w_ga.off_w, w_dn_qkvga[d]);
  }

  const T* v_active = P + lay.off_lowrank_v + k_base * rank * ne;
  double* v_active_f64 = nullptr;
  if (use_lemma) {
    const std::size_t nv = K * rank * ne;
    v_active_f64 = arena.alloc<double>(nv);
    se_cast_to_f64_kernel<T><<<static_cast<unsigned int>((nv + 255) / 256), 256, 0, ctx.stream()>>>(
        nv, v_active, v_active_f64);
  }

  // Dynamically size walker chunk `B_chunk_max` and move chunk `Q_chunk_max` from available VRAM!
  const std::size_t avail_vram = ctx.free_and_total_vram().first + arena.reusable_bytes();
  const std::size_t budget =
      (workspace_budget > 0) ? std::min(workspace_budget, avail_vram / 2) : (avail_vram / 2);
  const std::size_t cache_budget = std::max<std::size_t>(64ULL << 20, (budget * 2) / 5);
  const std::size_t move_budget = std::max<std::size_t>(64ULL << 20, (budget * 2) / 5);

  const std::size_t bytes_per_base_walker =
      (ne * (l0_cols + n_dense * dn_cols + d_u + d_g * 2) +
       H * ne * ne + n_upairs * h_tot +
       K * ne * ne + 2 * K * ne * rank) * sizeof(T) +
      (use_lemma ? (K * (2 * ne * ne + rank * ne) * sizeof(double)) : 0) +
      (ne + 2 * K + 2) * sizeof(double) + 4096;
  const std::size_t B_chunk_max = std::max<std::size_t>(
      1, std::min<std::size_t>(B, std::min<std::size_t>(1024, cache_budget / std::max<std::size_t>(1, bytes_per_base_walker))));

  const std::size_t bytes_per_move =
      (d_g * 3 + l0_cols + n_dense * dn_cols + d_u + na +
       ne * (h_tot + 2 * d_a + d_qk + K * rank) +
       K * (ne + rank)) * sizeof(T) +
      (2 * K + 2) * sizeof(double) + 1024;
  const std::size_t Q_chunk_max = std::max<std::size_t>(
      64, std::min<std::size_t>(32768, move_budget / std::max<std::size_t>(1, bytes_per_move)));

  const std::size_t smem_direct_slater =
      640 + align_up_se(ne * ne * sizeof(T)) + align_up_se(ne * rank * sizeof(T)) * 2;
  const bool can_direct_smem = use_lemma && (smem_direct_slater + 256 <= max_smem);

  // Iterate over active walker chunks `[w0, w1)` aligned to group boundaries
  std::size_t g_cursor = 0;
  while (g_cursor < num_groups) {
    const std::size_t w0 = static_cast<std::size_t>(h_gw[g_cursor]);
    const std::size_t w1_cap = std::min(B, w0 + B_chunk_max);
    std::size_t g_w_end = g_cursor;
    while (g_w_end < num_groups && static_cast<std::size_t>(h_gw[g_w_end]) < w1_cap) {
      ++g_w_end;
    }
    const std::size_t w1 = static_cast<std::size_t>(h_gw[g_w_end - 1]) + 1;
    const std::size_t B_c = w1 - w0;
    const T* d_R_c = d_R_base + w0 * D;

    DeviceArenaScope walker_scope(arena);

    // =========================================================================
    // STAGE A: Build Base Cache for `B_c` walkers (`w0 .. w1 - 1`)
    // =========================================================================
    T* d_l0_qkv_base = arena.alloc<T>(B_c * ne * l0_cols);
    T* d_l0_logits_base = arena.alloc<T>(B_c * H * ne * ne);
    T* d_b_u_all_base = (h_tot > 0) ? arena.alloc<T>(B_c * n_upairs * h_tot) : nullptr;
    std::vector<T*> d_dn_qkvga_base(n_dense, nullptr);
    for (std::size_t d = 0; d < n_dense; ++d) {
      d_dn_qkvga_base[d] = arena.alloc<T>(B_c * ne * dn_cols);
    }
    T* d_u_ctx_base = nj_enabled ? arena.alloc<T>(B_c * ne * d_u) : nullptr;
    T* d_a1e_base = arena.alloc<T>(B_c * K * ne * ne);
    T* d_env_lr_base = arena.alloc<T>(B_c * K * ne * rank);
    T* d_P_base = use_lemma ? arena.alloc<T>(B_c * K * ne * rank) : nullptr;

    double* d_Minv_f64 = use_lemma ? arena.alloc<double>(B_c * K * ne * ne) : nullptr;
    double* d_Bmat_f64 = use_lemma ? arena.alloc<double>(B_c * K * rank * ne) : nullptr;
    double* d_signs_base = use_lemma ? arena.alloc<double>(B_c * K) : nullptr;
    double* d_logdets_base = use_lemma ? arena.alloc<double>(B_c * K) : nullptr;
    std::uint8_t* d_det_bad = use_lemma ? arena.alloc<std::uint8_t>(B_c * K) : nullptr;
    std::uint8_t* d_walker_fallback =
        (use_lemma && !can_direct_smem) ? arena.alloc<std::uint8_t>(B_c) : nullptr;

    double* d_j_tot_base = any_jastrow ? arena.alloc<double>(B_c) : nullptr;
    double* d_j_e_base = any_jastrow ? arena.alloc<double>(B_c * ne) : nullptr;

    {
      DeviceArenaScope base_tmp_scope(arena);
      T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
      DeviceMatrixView<T> g_base = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
      DeviceMatrixView<T> a_base = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      {
        DeviceArenaScope bb_scope(arena);
        DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
        {
          DeviceArenaScope feat_scope(arena);
          DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
          se_build_1e_feat_rae_base_kernel<T>
              <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, na, lay.feat_spec.cfg.rescale_inputs, d_R_c, d_atoms, d_spins,
                  d_r_ae, feat.data());
          blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay.embed.off_w, d_in, d_g), g0);
        }

        if (h_tot > 0) {
          DeviceArenaScope rbf_scope(arena);
          DeviceMatrixView<T> pair_f_u =
              make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
          se_build_upair_rbf_base_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, n_upairs, d_R_c, d_spins, pair_f_u.data(), 0);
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
                se_tanh_bias_kernel<T>
                    <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                        zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
                z = zn;
              } else {
                const T* gs_ptr = (t > 0) ? (P + lay.g0_scale[t - 1].off) : nullptr;
                const T* ns_ptr = cfg.use_layer_norm ? (P + lay.norm_g[t].off) : nullptr;
                se_fused_tanh_res_g0_rmsnorm_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                    g_in.data(), zn.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
                    g_base.data(), B_c * ne, d_g);
              }
            }
          }

          if (t == 0) {
            blas::gemm<T>(ctx, g_base, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols),
                          DeviceMatrixView<T>(d_l0_qkv_base, B_c * ne, l0_cols));
            se_base_biased_attn_kernel<T><<<attn_blks, 128, smem_attn, ctx.stream()>>>(
                B_c, ne, H, qk_dim, v_dim,
                d_l0_qkv_base, d_l0_qkv_base + d_qk, d_l0_qkv_base + 2 * d_qk,
                d_b_u_all_base, h_tot, 0, a_base.data(), false, d_l0_logits_base,
                l0_cols, l0_cols, l0_cols);
            if (cfg.use_layer_norm) {
              se_rmsnorm_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                  a_base.data(), P + lay.norm_a0.off, a_base.data(), B_c * ne, d_a);
            }
          } else if (d_idx < n_dense && lay.dense_steps[d_idx] == t) {
            const auto& da = lay.dense_attn[d_idx];
            const auto& dm = lay.dense_mlp[d_idx];
            T* dn_buf = d_dn_qkvga_base[d_idx];
            blas::gemm<T>(ctx, g_base, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols),
                          DeviceMatrixView<T>(dn_buf, B_c * ne, dn_cols));
            DeviceArenaScope dn_tmp_scope(arena);
            // Keep `dn_buf` clean (stores pure `g @ W_q`, `K`, `V`, `g @ W_ga`); compute Q_tot in scratch!
            T* q_tot = arena.alloc<T>(B_c * ne * d_qk);
            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                q_tot, d_qk * sizeof(T), dn_buf, dn_cols * sizeof(T), d_qk * sizeof(T),
                B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                          B_c * ne, d_qk, d_a, inv_sqrt_qk, a_base.data(), d_a,
                          P + da.q_w_a.off_w, d_qk, T(1), q_tot, d_qk);
            se_base_biased_attn_kernel<T><<<attn_blks, 128, smem_attn, ctx.stream()>>>(
                B_c, ne, H, qk_dim, v_dim,
                q_tot, dn_buf + d_qk, dn_buf + 2 * d_qk,
                d_b_u_all_base, h_tot, (1 + d_idx) * H, a_base.data(), true, nullptr,
                d_qk, dn_cols, dn_cols);

            T* h_tmp = arena.alloc<T>(B_c * ne * d_a);
            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                h_tmp, d_a * sizeof(T), dn_buf + 2 * d_qk + d_a, dn_cols * sizeof(T),
                d_a * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                          B_c * ne, d_a, d_a, T(1), a_base.data(), d_a,
                          P + dm.w_aa.off_w, d_a, T(1), h_tmp, d_a);
            const T* ns_a = cfg.use_layer_norm ? (P + lay.dense_norm_a[d_idx].off) : nullptr;
            se_fused_tanh_res_g0_rmsnorm_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
                a_base.data(), h_tmp, P + dm.off_b_a, nullptr, nullptr, ns_a,
                a_base.data(), B_c * ne, d_a);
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
        se_deinterleave_spins_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns0, s1, ns1, d_a, a_base.data(), a_spin);

        T* olr_spin = arena.alloc<T>(B_c * ne * mr_act);
        {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay.active_spin_counts[ch];
            blas::gemm<T>(ctx,
                          ConstDeviceMatrixView<T>(a_spin + r_off * d_a, B_c * ns, d_a),
                          ConstDeviceMatrixView<T>(P + lay.orbital_lr[ch].off_w + k_base * rank,
                                                   d_a, mr_act, mr_full),
                          DeviceMatrixView<T>(olr_spin + r_off * mr_act, B_c * ns, mr_act));
            r_off += B_c * ns;
          }
        }
        se_base_env_plr_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * mr_act + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, ns0, s1, ns1, k_base, K, k_tot, rank, null_lr,
                lr_pi0, lr_sig0, lr_pi1, lr_sig1, d_r_ae, olr_spin, d_env_lr_base, d_P_base);

        T* o1_spin = arena.alloc<T>(B_c * ne * m1_act);
        {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay.active_spin_counts[ch];
            blas::gemm<T>(ctx,
                          ConstDeviceMatrixView<T>(g_spin + r_off * d_g, B_c * ns, d_g),
                          ConstDeviceMatrixView<T>(P + lay.orbital_1e[ch].off_w + k_base * ne,
                                                   d_g, m1_act, m1_full),
                          DeviceMatrixView<T>(o1_spin + r_off * m1_act, B_c * ns, m1_act));
            r_off += B_c * ns;
          }
        }
        double* d_M_base_f64 = use_lemma ? arena.alloc<double>(B_c * K * ne * ne) : nullptr;
        se_base_a1e_and_m_f64_kernel<T>
            <<<static_cast<unsigned int>((B_c * K * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, ns0, s1, ns1, k_base, K, k_tot, rank, null_1e,
                o1_spin, orb1_b0, orb1_b1, e1_pi0, e1_sig0, e1_pi1, e1_sig1,
                d_r_ae, d_P_base, v_active, d_a1e_base, d_M_base_f64);

        if (use_lemma) {
          constexpr double kCondLimit = std::is_same_v<T, float> ? 1.0e3 : 1.0e5;
          launch_se_fp64_slogdet_inv_cond(
              ctx, arena, B_c * K, ne, d_M_base_f64, kCondLimit,
              d_signs_base, d_logdets_base, d_Minv_f64, d_det_bad);
          if (d_walker_fallback != nullptr) {
            se_reduce_walker_fallback_kernel
                <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, K, d_det_bad, d_walker_fallback);
          }

          // B_mat_f64[w, k] = V_active_f64[k] @ M_inv_f64[w, k]  (`[rank, ne] = [rank, ne] x [ne, ne]`)
          for (std::size_t k = 0; k < K; ++k) {
            blas::gemm_strided_batched<double>(
                ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                rank, ne, ne, 1.0,
                v_active_f64 + k * rank * ne, ne, 0LL,
                d_Minv_f64 + k * ne * ne, ne, static_cast<long long>(K * ne * ne),
                0.0,
                d_Bmat_f64 + k * rank * ne, ne, static_cast<long long>(K * rank * ne),
                B_c);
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
            DeviceMatrixView<T> pf_t = make_device_arena_matrix<T>(arena, B_c * u_len, kPairFeatDim);
            se_build_upair_rbf_base_kernel<T>
                <<<static_cast<unsigned int>((B_c * u_len * 32 + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, u_len, d_R_c, d_spins, pf_t.data(), up0);
            DeviceMatrixView<T> pctx_t = make_device_arena_matrix<T>(arena, B_c * u_len, pair_in);
            se_build_nj_pctx_upair_base_kernel<T>
                <<<static_cast<unsigned int>((B_c * u_len * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, u_len, d_u, pf_t.data(), d_u_ctx_base, pctx_t.data(), up0);
            DeviceMatrixView<T> h_t = make_device_arena_matrix<T>(arena, B_c * u_len, d_h);
            blas::gemm<T>(ctx, pctx_t, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_t);
            se_tanh_bias_kernel<T>
                <<<static_cast<unsigned int>((h_t.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    h_t.data(), P + lay.nj.off_b1, h_t.data(), B_c * u_len, d_h);
            DeviceMatrixView<T> z_t =
                (u_len == n_upairs) ? z_u : make_device_arena_matrix<T>(arena, B_c * u_len, 1);
            blas::gemm<T>(ctx, h_t, ConstDeviceMatrixView<T>(P + lay.nj.w2.off_w, d_h, 1), z_t);
            if (u_len < n_upairs) {
              FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                  z_u.data() + up0, n_upairs * sizeof(T), z_t.data(), u_len * sizeof(T),
                  u_len * sizeof(T), B_c, cudaMemcpyDeviceToDevice, ctx.stream()));
            }
          }
          z_u_ptr = z_u.data();
        }
        const std::size_t smem_je = (ne <= 256) ? (ne * sizeof(double)) : 0;
        se_base_jastrow_per_elec_kernel<T>
            <<<static_cast<unsigned int>(B_c), 128, smem_je, ctx.stream()>>>(
                B_c, ne, n_upairs, cfg.pair_jastrow_scale,
                1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0),
                d_R_c, z_u_ptr, add_simple_ee, jp.n_alpha,
                add_simple_ee ? (P + jp.off_ee_par) : nullptr,
                add_simple_ee ? (P + jp.off_ee_anti) : nullptr,
                d_j_tot_base, d_j_e_base);
      }
    }  // `base_tmp_scope` freed!

    // Only sync walker fallback when `ne` is too large for per-determinant in-SMEM direct LU
    std::vector<std::uint8_t> h_walker_fb(B_c, 0);
    bool any_walker_fb = false;
    if (d_walker_fallback != nullptr) {
      std::uint8_t* stg_fb = ctx.staging_ptr<std::uint8_t>(B_c);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg_fb, d_walker_fallback, B_c * sizeof(std::uint8_t),
                                          cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      for (std::size_t w = 0; w < B_c; ++w) {
        h_walker_fb[w] = stg_fb[w];
        if (stg_fb[w] != 0) any_walker_fb = true;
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
            for (int q = h_gq[g]; q < h_gq[g + 1]; ++q) h_fb_moves.push_back(q);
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
      if (n_ch == 2) h_idx_ch1.reserve(Q_c);
      std::vector<int> h_wt_wloc, h_wt_qstart, h_wt_qend;
      constexpr std::size_t kMovesPerTile = 64;
      std::size_t cur_w = static_cast<std::size_t>(h_gw[g0]);
      std::size_t cur_qs = 0;
      for (std::size_t g = g0; g < g1; ++g) {
        const std::size_t gw = static_cast<std::size_t>(h_gw[g]);
        const std::size_t g_qs = static_cast<std::size_t>(h_gq[g]) - q0;
        if (gw != cur_w) {
          for (std::size_t t0 = cur_qs; t0 < g_qs; t0 += kMovesPerTile) {
            h_wt_wloc.push_back(static_cast<int>(cur_w - w0));
            h_wt_qstart.push_back(static_cast<int>(t0));
            h_wt_qend.push_back(static_cast<int>(std::min(t0 + kMovesPerTile, g_qs)));
          }
          cur_w = gw;
          cur_qs = g_qs;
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
        h_wt_wloc.push_back(static_cast<int>(cur_w - w0));
        h_wt_qstart.push_back(static_cast<int>(t0));
        h_wt_qend.push_back(static_cast<int>(std::min(t0 + kMovesPerTile, Q_c)));
      }
      const std::size_t N_wtiles = h_wt_wloc.size();
      const std::size_t n0 = h_idx_ch0.size();
      const std::size_t n1 = h_idx_ch1.size();

      DeviceArenaScope move_scope(arena);
      // Pack all per-chunk host index arrays into ONE pageable HtoD upload (avoids async staging DMA race).
      const std::size_t pack_ints = 3 * N_wtiles + Q_c + ((n0 > 0 && n1 > 0) ? (n0 + n1) : 0);
      int* d_pack_meta = arena.alloc<int>(pack_ints);
      std::vector<int> h_pack(pack_ints);
      std::size_t p_off = 0;
      std::copy_n(h_wt_wloc.data(), N_wtiles, h_pack.data() + p_off);
      int* d_wt_wloc = d_pack_meta + p_off; p_off += N_wtiles;
      std::copy_n(h_wt_qstart.data(), N_wtiles, h_pack.data() + p_off);
      int* d_wt_qstart = d_pack_meta + p_off; p_off += N_wtiles;
      std::copy_n(h_wt_qend.data(), N_wtiles, h_pack.data() + p_off);
      int* d_wt_qend = d_pack_meta + p_off; p_off += N_wtiles;
      std::copy_n(h_move_slot.data(), Q_c, h_pack.data() + p_off);
      int* d_move_slot_chunk = d_pack_meta + p_off; p_off += Q_c;
      int* d_idx0_chunk = nullptr;
      int* d_idx1_chunk = nullptr;
      if (n0 > 0 && n1 > 0) {
        std::copy_n(h_idx_ch0.data(), n0, h_pack.data() + p_off);
        d_idx0_chunk = d_pack_meta + p_off; p_off += n0;
        std::copy_n(h_idx_ch1.data(), n1, h_pack.data() + p_off);
        d_idx1_chunk = d_pack_meta + p_off; p_off += n1;
      }
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_pack_meta, h_pack.data(), pack_ints * sizeof(int),
                                          cudaMemcpyHostToDevice, ctx.stream()));

      // -----------------------------------------------------------------------
      // Stage B.1: 1e Backbone on Moved Row `e` ONLY (`Q_c` rows!)
      // -----------------------------------------------------------------------
      T* d_l0_qkv_q = arena.alloc<T>(Q_c * l0_cols);
      std::vector<T*> d_dn_qkvga_q(n_dense, nullptr);
      for (std::size_t d = 0; d < n_dense; ++d) {
        d_dn_qkvga_q[d] = arena.alloc<T>(Q_c * dn_cols);
      }
      T* d_u_ctx_q = nj_enabled ? arena.alloc<T>(Q_c * d_u) : nullptr;
      T* d_da1e_q = arena.alloc<T>(Q_c * K * ne);
      T* d_env_lr_e_q = arena.alloc<T>(Q_c * K * rank);

      {
        DeviceArenaScope b1_scope(arena);
        T* d_r_ae_q = (na > 0) ? arena.alloc<T>(Q_c * na) : nullptr;
        DeviceMatrixView<T> g_q = make_device_arena_matrix<T>(arena, Q_c, d_g);
        DeviceMatrixView<T> g0_q = make_device_arena_matrix<T>(arena, Q_c, d_g);
        {
          DeviceArenaScope f_scope(arena);
          DeviceMatrixView<T> feat_q = make_device_arena_matrix<T>(arena, Q_c, d_in);
          se_build_1e_feat_rae_moves_kernel<T>
              <<<static_cast<unsigned int>((Q_c + 255) / 256), 256, 0, ctx.stream()>>>(
                  Q_c, q0, na, lay.feat_spec.cfg.rescale_inputs,
                  d_group_elec, d_move_group, d_move_pos_3, d_atoms, d_spins,
                  d_r_ae_q, feat_q.data());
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
                se_tanh_bias_kernel<T>
                    <<<static_cast<unsigned int>((zn.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                        zn.data(), P + mr.off_b, zn.data(), Q_c, mr.out_dim);
                z = zn;
              } else {
                const T* gs_ptr = (t > 0) ? (P + lay.g0_scale[t - 1].off) : nullptr;
                const T* ns_ptr = cfg.use_layer_norm ? (P + lay.norm_g[t].off) : nullptr;
                se_fused_tanh_res_g0_rmsnorm_kernel<T><<<rn_q_blks, 128, 0, ctx.stream()>>>(
                    g_in.data(), zn.data(), P + mr.off_b, g0_q.data(), gs_ptr, ns_ptr,
                    g_q.data(), Q_c, d_g);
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
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[0].off_w + k_base * ne,
                                                     d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch0, n0, m1_act));
            } else {
              T* d_g0 = arena.alloc<T>(n0 * d_g);
              se_gather_rows_by_idx_kernel<T>
                  <<<static_cast<unsigned int>((n0 * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                      n0, d_g, d_idx0_chunk, g_q.data(), d_g0);
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_g0, n0, d_g),
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[0].off_w + k_base * ne,
                                                     d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch0, n0, m1_act));
            }
          }
          if (n1 > 0) {
            d_o1_ch1 = arena.alloc<T>(n1 * m1_act);
            if (n0 == 0) {
              blas::gemm<T>(ctx, g_q,
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[1].off_w + k_base * ne,
                                                     d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch1, n1, m1_act));
            } else {
              T* d_g1 = arena.alloc<T>(n1 * d_g);
              se_gather_rows_by_idx_kernel<T>
                  <<<static_cast<unsigned int>((n1 * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                      n1, d_g, d_idx1_chunk, g_q.data(), d_g1);
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_g1, n1, d_g),
                            ConstDeviceMatrixView<T>(P + lay.orbital_1e[1].off_w + k_base * ne,
                                                     d_g, m1_act, m1_full),
                            DeviceMatrixView<T>(d_o1_ch1, n1, m1_act));
            }
          }
          const std::size_t tot_da = Q_c * (m1_act + K * rank);
          se_build_da1e_and_envlr_e_kernel<T>
              <<<static_cast<unsigned int>((tot_da + 255) / 256), 256, 0, ctx.stream()>>>(
                  Q_c, q0, w0, ne, na, s1, ns1, k_base, K, k_tot, rank,
                  use_lemma, null_1e, null_lr,
                  d_group_walker, d_group_elec, d_move_group, d_move_slot,
                  d_o1_ch0, d_o1_ch1, orb1_b0, orb1_b1,
                  e1_pi0, e1_sig0, e1_pi1, e1_sig1,
                  lr_pi0, lr_sig0, lr_pi1, lr_sig1,
                  d_r_ae_q, d_a1e_base, d_da1e_q, d_env_lr_e_q);
        }
      }  // `b1_scope` freed!

      // -----------------------------------------------------------------------
      // Stage B.2: Pair RBF + Pair Biases `b_e_q` + Exact Jastrow `j_tot_q`
      // -----------------------------------------------------------------------
      T* d_b_e_q = (h_tot > 0) ? arena.alloc<T>(Q_c * ne * h_tot) : nullptr;
      double* d_j_tot_q = any_jastrow ? arena.alloc<double>(Q_c) : nullptr;
      if (h_tot > 0 || any_jastrow) {
        const std::size_t pair_in = kPairFeatDim + 2 * d_u;
        const std::size_t smem_fused_b2 =
            align_up_se(kPairFeatDim * h_tot * sizeof(T)) +
            align_up_se(ne * 3 * sizeof(T)) +
            align_up_se(ne * sizeof(T)) +
            (nj_enabled ? (align_up_se(pair_in * d_h * sizeof(T)) +
                           align_up_se(d_h * sizeof(T)) * 2 +
                           align_up_se(ne * d_u * sizeof(T)) +
                           align_up_se(4 * d_u * sizeof(T)))
                        : 0);
        const bool can_fuse_b2 =
            (!nj_enabled || (d_u <= 32 && d_h <= 64)) && (smem_fused_b2 + 256 <= max_smem);
        if (can_fuse_b2) {
          configure_se_smem<1, T>(ctx.device_id(), se_pair_rbf_bias_jastrow_fused_kernel<T>,
                                  smem_fused_b2, def_smem, ctx.stream());
          se_pair_rbf_bias_jastrow_fused_kernel<T>
              <<<static_cast<unsigned int>(G_c), 128, smem_fused_b2, ctx.stream()>>>(
                  g0, G_c, q0, w0, ne, h_tot, nj_enabled, d_u, d_h, nj_scale, nj_alpha,
                  add_simple_ee, jp.n_alpha,
                  add_simple_ee ? (P + jp.off_ee_par) : nullptr,
                  add_simple_ee ? (P + jp.off_ee_anti) : nullptr,
                  d_group_walker, d_group_elec, d_group_q_offsets,
                  d_R_c, d_spins, d_move_pos_3, w_pair_cat,
                  d_u_ctx_base, d_u_ctx_q,
                  nj_enabled ? (P + lay.nj.w1.off_w) : nullptr,
                  nj_enabled ? (P + lay.nj.off_b1) : nullptr,
                  nj_enabled ? (P + lay.nj.w2.off_w) : nullptr,
                  d_j_tot_base, d_j_e_base, d_b_e_q, d_j_tot_q);
        } else {
          DeviceArenaScope b2_fb_scope(arena);
          DeviceMatrixView<T> pf_e = make_device_arena_matrix<T>(arena, Q_c * ne, kPairFeatDim);
          DeviceMatrixView<T> pctx_e =
              nj_enabled ? make_device_arena_matrix<T>(arena, Q_c * ne, pair_in)
                         : DeviceMatrixView<T>{};
          se_build_move_pair_rbf_pctx_kernel<T>
              <<<static_cast<unsigned int>((Q_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  Q_c, q0, w0, ne, nj_enabled, d_u,
                  d_group_walker, d_group_elec, d_move_group,
                  d_R_c, d_spins, d_move_pos_3, d_u_ctx_base, d_u_ctx_q,
                  pf_e.data(), pctx_e.data());
          if (h_tot > 0) {
            blas::gemm<T>(ctx, pf_e, ConstDeviceMatrixView<T>(w_pair_cat, kPairFeatDim, h_tot),
                          DeviceMatrixView<T>(d_b_e_q, Q_c * ne, h_tot));
          }
          T* z_e_ptr = nullptr;
          if (nj_enabled) {
            DeviceMatrixView<T> h_e = make_device_arena_matrix<T>(arena, Q_c * ne, d_h);
            blas::gemm<T>(ctx, pctx_e, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_e);
            se_tanh_bias_kernel<T>
                <<<static_cast<unsigned int>((h_e.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    h_e.data(), P + lay.nj.off_b1, h_e.data(), Q_c * ne, d_h);
            DeviceMatrixView<T> z_e = make_device_arena_matrix<T>(arena, Q_c * ne, 1);
            blas::gemm<T>(ctx, h_e, ConstDeviceMatrixView<T>(P + lay.nj.w2.off_w, d_h, 1), z_e);
            z_e_ptr = z_e.data();
          }
          if (any_jastrow) {
            se_reduce_move_jastrow_kernel<T>
                <<<static_cast<unsigned int>((Q_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                    Q_c, q0, w0, ne, nj_scale, nj_alpha, z_e_ptr, add_simple_ee, jp.n_alpha,
                    add_simple_ee ? (P + jp.off_ee_par) : nullptr,
                    add_simple_ee ? (P + jp.off_ee_anti) : nullptr,
                    d_group_walker, d_group_elec, d_move_group,
                    d_R_c, d_move_pos_3, d_j_tot_base, d_j_e_base, d_j_tot_q);
          }
        }
      }

      // -----------------------------------------------------------------------
      // Stage B.3: L0 Zero-Cancellation Incremental Attention + Fused RMSNorm
      // -----------------------------------------------------------------------
      DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, Q_c * ne, d_a);
      {
        const std::size_t smem_l0_base =
            align_up_se(4 * d_a * sizeof(T)) +
            align_up_se(4 * ne * sizeof(T)) +
            align_up_se(4 * d_qk * sizeof(T)) +
            align_up_se(4 * H * sizeof(T)) * 3 +
            align_up_se(d_a * sizeof(T));
        const std::size_t smem_l0_kv =
            smem_l0_base + align_up_se(ne * d_a * sizeof(T)) + align_up_se(ne * d_qk * sizeof(T));
        const T* norm_a0_ptr = cfg.use_layer_norm ? (P + lay.norm_a0.off) : nullptr;
        if (smem_l0_kv + 256 <= max_smem) {
          configure_se_smem<2, T>(ctx.device_id(), se_l0_incr_attn_rmsnorm_kernel<T, true>,
                                  smem_l0_kv, def_smem, ctx.stream());
          se_l0_incr_attn_rmsnorm_kernel<T, true>
              <<<static_cast<unsigned int>(G_c), 128, smem_l0_kv, ctx.stream()>>>(
                  g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot,
                  d_group_walker, d_group_elec, d_group_q_offsets,
                  d_l0_qkv_base, d_l0_logits_base, d_l0_qkv_q, d_b_e_q, norm_a0_ptr, a_cur.data());
        } else {
          configure_se_smem<3, T>(ctx.device_id(), se_l0_incr_attn_rmsnorm_kernel<T, false>,
                                  smem_l0_base, def_smem, ctx.stream());
          se_l0_incr_attn_rmsnorm_kernel<T, false>
              <<<static_cast<unsigned int>(G_c), 128, smem_l0_base, ctx.stream()>>>(
                  g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot,
                  d_group_walker, d_group_elec, d_group_q_offsets,
                  d_l0_qkv_base, d_l0_logits_base, d_l0_qkv_q, d_b_e_q, norm_a0_ptr, a_cur.data());
        }
      }

      // -----------------------------------------------------------------------
      // Stage B.4: Dense Steps (`dense_attn` + `dense_mlp` + RMSNorm)
      // -----------------------------------------------------------------------
      if (n_dense > 0) {
        DeviceArenaScope dn_scope(arena);
        DeviceMatrixView<T> qa_buf = make_device_arena_matrix<T>(arena, Q_c * ne, d_qk);
        DeviceMatrixView<T> ha_buf = make_device_arena_matrix<T>(arena, Q_c * ne, d_a);
        const unsigned int dm_blks = static_cast<unsigned int>((Q_c * ne * 32 + 127) / 128);

        for (std::size_t d = 0; d < n_dense; ++d) {
          const auto& da = lay.dense_attn[d];
          const auto& dm = lay.dense_mlp[d];
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
                        Q_c * ne, d_qk, d_a, inv_sqrt_qk, a_cur.data(), d_a,
                        P + da.q_w_a.off_w, d_qk, T(0), qa_buf.data(), d_qk);

          launch_se_dense_attn<T>(
              ctx, N_wtiles, g0, G_c, q0, w0, ne, H, qk_dim, v_dim, h_tot, (1 + d) * H,
              d_wt_wloc, d_wt_qstart, d_wt_qend,
              d_group_walker, d_group_elec, d_group_q_offsets, d_move_group,
              d_dn_qkvga_base[d], d_b_u_all_base, d_dn_qkvga_q[d], d_b_e_q,
              qa_buf.data(), a_cur.data());

          blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), ha_buf);
          const T* ns_a = cfg.use_layer_norm ? (P + lay.dense_norm_a[d].off) : nullptr;
          se_dense_mlp_res_rmsnorm_kernel<T><<<dm_blks, 128, 0, ctx.stream()>>>(
              Q_c, q0, w0, ne, d_a, dn_cols, 2 * d_qk + d_a,
              d_group_walker, d_group_elec, d_move_group,
              d_dn_qkvga_base[d], d_dn_qkvga_q[d], ha_buf.data(), P + dm.off_b_a, ns_a,
              a_cur.data());
        }
      }

      // -----------------------------------------------------------------------
      // Stage B.5: `olr = a_cur @ W_lr` + Exact FP64 Slater (Rank-(R+1) or Direct)
      // -----------------------------------------------------------------------
      double* d_signs_q = arena.alloc<double>(Q_c * K);
      double* d_logdets_q = arena.alloc<double>(Q_c * K);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        DeviceArenaScope sl_scope(arena);
        const std::size_t mr_act = K * rank;
        const std::size_t mr_full = k_tot * rank;
        T* d_a_spin = arena.alloc<T>(Q_c * ne * d_a);
        T* d_olr_spin = arena.alloc<T>(Q_c * ne * mr_act);

        se_deinterleave_spins_kernel<T>
            <<<static_cast<unsigned int>((Q_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                Q_c, ne, ns0, s1, ns1, d_a, a_cur.data(), d_a_spin);

        if (n_ch == 2 && ns0 == ns1 &&
            lay.orbital_lr[1].off_w >= lay.orbital_lr[0].off_w) {
          blas::gemm_strided_batched<T>(
              ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans,
              Q_c * ns0, mr_act, d_a, T(1),
              d_a_spin, d_a, static_cast<long long>(Q_c * ns0 * d_a),
              P + lay.orbital_lr[0].off_w + k_base * rank, mr_full,
              static_cast<long long>(lay.orbital_lr[1].off_w - lay.orbital_lr[0].off_w),
              T(0), d_olr_spin, mr_act, static_cast<long long>(Q_c * ns0 * mr_act), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay.active_spin_counts[ch];
            blas::gemm<T>(ctx,
                          ConstDeviceMatrixView<T>(d_a_spin + r_off * d_a, Q_c * ns, d_a),
                          ConstDeviceMatrixView<T>(P + lay.orbital_lr[ch].off_w + k_base * rank,
                                                   d_a, mr_act, mr_full),
                          DeviceMatrixView<T>(d_olr_spin + r_off * mr_act, Q_c * ns, mr_act));
            r_off += Q_c * ns;
          }
        }

        if (use_lemma) {
          const std::size_t dim = rank + 1;
          const std::size_t ne_pad = (ne & 1u) ? ne : (ne + 1);
          const std::size_t smem_no_minv =
              align_up_se(ne * rank * sizeof(T), 16) +
              align_up_se(8 * ne * sizeof(T), 16) * 2 +
              align_up_se(8 * dim * dim * sizeof(double), 16) +
              align_up_se(8 * dim * sizeof(double), 16);
          const std::size_t smem_with_minv =
              smem_no_minv +
              align_up_se(ne * ne_pad * sizeof(T), 16) +
              align_up_se(ne * rank * sizeof(T), 16) * 2;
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
          constexpr double kMaxCLimit = std::is_same_v<T, float> ? 1.0e3 : 1.0e5;
          constexpr double kMinPivRatio = std::is_same_v<T, float> ? 1.0e-4 : 1.0e-7;

          const dim3 wt_grid(static_cast<unsigned int>(K), static_cast<unsigned int>(N_wtiles));
          auto launch_lemma = [&](auto rank_tag, auto smem_tag) {
            constexpr int kR = decltype(rank_tag)::value;
            constexpr bool kM = decltype(smem_tag)::value;
            auto kernel = se_rank_rp1_lemma_walker_kernel<T, kR, kM>;
            configure_se_smem<100 + kR * 2 + (kM ? 1 : 0), T>(
                ctx.device_id(), kernel, smem_lem, def_smem, ctx.stream());
            kernel<<<wt_grid, 256, smem_lem, ctx.stream()>>>(
                N_wtiles, q0, Q_c, ne, ns0, s1, ns1, K, rank, kMaxCLimit, kMinPivRatio,
                d_wt_wloc, d_wt_qstart, d_wt_qend, d_group_elec, d_move_group,
                can_direct_smem ? d_det_bad : nullptr,
                d_Minv_f64, d_Bmat_f64, d_a1e_base, d_P_base, d_env_lr_base,
                d_signs_base, d_logdets_base, d_da1e_q, d_env_lr_e_q, d_olr_spin,
                d_direct_cnt, d_direct_ql, d_direct_k, d_move_fb, d_move_fb_cnt,
                d_signs_q, d_logdets_q);
          };
          if (rank == 16) {
            if (use_smem_minv) launch_lemma(std::integral_constant<int, 16>{}, std::true_type{});
            else launch_lemma(std::integral_constant<int, 16>{}, std::false_type{});
          } else {
            if (use_smem_minv) launch_lemma(std::integral_constant<int, 0>{}, std::true_type{});
            else launch_lemma(std::integral_constant<int, 0>{}, std::false_type{});
          }

          if (can_direct_smem) {
            unsigned int* stg_cnt = ctx.staging_ptr<unsigned int>(1);
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(stg_cnt, d_direct_cnt, sizeof(unsigned int),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
            const std::size_t n_direct = static_cast<std::size_t>(stg_cnt[0]);
            if (n_direct > 0) {
              configure_se_smem<4, T>(ctx.device_id(), se_direct_flagged_slater_kernel<T>,
                                      smem_direct_slater, def_smem, ctx.stream());
              se_direct_flagged_slater_kernel<T>
                  <<<static_cast<unsigned int>(n_direct), 256, smem_direct_slater, ctx.stream()>>>(
                      n_direct, q0, w0, Q_c, ne, ns0, s1, ns1, K, rank,
                      d_direct_ql, d_direct_k, d_group_walker, d_group_elec, d_move_group,
                      d_a1e_base, d_env_lr_base, v_active, d_da1e_q, d_env_lr_e_q, d_olr_spin,
                      d_signs_q, d_logdets_q);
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
                if (any_walker_fb && h_walker_fb[wl] != 0) continue;
                for (int q = h_gq[g]; q < h_gq[g + 1]; ++q) {
                  const std::size_t ql = static_cast<std::size_t>(q) - q0;
                  if (h_move_fb[ql] != 0) h_fb_moves.push_back(q);
                }
              }
            }
          }
        } else if (ne <= 4) {
          const std::size_t n_qk = Q_c * K;
          se_direct_tiny4_slater_kernel<T>
              <<<static_cast<unsigned int>((n_qk + 255) / 256), 256, 0, ctx.stream()>>>(
                  Q_c, q0, w0, ne, ns0, s1, ns1, K, rank,
                  d_group_walker, d_group_elec, d_move_group,
                  d_a1e_base, d_env_lr_base, v_active, d_da1e_q, d_env_lr_e_q, d_olr_spin,
                  d_signs_q, d_logdets_q);
        } else {
          const dim3 sl_grid(static_cast<unsigned int>(G_c), static_cast<unsigned int>(K));
          const std::size_t smem_small =
              align_up_se(ne * ne * sizeof(double)) +
              align_up_se(rank * ne * sizeof(double)) +
              align_up_se(ne * rank * sizeof(T)) +
              align_up_se(4 * ne * ne * sizeof(double)) +
              align_up_se(4 * ne * sizeof(double));
          configure_se_smem<5, T>(ctx.device_id(), se_direct_small_slater_kernel<T>,
                                  smem_small, def_smem, ctx.stream());
          se_direct_small_slater_kernel<T><<<sl_grid, 128, smem_small, ctx.stream()>>>(
              g0, G_c, q0, w0, Q_c, ne, ns0, s1, ns1, K, rank,
              d_group_walker, d_group_elec, d_group_q_offsets,
              d_a1e_base, d_env_lr_base, v_active, d_da1e_q, d_env_lr_e_q, d_olr_spin,
              d_signs_q, d_logdets_q);
        }
      }

      // Stage B.6: Combine LogSumExp + Jastrow + state_scale
      se_combine_logsumexp_kernel<T>
          <<<static_cast<unsigned int>((Q_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              Q_c, q0, w0, K, d_group_walker, d_move_group, d_walker_fallback,
              d_signs_q, d_logdets_q, d_j_tot_q, s_scale, d_sign_out, d_log_abs_out);

      g0 = g1;
    }

    // Evaluate any singular / ill-conditioned fallback moves via exact full `eval_log_psi_batch`
    if (!h_fb_moves.empty()) {
      const std::size_t n_fb = h_fb_moves.size();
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
        se_build_fallback_R_kernel<T>
            <<<static_cast<unsigned int>((cnt * D + 255) / 256), 256, 0, ctx.stream()>>>(
                cnt, ne, d_fb_idx, d_group_walker, d_group_elec, d_move_group,
                d_R_base, d_move_pos_3, d_R_fb);
        eval_log_psi_fallback_fn(ctx, cnt, d_R_fb, d_s_fb, d_la_fb);
        se_scatter_fallback_out_kernel<T>
            <<<static_cast<unsigned int>((cnt + 255) / 256), 256, 0, ctx.stream()>>>(
                cnt, d_fb_idx, d_s_fb, d_la_fb, d_sign_out, d_log_abs_out);
      }
    }

    g_cursor = g_w_end;
  }
}

}  // namespace ferminet::cuda::nf_se
